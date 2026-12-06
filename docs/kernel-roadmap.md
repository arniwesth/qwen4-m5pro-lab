# Metal 4 / NAX GPU Kernel Roadmap (M5 Pro + Qwen4-35B-A3B + DFlash2)

This document captures the byte-level roofline analysis and concrete JIT Metal shader targets identified in [`arniwesth/omlx`](https://github.com/arniwesth/omlx) (`custom-m5pro` branch) on Apple M5 Pro (`applegpu_g17s`, 20 GPU cores with Metal 4 NAX, ~307 GB/s unified memory, 48 GB RAM).

---

## 1. Execution Model: Runtime JIT `mx.fast.metal_kernel`

oMLX accelerates Qwen4 on Apple Silicon across three kernel layers:
1. **Stock MLX kernels** (`mlx 0.32.5`) — general `quantized_matmul`, `gather_qmm`, SDPA.
2. **Precompiled `.metallib` / C++ extensions** (`omlx/custom_kernels/{attention,lowbit,oqh,quant_matmul,sparse_index}`) — requires Xcode's `metal` compiler to rebuild.
3. **260 runtime-JIT Metal shaders (`mx.fast.metal_kernel`)** — raw Metal Shading Language (MSL) strings inside Python modules, compiled at runtime by the macOS Metal driver (including Metal 4 `matmul2d` NAX instructions via `omlx/custom_kernels/nax_tiles.py`) with **zero Xcode dependency**.

All four targets below live entirely in layer 3 (`mx.fast.metal_kernel`) and can be profiled, edited, verified for numerical parity, and A/B benchmarked directly in Python.

---

## 2. Exact Weight-Traffic Roofline (`Qwen4-35B-A3B-oQ4e-mtp`)

Model geometry (`config.json`):
- `40` layers: `30` Gated DeltaNet (GDN, 8-bit g64) + `10` Qwen Sparse Attention (QSA, 4/8-bit g64)
- `256` routed MoE experts (`top_k = 8`, `hidden = 2048`, `inter = 512`, 4-bit g64 → `1.77 MB` / expert)
- `40` shared experts (`8-bit g128` → `3.24 MB` / layer → `130 MB` total)
- `80` hyper-connection blocks (2 per layer, `8-bit g64`)
- `lm_head`: `248,320 × 2048` (`6-bit g64` → **`413.2 MB`**)
- `DFlash2` drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, 4-bit g64 NAX-packed → **`~200 MB`**)
- Fixed dense traffic per verify cycle: **`~2.01 GB`**

| Verify Rows (`M`) | Est. Unique Experts / Layer | Dense Fixed | MoE Experts (40L) | Total Min DRAM Read | Floor @307 GB/s | Floor @260 GB/s | Measured Today | Unclaimed Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M=1` | 8 | 2.01 GB | 0.57 GB | **2.57 GB** | 8.4 ms | 9.9 ms | ~17–19 ms | ~7–9 ms |
| `M=3` | ~21 | 2.01 GB | 1.49 GB | **3.49 GB** | 11.4 ms | 13.4 ms | ~24 ms | ~10–12 ms |
| `M=6` | ~38 | 2.01 GB | 2.69 GB | **4.70 GB** | 15.3 ms | 18.1 ms | ~29–31 ms | ~11–13 ms |
| `M=8` | ~48 | 2.01 GB | 3.40 GB | **5.41 GB** | 17.6 ms | 20.8 ms | ~31–36 ms | ~11–15 ms |

---

## 3. Target Kernels (Ranked by Expected Gain)

### Target 1 (Highest Priority): Expert-Deduplicated + Shared-Once MoE Verify (`M = 2..16`)
- **Current code:** `omlx/patches/qwen35_moe_routed_decode.py` (`routed_verify_window`, `WINDOW_MAX_ROWS = 16`).
- **Bottleneck:** Currently dispatches `M` independent 1-row `qmv_fast` slices (`grid=(32, plan.gate_up_grid[1] * rows, 1)`), even for non-row-exact `DFlash2` (`is_verify_armed()`) and multi-request batching (`batch=4`).
  - Loads the `130 MB` 8-bit shared expert **`M` times** (`1.04 GB` at `M=8`, relying on SLC hits).
  - Loads every overlapping routed expert once per hitting token instead of once per unique expert across the `M` rows.
  - Uses scalar `qmv_fast` instead of M5 NAX `matmul2d`.
- **Design:** For non-row-exact verify (`not is_row_exact_armed()`):
  1. Compute router logits + top-k for all `M` rows (`M × 8` pairs).
  2. Run a tiny threadgroup-local sort/compact to group pairs by unique expert ID (`expert_id -> row_mask / row_list`, at most `min(256, 8*M)` unique experts).
  3. Stream each unique expert's `gate_up` and `down` weights **once** from DRAM against all rows in its group, and run the 8-bit shared expert **once** across all `M` rows (`nax_skinny_qmm` / multi-row GEMM).
- **Expected impact:** Cuts MoE + shared memory traffic by 25–45% at `M=6..8` and during 4-way parallel `omp` workloads; should significantly shrink the `24 ms → 36 ms` penalty between `M=3` and `M=8`.

### Target 2: 6-bit & 4-bit NAX `skinny_qmm` at `M = 2..8` (`lm_head` + QSA)
- **Current code:** `omlx/patches/qwen35_verify_qmm.py` (`skinny_eligible`), `omlx/custom_kernels/nax_skinny_qmm.py`.
- **Bottleneck:** `skinny_eligible` sets `min_rows = 7 if b == 8 else 9`, so:
  - `lm_head` (`6-bit g64`, `N=248,320`, `K=2048`, **413 MB**) never hits NAX `skinny_qmm` during `M=2..8` DFlash2 verify.
  - 4-bit QSA projections also skip NAX `skinny_qmm` below `M=9`.
- **Design:** Benchmark `nax_skinny_qmm` (and specialized `BN=32/64` wide-N schedules for `lm_head`) at `M=2..8` for `bits=4, 6`, and lower `min_rows` empirically where NAX beats `vk`/`msg` on M5 Pro's 20 cores.

### Target 3: Extend Fused Hyper-Connections V2 Beyond `_V2_MAX_ROWS = 6`
- **Current code:** `omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/hc_fused.py` (`_V2_MAX_ROWS = 6`).
- **Bottleneck:** All `80` hyper-connection blocks drop out of the V2 fused path whenever DFlash2 verifies `M=7` or `M=8` rows (PR `#6031` only added a fused path for `> 16` rows).
- **Design:** Extend V2 threadgroup register/accumulator layout to support `M=7..8` (and optionally `9..16`) cleanly, verifying exact tolerance vs reference.

### Target 4: M5 Pro `20`-Core Occupancy & Split-K Autotuning
- **Current code:** `qwen35_verify_qmm.py` (`_MSG_NSG = 8`), `qwen35_gdn_prework.py`, `qsa_fast.py`.
- **Observation:** `get_gpu_core_count()` returns `20` on M5 Pro, whereas many hardcoded threadgroup / split-K parameters were tuned on 40–80 core M3 Ultra / M5 Max GPUs.
- **Design:** Microbenchmark split-K and threadgroup sizing across `[2, 4, 8]` simdgroups on 20 cores and parameterize by `get_gpu_core_count()`.

---

## 4. Empirical Profile & Completed Kernel Results (M5 Pro 20-Core, Cold-DRAM 40L)

Running [`profiler/profile_qwen4_verify.py`](../profiler/profile_qwen4_verify.py) across all 40 layers (zero SLC cheating) refined our priorities immediately:

- **Already near DRAM roofline (deprioritized):**
  - `lm_head` (`413 MB`, 6-bit g64): `1.67–2.24 ms` (~200–245 GB/s). Stock MLX `quantized_matmul` already matches or beats `sg8` / `nax_skinny` on M5 Pro.
  - `GDN (30L)`: `5.19 ms @ M=1` → `6.19 ms @ M=8` → `6.61 ms @ M=16` (~200 GB/s, nearly flat).
- **Shipped — Target 1 (Metal 4 NAX Expert-Deduplicated + Folded-Shared MoE Verify, `arniwesth/omlx@5dc12c0`):**
  - Integrated in `omlx/patches/qwen35_moe_dedup_nax.py` (5 GPU launches/layer, zero CPU-GPU sync, `5 <= M <= 16`).
  - Independent 40-layer cold-DRAM speedups (correlated code activations / worst-case IID):
    - `M=6`: `9.22 → 8.14 ms` (`1.13×`) / `12.30 → 11.97 ms` (`1.03×`)
    - `M=8`: `11.42 → 8.98 ms` (**`1.27×`**, `236 GB/s` end-to-end) / `15.89 → 14.82 ms` (`1.07×`)
    - `M=12`: `15.74 → 10.33 ms` (**`1.52×`**) / `22.40 → 19.92 ms` (`1.12×`)
    - `M=16`: `20.33 → 11.44 ms` (**`1.78×`**, `240 GB/s` end-to-end) / `28.74 → 24.26 ms` (`1.18×`)
  - End-to-end streaming impact: `dflash2-q4-nativekv` reached **`116.6 tok/s` avg (`184.2 tok/s` `code-pure`)**, `M=8` verify dropped `-1.7 to -2.1 ms/cycle` across every workload, 4-way `omp bench --par 4` rose from `145–160` → **`153–169 tok/s` aggregate** with TTFT p50 down from `447ms` → `292ms`, and greedy parity remained **`EXACT_MATCH=True`**.
- **Shipped — QSA Fused Masked Verify Dispatch (`arniwesth/omlx@b58530e`):**
  - Enabled `prefer_masked` for `<= 16` rows on M5 NAX GPUs (`1.23×–2.62×` faster QSA on rank-2 text-only checkpoints across 2.5K–32K context).

## 5. Verification Protocol

Every kernel change must pass:
1. **Unit numerical accuracy** against the unfused MLX reference (`mx.allclose` in BF16/FP32).
2. **Greedy bit-exact parity** (`temperature=0.0`) on coding prompts vs baseline `custom-m5pro`.
3. **End-to-end SSE benchmark** (`benchmarks/bench_sse.py`) under `caffeinate -dim` with clean per-run salts.
