# qwen4-m5pro-lab

Empirical optimization, Metal 4 / NAX GPU kernel research, and reproducible benchmarking for running **Qwen4-35B-A3B** (55B total with 20B PLE table, 3B active MoE, 30 Gated DeltaNet + 10 Qwen Sparse Attention layers, 262K context) at maximum speed on an **Apple M5 Pro 48 GB** (`20`-core Metal 4 GPU with per-core Neural Accelerators / NAX, ~307 GB/s unified memory).

Companion oMLX fork with custom Metal/NAX kernel patches and rebased PRs: **[arniwesth/omlx](https://github.com/arniwesth/omlx)** (`custom-m5pro` branch).

Interactive GitHub Pages site: **[arniwesth.github.io/qwen4-m5pro-lab](https://arniwesth.github.io/qwen4-m5pro-lab/)** (including the **[Metal 4 / NAX GPU Kernel Stack visual guide](https://arniwesth.github.io/qwen4-m5pro-lab/docs/m5pro-gpu-kernel-stack.html)**).

---

## Measured Progression (Apple M5 Pro 48 GB, macOS 27.2.1)

All numbers measured end-to-end over SSE streaming with [`benchmarks/bench_sse.py`](benchmarks/bench_sse.py) under `caffeinate -dim` (prevents macOS idle display-sleep indexing from halving GPU throughput). Every DFlash2 configuration verified **bit-for-bit greedy parity** (`temperature=0.0`, `EXACT_MATCH=True`) against Lightning MTP.

| Configuration | Avg Decode | `code-pure` | `code-gen` | `think+code` | `div14k` Prefill (TTFT) | `div14k` Cold / Warm Decode | Warm TTFT | Active GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline `llama.cpp` (`UD-Q4_K_XL`, 64K) | 55.8 t/s | — | — | — | ~1,000 t/s | — | — | 30.4 GiB |
| `mlx-lm` Server V2 (`qwen4-moe` PR #2140) | 51.5 t/s | 53.2 t/s | 52.0 t/s | 51.6 t/s | 1,746 t/s (8.00s) | 49.6 / 51.0 t/s | 7.32s | ~23 GB |
| Tuned `llama.cpp` (`ngram + draft-mtp`, 256K) | 72.4 t/s | 85.6 t/s | 77.2 t/s | 74.0 t/s | 987 t/s (14.16s) | 69.6 / — t/s | 0.30s | 28.7 GiB |
| Stock `oMLX 0.8.5` (`oQ4e-mtp`, INT8 A8 + MTP) | 95.1 t/s | 112.2 t/s | 90.2 t/s | 102.4 t/s | 2,702 t/s (5.17s) | 90.4 / 80.3 t/s | 0.78s | 21.2 GB |
| `custom-m5pro` MTP (`max_depth=5`, tuned) | 98.6 t/s | 111.3 t/s | 100.4 t/s | 106.1 t/s | 2,961 t/s (4.72s) | 92.0 / 83.4 t/s | 0.74s | 21.2 GB |
| `custom-m5pro` DFlash2 Q4 + `affine8` QSA KV | 97.0 t/s | 150.4 t/s | 92.1 t/s | 105.4 t/s | 2,893 t/s (4.83s) | 69.4 / 67.5 t/s | 0.74s | 22.0 GB |
| `custom-m5pro` DFlash2 BF16 `fixed8` (`block=8`) | 99.2 t/s | **186.4 t/s** | 75.6 t/s | 104.5 t/s | 3,088 t/s (4.52s) | 69.7 / 59.6 t/s | 0.71s | 21.7 GB |
| `custom-m5pro` DFlash2 Q4 `fixed8` (`block=8`) | 107.5 t/s | 174.6 t/s | 90.5 t/s | 114.3 t/s | 2,984 t/s (4.68s) | 95.6 / 62.6 t/s | 0.74s | 22.0 GB |
| `custom-m5pro` DFlash2 BF16 `adaptive` | 107.6 t/s | 166.8 t/s | 93.4 t/s | 114.3 t/s | 2,884 t/s (4.84s) | 82.4 / 81.4 t/s | 0.75s | 21.7 GB |
| `custom-m5pro` DFlash2 Q4 NAX `adaptive` (stock MoE) | 112.4 t/s | 161.5 t/s | 98.8 t/s | 123.2 t/s | 3,085 t/s (4.53s) | 95.3 / 83.1 t/s | 0.71s | 21.4–22.1 GB |
| Daily Driver v1: + Metal 4 NAX Dedup MoE (`5dc12c0`) | 116.6 t/s | 184.2 t/s | 104.7 t/s | 120.9 t/s | 3,072 t/s (4.55s) | 89.8 / 83.5 t/s | 0.72s | 21.4–22.1 GB |
| **Combined NAX Stack (`main` + PR #1/#2/#3, `adaptive`, `block=8`)** | **116.4 t/s** | **162.9 t/s** | **109.4 t/s** | **133.1 t/s** | **3,079 t/s (4.54s)** | **92.5 / 83.9 t/s** | **0.71s** | **21.4–22.1 GB** |
| **Combined NAX Stack (`main` + PR #1/#2/#3, `fixed8`, `block=8`)** | **116.8 t/s** | **235.4 t/s** | 86.2 t/s | 117.3 t/s | 2,924 t/s (4.78s) | 75.7 / — t/s | 0.76s | 21.4–22.1 GB |
| **Wave 1–3 Full NAX Stack (`custom-m5pro` + PR #4, `adaptive`, `block=8`)** | **119.6 t/s** | **169.9 t/s** | **120.5 t/s** | **140.0 t/s** | **3,005 t/s (4.65s)** | **87.4 / 82.4 t/s** | **0.72s** | **21.4–22.1 GB** |
| **Wave 4 Full NAX Stack (`custom-m5pro` + PR #5, `adaptive`, `block=8`)** | **127.8 t/s** | **187.0 t/s** | **157.0 t/s** | **124.4 t/s** | **3,070 t/s (4.55s)** | **103.5 / 66.8 t/s** | **0.82s** | **21.6–22.6 GB** |
| **Wave 5 Exact Block Verify + Calibrated DFlash2 (`custom-m5pro` + PR #6, `adaptive`)** | **125.9 t/s** | **196.5 t/s** | 107.6 t/s | 107.0 t/s | 2,758 t/s (5.07s) | **93.7 / 124.4 t/s** | 0.89s | **21.6–22.6 GB** |
| **Wave 6 Front D Free-Branching Trees + Lossless `TreeBlockVerify` (`custom-m5pro` + PR #7, 3-rep mean)** | **133.6 t/s** | **203.2 t/s** | **114.0 t/s** | **153.3 t/s** | **2,985–3,070 t/s** | **110.2 / 96.0 t/s** | **0.78s** | **21.6–22.6 GB** |
| **Wave 7 Cycle-Latency Cuts (`custom-m5pro` + PR #8, paired 3-rep mean vs W6 `122.6 t/s`)** | **133.5 t/s** *(peak `140.3`)* | **208.2 t/s** *(peak `243.9`)* | **121.0 t/s** *(peak `160.3`)* | **144.6 t/s** *(peak `177.0`)* | **2,985–3,070 t/s** | **102.5 / 91.2 t/s** *(`24.76 ms/c`)* | **0.78s** | **22.2–22.6 GB** |

Real coding-agent (`omp`), long-context, and concurrent telemetry on **`custom-m5pro` (`arniwesth/omlx` PR #1–#8)**:
- **Wave 7 (`PR #8`, O(1) QSA Tree Rollback + Vectorized SSD-PLE + Shadow Q4 DFlash `lm_head` + In-Place Ring KV) paired wins:**
  - **Paired 3-rep live SSE (`bench_sse.py`, back-to-back vs Wave 6 `8350a00`):** **`133.5 t/s`** `[128.9, 131.3, 140.3]` vs Wave 6 `122.6 t/s` `[118.9, 125.0, 123.8]` (**`+8.9%`** — every Wave 7 rep beat every baseline rep), **`code-pure` `208.2 t/s` (`+13.2%`, peak `243.9 t/s`)**, **`code-gen` `121.0 t/s` (`+14.9%`, peak `160.3 t/s`)**, **`think+code` `144.6 t/s` (`+13.9%`, peak `177.0 t/s`)**, deterministic **Greedy `think+code` `123.4 t/s` (`+8.3%`)**, **`div14k-warm` `24.76 ms/c` (`-1.07 ms/c`)**, **`tool-call` `22.55 ms/c` (`-2.27 ms/c`)**, and **`PAR-4` `188.4 / 191.9 t/s` (`+3.2%–3.3%`)**.
  - **Real `omp` 23.5K-token marathon (`11.4K → 34.9K`, `6,675` cycles):** Backbone latency dropped another **`-1.28 ms/cycle`** (`26.50 → 25.22 ms/cycle`, `25.84 ms/cycle` total), acceptance stayed flat at **`76.5%`** (zero loss from draft-only Q4 `g128` shadow `lm_head`), pure non-copy decode rose **`119.7 → 123.1 t/s` (`+2.8%`)**, full-turn pure decode **`130.9 t/s`** (with a `260.6 t/s` / `8.29 t/c` tail after two `omp` title handoffs and `381.6 t/s` combined during concurrent `33K` overlap), `0` post-handoff `d1` lock-ins, `0` warnings/errors, and **`0.000 GB`** GPU leak.
- **Wave 6 (`PR #7`, Front D Free-Branching DFlash2 Trees + Lean 4-Verified Lossless `TreeBlockVerify`) real-world & 90.5K-context milestones:**
  - **Real `omp` 11-minute, 36-turn, 90.5K-context marathon (`69,071` generated tokens across `20,307` cycles):**
    - Turn 1 (`11.4K → 31.6K`, same `20,158`-token benchmark prompt): **`142.2 t/s` pure decode / `139.2 t/s` end-to-end** (`0.32s` TTFT, **`76.8%` acceptance**, **`3.85 tok/cycle`**, `26.50 ms/cycle` backbone, `0.025 ms/cycle` tree verify — **+16.6 t/s over Wave 5, +25.1 t/s over Wave 4, +39.8 t/s over Wave 3!**).
    - Deep-context scaling: **`136.7 t/s`** (`3.99 t/c`, `81.8%` acc) at `36.6K`, **`125.2 t/s`** (`27.04 ms/c`) at `57.4K`, **`120.9 t/s` pure / `118.3 t/s` e2e** (`16,521` tok, `79.7%` acc, `28.26 ms/c`) across **`72.4K → 88.9K` context**, and **`28.03 ms/cycle`** flat at **`90.5K` context** (overall 36-turn average: **`122.6 t/s` pure**, `3.40 tok/cycle`, `27.15 ms/c`, **`0` post-handoff lock-ins**, **`0.000 GB`** GPU leak).
  - **Paired 3-rep live SSE benchmarks (`bench_sse.py`):** **`133.6 t/s`** avg decode (`+5.4%` vs Wave 5's `126.7 t/s`), **`think+code` `153.3 t/s` (`+17.0%`)**, **`div14k-cold` `110.2 t/s` (`+13.6%`)**, **`code-pure` `203.2 t/s`** (peaking `207.1 t/s`), greedy `think+code` **`122.9 t/s` (`+19.2%`)**, single-stream `nucleus+min_p` **`120.3 t/s` (`+18.3%`)**, exact greedy SHA-256 parity (`d07b3ddae880292f`), and **`141.4 t/s` e2e** on `24.2K` context across double concurrent `late-join-handoff` interruptions (`172.4 t/s` pure post-handoff).
- **Wave 5 (`PR #6`, Exact Block Verification + Calibrated SparseDraftQ) real-world & concurrent milestones:**
  - **Real `omp` 21.7K-token marathon (`11.4K → 33.1K` context, same test prompt):** Stochastic draft acceptance jumped **`68.9% → 74.1%` (`+5.2 pp`)**, tokens/cycle jumped **`3.07 → 3.54 tok/cycle` (`+15.3%`)**, pure decode jumped **`117.1 → 125.6 t/s` (`+7.3%`)**, and end-to-end streamed `omp` speed rose **`115.3 → 123.0 t/s`** (`21,745` tok in `177.3s`, `0.53s` TTFT; `0.043 ms/cycle` exact block verify, `0` warnings/errors, **`0.000 GB`** memory leak); concurrent `B=2` `32K + 33K` overlap hit **`141.5 + 298.6 = 440.1 t/s`** combined (`6.63 tok/cycle` / `98.5%` acceptance on the 33K tail), and a 35.2K follow-up sustained **`25.34 ms/cycle`** (`118.0 t/s` pure).
  - **2-way concurrent long context (`PAR-2 LONG`, `2×15K` stochastic `temp=0.6, top_p=0.95`):** Jumped to **`137.5 t/s` aggregate wall / `161.9 t/s` sum-of-streams** (`82.9 + 79.0 t/s` concurrently at 15K — **+29% over Wave 4**, **+43% over Wave 3**!).
  - **SSE highlights (`bench_sse.py`):** **`code-pure` `196.5 t/s`**, **`div14k-warm` `124.4 t/s`** (`384` tok in `3.96s`, nearly `2×` Wave 4's `66.8 t/s`), **`125.9 t/s`** avg across 7 workloads; **`PAR-4`** (`4×384`) `184.7 t/s` wall / `216.4 t/s` stream-sum (`75.9%–91.7%` batch acceptance).
- **Wave 4 (`PR #5`) short, 14K–46K, and concurrent milestones:**
  - **7-workload SSE avg (`bench_sse.py`, warm shaders):** **`127.8 t/s`** (`code-pure` **`187.0 t/s`**, `code-gen` **`157.0 t/s`**, `think+code` **`124.4 t/s`**, `div14k-cold` **`103.5 t/s`** @ `3,069.9 t/s` prefill, `tool-call` **`112.9 t/s`**).
  - **4-way parallel concurrency (`PAR-4`, `4×384` coding):** **`200.9 t/s` aggregate wall / `244.9 t/s` sum-of-streams** (up from `158.1 / 179.9 t/s` on Wave 3, **+27% / +36%**), driven by `-7.78 ms/cycle` batched raw-logit nucleus verify and `-2.27 ms/cycle` Metal 4 NAX Split-K DFlash2 ring attention.
  - **2-way concurrent long context (`PAR-2 LONG`, `2×15K` distinct prompts):** **`106.6 t/s` aggregate wall / `127.1 t/s` sum-of-streams** (`40.4 ms/cycle` combined = **`20.2 ms/cycle`** amortized per 15K stream; up from `96.2 / 111.7 t/s` on Wave 3, **+11% / +14%**).
  - **22.9K single-stream greedy (`512 tok`):** **`172.8 t/s`** (**`26.74 ms/cycle`** backbone, up from `147.8 t/s` / `28.67 ms/cycle` on Wave 3, **+17%**); **15.9K cold + warm needle-in-haystack** exact match (`3,195 t/s` cold prefill, `0.33s` warm TTFT) with byte-identical GPU memory across the full suite (**`0.000 GB`** leak).
  - **Real `omp` 34.3K-token marathon (`11.4K → 46.0K` context, `10,700+` cycles):** Main 31,862-token turn sustained **`117.1 t/s` pure decode / `115.3 t/s` end-to-end** (`0.33s` warm TTFT) at **`25.58 ms/cycle` backbone / `26.20 ms/cycle` total** (`-4.01 ms/cycle` vs Wave 3's `29.59 ms/cycle`; DFlash2 exposed `0.14 ms/cycle`, 248K nucleus verify `0.026 ms/cycle`), scaling flat out to **`46.0K` context (`26.64 ms/cycle`)** with a **`165.0 t/s`** tail at `43.3K → 45.7K`, `18.18 ms/cycle` amortized during concurrent `B=2` 43K overlap, `0` warnings/errors, and **`0.000 GB`** GPU memory growth.
- **Previous `PR #1–#4` baselines:** Wave 1–3 (`PR #4`) hit `119.6 t/s` SSE avg, `28.67 ms/cycle` at 22.9K, `45.0 ms/cycle` on `PAR-2 LONG` (`2.7×` faster than pre-Wave-3 `121.5 ms/cycle`), and `102.4 t/s` pure backbone across a 20,962-token real `omp` session (`29.27 ms/cycle` at 32.6K); `PR #1–#3` `fixed8` peaked at `235.4 t/s` on `code-pure`.

---

## Key Hardware & Stack Takeaways

1. **SSD PLE offload (`qwen4_ple_ssd_offload: true`) is essential on 48 GB:** Qwen4's 20B per-layer embedding (PLE) table (~13 GB) would otherwise consume ~37 GB resident, leaving almost no room for KV cache or macOS. Offloading PLE to mmap keeps active GPU memory at **~21.4–22.1 GB** with full 262K context and persistent RAM/SSD prefix caching.
2. **4-bit NAX-packed DFlash2 (`adaptive`) beats BF16 and fixed-block overall:**
   - Reading `0.20 GB` (4-bit NAX-packed, 36 layers) instead of `0.74 GB` (BF16) saves ~1.3–1.8 ms/cycle on a 307 GB/s bus with identical greedy parity (`7.18 tok/cycle` on deterministic Python code).
   - `adaptive` scales up to depth 6–7 on code (`161.5 tok/s`) and trims back to depth 2–3 on high-entropy 14K prompts (`24 ms/cycle` vs `36 ms/cycle`, keeping 14K decode at `83–95 tok/s`).
3. **Keep native BF16 KV on Qwen4 (48 GB):** Only 10 of 40 layers use QSA (`2` KV heads × `256` head dim), so native BF16 KV is tiny (~2.6 GB at 128K). Enabling `affine8` KV via PR `#6015` pulls 14K decode off the fused BF16 sparse SDPA kernel (`-25%` decode).
4. **Keep `activation_fp16_enabled: false` on M5 Pro:** M5 Pro has native BF16 hardware; forcing FP16 activations hurt prefill by `-31%`.
5. **macOS idle throttling trap:** Always run servers under `caffeinate -im` (and benchmarks under `caffeinate -dim`) so `mediaanalysisd` / Spotlight don't fire on display sleep and halve GPU throughput.

---

## Custom Metal 4 / NAX Kernel Results

See [`docs/kernel-roadmap.md`](docs/kernel-roadmap.md) for the full 40-layer cold-DRAM profile and kernel progression, and [`docs/m5pro-gpu-kernel-stack.html`](docs/m5pro-gpu-kernel-stack.html) for an interactive visual explainer of the M5 Pro Metal 4 / NAX GPU kernel stack (execution path, 32-lane `BaseNAXFrag` tile explorer, roofline plot, and 5-launch MoE compaction simulator):

1. **Completed — Metal 4 NAX Expert-Deduplicated + Folded-Shared MoE Verify (`M = 5..32`)** ([`kernels/moe_dedup_nax_v3.py`](kernels/moe_dedup_nax_v3.py), [`arniwesth/omlx#1`](https://github.com/arniwesth/omlx/pull/1)):
   - **5 GPU launches/layer**, **zero CPU–GPU sync**, **236–240 GB/s** end-to-end across 40 cold-DRAM layers; `M = 17..32` uses `grid.z` (`NZ = 2`) with immediate 1-byte early-return for experts with `<= 16` rows (zero register spill):
   - **Single-stream `M=6..16`:** `M=6`: `8.33 → 6.65 ms` (`1.25×`); `M=8`: `10.45 → 7.43 ms` (`1.41×`); `M=12`: `14.70 → 8.50 ms` (`1.73×`); `M=16`: `18.97 → 9.27 ms` (`2.05×`).
   - **4-stream concurrent `M=20..32`:** `M=20`: `28.60 → 19.07 ms` (`1.50×`, `-9.53 ms`); `M=24`: `32.64 → 20.33 ms` (`1.61×`, `-12.31 ms`); `M=32`: `40.45 → 22.61 ms` (`1.79×`, `-17.84 ms`).
   - Still beats baseline on worst-case uncorrelated IID inputs across every `M = 6..32` (`1.01×–1.20×`), with bit-exact greedy parity (`EXACT_MATCH=True`).
2. **Completed — 3-Launch Metal 4 NAX Hyper-Connection Verify (`M = 2..32`) + DFlash2 NAX Unlock + 14K QSA Gate** ([`kernels/hc_nax_verify_v4.py`](kernels/hc_nax_verify_v4.py), [`arniwesth/omlx#3`](https://github.com/arniwesth/omlx/pull/3)):
   - Replaces scalar per-row `hc_fused.fused_forward` (`M <= 16`) and 64-row prefill-tiled `verify_forward` (`M > 16`) across all 80 layer HC sites + final mixer (`359.3 MB` 8-bit `g64`), using an `8 KB` shared union TG buffer (`act_smem -> mix_smem`) and `RF = 1` via `grid.z` (zero register spill at `M = 17..32`).
   - **True serial 80-site cold-DRAM chain (`max_diff = 0.00781`):** `M=4`: `4.26 → 3.61 ms` (`1.18×`); `M=6`: `5.52 → 3.69 ms` (`1.50×`); **`M=8`: `6.00 → 3.54 ms` (`1.69×`, `-2.46 ms/cycle`)**; **`M=12`: `7.47 → 3.84 ms` (`1.95×`, `-3.63 ms/cycle`)**; **`M=16`: `9.12 → 3.93 ms` (`2.32×`, `-5.19 ms/cycle`)**; `M=24`: `5.44 → 4.22 ms` (`1.29×`); `M=32`: `5.77 → 4.79 ms` (`1.20×`).
   - Unlocks multi-row NAX verify kernels for DFlash2 on M5 NAX GPUs (`LanguageModel._omlx_mtp_row_exact_verify` stays `True` for Lightning MTP & non-NAX GPUs) and keeps `_row_exact_masked_verify` engaged above 2K context (`-4.2 ms/cycle` at 14K).
3. **Completed — Wave 1–3 NAX QSA Verify, 30-Layer GDN Verify Fusion, Batched NAX QSA & Memory-Leak Fix** ([`arniwesth/omlx#4`](https://github.com/arniwesth/omlx/pull/4)):
   - **Single-stream NAX Sparse/Dense QSA Verify (`>2K` & `<=2K`):** Single-launch BF16→FP32 block scoring + radix top-512 (`decode_block_selection_scores_blocks`, `0` block mismatches vs FP32 reference) + 1-launch stacked `[9856, 2048]` QKV+`index_qk` + `qsa_nax` (`M=4`: `3.22×`, **`M=8`: `5.01 → 1.09 ms` (`4.59×`, `-3.92 ms`)**, **`M=16`: `9.20 → 1.79 ms` (`5.16×`, `-7.42 ms`)** across 10 QSA layers @ 23K); 8-row NAX chunked dense GQA SDPA (`M=16`: `3.80×`).
   - **30-Layer GDN Verify Fusion + PLE Layer-1 Host Mirror:** Extended `_mega_kernel` + `_norm_gate_kernel` for `Qwen4ExpRMSNormGated(activation="sigmoid")` (`0.000000` bit-exact diff vs reference including ragged pending replay), enabled 1-launch stacked `QKVZBA` `[12352, 2048]` verify projection (30L GDN core+replay `1.53 → 0.91 ms`, `1.68×` at `L=8`), and mirrored PLE `cache[3]` on host to remove mid-forward GPU sync in SSD `mmap` mode.
   - **Batched NAX QSA + Deferred Ragged Rollback + Pooled Bank Preservation:** Added batched Metal 4 NAX sparse GQA (`sparse_gqa_attention_batched`, `B=2, L=8` @ 23K: `6.39 → 2.39 ms`, `2.67×`), preserved `_pooled_bank` across `to_batch`/`extract`/`merge`, added deferred ragged rollback (`_qsa_tail`, `common = min(tail)` cancellation eliminates ~95% of `2.14 GB` `roll_rows` copies, verified 100% bit-exact over 40 ragged cycles), and ported `_sparse_top_k` to batched stochastic verify.
   - **MLX 0.32.5 `qmv_nax` Cutoffs, DFlash2 Fusion, MoE `M=4`, & Verify Leak Fix:** Routed `M=2..16` to native `qmv_nax` and fixed 8-bit `g128` cap for `M=17..48` `nax_skinny_qmm`; generalized DFlash2 short-ring shrink below 2K, fused `[context, x]` K/V + stacked NAX `gate+up`; lowered NAX MoE floor `MIN_ROWS = 5 -> 4`; fixed ~2 MB/cycle verify GPU leak in `_ROUTE_ARMED.sums` (`clear_group_sums()` on disarm + skip unused NAX registration).
4. **Completed — Wave 4 Split-K NAX Sparse QSA, Raw-Logit Nucleus+`min_p` Verify, NAX Split-K DFlash2 Ring Attention & Zero-Copy GDN** ([`arniwesth/omlx#5`](https://github.com/arniwesth/omlx/pull/5)):
   - **Split-K Metal 4 NAX Sparse QSA + Fused Sigmoid Gate (`M=1..16` single & `B=2` batched):** Splits the 512 selected 4-token blocks across `grid.z` (`SP=16/8/4/2`) to saturate all 20 M5 Pro GPU cores with FP32 base-2 LSE combine and fused BF16 `sigmoid(gate) * out`. Cuts 10L QSA@23K attention **1.8×–5.6×** (`M=1: 3.85 → 0.69 ms`, `M=4: 3.81 → 1.06 ms`, `M=8: 3.86 → 1.53 ms`), full 40L `lm@14K` by **`-2.0 to -2.7 ms/cycle`** (`M=2: 17.72 → 15.01 ms`, `M=8: 23.74 → 21.37 ms`), and `B=2@23K` batched QSA **1.57×–5.70×** (`max_diff <= 0.000977`).
   - **Raw-Logit Nucleus + `min_p` Stochastic Verify with Predraft (Singleton & Batched):** Re-enables `_nucleus_support` with DFlash2 predraft active (cleanly discarding predraft on the rare `exact=0` fallback), reads BF16 raw logits directly (skipping full-vocab FP32 log-softmax writes and redundant `exp().sum()`), adds `min_p` support, and batches 2D top-k across shared-sampler groups. Cuts 248K verify **2.7×–4.3×** singleton (`M=4: 1.43 → 0.53 ms`, `M=8: 2.50 → 0.59 ms`) and **7.0×** on PAR-4 (**`9.07 → 1.29 ms`, `-7.78 ms/cycle`**; `0.00e+00–2.38e-07` prob diff).
   - **1-Simdgroup Metal 4 NAX Split-K Zero-Copy DFlash2 Ring Attention + Stacked KV:** Zero-TG-memory, zero-barrier Metal 4 NAX `16×32×32` Split-K ring+proposal GQA kernel (`D=128`) reading `ring_keys/values` and `prop_keys/values` directly with no concat and no bool mask allocation, plus stacked `k_proj+v_proj`. Cuts 5L ring attention **4.95×** at `B=1` (`2.16 → 0.44 ms`), **2.85×** at `B=2` (`1.51 → 0.53 ms`), **3.65×** at `B=4` (`2.74 → 0.75 ms`); cuts full Q4 DFlash2 PAR-4 draft **`7.14 → 4.87 ms` (`-2.27 ms/cycle`)**.
   - **Zero-Copy Stacked `QKVZBA` Reads in GDN Prework & Verify `_mega_kernel`:** Reads `mixed_qkv` directly via `C_STRIDE` in `gdn_prework_fused` and `a/b/z` + pending replay `pa/pb` directly from contiguous `proj_3d` in `_mega_kernel` / `replay_state`, reusing `conv_out` on full-block commits and caching q/k scale scalars — eliminating up to **180 implicit Metal copy launches/cycle** across 30 GDN layers with `0.000000` bit-exact parity.
5. **Completed — Wave 5 Exact Block Verification & Calibrated SparseDraftQ Proposal** ([`arniwesth/omlx#6`](https://github.com/arniwesth/omlx/pull/6)):
   - **Provably-Optimal Stateless Block Verification (Sun et al., NeurIPS 2024):** Replaces token-by-token stochastic rejection sampling in `_verify_on_support` and `_stochastic_verify_tokens` with two tiny 1-thread Metal kernels (`omlx_block_verify_fwd` / `omlx_block_verify_bwd`) and scaled support residuals `max(r_prev * p - q, 0)` (automatically active for both singleton and `fused_batch` concurrent serving; `0.043 ms/cycle`). Preserves the exact target distribution for all $K \ge 1$ and leaves greedy (`temp <= 0`) bit-identical.
   - **Calibrated DFlash2 Proposal (`SparseDraftQ`):** Sharpens DFlash2's flatter 16-candidate proposal distribution (`q_temp = 0.70 * temp` before mild `min_p` clamped to `[0.03, 0.08]`, removing premature 16-item `top_p` clipping) in both Metal `select_kernel` and `sample_candidates` while keeping exact user filters on the target side. Lifts real `omp` stochastic acceptance **`68.9% → 74.1%`** (`3.07 → 3.54 tok/cycle`, **`117.1 → 125.6 t/s`** pure / **`123.0 t/s`** e2e) and **`PAR-2 LONG` (`2×15K`)** **`106.6 → 137.5 t/s` wall / `161.9 t/s` stream-sum (`+29%`)**.
6. **Completed — Wave 6 Front D Free-Branching DFlash2 Trees & Lossless `TreeBlockVerify`** ([`arniwesth/omlx#7`](https://github.com/arniwesth/omlx/pull/7)):
   - **GPU Caterpillar Tree Builder (`select_tree_kernel`) + 40-Layer Qwen4 Tree Verify Backbone:** Dynamically reallocates the fixed `M <= 8` verify budget into an uncertainty-guided 1-checkpoint caterpillar tree (`max_branch = 3`, without-replacement sibling sampling, zero-sync prefix clipping) with tree conv1d + single 8-float register checkpoint DFS across all 30 GDN layers, tree-exact sparse/dense NAX QSA attention + MRoPE `base_pos + depth`, dilated-3 PLE tree conv, and arbitrary-path rollback (`0.000000` bit-exact across 40L sparse QSA at `past=13,914`).
   - **Lean 4.36.0 Machine-Checked Lossless Recursive `TreeBlockVerify`:** 1-simdgroup GPU verifier (`0.025 ms/cycle`) with formal Lean 4 proof (`0 sorry`, standard axioms only) of exact joint target-distribution conservation (`treeBlockVerify_lossless`) and strict dominance over single-chain `BlockVerify` (`1.665e-16` max brute-force joint error), plus tree-aware depth controller scoring, singleton `BatchQSAKVCache` unwrap on `B>1 → B=1` shrink, and pre-draft `rollback_slack` gating across the `[2044..2047]` QSA crossover.
   - **End-to-End Impact:** Lifts 3-rep SSE avg **`126.7 → 133.6 t/s`** (`think+code` **`153.3 t/s`**, `div14k-cold` **`110.2 t/s`**) and real `omp` marathon decode **`125.6 → 142.2 t/s` pure / `139.2 t/s` e2e** (`3.85 t/c`, `76.8%` acc), sustaining **`122.6 t/s` pure** across 36 turns / 69,071 tokens out to **`90.5K` context** (`28.03 ms/cycle`).
7. **Completed — Wave 7 Cycle-Latency Cuts: O(1) QSA Tree Rollback, Vectorized SSD-PLE & Shadow Q4 DFlash `lm_head`** ([`arniwesth/omlx#8`](https://github.com/arniwesth/omlx/pull/8)):
   - **O(1) In-Place QSA Tree Rollback KV Compaction:** At `past_len >= 1024`, detaches only the `(keep - first_diff)` moved K/V rows on `mx.stream(mx.cpu)` in unified memory (zero GPU predraft stall), letting MLX donate the full O(context) KV banks in-place while keeping `_index_keys`/`_index_position_ids` lazy.
   - **Vectorized 64-bit SSD-PLE Gather + Grouped `MADV_WILLNEED` + Async Copy Prefetch:** Caches uniform shard plan metadata, gathers 8-byte-aligned rows via `np.uint64`, groups per-reader `MADV_WILLNEED` bursts before copying (avoiding OS page-eviction cliffs), and overlaps host PLE prefetch with SSE emit on context-copy cycles.
   - **Draft-Only Q4 `g128` Shadow `lm_head` & Zero-Copy In-Place DFlash2 Ring KV:** Builds a chunk-quantized 4-bit `g128` draft-only shadow `lm_head` (`+0.56 GB`, opt-out via `OMLX_DFLASH_SHADOW_LM_HEAD=0`; target `lm_head` untouched so verification remains 100% lossless) and donates DFlash2 ring KV buffers in-place via contiguous `SliceUpdate` (keeping `cohort.pos` untouched on predraft so `discard_predraft()` stays bit-exact). Cuts paired 3-rep SSE avg **`+8.9%`** (`122.6 → 133.5 t/s`, peak `140.3 t/s`), deterministic greedy `think+code` **`+8.3%`** (`113.9 → 123.4 t/s`), `tool-call` **`-2.27 ms/c`**, `div14k-warm` **`-1.07 ms/c`**, and real `omp` backbone **`-1.28 ms/c`** (`26.50 → 25.22 ms/c`).

---

## Repository Layout

```text
├── index.html                    # GitHub Pages landing hub (https://arniwesth.github.io/qwen4-m5pro-lab/)
├── benchmarks/
│   ├── bench_sse.py              # Engine-agnostic SSE streaming benchmark (7 coding/14K/tool workloads)
│   └── bench_dflash2_vs_mtp.py   # Multi-config DFlash2 vs MTP & greedy bit-exact parity runner
├── profiler/
│   └── profile_qwen4_verify.py   # Per-component Metal GPU verify profiler (M=1, 3, 6, 8)
├── configs/
│   ├── model_settings.dflash2.json
│   ├── model_settings.mtp.json
│   └── settings.tuning.json
├── scripts/
│   ├── qwen4-omlx                # oMLX launcher with ~/src/omlx custom overlay + --stock fallback
│   └── qwen4-server              # Tuned llama.cpp launcher (256K unified KV + MTP/ngram profiles)
├── kernels/                      # Standalone Metal 4 / NAX microbenchmarks & prototypes
└── docs/
    ├── kernel-roadmap.md           # Detailed roofline math & kernel optimization plan
    └── m5pro-gpu-kernel-stack.html # Interactive visual explainer of the M5 Pro Metal 4 / NAX kernel stack
```

---

## Quick Start

```bash
# 1. Run the SSE streaming benchmark against any OpenAI-compatible server on port 9931
caffeinate -dim python3 benchmarks/bench_sse.py my-run 9931 qwen4-35b-a3b

# 2. Run the per-component Metal GPU verify profiler (stop the live server first on 48 GB Macs)
caffeinate -dim python3 profiler/profile_qwen4_verify.py
```

## License

Apache-2.0
