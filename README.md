# qwen4-m5pro-lab

Empirical optimization, Metal 4 / NAX GPU kernel research, and reproducible benchmarking for running **Qwen4-35B-A3B** (55B total with 20B PLE table, 3B active MoE, 30 Gated DeltaNet + 10 Qwen Sparse Attention layers, 262K context) at maximum speed on an **Apple M5 Pro 48 GB** (`20`-core Metal 4 GPU with per-core Neural Accelerators / NAX, ~307 GB/s unified memory).

Companion oMLX fork with custom Metal/NAX kernel patches and rebased PRs: **[arniwesth/omlx](https://github.com/arniwesth/omlx)** (`custom-m5pro` branch).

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
| **Daily Driver: DFlash2 Q4 NAX `adaptive`** | **112.4 t/s** | **161.5 t/s** | **98.8 t/s** | **123.2 t/s** | **3,085 t/s (4.53s)** | **95.3 / 83.1 t/s** | **0.71s** | **21.4–22.1 GB** |

Real coding-agent (`omp`) production telemetry on the live DFlash2 Q4 NAX `adaptive` build:
- **Sustained long turn:** `11,394` generated tokens at **`103.7 tok/s`** (`11,389`-token prompt, **`0.80s` TTFT**).
- **Warm hot-cache hit (`9.5K`-token system prompt):** **`0.10s` TTFT**, `88–110 tok/s`.
- **4-way parallel concurrency (`omp bench --par 4`):** **`145–160 tok/s` aggregate** (`36–41 tok/s` per stream).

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

## Roofline & Metal 4 / NAX Kernel Roadmap

See [`docs/kernel-roadmap.md`](docs/kernel-roadmap.md) for the full byte-level bandwidth model and target kernels:

| Verify Rows (`M`) | Minimum Weight Read / Cycle | Physics Floor (@260–307 GB/s) | Measured Today | Headroom |
|---|---:|---:|---:|---:|
| `M=1` | 2.57 GB | 8.4–9.9 ms | ~17–19 ms | ~7–9 ms |
| `M=3` | 3.49 GB | 11.4–13.4 ms | ~24 ms | ~10–12 ms |
| `M=6` | 4.70 GB | 15.3–18.1 ms | ~29–31 ms | ~11–13 ms |
| `M=8` | 5.41 GB | 17.6–20.8 ms | ~31–36 ms | ~11–15 ms |

Top 4 runtime-JIT (`mx.fast.metal_kernel`) targets:
1. **Expert-deduplicated + shared-once MoE verify kernel (`M=2..16`)** — eliminates `M×` redundant shared-expert loads and duplicate routed-expert loads during non-row-exact DFlash2 / batched verify.
2. **6-bit & 4-bit NAX `skinny_qmm` at `M=2..8`** — brings the 413 MB 6-bit `lm_head` and 4-bit QSA projections onto NAX `matmul2d`.
3. **Hyper-connections V2 past `_V2_MAX_ROWS = 6 → 8`** — closes the `M=7..8` regression across all 80 HC sites.
4. **M5 Pro 20-core split-K & occupancy tuning** — right-sizing threadgroup/split-K parameters originally tuned on 40–80 core M3 Ultra / M5 Max chips.

---

## Repository Layout

```text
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
    └── kernel-roadmap.md         # Detailed roofline math & kernel optimization plan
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
