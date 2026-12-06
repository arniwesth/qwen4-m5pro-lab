# Experimental Metal 4 / NAX Kernels

Standalone `mx.fast.metal_kernel` prototypes & cold-DRAM microbenchmarks for `Qwen4-35B-A3B-oQ4e-mtp` on Apple M5 Pro (20-core Metal 4 NAX GPU, ~307 GB/s):

## 1. MoE Expert-Deduplicated + Folded-Shared Verify (40 Real Cold-DRAM Layers)

| File | Design | `M=8` (corr.) | `M=16` (corr.) | `M=32` (4-stream) | Notes |
|---|---|---:|---:|---:|---|
| Baseline (`routed_verify_window` / stock `>16`) | `M` independent `qmv_fast` slices (`<=16`), unfused `>16` | 10.45–11.42 ms | 18.97–20.33 ms | 40.45 ms | Row-exact baseline |
| [`moe_dedup_verify.py`](moe_dedup_verify.py) | Scalar `qmv_fast` expert dedup (14 launches) | 11.89 ms | 19.37 ms | — | Proved scalar ALU & launch overhead bottleneck |
| [`moe_dedup_nax.py`](moe_dedup_nax.py) | Metal 4 NAX `16×32×16` routed dedup + separate MLX shared | 9.48 ms (`1.19×`) | 12.21 ms (`1.67×`) | — | Routed NAX alone hit 278 GB/s (91% peak BW) |
| [`moe_dedup_nax_v2.py`](moe_dedup_nax_v2.py) | 5-launch fully fused NAX (`M=5..16`) | 8.98 ms (`1.27×`) | 11.44 ms (`1.78×`) | — | 236–240 GB/s end-to-end |
| **[`moe_dedup_nax_v3.py`](moe_dedup_nax_v3.py)** | **5-launch NAX extended to `M=5..32` (`NZ=2` early-return, `bfloat16` TG scores)** | **7.43 ms (`1.41×`)** | **9.27 ms (`2.05×`)** | **22.61 ms (`1.79×`)** | **Integrated in [`arniwesth/omlx#1`](https://github.com/arniwesth/omlx/pull/1)** |

## 2. Hyper-Connection Verify (True Serial 80-Site Cold-DRAM Chain, 359.3 MB 8-bit g64)

| File | Design | `M=8` | `M=16` | `M=32` | Notes |
|---|---|---:|---:|---:|---|
| Baseline (`hc_fused.fused_forward` / `verify_forward`) | Scalar per-row `qmv` (`<=16`), 64-row NAX prefill (`>16`) | 6.00 ms | 9.12 ms | 5.77 ms | Re-reads 359 MB `M` times for `M<=16` |
| [`hc_nax_verify.py`](hc_nax_verify.py) | v1 3-launch split-K NAX (`RF=1/2`, 16–24 KB TG mem) | 3.58 ms | 4.01 ms | 6.94 ms | Spilled registers at `M=24..32` (`RF=2`) |
| [`hc_nax_verify_v2.py`](hc_nax_verify_v2.py) | v2 3/4-launch direct `up_tail` (`4 KB` `mix_smem`) | 3.60 ms | 4.08 ms | 6.88 ms | Diagnosed serial vs overlapped wave utilization |
| [`hc_nax_verify_v3.py`](hc_nax_verify_v3.py) | v3 2-launch fused `norm_down` + `8 KB` union `up_tail` | 3.85 ms | 4.81 ms | 6.31 ms | Redundant `norm` in 32 TGs outweighed 1 fewer launch |
| **[`hc_nax_verify_v4.py`](hc_nax_verify_v4.py)** | **v4 3-launch NAX (`SK=4/2, NSG=8`, `8 KB` union, `RF=1` via `grid.z`)** | **3.54 ms (`1.69×`)** | **3.93 ms (`2.32×`)** | **4.79 ms (`1.20×`)** | **Integrated in [`arniwesth/omlx#3`](https://github.com/arniwesth/omlx/pull/3)** |

Run any microbenchmark using oMLX's bundled Python 3.11 (stop the live server first on 48 GB Macs):

```bash
PYROOT=/Applications/oMLX.app/Contents/Resources/Python
PYTHONHOME=$PYROOT/cpython-3.11 \
PYTHONPATH=$HOME/src/omlx:/Applications/oMLX.app/Contents/Resources:$PYROOT/framework-mlx-base/lib/python3.11/site-packages \
caffeinate -dim $PYROOT/cpython-3.11/bin/python3 kernels/hc_nax_verify_v4.py
```
