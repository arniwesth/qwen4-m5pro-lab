# Experimental Metal 4 / NAX Kernels

Standalone `mx.fast.metal_kernel` prototypes & 40-layer cold-DRAM microbenchmarks (all verified against production `routed_verify_window` on `Qwen4-35B-A3B-oQ4e-mtp`):

| File | Design | `M=8` (40L corr.) | `M=16` (40L corr.) | Notes |
|---|---|---:|---:|---|
| Baseline (`routed_verify_window`) | `M` independent `qmv_fast` slices | 11.42 ms | 20.33 ms | Row-exact MTP baseline |
| [`moe_dedup_verify.py`](moe_dedup_verify.py) | Scalar `qmv_fast` expert dedup (14 launches) | 11.89 ms | 19.37 ms | Proved scalar ALU & launch overhead bottleneck |
| [`moe_dedup_nax.py`](moe_dedup_nax.py) | Metal 4 NAX `16×32×16` routed dedup + separate MLX shared | 9.48 ms (`1.19×`) | 12.21 ms (`1.67×`) | Routed NAX alone hit 278 GB/s (91% peak BW) |
| **[`moe_dedup_nax_v2.py`](moe_dedup_nax_v2.py)** | **5-launch fully fused NAX (folded topk+compact+shgate + folded 8-bit shared)** | **8.98 ms (`1.27×`)** | **11.44 ms (`1.78×`)** | **236–240 GB/s end-to-end; integrated in `arniwesth/omlx@5dc12c0`** |

Run any microbenchmark using oMLX's bundled Python 3.11 (stop the live server first on 48 GB Macs):

```bash
PYROOT=/Applications/oMLX.app/Contents/Resources/Python
PYTHONHOME=$PYROOT/cpython-3.11 \
PYTHONPATH=$HOME/src/omlx:/Applications/oMLX.app/Contents/Resources:$PYROOT/framework-mlx-base/lib/python3.11/site-packages \
caffeinate -dim $PYROOT/cpython-3.11/bin/python3 kernels/moe_dedup_nax_v2.py
```
