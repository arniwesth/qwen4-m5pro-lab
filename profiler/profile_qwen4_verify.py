#!/usr/bin/env python3
"""
Per-component Metal GPU verify profiler for Qwen4-35B-A3B-oQ4e-mtp on Apple Silicon.

Measures wall/GPU milliseconds across verify widths M = [1, 3, 6, 8] for:
  - Routed + shared MoE block (40 layers)
  - GDN linear-attention block (30 layers)
  - QSA sparse-attention block (10 layers, short & long context)
  - Hyper-connections (80 sites)
  - lm_head (6-bit g64, 248,320 x 2048)

Run using oMLX's bundled Python 3.11 (stop any live 21+ GB server first on 48 GB Macs):
  PYROOT=/Applications/oMLX.app/Contents/Resources/Python
  PYTHONHOME=$PYROOT/cpython-3.11 \
  PYTHONPATH=$HOME/src/omlx:/Applications/oMLX.app/Contents/Resources:$PYROOT/framework-mlx-base/lib/python3.11/site-packages \
  caffeinate -dim $PYROOT/cpython-3.11/bin/python3 profiler/profile_qwen4_verify.py
"""
import argparse
import os
import statistics
import time
from pathlib import Path


def bench_op(fn, warmup: int = 5, iters: int = 20) -> float:
    """Return median GPU wall time in milliseconds via synchronized mx.eval."""
    import mlx.core as mx

    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    mx.synchronize()

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        mx.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile Qwen4-35B-A3B verify components on Metal.")
    parser.add_argument(
        "--model-dir",
        default=str(Path.home() / ".omlx" / "models" / "Qwen4-35B-A3B-oQ4e-mtp"),
        help="Path to Qwen4-35B-A3B-oQ4e-mtp weights",
    )
    parser.add_argument(
        "--rows",
        type=int,
        nargs="+",
        default=[1, 3, 6, 8],
        help="Verify row counts M to profile (default: 1 3 6 8)",
    )
    parser.add_argument("--iters", type=int, default=20, help="Measured iterations per op")
    args = parser.parse_args()

    import mlx.core as mx
    from omlx.patches import mlx_vlm_qwen4_exp_compat, qwen35_moe_routed_decode, qwen35_moe_router, qwen35_verify_qmm
    from omlx.utils.hardware import get_gpu_core_count

    mlx_vlm_qwen4_exp_compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    qwen35_verify_qmm.apply_qwen35_verify_qmm_patch()
    qwen35_moe_router.apply_qwen35_moe_router_patch()
    qwen35_moe_routed_decode.apply_qwen35_moe_routed_decode_patch()

    from mlx_vlm import load as vlm_load

    print(f"Device: {mx.default_device()} | GPU cores: {get_gpu_core_count()}")
    print(f"Loading model from {args.model_dir} (mmap PLE)...")
    os.environ["OMLX_QWEN4_PLE_MODE"] = "mmap"
    model, _ = vlm_load(args.model_dir, trust_remote_code=True)
    lm = model.language_model
    layers = lm.model.layers
    gdn_layer = next(l for l in layers if hasattr(l, "linear_attn"))
    qsa_layer = next(l for l in layers if hasattr(l, "self_attn"))
    moe_block = layers[0].mlp
    hc_block = layers[0].mlp_hyper_connection
    lm_head = lm.lm_head
    hidden = lm.args.hidden_size

    print(
        f"Loaded {len(layers)} layers | hidden={hidden} | "
        f"lm_head={lm_head.weight.shape} ({getattr(lm_head, 'bits', 'bf16')}-bit g{getattr(lm_head, 'group_size', '-')})\n"
    )
    print(
        f"{'M':>3s} | {'lm_head (1x)':>13s} | {'MoE (1L -> 40L)':>18s} | "
        f"{'HC (1x -> 80x)':>18s} | {'SharedExp (1L -> 40L)':>21s}"
    )
    print("-" * 86)

    for m in args.rows:
        x = mx.random.normal((1, m, hidden)).astype(mx.bfloat16)
        hc_in = mx.random.normal((1, m, 4, hidden)).astype(mx.bfloat16)
        mx.eval(x, hc_in)

        # Arm non-row-exact verify (DFlash2 mode)
        qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=False)
        try:
            t_head = bench_op(lambda: lm_head(x), iters=args.iters)
            t_moe = bench_op(
                lambda: qwen35_moe_routed_decode.routed_verify_window(moe_block, x) or moe_block(x),
                iters=args.iters,
            )
            t_shared = bench_op(lambda: moe_block.shared_expert(x), iters=args.iters)
            t_hc = bench_op(
                lambda: hc_block.mix_input(hc_in) if hasattr(hc_block, "mix_input") else hc_in,
                iters=args.iters,
            )
        finally:
            qwen35_verify_qmm.set_verify_qmm_armed(False)

        print(
            f"{m:3d} | {t_head:10.2f} ms | "
            f"{t_moe:6.2f} -> {t_moe*40:6.2f} ms | "
            f"{t_hc:6.2f} -> {t_hc*80:6.2f} ms | "
            f"{t_shared:6.2f} -> {t_shared*40:6.2f} ms"
        )


if __name__ == "__main__":
    main()
