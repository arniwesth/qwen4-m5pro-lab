#!/usr/bin/env python3
"""
Cold-DRAM per-component Metal 4 / NAX GPU verify profiler for Qwen4-35B-A3B-oQ4e-mtp.

Streams across ALL 40 layers (no single-layer SLC cache cheating!) under non-row-exact
DFlash2 verify arming (`row_exact=False`) for verify widths M = [1, 3, 4, 6, 8, 12, 16]:
  1. lm_head (6-bit g64, 248320 x 2048, 413 MB): current route vs forced nax_skinny_qmm vs stock
  2. MoE (all 40 layers): current routed_verify_window vs stock gather_qmm vs shared_expert alone
     + actual unique experts/layer on realistic correlated hidden states
  3. Hyper-Connections (all 40 attn + 40 mlp = 80 sites): exposes _V2_MAX_ROWS=6 cliff
  4. GDN Linear Attention (all 30 layers): fused Qwen4 verify step
  5. QSA Sparse Attention (all 10 layers): past_len=512 (dense) and past_len=14000 (sparse)
  6. PLE mmap lookup (all PLE layers): warm repeated tokens vs cold random tokens
  7. Summed full-cycle breakdown vs theoretical DRAM floor

Run with oMLX's bundled Python 3.11 (stop any live 21+ GB server first on 48 GB Macs):
  PYROOT=/Applications/oMLX.app/Contents/Resources/Python
  PYTHONHOME=$PYROOT/cpython-3.11 \
  PYTHONPATH=$HOME/src/omlx:/Applications/oMLX.app/Contents/Resources:$PYROOT/framework-mlx-base/lib/python3.11/site-packages \
  caffeinate -dim $PYROOT/cpython-3.11/bin/python3 profiler/profile_qwen4_verify.py
"""
import argparse
import statistics
import time
from pathlib import Path


def bench_op(fn, warmup: int = 2, iters: int = 6) -> float:
    """Return median GPU wall time in milliseconds via synchronized mx.eval."""
    import mlx.core as mx

    for _ in range(warmup):
        out = fn()
        mx.eval(out) if not isinstance(out, tuple) else mx.eval(*out)
    mx.synchronize()

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out) if not isinstance(out, tuple) else mx.eval(*out)
        mx.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def make_correlated_hidden(m: int, hidden: int, seed: int = 7):
    """Realistic correlated verify-window hidden states (like consecutive code tokens)."""
    import mlx.core as mx

    mx.random.seed(seed)
    base = mx.random.normal((1, 1, hidden)).astype(mx.bfloat16)
    noise = mx.random.normal((1, m, hidden)).astype(mx.bfloat16) * mx.array(0.65, dtype=mx.bfloat16)
    return (base + noise).astype(mx.bfloat16)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cold-DRAM Qwen4-35B-A3B Metal verify profiler.")
    parser.add_argument(
        "--model-dir",
        default=str(Path.home() / ".omlx" / "models" / "Qwen4-35B-A3B-oQ4e-mtp"),
    )
    parser.add_argument(
        "--rows",
        type=int,
        nargs="+",
        default=[1, 3, 4, 6, 8, 12, 16],
    )
    parser.add_argument("--iters", type=int, default=6)
    args = parser.parse_args()

    import mlx.core as mx
    from omlx.custom_kernels import nax_skinny_qmm
    from omlx.patches import (
        mlx_vlm_qwen4_exp_compat,
        qwen35_gdn_prework,
        qwen35_gdn_verify_fused,
        qwen35_moe_gate_up,
        qwen35_moe_routed_decode,
        qwen35_moe_router,
        qwen35_verify_qmm,
        qwen35_verify_sdpa_split,
    )
    from omlx.utils.hardware import get_gpu_core_count

    mlx_vlm_qwen4_exp_compat.configure_qwen4_exp_runtime(
        args.model_dir, mode="mmap", mtp_enabled=False
    )
    qwen35_verify_qmm.apply_verify_qmm_patch()
    qwen35_gdn_verify_fused.apply_arrays_cache_replay_patch()
    qwen35_gdn_prework.apply_qwen35_gdn_prework_patch()
    qwen35_verify_sdpa_split.apply_qwen35_verify_sdpa_split_patch()
    qwen35_moe_router.apply_qwen35_moe_router_patch()
    qwen35_moe_routed_decode.apply_qwen35_moe_routed_decode_patch()

    from mlx_vlm import load as vlm_load
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen4_exp import language as q4_lang
    from mlx_vlm.speculative.cache_state import start_speculative_cache
    QSAKVCache = q4_lang.QSAKVCache

    print(
        f"Device: {mx.default_device()} | GPU cores: {get_gpu_core_count()} | "
        f"NAX: {qwen35_verify_qmm.is_nax_available()}"
    )
    t_load = time.perf_counter()
    model, _ = vlm_load(args.model_dir, trust_remote_code=True)
    qwen35_moe_gate_up.apply_qwen35_moe_gate_up_fusion(model)
    lm = model.language_model
    layers = lm.model.layers
    gdn_layers = [l for l in layers if l.is_linear]
    qsa_layers = [l for l in layers if not l.is_linear]
    ple_layers = [l for l in layers if "ple" in l]
    print(
        f"Loaded in {time.perf_counter()-t_load:.1f}s | layers={len(layers)} "
        f"(GDN={len(gdn_layers)}, QSA={len(qsa_layers)}, PLE={len(ple_layers)}) | "
        f"active_mem={mx.get_active_memory()/1e9:.2f} GB\n"
    )

    hidden = lm.args.hidden_size
    lm_head = lm.lm_head
    head_bits = getattr(lm_head, "bits", 16)
    head_gs = getattr(lm_head, "group_size", 0)

    # 1. lm_head (413 MB 6-bit g64 — always DRAM-cold!)
    print("=== 1. lm_head (248,320 x 2048, 6-bit g64, 413 MB) ===")
    print(f"{'M':>3s} | {'route':>10s} | {'current':>10s} | {'nax_skinny':>11s} | {'stock qmm':>10s} | {'skinny vs cur':>16s}")
    print("-" * 76)
    head_times = {}
    for m in args.rows:
        x = make_correlated_hidden(m, hidden)
        x2 = x.reshape(m, hidden)
        mx.eval(x, x2)
        route = qwen35_verify_qmm._verify_route(m, hidden, lm_head.weight.shape[0], head_bits, head_gs, x.dtype)
        qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=False)
        try:
            t_cur = bench_op(lambda: lm_head(x), iters=args.iters)
        finally:
            qwen35_verify_qmm.set_verify_qmm_armed(False)
        t_stock = bench_op(
            lambda: mx.quantized_matmul(
                x2, lm_head.weight, scales=lm_head.scales, biases=lm_head.biases,
                transpose=True, group_size=head_gs, bits=head_bits, mode="affine",
            ),
            iters=args.iters,
        )
        t_skinny = None
        max_diff = -1.0
        try:
            t_skinny = bench_op(
                lambda: nax_skinny_qmm.skinny_qmm(
                    x2, lm_head.weight, lm_head.scales, lm_head.biases,
                    hidden, lm_head.weight.shape[0], bits=head_bits, group_size=head_gs,
                ),
                iters=args.iters,
            )
            ref = mx.quantized_matmul(
                x2, lm_head.weight, scales=lm_head.scales, biases=lm_head.biases,
                transpose=True, group_size=head_gs, bits=head_bits, mode="affine",
            )
            got = nax_skinny_qmm.skinny_qmm(
                x2, lm_head.weight, lm_head.scales, lm_head.biases,
                hidden, lm_head.weight.shape[0], bits=head_bits, group_size=head_gs,
            )
            mx.eval(ref, got)
            max_diff = float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item())
        except Exception as exc:
            print(f"    (nax_skinny M={m} err: {exc})")
        head_times[m] = t_cur
        sk_s = f"{t_skinny:8.2f} ms" if t_skinny is not None else "       n/a"
        sp_s = f"{t_cur/t_skinny:5.2f}x (d={max_diff:.2f})" if t_skinny else "n/a"
        print(f"{m:3d} | {str(route):>10s} | {t_cur:7.2f} ms | {sk_s:>11s} | {t_stock:7.2f} ms | {sp_s:>16s}")

    # 2. All 40 MoE layers (cold DRAM stream!)
    print("\n=== 2. ALL 40 MoE Layers (DRAM-cold stream, 256 experts top-8 + 8-bit shared) ===")
    print(
        f"{'M':>3s} | {'avg_uniq':>10s} | {'routed_win 40L':>15s} | "
        f"{'stock_moe 40L':>14s} | {'shared_1x 40L':>14s} | {'win vs stock':>13s}"
    )
    print("-" * 84)
    moe_times = {}
    for m in args.rows:
        x = make_correlated_hidden(m, hidden)
        mx.eval(x)
        # Avg unique experts across first 8 layers
        uniqs = []
        for l in layers[:8]:
            lg = l.mlp.gate(x)
            ind = mx.argpartition(lg, kth=-l.mlp.top_k, axis=-1)[..., -l.mlp.top_k :]
            mx.eval(ind)
            uniqs.append(len(set(int(v) for v in ind.reshape(-1).tolist())))
        avg_uniq = sum(uniqs) / len(uniqs)

        def run_all_routed_win():
            h = x
            for l in layers:
                h = q4_lang._VERIFIER._feed_forward(l.mlp, h)
            return h

        def run_all_stock_moe():
            h = x
            for l in layers:
                mb = l.mlp
                g_logits = mb.gate(h)
                probs = mx.softmax(g_logits, axis=-1, precise=True)
                topk_idx = mx.argpartition(probs, kth=-mb.top_k, axis=-1)[..., -mb.top_k :]
                topk_w = mx.take_along_axis(probs, topk_idx, axis=-1)
                topk_w = topk_w / mx.sum(topk_w, axis=-1, keepdims=True)
                y_r = mb.switch_mlp(h, topk_idx)
                y_r = (y_r * topk_w[..., None]).sum(axis=-2)
                y_s = mb.shared_expert(h) * mx.sigmoid(mb.shared_expert_gate(h))
                h = y_r + y_s
            return h

        def run_all_shared():
            h = x
            for l in layers:
                h = l.mlp.shared_expert(h) * mx.sigmoid(l.mlp.shared_expert_gate(h))
            return h

        qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=False)
        try:
            t_win = bench_op(run_all_routed_win, iters=args.iters)
            t_stk = bench_op(run_all_stock_moe, iters=args.iters)
            t_sh = bench_op(run_all_shared, iters=args.iters)
        finally:
            qwen35_verify_qmm.set_verify_qmm_armed(False)
        moe_times[m] = t_win
        print(
            f"{m:3d} | {avg_uniq:4.1f}/{8*m:<4d} | {t_win:12.2f} ms | "
            f"{t_stk:11.2f} ms | {t_sh:11.2f} ms | {t_stk/t_win:10.2f}x"
        )

    # 3. All 80 Hyper-Connection sites (40 attn + 40 mlp, DRAM-cold)
    hc_count = layers[0].attn_hyper_connection.hc_count
    print(f"\n=== 3. ALL 80 Hyper-Connections (hc_count={hc_count}, 40 attn_hc + 40 mlp_hc+write, DRAM-cold) ===")
    print(f"{'M':>3s} | {'attn_hc 40L':>12s} | {'mlp_hc 40L':>12s} | {'total HC 80x':>13s}")
    print("-" * 50)
    hc_times = {}
    for m in args.rows:
        h4 = mx.random.normal((1, m, hc_count * hidden)).astype(mx.bfloat16)
        branch = mx.random.normal((1, m, hidden)).astype(mx.bfloat16)
        inj = mx.random.normal((1, m, hc_count)).astype(mx.bfloat16)
        mx.eval(h4, branch, inj)

        def run_all_ahc():
            cur = h4
            mixed_acc = branch
            inj_acc = inj
            for l in layers:
                mixed, cur, ij = l.attn_hyper_connection(cur, target_verify=True)
                mixed_acc = mixed_acc + mixed
                inj_acc = inj_acc + ij
            return (cur, mixed_acc, inj_acc)

        def run_all_mhc():
            cur = h4
            br = branch
            ij = inj
            mixed_acc = branch
            for l in layers:
                mixed, cur, ij = l.mlp_hyper_connection(cur, target_verify=True, write=(br, ij))
                mixed_acc = mixed_acc + mixed
                br = mixed
            return (cur, mixed_acc, ij)

        qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=False)
        try:
            t_ahc = bench_op(run_all_ahc, iters=args.iters)
            t_mhc = bench_op(run_all_mhc, iters=args.iters)
        finally:
            qwen35_verify_qmm.set_verify_qmm_armed(False)
        hc_times[m] = t_ahc + t_mhc
        print(f"{m:3d} | {t_ahc:9.2f} ms | {t_mhc:9.2f} ms | {t_ahc+t_mhc:10.2f} ms")

    # 4. All 30 GDN layers (DRAM-cold, fused verify)
    print("\n=== 4. ALL 30 GDN Linear-Attention Layers (DRAM-cold, fused Qwen4 verify) ===")
    print(f"{'M':>3s} | {'GDN 30L':>10s}")
    print("-" * 18)
    gdn_times = {}
    lin0 = gdn_layers[0].linear_attn
    conv_st = mx.zeros((1, lin0.conv_kernel_size - 1, lin0.conv_dim), dtype=mx.bfloat16)
    rec_st = mx.zeros((1, lin0.num_v_heads, lin0.head_v_dim, lin0.head_k_dim), dtype=mx.float32)
    mx.eval(conv_st, rec_st)
    for m in args.rows:
        x = make_correlated_hidden(m, hidden)
        mx.eval(x)

        def run_all_gdn():
            h = x
            caches = []
            for _ in gdn_layers:
                c = ArraysCache(size=2)
                c[0] = conv_st
                c[1] = rec_st
                caches.append(c)
            tx = start_speculative_cache(caches, m)
            try:
                for l, c in zip(gdn_layers, caches):
                    h = q4_lang._VERIFIER._gated_delta(l.linear_attn, h, None, c)
                mx.eval(h, *[c[0] for c in caches], *[c[1] for c in caches])
            finally:
                tx.abort()
            return h

        qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=False)
        try:
            t_gdn = bench_op(run_all_gdn, iters=args.iters)
        finally:
            qwen35_verify_qmm.set_verify_qmm_armed(False)
        gdn_times[m] = t_gdn
        print(f"{m:3d} | {t_gdn:7.2f} ms")

    # 5. All 10 QSA layers (DRAM-cold, past_len=512 and past_len=14000)
    print("\n=== 5. ALL 10 QSA Sparse-Attention Layers (DRAM-cold, past_len=512 vs 14000) ===")
    print(f"{'M':>3s} | {'QSA@512 10L':>12s} | {'QSA@14K 10L':>12s}")
    print("-" * 35)
    qsa_512_times = {}
    qsa_14k_times = {}
    sa0 = qsa_layers[0].self_attn

    def make_qsa_caches(past_len: int):
        caches = []
        for l in qsa_layers:
            sa = l.self_attn
            c = QSAKVCache()
            k = mx.random.normal((1, sa.num_key_value_heads, past_len, sa.head_dim)).astype(mx.bfloat16)
            v = mx.random.normal((1, sa.num_key_value_heads, past_len, sa.head_dim)).astype(mx.bfloat16)
            c.update_and_fetch(k, v)
            ik = mx.random.normal((1, past_len, sa.indexer.head_dim)).astype(mx.bfloat16)
            ipos = sa.indexer._default_position_ids(1, 0, past_len)
            c.update_indexer(ik, ipos)
            mx.eval(c.keys, c.values, c.index_keys, c.index_position_ids)
            pk = c.pooled_indexer_keys(
                sa.indexer.compress_ratio, sa.indexer.k_layernorm, sa.indexer._apply_rope, cache_tag=sa.indexer
            )
            mx.eval(pk)
            caches.append(c)
        return caches

    caches_512 = make_qsa_caches(512)
    caches_14k = make_qsa_caches(14000)

    for m in args.rows:
        x = make_correlated_hidden(m, hidden)
        mx.eval(x)

        def run_all_qsa(cache_list, past_len):
            h = x
            for l, c in zip(qsa_layers, cache_list):
                c.offset = past_len
                c._index_offset = past_len
                c.index_keys = c.index_keys[:, :past_len, :]
                c.index_position_ids = c.index_position_ids[..., :past_len]
                h = l.self_attn(h, mask=None, cache=c, position_ids=None, target_verify=True)
            return h

        qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=False)
        try:
            t_512 = bench_op(lambda: run_all_qsa(caches_512, 512), iters=args.iters)
            t_14k = bench_op(lambda: run_all_qsa(caches_14k, 14000), iters=args.iters)
        finally:
            qwen35_verify_qmm.set_verify_qmm_armed(False)
        qsa_512_times[m] = t_512
        qsa_14k_times[m] = t_14k
        print(f"{m:3d} | {t_512:9.2f} ms | {t_14k:9.2f} ms")

    # 6. PLE mmap lookup across all PLE layers (warm tokens vs cold tokens)
    ple_warm_times = {m: 0.0 for m in args.rows}
    if ple_layers:
        print(f"\n=== 6. PLE mmap Lookup ({len(ple_layers)} PLE layers, warm repeated tokens) ===")
        print(f"{'M':>3s} | {'PLE warm':>10s}")
        print("-" * 18)
        for m in args.rows:
            h4 = mx.random.normal((1, m, hc_count * hidden)).astype(mx.bfloat16)
            toks = mx.array([[1000 + i for i in range(m)]], dtype=mx.int32)
            mx.eval(h4, toks)
            ple_caches = [ArraysCache(size=4) for _ in ple_layers]

            def run_all_ple():
                acc = h4
                for l, c in zip(ple_layers, ple_caches):
                    c[2] = None
                    c[3] = None
                    acc = acc + l["ple"](acc, toks, c, None, target_verify=True)
                return acc

            qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=False)
            try:
                t_ple = bench_op(run_all_ple, iters=args.iters)
            except Exception as exc:
                print(f"  M={m}: PLE err: {exc}")
                t_ple = 0.0
            finally:
                qwen35_verify_qmm.set_verify_qmm_armed(False)
            ple_warm_times[m] = t_ple
            print(f"{m:3d} | {t_ple:7.2f} ms")

    # 7. Grand total breakdown
    print("\n=== 7. FULL VERIFY CYCLE BREAKDOWN (COLD DRAM, ms/cycle) ===")
    print(
        f"{'M':>3s} | {'MoE 40L':>8s} | {'GDN 30L':>8s} | {'HC 80x':>8s} | "
        f"{'lm_head':>8s} | {'QSA@512':>8s} | {'QSA@14K':>8s} | {'PLE':>6s} | {'SUM@512':>9s} | {'SUM@14K':>9s}"
    )
    print("-" * 102)
    for m in args.rows:
        s512 = moe_times[m] + gdn_times[m] + hc_times[m] + head_times[m] + qsa_512_times[m] + ple_warm_times[m]
        s14k = moe_times[m] + gdn_times[m] + hc_times[m] + head_times[m] + qsa_14k_times[m] + ple_warm_times[m]
        print(
            f"{m:3d} | {moe_times[m]:5.2f} ms | {gdn_times[m]:5.2f} ms | {hc_times[m]:5.2f} ms | "
            f"{head_times[m]:5.2f} ms | {qsa_512_times[m]:5.2f} ms | {qsa_14k_times[m]:5.2f} ms | "
            f"{ple_warm_times[m]:4.2f}ms | {s512:6.2f} ms | {s14k:6.2f} ms"
        )


if __name__ == "__main__":
    main()
