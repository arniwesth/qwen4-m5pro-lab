#!/usr/bin/env python3
"""
Custom Metal 4 JIT kernel: Expert-Deduplicated + Shared-Once MoE Verify for Qwen4-35B-A3B.

Targets M = 2..16 verify windows (DFlash2 block verify & multi-request batching) on
Apple Silicon (M5 Pro 20-core). Eliminates redundant DRAM weight reads when multiple
verify tokens route to the same experts (57% duplicate pairs at M=8, 70% at M=16) and
runs the 8-bit shared expert once across all M rows instead of M times.

Design (zero CPU-GPU sync, zero atomics on output, bit-faithful qmv_fast 4-bit g64):
  1. omlx_moe_compact_experts (1 TG, 256 threads):
     Builds unique expert table (u_expert, u_rows, u_slots, u_scores, u_row_cnt, u_count).
  2. omlx_moe_dedup_gate_up_swiglu_q4g64 (grid: (32, NI/(NSG*RPS), MAX_U)):
     Streams each unique expert's 4-bit gate+up weights ONCE from DRAM into registers,
     reuses them across all active token rows for that expert, fuses SwiGLU, writes compact
     intermediate H[u, ri, NI].
  3. omlx_moe_dedup_down_q4g64 (grid: (32, N/(NSG*RPS), MAX_U)):
     Single K=512 pass (no K loop!) streaming each unique expert's 4-bit down weights ONCE
     into registers, multiplies by router score, writes lock-free Y_parts[m, slot, N].
  4. omlx_moe_combine_shared (grid: (N/4, M, 1)):
     Reduces Y_parts[m, 0..TOPK-1, N] + shared_out[m, N] -> Y[m, N].
"""
from __future__ import annotations

from functools import cache
import statistics
import time
from pathlib import Path

import mlx.core as mx


# ---------------------------------------------------------------------------
# Kernel 1: Compact unique experts across M <= 16 rows (1 threadgroup, 256 threads)
# ---------------------------------------------------------------------------
_COMPACT_SRC = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    threadgroup atomic_uint tg_mask[256];
    threadgroup uint8_t tg_slot[256 * 16];
    threadgroup float tg_score[256 * 16];
    threadgroup uint tg_sg_totals[8];

    atomic_store_explicit(&tg_mask[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Scatter (m, s) -> expert bitmask + per-(expert, m) slot & score
    const uint total_pairs = uint(M * TOPK);
    if (tid < total_pairs) {
        const uint m = tid / uint(TOPK);
        const uint s = tid % uint(TOPK);
        const uint e = uint(indices[tid]);
        if (e < 256u) {
            atomic_fetch_or_explicit(&tg_mask[e], (1u << m), memory_order_relaxed);
            tg_slot[e * 16u + m] = uint8_t(s);
            tg_score[e * 16u + m] = float(scores[tid]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Simd + TG exclusive prefix sum over active experts (tid = expert id 0..255)
    const uint mask = atomic_load_explicit(&tg_mask[tid], memory_order_relaxed);
    const uint active = (mask != 0u) ? 1u : 0u;
    const uint sg_off = simd_prefix_exclusive_sum(active);
    const uint sg_sum = simd_sum(active);
    if (lane == 0u) {
        tg_sg_totals[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = 0u;
    for (uint i = 0u; i < sg; ++i) {
        base += tg_sg_totals[i];
    }
    const uint u = base + sg_off;

    if (active) {
        u_expert[u] = tid;
        uint c = 0u;
        uint rem = mask;
        while (rem != 0u) {
            const uint m = ctz(rem);
            rem &= (rem - 1u);
            u_rows[u * uint(M) + c] = uint8_t(m);
            u_slots[u * uint(M) + c] = tg_slot[tid * 16u + m];
            u_scores[u * uint(M) + c] = T(tg_score[tid * 16u + m]);
            c += 1u;
        }
        u_row_cnt[u] = uint8_t(c);
    }
    if (tid == 255u) {
        u_count[0] = base + sg_sum;
    }
"""


# ---------------------------------------------------------------------------
# Shared q4 g64 helpers (bit-faithful to MLX qmv_fast)
# ---------------------------------------------------------------------------
_Q4G64_HEADER = r"""
using namespace metal;

template <typename U>
inline U omlx_mlx_sigmoid(U x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
}

template <typename T>
inline float load_x16_q4(const device T* x, thread float* xt) {
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; i += 4) {
        const float x0 = float(x[i]);
        const float x1 = float(x[i + 1]);
        const float x2 = float(x[i + 2]);
        const float x3 = float(x[i + 3]);
        sum += x0 + x1 + x2 + x3;
        xt[i]     = x0;
        xt[i + 1] = x1 * (1.0f / 16.0f);
        xt[i + 2] = x2 * (1.0f / 256.0f);
        xt[i + 3] = x3 * (1.0f / 4096.0f);
    }
    return sum;
}

inline float dot_q4_regs(
    const thread uint16_t* wv,
    const thread float* xt,
    float s,
    float b,
    float xsum) {
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        const uint16_t w = wv[i];
        acc += (xt[4 * i]     * float(w & 0x000fu) +
                xt[4 * i + 1] * float(w & 0x00f0u) +
                xt[4 * i + 2] * float(w & 0x0f00u) +
                xt[4 * i + 3] * float(w & 0xf000u));
    }
    return s * acc + b * xsum;
}
"""


# ---------------------------------------------------------------------------
# Kernel 2: Expert-deduplicated gate+up + SwiGLU (4-bit g64, K % 512 == 0)
# Grid: (32, NI / (NSG * RPS), MAX_U), Threadgroup: (32, NSG, 1)
# ---------------------------------------------------------------------------
_GATE_UP_DEDUP_SRC = r"""
    const uint u = threadgroup_position_in_grid.z;
    if (u >= u_count[0]) {
        return;
    }
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const uint expert = u_expert[u];
    const int c = int(u_row_cnt[u]);
    const int out_row0 = int(threadgroup_position_in_grid.y) * (NSG * RPS) + int(simd_gid) * RPS;

    constexpr size_t IN_W = size_t(K) / 2;   // 4-bit: K/2 bytes per row
    constexpr size_t IN_G = size_t(K) / 64;  // g64: K/64 scales per row
    const size_t lane_w = size_t(simd_lid) * 8;   // 16 nibbles = 8 bytes
    const size_t lane_g = size_t(simd_lid) / 4;   // 4 lanes per group of 64

    const device uint8_t* w_base = (const device uint8_t*)w;
    const size_t g_row_base = size_t(expert) * size_t(2 * NI) + size_t(out_row0);
    const size_t u_row_base = g_row_base + size_t(NI);

    // Tile active rows in chunks of CHUNK (8 covers >98% of experts in 1 DRAM pass)
    for (int c0 = 0; c0 < c; c0 += CHUNK) {
        const int cn = min(CHUNK, c - c0);
        int rows_idx[CHUNK];
        for (int ri = 0; ri < cn; ++ri) {
            rows_idx[ri] = int(u_rows[u * uint(M) + uint(c0 + ri)]);
        }

        float acc_g[RPS][CHUNK];
        float acc_u[RPS][CHUNK];
        #pragma clang loop unroll(full)
        for (int r = 0; r < RPS; ++r) {
            #pragma clang loop unroll(full)
            for (int ri = 0; ri < CHUNK; ++ri) {
                acc_g[r][ri] = 0.0f;
                acc_u[r][ri] = 0.0f;
            }
        }

        const device uint8_t* wg_ptr = w_base + g_row_base * IN_W + lane_w;
        const device uint8_t* wu_ptr = w_base + u_row_base * IN_W + lane_w;
        const device T* sg_ptr = scales + g_row_base * IN_G + lane_g;
        const device T* bg_ptr = biases + g_row_base * IN_G + lane_g;
        const device T* su_ptr = scales + u_row_base * IN_G + lane_g;
        const device T* bu_ptr = biases + u_row_base * IN_G + lane_g;

        for (int k = 0; k < K; k += 512) {
            // Load gate & up weights for this K-block ONCE from DRAM into registers
            uint16_t wgv[RPS][4];
            uint16_t wuv[RPS][4];
            float sgv[RPS], bgv[RPS], suv[RPS], buv[RPS];

            #pragma clang loop unroll(full)
            for (int r = 0; r < RPS; ++r) {
                const device uint16_t* gp = (const device uint16_t*)(wg_ptr + size_t(r) * IN_W);
                const device uint16_t* up = (const device uint16_t*)(wu_ptr + size_t(r) * IN_W);
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) {
                    wgv[r][i] = gp[i];
                    wuv[r][i] = up[i];
                }
                sgv[r] = float(sg_ptr[size_t(r) * IN_G]);
                bgv[r] = float(bg_ptr[size_t(r) * IN_G]);
                suv[r] = float(su_ptr[size_t(r) * IN_G]);
                buv[r] = float(bu_ptr[size_t(r) * IN_G]);
            }

            // Reuse loaded weights across all cn active token rows
            const size_t x_off = size_t(k) + size_t(simd_lid) * 16;
            for (int ri = 0; ri < cn; ++ri) {
                float xt[16];
                const float xsum = load_x16_q4<T>(x + size_t(rows_idx[ri]) * size_t(K) + x_off, xt);
                #pragma clang loop unroll(full)
                for (int r = 0; r < RPS; ++r) {
                    acc_g[r][ri] += dot_q4_regs(wgv[r], xt, sgv[r], bgv[r], xsum);
                    acc_u[r][ri] += dot_q4_regs(wuv[r], xt, suv[r], buv[r], xsum);
                }
            }

            wg_ptr += 256;  // 512 * 4 / 8
            wu_ptr += 256;
            sg_ptr += 8;    // 512 / 64
            bg_ptr += 8;
            su_ptr += 8;
            bu_ptr += 8;
        }

        // Reduce across simdgroup, apply SwiGLU, store into H[u, c0+ri, out_row0+r]
        for (int ri = 0; ri < cn; ++ri) {
            const size_t h_base = (size_t(u) * size_t(M) + size_t(c0 + ri)) * size_t(NI) + size_t(out_row0);
            #pragma clang loop unroll(full)
            for (int r = 0; r < RPS; ++r) {
                const float g_sum = simd_sum(acc_g[r][ri]);
                const float u_sum = simd_sum(acc_u[r][ri]);
                if (simd_lid == 0u) {
                    const T g_val = static_cast<T>(g_sum);
                    const T u_val = static_cast<T>(u_sum);
                    const T t = g_val * omlx_mlx_sigmoid<T>(g_val);
                    H[h_base + size_t(r)] = t * u_val;
                }
            }
        }
    }
"""


# ---------------------------------------------------------------------------
# Kernel 3: Expert-deduplicated down_proj (4-bit g64, K = NI = 512 -> single pass!)
# Grid: (32, N / (NSG * RPS), MAX_U), Threadgroup: (32, NSG, 1)
# Writes lock-free weighted contribution into Y_parts[m, slot, N].
# ---------------------------------------------------------------------------
_DOWN_DEDUP_SRC = r"""
    const uint u = threadgroup_position_in_grid.z;
    if (u >= u_count[0]) {
        return;
    }
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const uint expert = u_expert[u];
    const int c = int(u_row_cnt[u]);
    const int out_row0 = int(threadgroup_position_in_grid.y) * (NSG * RPS) + int(simd_gid) * RPS;

    constexpr size_t IN_W = size_t(NI) / 2;   // 256 bytes for NI=512
    constexpr size_t IN_G = size_t(NI) / 64;  // 8 groups for NI=512
    const size_t lane_w = size_t(simd_lid) * 8;
    const size_t lane_g = size_t(simd_lid) / 4;

    const device uint8_t* w_base = (const device uint8_t*)w;
    const size_t row_base = size_t(expert) * size_t(N) + size_t(out_row0);

    // Since NI == 512 == 32 * 16, there is NO K loop — load all RPS down weight rows ONCE!
    uint16_t wv[RPS][4];
    float sv[RPS], bv[RPS];
    const device uint8_t* wp = w_base + row_base * IN_W + lane_w;
    const device T* sp = scales + row_base * IN_G + lane_g;
    const device T* bp = biases + row_base * IN_G + lane_g;

    #pragma clang loop unroll(full)
    for (int r = 0; r < RPS; ++r) {
        const device uint16_t* rp = (const device uint16_t*)(wp + size_t(r) * IN_W);
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            wv[r][i] = rp[i];
        }
        sv[r] = float(sp[size_t(r) * IN_G]);
        bv[r] = float(bp[size_t(r) * IN_G]);
    }

    const size_t h_lane_off = size_t(simd_lid) * 16;
    for (int ri = 0; ri < c; ++ri) {
        const size_t h_ptr_off = (size_t(u) * size_t(M) + size_t(ri)) * size_t(NI) + h_lane_off;
        float xt[16];
        const float xsum = load_x16_q4<T>(H + h_ptr_off, xt);
        const uint m_row = uint(u_rows[u * uint(M) + uint(ri)]);
        const uint slot = uint(u_slots[u * uint(M) + uint(ri)]);
        const float sc = float(u_scores[u * uint(M) + uint(ri)]);
        const size_t y_base = (size_t(m_row) * size_t(TOPK) + size_t(slot)) * size_t(N) + size_t(out_row0);

        #pragma clang loop unroll(full)
        for (int r = 0; r < RPS; ++r) {
            const float dot = simd_sum(dot_q4_regs(wv[r], xt, sv[r], bv[r], xsum));
            if (simd_lid == 0u) {
                Y_parts[y_base + size_t(r)] = T(float(T(dot)) * sc);
            }
        }
    }
"""


# ---------------------------------------------------------------------------
# Kernel 4: Combine Y_parts[M, TOPK, N] + shared_out[M, N] -> Y[M, N]
# Grid: (N, M, 1), Threadgroup: (256, 1, 1)
# ---------------------------------------------------------------------------
_COMBINE_SRC = r"""
    const uint h = thread_position_in_grid.x;
    const uint m = thread_position_in_grid.y;
    if (h >= uint(N) || m >= uint(M)) {
        return;
    }
    const size_t base = size_t(m) * size_t(TOPK) * size_t(N) + size_t(h);
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (int s = 0; s < TOPK; ++s) {
        acc += float(Y_parts[base + size_t(s) * size_t(N)]);
    }
    acc += float(shared_out[size_t(m) * size_t(N) + size_t(h)]);
    Y[size_t(m) * size_t(N) + size_t(h)] = T(acc);
"""


@cache
def _compact_kernel():
    return mx.fast.metal_kernel(
        name="omlx_moe_compact_experts",
        input_names=["indices", "scores"],
        output_names=["u_expert", "u_rows", "u_slots", "u_scores", "u_row_cnt", "u_count"],
        header="using namespace metal;\n",
        source=_COMPACT_SRC,
    )


@cache
def _gate_up_dedup_kernel():
    return mx.fast.metal_kernel(
        name="omlx_moe_dedup_gate_up_swiglu_q4g64",
        input_names=["x", "w", "scales", "biases", "u_expert", "u_rows", "u_row_cnt", "u_count"],
        output_names=["H"],
        header=_Q4G64_HEADER,
        source=_GATE_UP_DEDUP_SRC,
    )


@cache
def _down_dedup_kernel():
    return mx.fast.metal_kernel(
        name="omlx_moe_dedup_down_q4g64",
        input_names=["H", "w", "scales", "biases", "u_expert", "u_rows", "u_slots", "u_scores", "u_row_cnt", "u_count"],
        output_names=["Y_parts"],
        header=_Q4G64_HEADER,
        source=_DOWN_DEDUP_SRC,
    )


@cache
def _combine_kernel():
    return mx.fast.metal_kernel(
        name="omlx_moe_combine_shared",
        input_names=["Y_parts", "shared_out"],
        output_names=["Y"],
        header="using namespace metal;\n",
        source=_COMBINE_SRC,
    )


def moe_dedup_forward(
    block,
    x: mx.array,
    *,
    gu_nsg: int = 4,
    gu_rps: int = 2,
    dn_nsg: int = 4,
    dn_rps: int = 4,
    chunk: int = 8,
) -> mx.array:
    """Run one Qwen4 MoE block for [1, M, K] (2 <= M <= 16) with expert deduplication."""
    from omlx.patches.qwen35_moe_router import softmax_topk_rows

    orig_shape = x.shape
    M = x.size // orig_shape[-1]
    K = orig_shape[-1]
    dtype = x.dtype
    x2 = x.reshape(M, K)

    # 1. Router logits + fused softmax/topk
    logits = block.gate(x2)
    routing = softmax_topk_rows(logits, block.top_k, 16)
    if routing is not None:
        indices, scores = routing
    else:
        probs = mx.softmax(logits, axis=-1, precise=True)
        indices = mx.argpartition(probs, kth=-block.top_k, axis=-1)[..., -block.top_k :]
        scores = mx.take_along_axis(probs, indices, axis=-1)
        scores = (scores / mx.sum(scores, axis=-1, keepdims=True)).astype(dtype)
    indices = indices.astype(mx.uint32)

    top_k = block.top_k
    max_u = min(256, M * top_k)

    # 2. Compact unique experts on GPU (zero CPU sync)
    u_expert, u_rows, u_slots, u_scores, u_row_cnt, u_count = _compact_kernel()(
        inputs=[indices, scores],
        template=[("T", dtype), ("M", M), ("TOPK", top_k)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (max_u,),
            (max_u, M),
            (max_u, M),
            (max_u, M),
            (max_u,),
            (1,),
        ],
        output_dtypes=[mx.uint32, mx.uint8, mx.uint8, dtype, mx.uint8, mx.uint32],
    )

    sw = block.switch_mlp
    gu = sw.gate_up_proj
    dn = sw.down_proj
    NI = dn.weight.shape[-1] * 32 // dn.bits  # 512

    # 3. Expert-deduplicated gate_up + SwiGLU (4-bit g64, reads each unique expert ONCE)
    gu_blocks_y = NI // (gu_nsg * gu_rps)
    H = _gate_up_dedup_kernel()(
        inputs=[x2, gu.weight, gu.scales, gu.biases, u_expert, u_rows, u_row_cnt, u_count],
        template=[
            ("T", dtype),
            ("M", M),
            ("K", K),
            ("NI", NI),
            ("NSG", gu_nsg),
            ("RPS", gu_rps),
            ("CHUNK", chunk),
        ],
        grid=(32, gu_blocks_y * gu_nsg, max_u),
        threadgroup=(32, gu_nsg, 1),
        output_shapes=[(max_u, M, NI)],
        output_dtypes=[dtype],
    )[0]

    # 4. Expert-deduplicated down_proj (4-bit g64, NI=512 single pass, lock-free Y_parts)
    dn_blocks_y = K // (dn_nsg * dn_rps)
    Y_parts = _down_dedup_kernel()(
        inputs=[H, dn.weight, dn.scales, dn.biases, u_expert, u_rows, u_slots, u_scores, u_row_cnt, u_count],
        template=[
            ("T", dtype),
            ("M", M),
            ("NI", NI),
            ("N", K),
            ("TOPK", top_k),
            ("NSG", dn_nsg),
            ("RPS", dn_rps),
        ],
        grid=(32, dn_blocks_y * dn_nsg, max_u),
        threadgroup=(32, dn_nsg, 1),
        output_shapes=[(M, top_k, K)],
        output_dtypes=[dtype],
    )[0]

    # 5. Shared expert ONCE across all M rows
    shared_out = block.shared_expert(x2) * mx.sigmoid(block.shared_expert_gate(x2))

    # 6. Combine routed Y_parts + shared_out
    Y = _combine_kernel()(
        inputs=[Y_parts, shared_out],
        template=[("T", dtype), ("M", M), ("N", K), ("TOPK", top_k)],
        grid=(K, M, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(M, K)],
        output_dtypes=[dtype],
    )[0]

    return Y.reshape(orig_shape)


def _bench(fn, warmup: int = 2, iters: int = 6) -> float:
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    mx.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        mx.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts)


def main() -> None:
    from omlx.patches import (
        mlx_vlm_qwen4_exp_compat,
        qwen35_moe_gate_up,
        qwen35_moe_routed_decode,
        qwen35_moe_router,
        qwen35_verify_qmm,
    )

    model_dir = str(Path.home() / ".omlx" / "models" / "Qwen4-35B-A3B-oQ4e-mtp")
    mlx_vlm_qwen4_exp_compat.configure_qwen4_exp_runtime(model_dir, mode="mmap", mtp_enabled=False)
    qwen35_verify_qmm.apply_verify_qmm_patch()
    qwen35_moe_router.apply_qwen35_moe_router_patch()
    qwen35_moe_routed_decode.apply_qwen35_moe_routed_decode_patch()

    from mlx_vlm import load as vlm_load
    from mlx_vlm.models.qwen4_exp import language as q4_lang

    model, _ = vlm_load(model_dir, trust_remote_code=True)
    fused_cnt = qwen35_moe_gate_up.apply_qwen35_moe_gate_up_fusion(model)
    layers = model.language_model.model.layers
    hidden = model.language_model.args.hidden_size

    print(f"Loaded {len(layers)} MoE layers (gate_up fused: {fused_cnt}) | testing accuracy + cold-DRAM 40-layer speed\n")
    print(
        f"{'M':>3s} | {'uniq':>9s} | {'routed_win 40L':>15s} | {'dedup_v1 40L':>13s} | "
        f"{'speedup':>8s} | {'saved ms':>9s} | {'max_diff':>9s}"
    )
    print("-" * 82)

    for m in [2, 3, 4, 6, 8, 12, 16]:
        mx.random.seed(7)
        base = mx.random.normal((1, 1, hidden)).astype(mx.bfloat16)
        noise = mx.random.normal((1, m, hidden)).astype(mx.bfloat16) * mx.array(0.65, dtype=mx.bfloat16)
        x = (base + noise).astype(mx.bfloat16)
        mx.eval(x)

        # Unique expert count check
        uniqs = []
        for l in layers[:8]:
            lg = l.mlp.gate(x)
            ind = mx.argpartition(lg, kth=-l.mlp.top_k, axis=-1)[..., -l.mlp.top_k :]
            mx.eval(ind)
            uniqs.append(len(set(int(v) for v in ind.reshape(-1).tolist())))
        avg_u = sum(uniqs) / len(uniqs)

        # Single-layer numerical accuracy check vs routed_verify_window
        qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=False)
        try:
            ref0 = q4_lang._VERIFIER._feed_forward(layers[0].mlp, x)
            got0 = moe_dedup_forward(layers[0].mlp, x)
            mx.eval(ref0, got0)
            max_diff = float(mx.max(mx.abs(ref0.astype(mx.float32) - got0.astype(mx.float32))).item())

            def run_ref():
                h = x
                for l in layers:
                    h = q4_lang._VERIFIER._feed_forward(l.mlp, h)
                return h

            def run_dedup():
                h = x
                for l in layers:
                    h = moe_dedup_forward(l.mlp, h)
                return h

            t_ref = _bench(run_ref)
            t_ded = _bench(run_dedup)
        finally:
            qwen35_verify_qmm.set_verify_qmm_armed(False)

        print(
            f"{m:3d} | {avg_u:4.1f}/{8*m:<4d} | {t_ref:12.2f} ms | {t_ded:10.2f} ms | "
            f"{t_ref/t_ded:7.2f}x | {t_ref-t_ded:+6.2f} ms | {max_diff:9.4f}"
        )


if __name__ == "__main__":
    main()
