#!/usr/bin/env python3
"""
Metal 4 NAX Expert-Deduplicated + Shared-Once MoE Verify Kernel for Qwen4-35B-A3B (M5 Pro).

Uses Apple M5's hardware `matmul2d` Neural Accelerator (NAX 16x32x16) fragments via
`omlx.custom_kernels.nax_tiles.NAX_TILE_HEADER` so that EVERY unique expert in an M <= 16
verify window (DFlash2 block verify or multi-request batching) is streamed from DRAM
EXACTLY ONCE and multiplied against ALL 1..16 active token rows in ONE hardware tensor op:

  1. `omlx_moe_compact_experts` (1 TG, 256 threads, zero CPU-GPU sync):
     Compacts [M, TOPK] routing into dense unique experts (u_expert, u_rows, u_slots, u_scores, u_row_cnt, u_count).
  2. `omlx_moe_dedup_nax_gate_up_swiglu` (grid: (32*S_gu, NI/16, MAX_U)):
     f=0 loads 16 GATE weight cols, f=1 loads the matching 16 UP weight cols (4-bit g64).
     One NAX Frag::mma computes ALL c <= 16 active token rows simultaneously!
     SwiGLU(acc[0], acc[1]) runs in-register with zero extra barriers, storing directly to
     compact L2-resident H[M, TOPK, NI] (only 64 KB at M=8, 128 KB at M=16!).
  3. `omlx_moe_dedup_nax_down` (grid: (32*S_dn, N/32, MAX_U)):
     Reads H[m_row, slot, :], streams 32 down_proj cols ONCE, computes ALL c <= 16 active rows
     in hardware NAX matmul2d, multiplies by router score, writes lock-free Y_parts[M, TOPK, N].
  4. Shared expert runs ONCE across all M rows + tiny fused combine kernel.
"""
from __future__ import annotations

from functools import cache
import statistics
import time
from pathlib import Path

import mlx.core as mx
from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER


_SIGMOID_HELPER = r"""
template <typename U>
inline U omlx_mlx_sigmoid(U x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
}
"""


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
# NAX Gate+Up + in-register SwiGLU (4-bit g64, M <= 16 -> RF = 1!)
# Grid: (32 * S, NI / 16, MAX_U), Threadgroup: (32 * S, 1, 1)
# f=0 owns 16 GATE cols [n0 .. n0+15], f=1 owns matching 16 UP cols [NI+n0 .. NI+n0+15].
# ---------------------------------------------------------------------------
_NAX_GATE_UP_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = K / 64;

    const uint u = threadgroup_position_in_grid.z;
    if (u >= u_count[0]) {
        return;
    }
    const int cnt = int(u_row_cnt[u]);
    const ulong expert = ulong(u_expert[u]);
    const int n0 = int(threadgroup_position_in_grid.y) * 16;

    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;

    // Weight pointers: f=0 is gate row (n0 + fm + 8*i), f=1 is up row (NI + n0 + fm + 8*i)
    const device uchar* wrow[2][2];
    const device T* srow[2][2];
    const device T* brow[2][2];
    const ulong exp_row_base = expert * ulong(2 * NI);
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2; ++f) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong row = exp_row_base + ulong(f * NI + n0 + fm + 8 * i);
            wrow[f][i] = (const device uchar*)w + row * ulong(K / 2) + ulong(8 * q4);
            srow[f][i] = sc + row * ulong(GROUPS);
            brow[f][i] = bi + row * ulong(GROUPS);
        }
    }

    // Active token x row pointers for this unique expert (up to 16 rows in RF=1!)
    const device T* xrow[2];
    OMLX_NAX_UNROLL
    for (int i = 0; i < 2; ++i) {
        const int ri = min(fm + 8 * i, cnt - 1);
        const ulong m_row = ulong(u_rows[u * uint(M) + uint(ri)]);
        xrow[i] = x + m_row * ulong(K) + ulong(16 * q4);
    }

    Frag::dtype_frag_t<float> acc[2];
    acc[0] = Frag::dtype_frag_t<float>(0);
    acc[1] = Frag::dtype_frag_t<float>(0);

    for (int g = sg; g < GROUPS; g += S) {
        uint2 wv[2][2];
        float s[2][2];
        float b[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *(const device uint2*)(wrow[f][i] + ulong(g) * 32ul);
                s[f][i] = float(srow[f][i][g]);
                b[f][i] = float(brow[f][i][g]);
            }
        }
        OMLX_NAX_UNROLL
        for (int j = 0; j < 4; ++j) {
            Frag::dtype_frag_t<T> A;
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                const vec<T, 4> xv = *(const device vec<T, 4>*)(xrow[i] + 64 * g + 4 * j);
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    A[4 * i + c] = xv[c];
                }
            }
            Frag::dtype_frag_t<T> B[2];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const uint word = (j < 2) ? wv[f][i].x : wv[f][i].y;
                    const uint half_w = word >> ((j & 1) * 16);
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        const float q = float((half_w >> (4 * c)) & 0xFu);
                        B[f][4 * i + c] = static_cast<T>(fma(s[f][i], q, b[f][i]));
                    }
                }
            }
            Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
        }
    }

    if (S > 1) {
        threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
        if (sg > 0) {
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                OMLX_NAX_UNROLL
                for (int e = 0; e < 8; ++e) {
                    red[(((sg - 1) * 2 + f) * 8 + e) * 32 + lane] = acc[f][e];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (int o = 0; o < S - 1; ++o) {
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int e = 0; e < 8; ++e) {
                        acc[f][e] += red[((o * 2 + f) * 8 + e) * 32 + lane];
                    }
                }
            }
        }
    }

    // In-register SwiGLU(gate=acc[0], up=acc[1]) -> compact H[m_row, slot, n0 + fn + c]
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int ri = fm + 8 * i;
            if (ri < cnt) {
                const ulong m_row = ulong(u_rows[u * uint(M) + uint(ri)]);
                const ulong slot  = ulong(u_slots[u * uint(M) + uint(ri)]);
                device T* hp = H + (m_row * ulong(TOPK) + slot) * ulong(NI) + ulong(n0 + fn);
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    const T g_val = static_cast<T>(acc[0][4 * i + c]);
                    const T u_val = static_cast<T>(acc[1][4 * i + c]);
                    const T t_val = g_val * omlx_mlx_sigmoid<T>(g_val);
                    hp[c] = t_val * u_val;
                }
            }
        }
    }
"""


# ---------------------------------------------------------------------------
# NAX Down Projection (4-bit g64, K = NI = 512 -> 8 groups, N = 2048)
# Grid: (32 * S, N / 32, MAX_U), Threadgroup: (32 * S, 1, 1)
# f=0 owns cols [n0..n0+15], f=1 owns cols [n0+16..n0+31].
# Multiplies by router score and stores lock-free into Y_parts[m_row, slot, col].
# ---------------------------------------------------------------------------
_NAX_DOWN_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = NI / 64;

    const uint u = threadgroup_position_in_grid.z;
    if (u >= u_count[0]) {
        return;
    }
    const int cnt = int(u_row_cnt[u]);
    const ulong expert = ulong(u_expert[u]);
    const int n0 = int(threadgroup_position_in_grid.y) * 32;

    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;

    const device uchar* wrow[2][2];
    const device T* srow[2][2];
    const device T* brow[2][2];
    const ulong exp_row_base = expert * ulong(N);
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2; ++f) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong row = exp_row_base + ulong(n0 + 16 * f + fm + 8 * i);
            wrow[f][i] = (const device uchar*)w + row * ulong(NI / 2) + ulong(8 * q4);
            srow[f][i] = sc + row * ulong(GROUPS);
            brow[f][i] = bi + row * ulong(GROUPS);
        }
    }

    const device T* hrow[2];
    OMLX_NAX_UNROLL
    for (int i = 0; i < 2; ++i) {
        const int ri = min(fm + 8 * i, cnt - 1);
        const ulong m_row = ulong(u_rows[u * uint(M) + uint(ri)]);
        const ulong slot  = ulong(u_slots[u * uint(M) + uint(ri)]);
        hrow[i] = H + (m_row * ulong(TOPK) + slot) * ulong(NI) + ulong(16 * q4);
    }

    Frag::dtype_frag_t<float> acc[2];
    acc[0] = Frag::dtype_frag_t<float>(0);
    acc[1] = Frag::dtype_frag_t<float>(0);

    for (int g = sg; g < GROUPS; g += S) {
        uint2 wv[2][2];
        float s[2][2];
        float b[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *(const device uint2*)(wrow[f][i] + ulong(g) * 32ul);
                s[f][i] = float(srow[f][i][g]);
                b[f][i] = float(brow[f][i][g]);
            }
        }
        OMLX_NAX_UNROLL
        for (int j = 0; j < 4; ++j) {
            Frag::dtype_frag_t<T> A;
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                const vec<T, 4> hv = *(const device vec<T, 4>*)(hrow[i] + 64 * g + 4 * j);
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    A[4 * i + c] = hv[c];
                }
            }
            Frag::dtype_frag_t<T> B[2];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const uint word = (j < 2) ? wv[f][i].x : wv[f][i].y;
                    const uint half_w = word >> ((j & 1) * 16);
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        const float q = float((half_w >> (4 * c)) & 0xFu);
                        B[f][4 * i + c] = static_cast<T>(fma(s[f][i], q, b[f][i]));
                    }
                }
            }
            Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
        }
    }

    if (S > 1) {
        threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
        if (sg > 0) {
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                OMLX_NAX_UNROLL
                for (int e = 0; e < 8; ++e) {
                    red[(((sg - 1) * 2 + f) * 8 + e) * 32 + lane] = acc[f][e];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (int o = 0; o < S - 1; ++o) {
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int e = 0; e < 8; ++e) {
                        acc[f][e] += red[((o * 2 + f) * 8 + e) * 32 + lane];
                    }
                }
            }
        }
    }

    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int ri = fm + 8 * i;
            if (ri < cnt) {
                const ulong m_row = ulong(u_rows[u * uint(M) + uint(ri)]);
                const ulong slot  = ulong(u_slots[u * uint(M) + uint(ri)]);
                const float score = float(u_scores[u * uint(M) + uint(ri)]);
                device T* yp = Y_parts + (m_row * ulong(TOPK) + slot) * ulong(N) + ulong(n0 + fn);
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        yp[16 * f + c] = static_cast<T>(float(static_cast<T>(acc[f][4 * i + c])) * score);
                    }
                }
            }
        }
    }
"""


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
        name="omlx_moe_nax_compact_experts",
        input_names=["indices", "scores"],
        output_names=["u_expert", "u_rows", "u_slots", "u_scores", "u_row_cnt", "u_count"],
        header="using namespace metal;\n",
        source=_COMPACT_SRC,
    )


@cache
def _nax_gate_up_kernel():
    return mx.fast.metal_kernel(
        name="omlx_moe_dedup_nax_gate_up_swiglu",
        input_names=["x", "w", "sc", "bi", "u_expert", "u_rows", "u_slots", "u_row_cnt", "u_count"],
        output_names=["H"],
        header=NAX_TILE_HEADER + _SIGMOID_HELPER,
        source=_NAX_GATE_UP_SRC,
    )


@cache
def _nax_down_kernel():
    return mx.fast.metal_kernel(
        name="omlx_moe_dedup_nax_down",
        input_names=["H", "w", "sc", "bi", "u_expert", "u_rows", "u_slots", "u_scores", "u_row_cnt", "u_count"],
        output_names=["Y_parts"],
        header=NAX_TILE_HEADER,
        source=_NAX_DOWN_SRC,
    )


@cache
def _combine_kernel():
    return mx.fast.metal_kernel(
        name="omlx_moe_nax_combine_shared",
        input_names=["Y_parts", "shared_out"],
        output_names=["Y"],
        header="using namespace metal;\n",
        source=_COMBINE_SRC,
    )


def moe_dedup_nax_forward(block, x: mx.array, *, s_gu: int = 2, s_dn: int = 1) -> mx.array:
    """Run one Qwen4 MoE block for [1, M, K] (2 <= M <= 16) via Metal 4 NAX expert deduplication."""
    from omlx.patches.qwen35_moe_router import softmax_topk_rows

    orig_shape = x.shape
    M = x.size // orig_shape[-1]
    K = orig_shape[-1]
    dtype = x.dtype
    x2 = x.reshape(M, K)

    # 1. Router + softmax/topk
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

    # 2. Compact unique experts on GPU (1 TG)
    u_expert, u_rows, u_slots, u_scores, u_row_cnt, u_count = _compact_kernel()(
        inputs=[indices, scores],
        template=[("T", dtype), ("M", M), ("TOPK", top_k)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(max_u,), (max_u, M), (max_u, M), (max_u, M), (max_u,), (1,)],
        output_dtypes=[mx.uint32, mx.uint8, mx.uint8, dtype, mx.uint8, mx.uint32],
    )

    sw = block.switch_mlp
    gu = sw.gate_up_proj
    dn = sw.down_proj
    NI = dn.weight.shape[-1] * 32 // dn.bits  # 512

    # 3. NAX gate_up + SwiGLU -> compact L2-resident H[M, TOPK, NI]
    H = _nax_gate_up_kernel()(
        inputs=[x2, gu.weight, gu.scales, gu.biases, u_expert, u_rows, u_slots, u_row_cnt, u_count],
        template=[("T", dtype), ("M", M), ("K", K), ("NI", NI), ("TOPK", top_k), ("S", s_gu)],
        grid=(32 * s_gu, NI // 16, max_u),
        threadgroup=(32 * s_gu, 1, 1),
        output_shapes=[(M, top_k, NI)],
        output_dtypes=[dtype],
    )[0]

    # 4. NAX down_proj -> Y_parts[M, TOPK, K]
    Y_parts = _nax_down_kernel()(
        inputs=[H, dn.weight, dn.scales, dn.biases, u_expert, u_rows, u_slots, u_scores, u_row_cnt, u_count],
        template=[("T", dtype), ("M", M), ("NI", NI), ("N", K), ("TOPK", top_k), ("S", s_dn)],
        grid=(32 * s_dn, K // 32, max_u),
        threadgroup=(32 * s_dn, 1, 1),
        output_shapes=[(M, top_k, K)],
        output_dtypes=[dtype],
    )[0]

    # 5. Shared expert ONCE across all M rows
    shared_out = block.shared_expert(x2) * mx.sigmoid(block.shared_expert_gate(x2))

    # 6. Combine routed + shared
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

    print(f"Loaded {len(layers)} MoE layers (gate_up fused: {fused_cnt}) | Metal 4 NAX dedup benchmark\n")
    print(
        f"{'M':>3s} | {'uniq':>9s} | {'routed_win':>11s} | {'nax(2,1)':>10s} | {'nax(4,2)':>10s} | "
        f"{'nax(1,1)':>10s} | {'best spdup':>11s} | {'saved ms':>9s} | {'max_diff':>8s}"
    )
    print("-" * 102)

    for m in [2, 3, 4, 6, 8, 12, 16]:
        mx.random.seed(7)
        base = mx.random.normal((1, 1, hidden)).astype(mx.bfloat16)
        noise = mx.random.normal((1, m, hidden)).astype(mx.bfloat16) * mx.array(0.65, dtype=mx.bfloat16)
        x = (base + noise).astype(mx.bfloat16)
        mx.eval(x)

        uniqs = []
        for l in layers[:8]:
            lg = l.mlp.gate(x)
            ind = mx.argpartition(lg, kth=-l.mlp.top_k, axis=-1)[..., -l.mlp.top_k :]
            mx.eval(ind)
            uniqs.append(len(set(int(v) for v in ind.reshape(-1).tolist())))
        avg_u = sum(uniqs) / len(uniqs)

        qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=False)
        try:
            ref0 = q4_lang._VERIFIER._feed_forward(layers[0].mlp, x)
            got0 = moe_dedup_nax_forward(layers[0].mlp, x, s_gu=2, s_dn=1)
            mx.eval(ref0, got0)
            max_diff = float(mx.max(mx.abs(ref0.astype(mx.float32) - got0.astype(mx.float32))).item())

            def run_ref():
                h = x
                for l in layers:
                    h = q4_lang._VERIFIER._feed_forward(l.mlp, h)
                return h

            def run_nax(s_gu, s_dn):
                h = x
                for l in layers:
                    h = moe_dedup_nax_forward(l.mlp, h, s_gu=s_gu, s_dn=s_dn)
                return h

            t_ref = _bench(run_ref)
            t_21 = _bench(lambda: run_nax(2, 1))
            t_42 = _bench(lambda: run_nax(4, 2))
            t_11 = _bench(lambda: run_nax(1, 1))
        finally:
            qwen35_verify_qmm.set_verify_qmm_armed(False)

        best = min(t_21, t_42, t_11)
        print(
            f"{m:3d} | {avg_u:4.1f}/{8*m:<4d} | {t_ref:8.2f} ms | {t_21:7.2f} ms | {t_42:7.2f} ms | "
            f"{t_11:7.2f} ms | {t_ref/best:10.2f}x | {t_ref-best:+6.2f} ms | {max_diff:8.4f}"
        )


if __name__ == "__main__":
    main()
