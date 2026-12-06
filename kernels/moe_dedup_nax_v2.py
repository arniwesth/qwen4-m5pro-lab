#!/usr/bin/env python3
"""
Metal 4 NAX Fully-Fused Expert-Deduplicated + Folded-Shared MoE Verify Kernel (v2).

Zero CPU-GPU sync, 5 launches per MoE layer (down from 14 in v1):
  1. Router gemv: logits = gate(x2)
  2. `omlx_moe_topk_compact_shgate` (1 TG, 256 threads):
     Fuses softmax + top-8 selection (exact `omlx_router_topk`) + unique-expert compaction
     + 8-bit g64 `shared_expert_gate` + sigmoid into ONE single launch!
  3. `omlx_moe_dedup_nax_gate_up_v2` (grid: (32*S_gu, NI/16, max_u + 1)):
     - z == 0: 8-bit g128 NAX shared_expert (gate_proj + up_proj + in-register SwiGLU) -> H[m, TOPK, :]
     - z == 1..u_count: 4-bit g64 NAX unique routed experts (gate_up + SwiGLU) -> H[m, slot, :]
  4. `omlx_moe_dedup_nax_down_v2` (grid: (32*S_dn, N/32, max_u + 1)):
     - z == 0: 8-bit g128 NAX shared_expert down_proj * sh_gate[m] -> Y_parts[m, TOPK, :]
     - z == 1..u_count: 4-bit g64 NAX unique routed down_proj * score -> Y_parts[m, slot, :]
  5. `omlx_moe_combine_v2` (grid: (N/4, M, 1), vec4 coalesced):
     Reduces Y_parts[m, 0..TOPK, N] -> Y[m, N].
"""
from __future__ import annotations

from functools import cache
import statistics
import time
from pathlib import Path

import mlx.core as mx
from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER
from omlx.patches.module_cache import cached_per_module
from omlx.patches.qwen35_moe_router import TOPK_HEADER, router_gemv


_SIGMOID_HELPER = r"""
template <typename U>
inline U omlx_mlx_sigmoid(U x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
}
"""


# ---------------------------------------------------------------------------
# Kernel 1: Fused softmax + top-8 + unique-expert compaction + shared_expert_gate (8-bit g64)
# 1 threadgroup of 256 threads (8 simdgroups).
# ---------------------------------------------------------------------------
_TOPK_COMPACT_SHGATE_SRC = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    threadgroup atomic_uint tg_mask[256];
    threadgroup uint8_t tg_slot[256 * 16];
    threadgroup float tg_score[256 * 16];
    threadgroup uint tg_sg_totals[8];

    atomic_store_explicit(&tg_mask[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 simdgroups process all M <= 16 rows in 1..2 iterations:
    //   (a) exact softmax + top-K selection (omlx_router_topk) -> scatter into tg_mask/slot/score
    //   (b) 8-bit g64 shared_expert_gate dot product + sigmoid -> sh_gate[m]
    const device uchar* gw_bytes = (const device uchar*)g_w;
    for (int m = int(sg); m < M; m += 8) {
        // (a) Top-K selection for row m
        const device T* row_logits = logits + ulong(m) * ulong(NE);
        uint key[omlx_router_topk<T, NE>::PER];
        omlx_router_topk<T, NE>::keys(row_logits, lane, key);
        uint head[3];
        omlx_router_topk<T, NE>::top3(key, 0xffffffffu, head);
        int left = 3;
        float sel_p[TOPK];
        uint sel_i[TOPK];
        for (int j = 0; j < TOPK; ++j) {
            const uint sel = omlx_router_topk<T, NE>::step(key, head, left);
            sel_p[j] = sel == 0u ? -INFINITY : as_type<float>(((sel >> 16) - 1u) << 16);
            sel_i[j] = sel == 0u ? uint(NE) : (sel & 0xffffu);
        }
        if (lane == 0u) {
            float p_sum = 0.0f;
            for (int j = 0; j < TOPK; ++j) {
                p_sum += float(T(sel_p[j]));
            }
            const float inv = 1.0f / p_sum;
            for (int j = 0; j < TOPK; ++j) {
                const uint e = sel_i[j];
                if (e < 256u) {
                    atomic_fetch_or_explicit(&tg_mask[e], (1u << uint(m)), memory_order_relaxed);
                    tg_slot[e * 16u + uint(m)] = uint8_t(j);
                    tg_score[e * 16u + uint(m)] = float(T(float(T(sel_p[j])) * inv));
                }
            }
        }

        // (b) shared_expert_gate (1 x K, 8-bit affine g64): 32 lanes x 2 groups/lane?
        // K=2048 -> 32 groups of 64! Lane `lane` owns group `lane` (64 elements = 16 uint4? 64 bytes!)
        // General for K % 64 == 0: loop g = lane; g < K/64; g += 32.
        const device T* xm = x + ulong(m) * ulong(K);
        float g_acc = 0.0f;
        for (uint g = lane; g < uint(K / 64); g += 32u) {
            const float gs = float(g_s[g]);
            const float gb = float(g_b[g]);
            const device uchar* wp = gw_bytes + ulong(g) * 64ul;
            const device T* xp = xm + ulong(g) * 64ul;
            float dot = 0.0f;
            float xsum = 0.0f;
            for (int i = 0; i < 64; i += 4) {
                const uchar4 w4 = *(const device uchar4*)(wp + i);
                const vec<T, 4> x4 = *(const device vec<T, 4>*)(xp + i);
                const float x0 = float(x4[0]), x1 = float(x4[1]), x2 = float(x4[2]), x3 = float(x4[3]);
                xsum += x0 + x1 + x2 + x3;
                dot += x0 * float(w4.x) + x1 * float(w4.y) + x2 * float(w4.z) + x3 * float(w4.w);
            }
            g_acc += gs * dot + gb * xsum;
        }
        g_acc = simd_sum(g_acc);
        if (lane == 0u) {
            sh_gate[m] = omlx_mlx_sigmoid<T>(T(g_acc));
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compact active experts (tid = expert 0..255)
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
# Kernel 2: NAX Gate+Up + SwiGLU (z==0: 8-bit g128 shared expert; z>=1: 4-bit g64 routed experts)
# Grid: (32 * S, NI / 16, max_u + 1), Threadgroup: (32 * S, 1, 1)
# Output H: [M, TOPK + 1, NI] (slot TOPK is shared expert!)
# ---------------------------------------------------------------------------
_NAX_GATE_UP_V2_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = K / 64;

    const uint z = threadgroup_position_in_grid.z;
    const bool is_shared = (z == 0u);
    const uint u = z - 1u;
    if (!is_shared && u >= u_count[0]) {
        return;
    }

    const int n0 = int(threadgroup_position_in_grid.y) * 16;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;

    Frag::dtype_frag_t<float> acc[2];
    acc[0] = Frag::dtype_frag_t<float>(0);
    acc[1] = Frag::dtype_frag_t<float>(0);

    if (is_shared) {
        // 8-bit g128 shared_expert: f=0 is sg_w (gate_proj), f=1 is su_w (up_proj)
        const device uchar* wrow[2][2];
        const device T* srow[2][2];
        const device T* brow[2][2];
        constexpr ulong SH_G = ulong(K / 128);
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong row = ulong(n0 + fm + 8 * i);
            wrow[0][i] = (const device uchar*)sg_w + row * ulong(K) + ulong(16 * q4);
            srow[0][i] = sg_s + row * SH_G;
            brow[0][i] = sg_b + row * SH_G;
            wrow[1][i] = (const device uchar*)su_w + row * ulong(K) + ulong(16 * q4);
            srow[1][i] = su_s + row * SH_G;
            brow[1][i] = su_b + row * SH_G;
        }
        const device T* xrow[2];
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong m_row = ulong(min(fm + 8 * i, M - 1));
            xrow[i] = x + m_row * ulong(K) + ulong(16 * q4);
        }

        for (int g = sg; g < GROUPS; g += S) {
            uint4 wv[2][2];
            float s[2][2];
            float b[2][2];
            const int g128 = g >> 1;
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    wv[f][i] = *(const device uint4*)(wrow[f][i] + ulong(g) * 64ul);
                    s[f][i] = float(srow[f][i][g128]);
                    b[f][i] = float(brow[f][i][g128]);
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
                        const uint word = wv[f][i][j];
                        OMLX_NAX_UNROLL
                        for (int c = 0; c < 4; ++c) {
                            const float q = float((word >> (8 * c)) & 0xFFu);
                            B[f][4 * i + c] = static_cast<T>(fma(s[f][i], q, b[f][i]));
                        }
                    }
                }
                Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
            }
        }
    } else {
        // 4-bit g64 routed expert u
        const int cnt = int(u_row_cnt[u]);
        const ulong expert = ulong(u_expert[u]);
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
        const device T* xrow[2];
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int ri = min(fm + 8 * i, cnt - 1);
            const ulong m_row = ulong(u_rows[u * uint(M) + uint(ri)]);
            xrow[i] = x + m_row * ulong(K) + ulong(16 * q4);
        }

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
        const int lim = is_shared ? M : int(u_row_cnt[u]);
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int ri = fm + 8 * i;
            if (ri < lim) {
                const ulong m_row = is_shared ? ulong(ri) : ulong(u_rows[u * uint(M) + uint(ri)]);
                const ulong slot  = is_shared ? ulong(TOPK) : ulong(u_slots[u * uint(M) + uint(ri)]);
                device T* hp = H + (m_row * ulong(TOPK + 1) + slot) * ulong(NI) + ulong(n0 + fn);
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
# Kernel 3: NAX Down Projection (z==0: 8-bit g128 shared_down * sh_gate; z>=1: 4-bit g64 routed * score)
# Grid: (32 * S, N / 32, max_u + 1), Threadgroup: (32 * S, 1, 1)
# Output Y_parts: [M, TOPK + 1, N]
# ---------------------------------------------------------------------------
_NAX_DOWN_V2_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = NI / 64;

    const uint z = threadgroup_position_in_grid.z;
    const bool is_shared = (z == 0u);
    const uint u = z - 1u;
    if (!is_shared && u >= u_count[0]) {
        return;
    }

    const int n0 = int(threadgroup_position_in_grid.y) * 32;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;

    Frag::dtype_frag_t<float> acc[2];
    acc[0] = Frag::dtype_frag_t<float>(0);
    acc[1] = Frag::dtype_frag_t<float>(0);

    if (is_shared) {
        const device uchar* wrow[2][2];
        const device T* srow[2][2];
        const device T* brow[2][2];
        constexpr ulong SH_G = ulong(NI / 128);
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                const ulong row = ulong(n0 + 16 * f + fm + 8 * i);
                wrow[f][i] = (const device uchar*)sd_w + row * ulong(NI) + ulong(16 * q4);
                srow[f][i] = sd_s + row * SH_G;
                brow[f][i] = sd_b + row * SH_G;
            }
        }
        const device T* hrow[2];
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong m_row = ulong(min(fm + 8 * i, M - 1));
            hrow[i] = H + (m_row * ulong(TOPK + 1) + ulong(TOPK)) * ulong(NI) + ulong(16 * q4);
        }

        for (int g = sg; g < GROUPS; g += S) {
            uint4 wv[2][2];
            float s[2][2];
            float b[2][2];
            const int g128 = g >> 1;
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    wv[f][i] = *(const device uint4*)(wrow[f][i] + ulong(g) * 64ul);
                    s[f][i] = float(srow[f][i][g128]);
                    b[f][i] = float(brow[f][i][g128]);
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
                        const uint word = wv[f][i][j];
                        OMLX_NAX_UNROLL
                        for (int c = 0; c < 4; ++c) {
                            const float q = float((word >> (8 * c)) & 0xFFu);
                            B[f][4 * i + c] = static_cast<T>(fma(s[f][i], q, b[f][i]));
                        }
                    }
                }
                Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
            }
        }
    } else {
        const int cnt = int(u_row_cnt[u]);
        const ulong expert = ulong(u_expert[u]);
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
            hrow[i] = H + (m_row * ulong(TOPK + 1) + slot) * ulong(NI) + ulong(16 * q4);
        }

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
        const int lim = is_shared ? M : int(u_row_cnt[u]);
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int ri = fm + 8 * i;
            if (ri < lim) {
                const ulong m_row = is_shared ? ulong(ri) : ulong(u_rows[u * uint(M) + uint(ri)]);
                const ulong slot  = is_shared ? ulong(TOPK) : ulong(u_slots[u * uint(M) + uint(ri)]);
                const float mult  = is_shared ? float(sh_gate[m_row]) : float(u_scores[u * uint(M) + uint(ri)]);
                device T* yp = Y_parts + (m_row * ulong(TOPK + 1) + slot) * ulong(N) + ulong(n0 + fn);
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        yp[16 * f + c] = static_cast<T>(float(static_cast<T>(acc[f][4 * i + c])) * mult);
                    }
                }
            }
        }
    }
"""


# ---------------------------------------------------------------------------
# Kernel 4: Vec4 coalesced combine over TOPK + 1 = 9 slots -> Y[M, N]
# Grid: (N / 4, M, 1), Threadgroup: (256, 1, 1)
# ---------------------------------------------------------------------------
_COMBINE_V2_SRC = r"""
    const uint h4 = thread_position_in_grid.x;
    const uint m = thread_position_in_grid.y;
    if (h4 * 4u >= uint(N) || m >= uint(M)) {
        return;
    }
    const ulong base = ulong(m) * ulong(TOPK + 1) * ulong(N) + ulong(h4 * 4u);
    float4 acc = float4(0.0f);
    #pragma clang loop unroll(full)
    for (int s = 0; s < TOPK + 1; ++s) {
        const vec<T, 4> v = *(const device vec<T, 4>*)(Y_parts + base + ulong(s) * ulong(N));
        acc += float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
    }
    *(device vec<T, 4>*)(Y + ulong(m) * ulong(N) + ulong(h4 * 4u)) =
        vec<T, 4>(T(acc.x), T(acc.y), T(acc.z), T(acc.w));
"""


@cache
def _topk_compact_shgate_kernel():
    return mx.fast.metal_kernel(
        name="omlx_moe_topk_compact_shgate",
        input_names=["logits", "x", "g_w", "g_s", "g_b"],
        output_names=["u_expert", "u_rows", "u_slots", "u_scores", "u_row_cnt", "u_count", "sh_gate"],
        header="using namespace metal;\n" + TOPK_HEADER + _SIGMOID_HELPER,
        source=_TOPK_COMPACT_SHGATE_SRC,
    )


@cache
def _nax_gate_up_v2_kernel():
    return mx.fast.metal_kernel(
        name="omlx_moe_dedup_nax_gate_up_v2",
        input_names=[
            "x", "w", "sc", "bi",
            "sg_w", "sg_s", "sg_b", "su_w", "su_s", "su_b",
            "u_expert", "u_rows", "u_slots", "u_row_cnt", "u_count",
        ],
        output_names=["H"],
        header=NAX_TILE_HEADER + _SIGMOID_HELPER,
        source=_NAX_GATE_UP_V2_SRC,
    )


@cache
def _nax_down_v2_kernel():
    return mx.fast.metal_kernel(
        name="omlx_moe_dedup_nax_down_v2",
        input_names=[
            "H", "w", "sc", "bi",
            "sd_w", "sd_s", "sd_b",
            "u_expert", "u_rows", "u_slots", "u_scores", "u_row_cnt", "u_count", "sh_gate",
        ],
        output_names=["Y_parts"],
        header=NAX_TILE_HEADER,
        source=_NAX_DOWN_V2_SRC,
    )


@cache
def _combine_v2_kernel():
    return mx.fast.metal_kernel(
        name="omlx_moe_combine_v2",
        input_names=["Y_parts"],
        output_names=["Y"],
        header="using namespace metal;\n",
        source=_COMBINE_V2_SRC,
    )


def _build_dedup_plan(block):
    sw = block.switch_mlp
    gu = getattr(sw, "gate_up_proj", None)
    dn = getattr(sw, "down_proj", None)
    sh = getattr(block, "shared_expert", None)
    shg = getattr(block, "shared_expert_gate", None)
    if gu is None or dn is None or sh is None or shg is None:
        return None
    if not (
        getattr(gu, "bits", 0) == 4
        and getattr(gu, "group_size", 0) == 64
        and getattr(dn, "bits", 0) == 4
        and getattr(dn, "group_size", 0) == 64
        and getattr(sh.gate_proj, "bits", 0) == 8
        and getattr(sh.gate_proj, "group_size", 0) == 128
        and getattr(sh.up_proj, "bits", 0) == 8
        and getattr(sh.up_proj, "group_size", 0) == 128
        and getattr(sh.down_proj, "bits", 0) == 8
        and getattr(sh.down_proj, "group_size", 0) == 128
        and getattr(shg, "bits", 0) == 8
        and getattr(shg, "group_size", 0) == 64
    ):
        return None
    hidden = dn.weight.shape[1]
    ni = dn.weight.shape[-1] * 32 // dn.bits
    if hidden % 128 != 0 or ni % 128 != 0 or block.num_experts != 256:
        return None
    gate = block.gate
    rtr = router_gemv(gate["weight"]) if "weight" in gate and gate["weight"].dtype == gu.scales.dtype else None
    return (
        hidden,
        ni,
        block.top_k,
        gu.scales.dtype,
        rtr,
        (gu.weight, gu.scales, gu.biases),
        (dn.weight, dn.scales, dn.biases),
        (sh.gate_proj.weight, sh.gate_proj.scales, sh.gate_proj.biases),
        (sh.up_proj.weight, sh.up_proj.scales, sh.up_proj.biases),
        (sh.down_proj.weight, sh.down_proj.scales, sh.down_proj.biases),
        (shg.weight, shg.scales, shg.biases),
    )


def moe_dedup_nax_v2_forward(block, x: mx.array, *, s_gu: int = 4, s_dn: int = 2) -> mx.array | None:
    plan = cached_per_module(block, "_omlx_moe_dedup_nax_v2_plan", _build_dedup_plan, depth=2)
    if plan is None:
        return None
    K, NI, top_k, dtype, rtr, gu_ops, dn_ops, sg_ops, su_ops, sd_ops, g_ops = plan
    orig_shape = x.shape
    M = x.size // K
    if not (2 <= M <= 16) or x.dtype != dtype:
        return None
    x2 = x.reshape(M, K)

    # 1. Router logits
    logits = rtr(x2) if rtr is not None else block.gate(x2)

    # 2. Fused softmax + top-8 + unique-expert compaction + shared_expert_gate
    max_u = min(256, M * top_k)
    u_expert, u_rows, u_slots, u_scores, u_row_cnt, u_count, sh_gate = _topk_compact_shgate_kernel()(
        inputs=[logits, x2, *g_ops],
        template=[("T", dtype), ("M", M), ("K", K), ("NE", 256), ("TOPK", top_k)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(max_u,), (max_u, M), (max_u, M), (max_u, M), (max_u,), (1,), (M,)],
        output_dtypes=[mx.uint32, mx.uint8, mx.uint8, dtype, mx.uint8, mx.uint32, dtype],
    )

    # 3. NAX gate+up + SwiGLU (shared z=0 + unique routed z=1..u_count)
    H = _nax_gate_up_v2_kernel()(
        inputs=[x2, *gu_ops, *sg_ops, *su_ops, u_expert, u_rows, u_slots, u_row_cnt, u_count],
        template=[("T", dtype), ("M", M), ("K", K), ("NI", NI), ("TOPK", top_k), ("S", s_gu)],
        grid=(32 * s_gu, NI // 16, max_u + 1),
        threadgroup=(32 * s_gu, 1, 1),
        output_shapes=[(M, top_k + 1, NI)],
        output_dtypes=[dtype],
    )[0]

    # 4. NAX down_proj (shared z=0 + unique routed z=1..u_count)
    Y_parts = _nax_down_v2_kernel()(
        inputs=[H, *dn_ops, *sd_ops, u_expert, u_rows, u_slots, u_scores, u_row_cnt, u_count, sh_gate],
        template=[("T", dtype), ("M", M), ("NI", NI), ("N", K), ("TOPK", top_k), ("S", s_dn)],
        grid=(32 * s_dn, K // 32, max_u + 1),
        threadgroup=(32 * s_dn, 1, 1),
        output_shapes=[(M, top_k + 1, K)],
        output_dtypes=[dtype],
    )[0]

    # 5. Vec4 coalesced combine over all TOPK + 1 slots
    Y = _combine_v2_kernel()(
        inputs=[Y_parts],
        template=[("T", dtype), ("M", M), ("N", K), ("TOPK", top_k)],
        grid=(K // 4, M, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(M, K)],
        output_dtypes=[dtype],
    )[0]
    return Y.reshape(orig_shape)


def _bench(fn, warmup: int = 2, iters: int = 6) -> float:
    for _ in range(warmup):
        out = fn()
        mx.eval(*out)
    mx.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(*out)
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
    print(f"Loaded {len(layers)} MoE layers (gate_up fused: {fused_cnt}) | Metal 4 NAX v2 (5-launch fully fused)\n")

    for mode, noise_scale in [("CORRELATED (code tokens)", 0.65), ("UNCORRELATED (worst-case IID)", 100.0)]:
        print(f"\n=== {mode} — 40 INDEPENDENT normalized inputs ===")
        print(
            f"{'M':>3s} | {'avg_uniq':>10s} | {'routed_win':>11s} | {'nax_v2(4,2)':>12s} | "
            f"{'nax_v2(4,4)':>12s} | {'speedup':>8s} | {'saved':>9s} | {'max_diff40':>10s}"
        )
        print("-" * 96)
        for m in [2, 3, 4, 6, 8, 12, 16]:
            xs, uniqs = [], []
            for idx, l in enumerate(layers):
                mx.random.seed(100 + idx)
                if noise_scale < 10.0:
                    base = mx.random.normal((1, 1, hidden)).astype(mx.bfloat16)
                    x = (base + mx.random.normal((1, m, hidden)).astype(mx.bfloat16) * mx.array(noise_scale, dtype=mx.bfloat16)).astype(mx.bfloat16)
                else:
                    x = mx.random.normal((1, m, hidden)).astype(mx.bfloat16)
                x = (x * mx.rsqrt(mx.mean(x.astype(mx.float32) ** 2, axis=-1, keepdims=True) + 1e-6)).astype(mx.bfloat16)
                xs.append(x)
                lg = l.mlp.gate(x)
                ind = mx.argpartition(lg, kth=-l.mlp.top_k, axis=-1)[..., -l.mlp.top_k :]
                mx.eval(x, ind)
                uniqs.append(len(set(int(v) for v in ind.reshape(-1).tolist())))
            avg_u = sum(uniqs) / len(uniqs)

            qwen35_verify_qmm.set_verify_qmm_armed(True, row_exact=False)
            try:
                refs = [q4_lang._VERIFIER._feed_forward(l.mlp, x) for l, x in zip(layers, xs)]
                gots = [moe_dedup_nax_v2_forward(l.mlp, x, s_gu=4, s_dn=2) for l, x in zip(layers, xs)]
                mx.eval(*refs, *gots)
                max_d = max(float(mx.max(mx.abs(r.astype(mx.float32) - g.astype(mx.float32))).item()) for r, g in zip(refs, gots))

                t_ref = _bench(lambda: tuple(q4_lang._VERIFIER._feed_forward(l.mlp, x) for l, x in zip(layers, xs)))
                t_42 = _bench(lambda: tuple(moe_dedup_nax_v2_forward(l.mlp, x, s_gu=4, s_dn=2) for l, x in zip(layers, xs)))
                t_44 = _bench(lambda: tuple(moe_dedup_nax_v2_forward(l.mlp, x, s_gu=4, s_dn=4) for l, x in zip(layers, xs)))
            finally:
                qwen35_verify_qmm.set_verify_qmm_armed(False)
            best = min(t_42, t_44)
            print(
                f"{m:3d} | {avg_u:4.1f}/{8*m:<4d} | {t_ref:8.2f} ms | {t_42:9.2f} ms | "
                f"{t_44:9.2f} ms | {t_ref/best:7.2f}x | {t_ref-best:+6.2f} ms | {max_d:10.4f}"
            )


if __name__ == "__main__":
    main()
