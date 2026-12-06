# SPDX-License-Identifier: Apache-2.0
"""v3 Metal 4 NAX expert-deduplicated + folded-shared MoE verify (M = 5..32).

Extends v2 (M = 5..16) cleanly to M = 17..32 (e.g. 4 concurrent streams x 6-8 drafts)
with ZERO register spills and ZERO regression on M = 5..16:
  - Stage 2 (topk_compact_shgate): stores tg_score as bfloat16 (T) instead of float,
    fitting 256 x 32 slots + scores + 32-bit tg_mask in 25 KB TG memory (13 KB when M<=16).
  - Stages 3 & 4 (gate_up & down): uses grid.z = (max_u + 1) * NZ where NZ = ceil(M / 16).
    For the ~90% of routed experts with u_row_cnt[u] <= 16, m_tile=1 exits immediately on
    a 1-byte check; for shared (z=0) and hot routed experts (cnt > 16), m_tile=0 and
    m_tile=1 run concurrently on the same SLC-resident expert weights with RF=1 (zero spill!).
"""

from __future__ import annotations

from functools import cache
import time

import mlx.core as mx

from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER
from omlx.patches.qwen35_moe_router import TOPK_HEADER, router_gemv

_SIGMOID_HELPER = r"""
template <typename U>
inline U omlx_mlx_sigmoid(U x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
}
"""

_TOPK_COMPACT_SHGATE_V3_SRC = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    threadgroup atomic_uint tg_mask[256];
    threadgroup uint8_t tg_slot[256 * CAP];
    threadgroup T tg_score[256 * CAP];
    threadgroup uint tg_sg_totals[8];

    atomic_store_explicit(&tg_mask[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uchar* gw_bytes = (const device uchar*)g_w;
    for (int m = int(sg); m < M; m += 8) {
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
                    tg_slot[e * uint(CAP) + uint(m)] = uint8_t(j);
                    tg_score[e * uint(CAP) + uint(m)] = T(float(T(sel_p[j])) * inv);
                }
            }
        }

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
            u_slots[u * uint(M) + c] = tg_slot[tid * uint(CAP) + m];
            u_scores[u * uint(M) + c] = tg_score[tid * uint(CAP) + m];
            c += 1u;
        }
        u_row_cnt[u] = uint8_t(c);
    }
    if (tid == 255u) {
        u_count[0] = base + sg_sum;
    }
"""

_NAX_GATE_UP_V3_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = K / 64;

    const uint z_all = threadgroup_position_in_grid.z;
    const uint z_stride = uint(MAX_U + 1);
    const int m_tile = int(z_all / z_stride);
    const int m0 = m_tile * 16;
    const uint z = z_all % z_stride;
    const bool is_shared = (z == 0u);
    const uint u = z - 1u;

    int lim;
    if (is_shared) {
        lim = M;
        if (m0 >= lim) return;
    } else {
        if (u >= u_count[0]) return;
        lim = int(u_row_cnt[u]);
        if (m0 >= lim) return;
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
            const ulong m_row = ulong(min(m0 + fm + 8 * i, M - 1));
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
                    for (int c = 0; c < 4; ++c) A[4 * i + c] = xv[c];
                }
                Frag::dtype_frag_t<T> B[2];
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        const uint word = wv[f][i][j];
                        OMLX_NAX_UNROLL
                        for (int c = 0; c < 4; ++c) {
                            B[f][4 * i + c] = static_cast<T>(fma(s[f][i], float((word >> (8 * c)) & 0xFFu), b[f][i]));
                        }
                    }
                }
                Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
            }
        }
    } else {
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
            const int ri = min(m0 + fm + 8 * i, lim - 1);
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
                    for (int c = 0; c < 4; ++c) A[4 * i + c] = xv[c];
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
                            B[f][4 * i + c] = static_cast<T>(fma(s[f][i], float((half_w >> (4 * c)) & 0xFu), b[f][i]));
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
            for (int f = 0; f < 2; ++f)
                for (int e = 0; e < 8; ++e)
                    red[(((sg - 1) * 2 + f) * 8 + e) * 32 + lane] = acc[f][e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (int o = 0; o < S - 1; ++o)
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int e = 0; e < 8; ++e)
                        acc[f][e] += red[((o * 2 + f) * 8 + e) * 32 + lane];
        }
    }

    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int ri = m0 + fm + 8 * i;
            if (ri < lim) {
                const ulong m_row = is_shared ? ulong(ri) : ulong(u_rows[u * uint(M) + uint(ri)]);
                const ulong slot = is_shared ? ulong(TOPK) : ulong(u_slots[u * uint(M) + uint(ri)]);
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

_NAX_DOWN_V3_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = NI / 64;

    const uint z_all = threadgroup_position_in_grid.z;
    const uint z_stride = uint(MAX_U + 1);
    const int m_tile = int(z_all / z_stride);
    const int m0 = m_tile * 16;
    const uint z = z_all % z_stride;
    const bool is_shared = (z == 0u);
    const uint u = z - 1u;

    int lim;
    if (is_shared) {
        lim = M;
        if (m0 >= lim) return;
    } else {
        if (u >= u_count[0]) return;
        lim = int(u_row_cnt[u]);
        if (m0 >= lim) return;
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
            const ulong m_row = ulong(min(m0 + fm + 8 * i, M - 1));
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
                    for (int c = 0; c < 4; ++c) A[4 * i + c] = hv[c];
                }
                Frag::dtype_frag_t<T> B[2];
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        const uint word = wv[f][i][j];
                        OMLX_NAX_UNROLL
                        for (int c = 0; c < 4; ++c) {
                            B[f][4 * i + c] = static_cast<T>(fma(s[f][i], float((word >> (8 * c)) & 0xFFu), b[f][i]));
                        }
                    }
                }
                Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
            }
        }
    } else {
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
            const int ri = min(m0 + fm + 8 * i, lim - 1);
            const ulong m_row = ulong(u_rows[u * uint(M) + uint(ri)]);
            const ulong slot = ulong(u_slots[u * uint(M) + uint(ri)]);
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
                    for (int c = 0; c < 4; ++c) A[4 * i + c] = hv[c];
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
                            B[f][4 * i + c] = static_cast<T>(fma(s[f][i], float((half_w >> (4 * c)) & 0xFu), b[f][i]));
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
            for (int f = 0; f < 2; ++f)
                for (int e = 0; e < 8; ++e)
                    red[(((sg - 1) * 2 + f) * 8 + e) * 32 + lane] = acc[f][e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (int o = 0; o < S - 1; ++o)
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int e = 0; e < 8; ++e)
                        acc[f][e] += red[((o * 2 + f) * 8 + e) * 32 + lane];
        }
    }

    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int ri = m0 + fm + 8 * i;
            if (ri < lim) {
                const ulong m_row = is_shared ? ulong(ri) : ulong(u_rows[u * uint(M) + uint(ri)]);
                const ulong slot = is_shared ? ulong(TOPK) : ulong(u_slots[u * uint(M) + uint(ri)]);
                const float mult = is_shared ? float(sh_gate[m_row]) : float(u_scores[u * uint(M) + uint(ri)]);
                device T* yp = Y_parts + (m_row * ulong(TOPK + 1) + slot) * ulong(N) + ulong(n0 + fn);
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f)
                    for (int c = 0; c < 4; ++c)
                        yp[16 * f + c] = static_cast<T>(float(static_cast<T>(acc[f][4 * i + c])) * mult);
            }
        }
    }
"""

_COMBINE_V3_SRC = r"""
    const uint h4 = thread_position_in_grid.x;
    const uint m = thread_position_in_grid.y;
    if (h4 * 4u >= uint(N) || m >= uint(M)) return;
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
def _topk_k():
    return mx.fast.metal_kernel(
        name="omlx_moe_topk_compact_shgate_v3",
        input_names=["logits", "x", "g_w", "g_s", "g_b"],
        output_names=["u_expert", "u_rows", "u_slots", "u_scores", "u_row_cnt", "u_count", "sh_gate"],
        header="using namespace metal;\n" + TOPK_HEADER + _SIGMOID_HELPER,
        source=_TOPK_COMPACT_SHGATE_V3_SRC,
    )


@cache
def _gu_k():
    return mx.fast.metal_kernel(
        name="omlx_moe_dedup_nax_gate_up_v3",
        input_names=[
            "x", "w", "sc", "bi",
            "sg_w", "sg_s", "sg_b", "su_w", "su_s", "su_b",
            "u_expert", "u_rows", "u_slots", "u_row_cnt", "u_count",
        ],
        output_names=["H"],
        header=NAX_TILE_HEADER + _SIGMOID_HELPER,
        source=_NAX_GATE_UP_V3_SRC,
    )


@cache
def _dn_k():
    return mx.fast.metal_kernel(
        name="omlx_moe_dedup_nax_down_v3",
        input_names=[
            "H", "w", "sc", "bi",
            "sd_w", "sd_s", "sd_b",
            "u_expert", "u_rows", "u_slots", "u_scores", "u_row_cnt", "u_count", "sh_gate",
        ],
        output_names=["Y_parts"],
        header=NAX_TILE_HEADER,
        source=_NAX_DOWN_V3_SRC,
    )


@cache
def _comb_k():
    return mx.fast.metal_kernel(
        name="omlx_moe_combine_v3",
        input_names=["Y_parts"],
        output_names=["Y"],
        header="using namespace metal;\n",
        source=_COMBINE_V3_SRC,
    )


def moe_dedup_nax_v3(block, x: mx.array, *, use_gemv_router: bool | None = None) -> mx.array:
    orig_shape = x.shape
    K = x.shape[-1]
    rows = x.size // K
    assert 1 <= rows <= 32
    x2 = x.reshape(rows, K)
    dtype = x.dtype
    top_k = int(block.top_k)
    sw = block.switch_mlp
    gu, dn = sw.gate_up_proj, sw.down_proj
    sh, shg = block.shared_expert, block.shared_expert_gate
    NI = int(dn.weight.shape[-1]) * 32 // dn.bits
    cap = 16 if rows <= 16 else 32
    nz = 1 if rows <= 16 else 2

    if use_gemv_router is None:
        use_gemv_router = rows <= 16
    if use_gemv_router:
        rtr = router_gemv(block.gate.weight)
        logits = rtr(x2) if rtr is not None else block.gate(x2)
    else:
        logits = block.gate(x2)

    max_u = min(256, rows * top_k)
    u_expert, u_rows, u_slots, u_scores, u_row_cnt, u_count, sh_gate = _topk_k()(
        inputs=[logits, x2, shg.weight, shg.scales, shg.biases],
        template=[("T", dtype), ("M", rows), ("K", K), ("NE", 256), ("TOPK", top_k), ("CAP", cap)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(max_u,), (max_u, rows), (max_u, rows), (max_u, rows), (max_u,), (1,), (rows,)],
        output_dtypes=[mx.uint32, mx.uint8, mx.uint8, dtype, mx.uint8, mx.uint32, dtype],
    )

    s_gu = 4
    s_dn = 4
    H = _gu_k()(
        inputs=[
            x2, gu.weight, gu.scales, gu.biases,
            sh.gate_proj.weight, sh.gate_proj.scales, sh.gate_proj.biases,
            sh.up_proj.weight, sh.up_proj.scales, sh.up_proj.biases,
            u_expert, u_rows, u_slots, u_row_cnt, u_count,
        ],
        template=[("T", dtype), ("M", rows), ("K", K), ("NI", NI), ("TOPK", top_k), ("S", s_gu), ("MAX_U", max_u)],
        grid=(32 * s_gu, NI // 16, (max_u + 1) * nz),
        threadgroup=(32 * s_gu, 1, 1),
        output_shapes=[(rows, top_k + 1, NI)],
        output_dtypes=[dtype],
    )[0]

    Y_parts = _dn_k()(
        inputs=[
            H, dn.weight, dn.scales, dn.biases,
            sh.down_proj.weight, sh.down_proj.scales, sh.down_proj.biases,
            u_expert, u_rows, u_slots, u_scores, u_row_cnt, u_count, sh_gate,
        ],
        template=[("T", dtype), ("M", rows), ("NI", NI), ("N", K), ("TOPK", top_k), ("S", s_dn), ("MAX_U", max_u)],
        grid=(32 * s_dn, K // 32, (max_u + 1) * nz),
        threadgroup=(32 * s_dn, 1, 1),
        output_shapes=[(rows, top_k + 1, K)],
        output_dtypes=[dtype],
    )[0]

    Y = _comb_k()(
        inputs=[Y_parts],
        template=[("T", dtype), ("M", rows), ("N", K), ("TOPK", top_k)],
        grid=(K // 4, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, K)],
        output_dtypes=[dtype],
    )[0]
    return Y.reshape(orig_shape)


if __name__ == "__main__":
    import os
    from pathlib import Path
    from omlx.patches import (
        mlx_vlm_qwen4_exp_compat,
        qwen35_moe_gate_up,
        qwen35_moe_routed_decode,
        qwen35_moe_router,
        qwen35_verify_qmm,
    )
    from omlx.patches.mlx_vlm_mtp import qwen35_verify_linear
    from mlx_vlm import load as vlm_load
    from mlx_vlm.models.qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward

    os.environ["OMLX_QWEN4_PLE_SSD_OFFLOAD"] = "1"
    mlx_vlm_qwen4_exp_compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    qwen35_verify_qmm.apply_verify_qmm_patch()
    qwen35_verify_linear.apply()
    qwen35_moe_router.apply_qwen35_moe_router_patch()
    qwen35_moe_routed_decode.apply_qwen35_moe_routed_decode_patch()

    model_path = os.environ.get(
        "QWEN4_MODEL_PATH",
        str(Path.home() / ".omlx" / "models" / "Qwen4-35B-A3B-oQ4e-mtp"),
    )
    print(f"Loading real 40-layer Qwen4-35B-A3B-oQ4e-mtp weights...")
    model, _ = vlm_load(model_path, lazy=False)
    fused_cnt = qwen35_moe_gate_up.apply_qwen35_moe_gate_up_fusion(model)
    print(f"Fused gate_up on {fused_cnt} layers")
    layers = model.language_model.model.layers
    mlps = [l.mlp for l in layers]
    assert len(mlps) == 40

    # Warm GPU clocks
    a = mx.random.normal((2048, 2048)).astype(mx.bfloat16)
    for _ in range(15): mx.eval(a @ a)

    def bench(fn, warmup=2, iters=7):
        for _ in range(warmup): mx.eval(fn())
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter(); mx.eval(fn()); ts.append((time.perf_counter()-t0)*1000)
        ts.sort()
        return ts[len(ts)//2]

    verifier = Qwen3_5BatchInvariantForward()
    orig_ff = Qwen3_5BatchInvariantForward._feed_forward

    def make_inputs(M, correlated=True):
        mx.random.seed(123 + M)
        xs = []
        for i in range(40):
            if correlated:
                # Simulate 4 concurrent streams of M/4 correlated draft tokens when M > 16, else 1 stream
                n_streams = 1 if M <= 16 else 4
                per = M // n_streams
                parts = []
                for s in range(n_streams):
                    cnt = per + (1 if s < M % n_streams else 0)
                    base = mx.random.normal((1, 1, 2048))
                    parts.append(0.85 * base + 0.35 * mx.random.normal((1, cnt, 2048)))
                x = mx.concatenate(parts, axis=1)
            else:
                x = mx.random.normal((1, M, 2048))
            x = x / mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)
            xs.append(x.astype(mx.bfloat16))
        mx.eval(xs)
        return xs

    for mode, corr in [("CORRELATED (single-stream M<=16, 4-stream M>16)", True), ("WORST-CASE IID", False)]:
        print(f"\n=== 40-Layer REAL Cold-DRAM MoE Benchmark: {mode} ===")
        print(f"{'M':>3s} | {'baseline':>9s} | {'dedup_v3':>9s} | {'speedup':>8s} | {'max_diff40':>10s}")
        print("-" * 55)
        for M in (6, 8, 12, 16, 20, 24, 32):
            xs = make_inputs(M, correlated=corr)

            def run_base():
                qwen35_verify_qmm.set_verify_qmm_armed(True)
                try:
                    if M <= 16:
                        return tuple(qwen35_moe_routed_decode.routed_verify_window(mlps[i], xs[i]).reshape(xs[i].shape) for i in range(40))
                    else:
                        return tuple(mlps[i](xs[i]) for i in range(40))
                finally:
                    qwen35_verify_qmm.set_verify_qmm_armed(False)

            def run_v3():
                return tuple(moe_dedup_nax_v3(mlps[i], xs[i]) for i in range(40))

            t_base = bench(run_base)
            t_v3 = bench(run_v3)

            ref_outs = run_base()
            new_outs = run_v3()
            mx.eval(ref_outs, new_outs)
            md = max(mx.max(mx.abs((a - b).astype(mx.float32))).item() for a, b in zip(ref_outs, new_outs))
            print(f"{M:3d} | {t_base:7.2f}ms | {t_v3:7.2f}ms | {t_base/t_v3:7.2f}x | {md:10.5f}")
