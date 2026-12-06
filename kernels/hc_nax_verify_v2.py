# SPDX-License-Identifier: Apache-2.0
"""v2 Metal 4 NAX Hyper-Connection verify benchmark: pushing toward 250+ GB/s.

Improvements over v1 (2.67 ms @ M=8, 3.18 ms @ M=16, 5.85 ms @ M=32):
  1. Launch 1 (norm_inject): process multiple rows per TG so nw & inject weights are
     loaded ONCE into registers instead of M times!
  2. Launch 2 (down): benchmark SK=1 (BN=16, NSG=4/8, zero split-K, fuses /4 + SiLU
     directly into act[M, 256]!) vs SK=4 + fast reduce, eliminating 64x redundant exp()
     in Launch 3.
  3. Launch 3 (up_tail): ZERO act_smem (reads tiny 4-16 KB act[M, 256] straight from
     L1/L2 cache!) + tiny 4 KB mix_smem (processes 8 rows at a time) -> MAX occupancy
     across ALL M = 1..32! Also tests 32 vs 64 hidden cols/TG and BN=32 vs BN=16.
"""

from __future__ import annotations

from functools import cache
import time

import mlx.core as mx
import mlx.nn as nn

from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER

_SIGMOID_HEADER = r"""
template <typename U>
inline float omlx_hc_sigmoid_f32(U x) {
    float fx = float(x);
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(fx)));
    return (fx < 0.0f) ? y : (1.0f - y);
}
"""

# ---------------------------------------------------------------------------
# Launch 1 v2: Multi-row-per-TG coalesced norm + write + inject
# Loads nw[8] and all 4 inject rows (uint2 + scale + bias) ONCE into registers,
# then loops over RPT rows!
# Grid: (256, HC, (M + RPT - 1) / RPT), Threadgroup: (256, 1, 1)
# ---------------------------------------------------------------------------
_NORM_INJECT_V2_SRC = r"""
    const uint blk = threadgroup_position_in_grid.z;
    const uint s = threadgroup_position_in_grid.y;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    constexpr int H_GROUPS = H / 64;
    const ulong w_off = ulong(s) * ulong(H) + ulong(t) * 8ul;

    // Load norm weights once into registers (1 + nw)
    vec<T, 4> nw0 = *(const device vec<T, 4>*)(nw + w_off);
    vec<T, 4> nw1 = *(const device vec<T, 4>*)(nw + w_off + 4ul);
    float nwf[8];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        nwf[i] = 1.0f + float(nw0[i]);
        nwf[i + 4] = 1.0f + float(nw1[i]);
    }

#if HAS_INJ
    // Load inject weights, scales, biases ONCE for all rows in this block!
    const uint g = s * uint(H_GROUPS) + (t >> 3);
    const ulong K_GROUPS = ulong(K / 64);
    const device uchar* iw_bytes = (const device uchar*)inj_w;
    uint2 iw_p[4];
    float isc[4], ibi[4];
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const ulong row_w = ulong(j) * ulong(K) + w_off;
        const ulong row_g = ulong(j) * K_GROUPS + ulong(g);
        iw_p[j] = *(const device uint2*)(iw_bytes + row_w);
        isc[j] = float(inj_s[row_g]);
        ibi[j] = float(inj_b[row_g]);
    }
    threadgroup float tg_inj[8 * 4];
#endif

    threadgroup float tg_ss[8];
    const uint m_start = blk * uint(RPT);
    const uint m_end = min(m_start + uint(RPT), uint(M));

    for (uint row = m_start; row < m_end; ++row) {
        const ulong base = ulong(row) * ulong(K) + w_off;
        vec<T, 4> x0 = *(const device vec<T, 4>*)(x + base);
        vec<T, 4> x1 = *(const device vec<T, 4>*)(x + base + 4ul);

        float yv[8];
#if HAS_WRITE
        const float gf = float(gate[ulong(row) * ulong(HC) + ulong(s)]);
        const ulong b_off = ulong(row) * ulong(H) + ulong(t) * 8ul;
        vec<T, 4> b0 = *(const device vec<T, 4>*)(branch + b_off);
        vec<T, 4> b1 = *(const device vec<T, 4>*)(branch + b_off + 4ul);
        vec<T, 4> o0, o1;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const T y0 = T(float(x0[i]) + float(T(float(b0[i]) * gf)));
            const T y1 = T(float(x1[i]) + float(T(float(b1[i]) * gf)));
            o0[i] = y0;
            o1[i] = y1;
            yv[i] = float(y0);
            yv[i + 4] = float(y1);
        }
        *(device vec<T, 4>*)(y_out + base) = o0;
        *(device vec<T, 4>*)(y_out + base + 4ul) = o1;
#else
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            yv[i] = float(x0[i]);
            yv[i + 4] = float(x1[i]);
        }
#endif

        float ss = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) ss = fma(yv[i], yv[i], ss);
        ss = simd_sum(ss);
        if (lane == 0u) tg_ss[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tot = tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3]
                  + tg_ss[4] + tg_ss[5] + tg_ss[6] + tg_ss[7];
        const float inv = metal::precise::rsqrt(tot / float(H) + eps[0]);

        vec<T, 4> n0, n1;
        float nv[8];
        float nsum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const T v0 = T(yv[i] * inv * nwf[i]);
            const T v1 = T(yv[i + 4] * inv * nwf[i + 4]);
            n0[i] = v0;
            n1[i] = v1;
            nv[i] = float(v0);
            nv[i + 4] = float(v1);
            nsum += nv[i] + nv[i + 4];
        }
        *(device vec<T, 4>*)(xn + base) = n0;
        *(device vec<T, 4>*)(xn + base + 4ul) = n1;

#if HAS_INJ
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            float dot = 0.0f;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                dot = fma(nv[i], float((iw_p[j].x >> (8 * i)) & 0xFFu), dot);
                dot = fma(nv[i + 4], float((iw_p[j].y >> (8 * i)) & 0xFFu), dot);
            }
            float p = simd_sum(fma(isc[j], dot, ibi[j] * nsum));
            if (lane == 0u) tg_inj[sg * 4u + uint(j)] = p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < 4u) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (int k = 0; k < 8; ++k) acc += tg_inj[k * 4 + int(t)];
            inj_part[ulong(row) * ulong(HC * 4) + ulong(s) * 4ul + ulong(t)] = acc;
        }
        if (row + 1u < m_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#endif
    }
"""

# ---------------------------------------------------------------------------
# Launch 2A: Single-pass (SK=1) NAX 16x32x16 down + fused /4 + SiLU -> act[M, R] bf16!
# BN=32 -> 8 TGs x NSG=4/8 -> ZERO split-K, writes act[M, R] directly!
# ---------------------------------------------------------------------------
_DOWN_SK1_BN32_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = K / 64;

    const int n0 = int(threadgroup_position_in_grid.y) * 32;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;

    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;

    Frag::dtype_frag_t<float> acc[RF][2];
    OMLX_NAX_UNROLL
    for (int rf = 0; rf < RF; ++rf) {
        acc[rf][0] = Frag::dtype_frag_t<float>(0);
        acc[rf][1] = Frag::dtype_frag_t<float>(0);
    }

    const device uchar* wrow[2][2];
    const device T* srow[2][2];
    const device T* brow[2][2];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2; ++f) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong row = ulong(n0 + f * 16 + fm + 8 * i);
            wrow[f][i] = (const device uchar*)down_w + row * ulong(K) + ulong(16 * q4);
            srow[f][i] = down_s + row * ulong(GROUPS);
            brow[f][i] = down_b + row * ulong(GROUPS);
        }
    }

    const device T* xrow[RF][2];
    OMLX_NAX_UNROLL
    for (int rf = 0; rf < RF; ++rf) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong m_row = ulong(min(rf * 16 + fm + 8 * i, M - 1));
            xrow[rf][i] = xn + m_row * ulong(K) + ulong(16 * q4);
        }
    }

    for (int g = sg; g < GROUPS; g += NSG) {
        uint4 wv[2][2];
        float s[2][2], b[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *(const device uint4*)(wrow[f][i] + ulong(g) * 64ul);
                s[f][i] = float(srow[f][i][g]);
                b[f][i] = float(brow[f][i][g]);
            }
        }
        OMLX_NAX_UNROLL
        for (int j = 0; j < 4; ++j) {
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
            OMLX_NAX_UNROLL
            for (int rf = 0; rf < RF; ++rf) {
                Frag::dtype_frag_t<T> A;
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const vec<T, 4> xv = *(const device vec<T, 4>*)(xrow[rf][i] + 64 * g + 4 * j);
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) A[4 * i + c] = xv[c];
                }
                Frag::mma(acc[rf][0], acc[rf][1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
            }
        }
    }

    if (NSG > 1) {
        threadgroup float red[(NSG > 1 ? NSG - 1 : 1) * RF * 2 * 8 * 32];
        if (sg > 0) {
            OMLX_NAX_UNROLL
            for (int rf = 0; rf < RF; ++rf) {
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int e = 0; e < 8; ++e) {
                        red[((((sg - 1) * RF + rf) * 2 + f) * 8 + e) * 32 + int(lane)] = acc[rf][f][e];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) return;
        for (int k = 1; k < NSG; ++k) {
            OMLX_NAX_UNROLL
            for (int rf = 0; rf < RF; ++rf) {
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int e = 0; e < 8; ++e) {
                        acc[rf][f][e] += red[((((k - 1) * RF + rf) * 2 + f) * 8 + e) * 32 + int(lane)];
                    }
                }
            }
        }
    }

    const float inv_hc = 1.0f / float(HC);
    OMLX_NAX_UNROLL
    for (int rf = 0; rf < RF; ++rf) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int m = rf * 16 + fm + 8 * i;
            if (m < M) {
                const ulong row_base = ulong(m) * ulong(R) + ulong(n0);
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        const float xd = float(T(acc[rf][f][4 * i + c])) * inv_hc;
                        act[row_base + ulong(f * 16 + fn + c)] = T(xd * omlx_hc_sigmoid_f32(xd));
                    }
                }
            }
        }
    }
"""

# ---------------------------------------------------------------------------
# Launch 2B: Split-K BN=32 (8 N-tiles x SK slices = 16/32/64 TGs!)
# ---------------------------------------------------------------------------
_DOWN_SPLITK_BN32_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = K / 64;
    constexpr int G_PER_SK = GROUPS / SK;

    const int n0 = int(threadgroup_position_in_grid.y) * 32;
    const int sk = int(threadgroup_position_in_grid.z);
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;

    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;

    Frag::dtype_frag_t<float> acc[RF][2];
    OMLX_NAX_UNROLL
    for (int rf = 0; rf < RF; ++rf) {
        acc[rf][0] = Frag::dtype_frag_t<float>(0);
        acc[rf][1] = Frag::dtype_frag_t<float>(0);
    }

    const device uchar* wrow[2][2];
    const device T* srow[2][2];
    const device T* brow[2][2];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2; ++f) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong row = ulong(n0 + f * 16 + fm + 8 * i);
            wrow[f][i] = (const device uchar*)down_w + row * ulong(K) + ulong(16 * q4);
            srow[f][i] = down_s + row * ulong(GROUPS);
            brow[f][i] = down_b + row * ulong(GROUPS);
        }
    }

    const device T* xrow[RF][2];
    OMLX_NAX_UNROLL
    for (int rf = 0; rf < RF; ++rf) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong m_row = ulong(min(rf * 16 + fm + 8 * i, M - 1));
            xrow[rf][i] = xn + m_row * ulong(K) + ulong(16 * q4);
        }
    }

    const int g_start = sk * G_PER_SK;
    const int g_end = g_start + G_PER_SK;
    for (int g = g_start + sg; g < g_end; g += NSG) {
        uint4 wv[2][2];
        float s[2][2], b[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *(const device uint4*)(wrow[f][i] + ulong(g) * 64ul);
                s[f][i] = float(srow[f][i][g]);
                b[f][i] = float(brow[f][i][g]);
            }
        }
        OMLX_NAX_UNROLL
        for (int j = 0; j < 4; ++j) {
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
            OMLX_NAX_UNROLL
            for (int rf = 0; rf < RF; ++rf) {
                Frag::dtype_frag_t<T> A;
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const vec<T, 4> xv = *(const device vec<T, 4>*)(xrow[rf][i] + 64 * g + 4 * j);
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) A[4 * i + c] = xv[c];
                }
                Frag::mma(acc[rf][0], acc[rf][1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
            }
        }
    }

    if (NSG > 1) {
        threadgroup float red[(NSG > 1 ? NSG - 1 : 1) * RF * 2 * 8 * 32];
        if (sg > 0) {
            OMLX_NAX_UNROLL
            for (int rf = 0; rf < RF; ++rf) {
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int e = 0; e < 8; ++e) {
                        red[((((sg - 1) * RF + rf) * 2 + f) * 8 + e) * 32 + int(lane)] = acc[rf][f][e];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) return;
        for (int k = 1; k < NSG; ++k) {
            OMLX_NAX_UNROLL
            for (int rf = 0; rf < RF; ++rf) {
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int e = 0; e < 8; ++e) {
                        acc[rf][f][e] += red[((((k - 1) * RF + rf) * 2 + f) * 8 + e) * 32 + int(lane)];
                    }
                }
            }
        }
    }

    const ulong sk_base = ulong(sk) * ulong(M * R);
    OMLX_NAX_UNROLL
    for (int rf = 0; rf < RF; ++rf) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int m = rf * 16 + fm + 8 * i;
            if (m < M) {
                const ulong row_base = sk_base + ulong(m) * ulong(R) + ulong(n0);
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        parts[row_base + ulong(f * 16 + fn + c)] = acc[rf][f][4 * i + c];
                    }
                }
            }
        }
    }
"""

# ---------------------------------------------------------------------------
# Launch 3 v2: ZERO act_smem (reads act[M, R] directly from L1/L2 cache!),
# ONLY 4 KB mix_smem (reused per 8-row half -> MAX occupancy for M=1..32!).
# Supports both direct act[M, R] (SK=1) and tiny-SK reduction (optional).
# Grid: (128, H / 32, 1), Threadgroup: (128, 1, 1) -> 64 TGs, 4 simdgroups (sg = stream 0..3)
# ---------------------------------------------------------------------------
_UP_TAIL_V2_DIRECT_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = R / 64;

    const int tg_y = int(threadgroup_position_in_grid.y);
    const int h0 = tg_y * 32;
    const int tid = int(thread_index_in_threadgroup);
    const int sg = int(simdgroup_index_in_threadgroup); // stream s = 0..3
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;

    Frag::dtype_frag_t<float> acc[RF][2];
    OMLX_NAX_UNROLL
    for (int rf = 0; rf < RF; ++rf) {
        acc[rf][0] = Frag::dtype_frag_t<float>(0);
        acc[rf][1] = Frag::dtype_frag_t<float>(0);
    }

    const ulong stream_row_base = ulong(sg) * ulong(H) + ulong(h0);
    const device uchar* wrow[2][2];
    const device T* srow[2][2];
    const device T* brow[2][2];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2; ++f) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong row = stream_row_base + ulong(f * 16 + fm + 8 * i);
            wrow[f][i] = (const device uchar*)up_w + row * ulong(R) + ulong(16 * q4);
            srow[f][i] = up_s + row * ulong(GROUPS);
            brow[f][i] = up_b + row * ulong(GROUPS);
        }
    }

    const device T* arow[RF][2];
    OMLX_NAX_UNROLL
    for (int rf = 0; rf < RF; ++rf) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong m = ulong(min(rf * 16 + fm + 8 * i, M - 1));
            arow[rf][i] = act + m * ulong(R) + ulong(16 * q4);
        }
    }

    OMLX_NAX_UNROLL
    for (int g = 0; g < GROUPS; ++g) {
        uint4 wv[2][2];
        float s[2][2];
        float b[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *(const device uint4*)(wrow[f][i] + ulong(g) * 64ul);
                s[f][i] = float(srow[f][i][g]);
                b[f][i] = float(brow[f][i][g]);
            }
        }
        OMLX_NAX_UNROLL
        for (int j = 0; j < 4; ++j) {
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
            OMLX_NAX_UNROLL
            for (int rf = 0; rf < RF; ++rf) {
                Frag::dtype_frag_t<T> A;
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const vec<T, 4> av = *(const device vec<T, 4>*)(arow[rf][i] + 64 * g + 4 * j);
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) A[4 * i + c] = av[c];
                }
                Frag::mma(acc[rf][0], acc[rf][1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
            }
        }
    }

    // Only 4 KB TG memory! Process 8 rows at a time (i=0, then i=1) per rf!
    threadgroup float mix_smem[4 * 8 * 32];
    const float inv_hc = 1.0f / float(HC);
    OMLX_NAX_UNROLL
    for (int rf = 0; rf < RF; ++rf) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int m_base = rf * 16 + 8 * i;
            if (m_base >= M) break;
            if (rf > 0 || i > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const int m = m_base + fm;
            if (m < M) {
                const ulong xn_base = ulong(m) * ulong(K) + stream_row_base;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    const int col_base = f * 16 + fn;
                    const vec<T, 4> xnv = *(const device vec<T, 4>*)(xn + xn_base + ulong(col_base));
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        const float gval = omlx_hc_sigmoid_f32(T(acc[rf][f][4 * i + c]));
                        mix_smem[(sg * 8 + fm) * 32 + col_base + c] = gval * float(xnv[c]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int rows_here = min(8, M - m_base);
            for (int idx = tid; idx < rows_here * 32; idx += 128) {
                const int m_loc = idx >> 5;
                const int col = idx & 31;
                const float sum4 =
                      mix_smem[(0 * 8 + m_loc) * 32 + col]
                    + mix_smem[(1 * 8 + m_loc) * 32 + col]
                    + mix_smem[(2 * 8 + m_loc) * 32 + col]
                    + mix_smem[(3 * 8 + m_loc) * 32 + col];
                mixed[ulong(m_base + m_loc) * ulong(H) + ulong(h0 + col)] = T(sum4 * inv_hc);
            }
        }
    }

#if HAS_INJ
    if (tg_y == 0 && tid < M * 4) {
        const int m = tid >> 2;
        const int j = tid & 3;
        const ulong base = ulong(m) * ulong(HC * 4) + ulong(j);
        const float sum4 = inj_part[base] + inj_part[base + 4ul]
                         + inj_part[base + 8ul] + inj_part[base + 12ul];
        inj_out[ulong(m) * 4ul + ulong(j)] = T(2.0f * omlx_hc_sigmoid_f32(T(sum4) * T(inv_hc)));
    }
#endif
"""

# Tiny 1-TG split-K reduce + /4 + SiLU kernel (for benchmarking SK>1 + direct up_tail!)
_REDUCE_SILU_SRC = r"""
    const int tid = int(thread_index_in_threadgroup);
    const float inv_hc = 1.0f / float(HC);
    for (int idx = tid; idx < M * R; idx += 256) {
        float sum = 0.0f;
        for (int sk = 0; sk < SK; ++sk) {
            sum += parts[ulong(sk) * ulong(M * R) + ulong(idx)];
        }
        const float xd = float(T(sum)) * inv_hc;
        act[idx] = T(xd * omlx_hc_sigmoid_f32(xd));
    }
"""


@cache
def _norm_v2_kernel(has_write: bool, has_inj: bool):
    inputs = ["x"]
    if has_write:
        inputs += ["branch", "gate"]
    inputs += ["nw", "eps"]
    if has_inj:
        inputs += ["inj_w", "inj_s", "inj_b"]
    outputs = []
    if has_write:
        outputs.append("y_out")
    outputs.append("xn")
    if has_inj:
        outputs.append("inj_part")
    header = f"#define HAS_WRITE {int(has_write)}\n#define HAS_INJ {int(has_inj)}\n"
    return mx.fast.metal_kernel(
        name=f"omlx_hc_nax_norm_v2_w{int(has_write)}_i{int(has_inj)}",
        input_names=inputs,
        output_names=outputs,
        header=header,
        source=_NORM_INJECT_V2_SRC,
        ensure_row_contiguous=True,
    )


@cache
def _down_sk1_bn32_kernel():
    return mx.fast.metal_kernel(
        name="omlx_hc_nax_down_sk1_bn32",
        input_names=["xn", "down_w", "down_s", "down_b"],
        output_names=["act"],
        header=NAX_TILE_HEADER + _SIGMOID_HEADER,
        source=_DOWN_SK1_BN32_SRC,
        ensure_row_contiguous=True,
    )


@cache
def _down_splitk_bn32_kernel():
    return mx.fast.metal_kernel(
        name="omlx_hc_nax_down_sk_bn32",
        input_names=["xn", "down_w", "down_s", "down_b"],
        output_names=["parts"],
        header=NAX_TILE_HEADER,
        source=_DOWN_SPLITK_BN32_SRC,
        ensure_row_contiguous=True,
    )


@cache
def _reduce_silu_kernel():
    return mx.fast.metal_kernel(
        name="omlx_hc_nax_reduce_silu",
        input_names=["parts"],
        output_names=["act"],
        header=_SIGMOID_HEADER,
        source=_REDUCE_SILU_SRC,
        ensure_row_contiguous=True,
    )


@cache
def _up_tail_v2_kernel(has_inj: bool):
    inputs = ["act", "up_w", "up_s", "up_b", "xn"]
    outputs = ["mixed"]
    if has_inj:
        inputs.append("inj_part")
        outputs.append("inj_out")
    header = NAX_TILE_HEADER + _SIGMOID_HEADER + f"\n#define HAS_INJ {int(has_inj)}\n"
    return mx.fast.metal_kernel(
        name=f"omlx_hc_nax_up_tail_v2_i{int(has_inj)}",
        input_names=inputs,
        output_names=outputs,
        header=header,
        source=_UP_TAIL_V2_DIRECT_SRC,
        ensure_row_contiguous=True,
    )


def run_v2(module, hyper_input, write=None, *, rpt=4, sk=1, nsg_down=8):
    hc, hidden, lowrank = module.hc_count, module.hidden_size, module.hc_lowrank
    width = hc * hidden
    lead = hyper_input.shape[:-1]
    rows = hyper_input.size // width
    rf = 1 if rows <= 16 else 2
    dtype = hyper_input.dtype
    flat = hyper_input.reshape(rows, width)
    down = module["input_mix_weight_down"]
    up = module["input_mix_weight_up"]
    inject = module.get("block_inject_weight")
    has_write = write is not None
    has_inj = inject is not None

    eps = getattr(module, "_omlx_eps_arr", None)
    if eps is None:
        eps = mx.array([float(module.hc_norm.eps)], dtype=mx.float32)
        module._omlx_eps_arr = eps

    # L1: multi-row norm + write + inject
    eff_rpt = min(rpt, rows)
    n_blks = (rows + eff_rpt - 1) // eff_rpt
    n_inputs = [flat]
    n_shapes, n_dtypes = [], []
    if has_write:
        branch, gate = write
        n_inputs += [branch.reshape(rows, hidden), gate.reshape(rows, hc)]
        n_shapes.append((rows, width))
        n_dtypes.append(dtype)
    n_inputs += [module.hc_norm.weight, eps]
    n_shapes.append((rows, width))
    n_dtypes.append(dtype)
    if has_inj:
        n_inputs += [inject.weight, inject.scales, inject.biases]
        n_shapes.append((rows, hc, 4))
        n_dtypes.append(mx.float32)

    n_outs = _norm_v2_kernel(has_write, has_inj)(
        inputs=n_inputs,
        template=[("T", dtype), ("K", width), ("H", hidden), ("HC", hc), ("M", rows), ("RPT", eff_rpt)],
        grid=(256, hc, n_blks),
        threadgroup=(256, 1, 1),
        output_shapes=n_shapes,
        output_dtypes=n_dtypes,
    )
    idx = 0
    written = n_outs[idx] if has_write else None
    if has_write: idx += 1
    xn = n_outs[idx]; idx += 1
    inj_part = n_outs[idx] if has_inj else None

    # L2: down
    if sk == 1:
        act = _down_sk1_bn32_kernel()(
            inputs=[xn, down.weight, down.scales, down.biases],
            template=[("T", dtype), ("K", width), ("R", lowrank), ("HC", hc), ("M", rows), ("NSG", nsg_down), ("RF", rf)],
            grid=(nsg_down * 32, lowrank // 32, 1),
            threadgroup=(nsg_down * 32, 1, 1),
            output_shapes=[(rows, lowrank)],
            output_dtypes=[dtype],
        )[0]
    else:
        parts = _down_splitk_bn32_kernel()(
            inputs=[xn, down.weight, down.scales, down.biases],
            template=[("T", dtype), ("K", width), ("R", lowrank), ("M", rows), ("SK", sk), ("NSG", nsg_down), ("RF", rf)],
            grid=(nsg_down * 32, lowrank // 32, sk),
            threadgroup=(nsg_down * 32, 1, 1),
            output_shapes=[(sk, rows, lowrank)],
            output_dtypes=[mx.float32],
        )[0]
        act = _reduce_silu_kernel()(
            inputs=[parts],
            template=[("T", dtype), ("R", lowrank), ("HC", hc), ("M", rows), ("SK", sk)],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, lowrank)],
            output_dtypes=[dtype],
        )[0]

    # L3: direct up_tail (4 KB TG mem, zero act_smem!)
    u_inputs = [act, up.weight, up.scales, up.biases, xn]
    u_shapes, u_dtypes = [(rows, hidden)], [dtype]
    if has_inj:
        u_inputs.append(inj_part)
        u_shapes.append((rows, hc))
        u_dtypes.append(dtype)
    u_outs = _up_tail_v2_kernel(has_inj)(
        inputs=u_inputs,
        template=[("T", dtype), ("K", width), ("H", hidden), ("R", lowrank), ("HC", hc), ("M", rows), ("RF", rf)],
        grid=(128, hidden // 32, 1),
        threadgroup=(128, 1, 1),
        output_shapes=u_shapes,
        output_dtypes=u_dtypes,
    )
    mixed = u_outs[0].reshape(*lead, hidden)
    passthrough = hyper_input if written is None else written.reshape(hyper_input.shape)
    if not has_inj:
        return mixed if written is None else (mixed, passthrough)
    return mixed, passthrough, u_outs[1].reshape(*lead, hc)


if __name__ == "__main__":
    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import hc_fused, language
    from omlx.patches import qwen35_verify_qmm
    qwen35_verify_qmm.apply_verify_qmm_patch()

    HC, H, R, W, N_SITES = 4, 2048, 256, 8192, 80
    mx.random.seed(0)

    class _FakeHC(nn.Module):
        def __init__(self):
            super().__init__()
            self.hc_count, self.hidden_size, self.hc_lowrank = HC, H, R
            self.hc_norm = language.Qwen4ExpRMSNorm(W, eps=1e-6)
            self.input_mix_weight_down = nn.QuantizedLinear.from_linear(nn.Linear(W, R, bias=False), group_size=64, bits=8)
            self.input_mix_weight_up = nn.QuantizedLinear.from_linear(nn.Linear(R, W, bias=False), group_size=64, bits=8)
            self.block_inject_weight = nn.QuantizedLinear.from_linear(nn.Linear(W, HC, bias=False), group_size=64, bits=8)

    sites = [_FakeHC() for _ in range(N_SITES)]
    for s in sites: s.set_dtype(mx.bfloat16)
    mx.eval([s.parameters() for s in sites])
    total_bytes = sum(
        s.input_mix_weight_down.weight.nbytes + s.input_mix_weight_down.scales.nbytes + s.input_mix_weight_down.biases.nbytes +
        s.input_mix_weight_up.weight.nbytes + s.input_mix_weight_up.scales.nbytes + s.input_mix_weight_up.biases.nbytes +
        s.block_inject_weight.weight.nbytes + s.block_inject_weight.scales.nbytes + s.block_inject_weight.biases.nbytes
        for s in sites
    )

    def bench(fn, warmup=3, iters=9):
        for _ in range(warmup): mx.eval(fn())
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter(); mx.eval(fn()); ts.append((time.perf_counter()-t0)*1000)
        ts.sort()
        return ts[len(ts)//2]

    xs8 = [mx.random.normal((1, 8, W)).astype(mx.bfloat16) for _ in range(N_SITES)]
    br8 = [mx.random.normal((1, 8, H)).astype(mx.bfloat16) for _ in range(N_SITES)]
    gt8 = [mx.random.uniform(0.0, 2.0, (1, 8, HC)).astype(mx.bfloat16) for _ in range(N_SITES)]
    mx.eval(xs8, br8, gt8)

    print("=== Sweep (rpt, sk, nsg_down) at M=8 (80 sites, 359.3 MB) ===")
    best = (1e9, 2, 1, 8)
    for rpt in (1, 2, 4, 8):
        for sk, nsg in ((1, 4), (1, 8), (2, 4), (4, 2), (4, 4), (8, 2)):
            t = bench(lambda rpt=rpt, sk=sk, nsg=nsg: [run_v2(sites[i], xs8[i], (br8[i], gt8[i]), rpt=rpt, sk=sk, nsg_down=nsg) for i in range(N_SITES)])
            print(f"  rpt={rpt} sk={sk} nsg={nsg}: {t:.2f} ms ({total_bytes / (t * 1e6):.1f} GB/s)")
            if t < best[0]:
                best = (t, rpt, sk, nsg)
    _, best_rpt, best_sk, best_nsg = best
    print(f"--> Best: rpt={best_rpt}, sk={best_sk}, nsg={best_nsg}\n")

    print("=== Full 80-Site Cold-DRAM v2 Comparison ===")
    print(f"{'M':>3s} | {'fused_fwd':>9s} | {'verify_fwd':>10s} | {'nax_v2':>8s} | {'vs fused':>8s} | {'vs ver':>7s} | {'GB/s':>6s} | {'max_diff':>8s}")
    print("-" * 82)
    for M in (1, 2, 4, 6, 8, 12, 16, 24, 32):
        xs = [mx.random.normal((1, M, W)).astype(mx.bfloat16) for _ in range(N_SITES)]
        brs = [mx.random.normal((1, M, H)).astype(mx.bfloat16) for _ in range(N_SITES)]
        gts = [mx.random.uniform(0.0, 2.0, (1, M, HC)).astype(mx.bfloat16) for _ in range(N_SITES)]
        mx.eval(xs, brs, gts)

        t_fused = bench(lambda: [hc_fused.fused_forward(sites[i], xs[i], (brs[i], gts[i])) for i in range(N_SITES)]) if M <= 16 else float("nan")
        def run_ver():
            qwen35_verify_qmm.set_verify_qmm_armed(True)
            try:
                return [hc_fused.verify_forward(sites[i], xs[i], (brs[i], gts[i])) for i in range(N_SITES)]
            finally:
                qwen35_verify_qmm.set_verify_qmm_armed(False)
        t_ver = bench(run_ver)
        t_v2 = bench(lambda: [run_v2(sites[i], xs[i], (brs[i], gts[i]), rpt=best_rpt, sk=best_sk, nsg_down=best_nsg) for i in range(N_SITES)])

        max_d = 0.0
        for i in range(4):
            r_ref = hc_fused.prefill_forward(sites[i], xs[i], (brs[i], gts[i]), nax=False)
            r_new = run_v2(sites[i], xs[i], (brs[i], gts[i]), rpt=best_rpt, sk=best_sk, nsg_down=best_nsg)
            mx.eval(r_ref, r_new)
            for a, b in zip(r_ref, r_new):
                max_d = max(max_d, mx.max(mx.abs((a - b).astype(mx.float32))).item())

        bw = total_bytes / (t_v2 * 1e6)
        f_str = f"{t_fused:7.2f}ms" if M <= 16 else "  (>16)  "
        vf_str = f"{t_fused / t_v2:7.2f}x" if M <= 16 else "   --   "
        print(f"{M:3d} | {f_str} | {t_ver:8.2f}ms | {t_v2:6.2f}ms | {vf_str} | {t_ver / t_v2:6.2f}x | {bw:6.1f} | {max_d:8.5f}")
