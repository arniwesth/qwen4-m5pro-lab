# SPDX-License-Identifier: Apache-2.0
"""v3 2-Launch Metal 4 NAX Hyper-Connection Verify Kernel (M = 1..32).

Fuses ALL of Qwen4ExpHyperConnection into ONLY 2 serial GPU launches per site
(eliminating 80 serial GPU barriers across the 80 HC sites of Qwen4-35B-A3B!):

  Launch 1 — omlx_hc_nax_norm_down (grid: (NSG*32, R/32=8, 4*SPS*NZ)):
    - Stream s = (z / SPS) % 4 owns 2048 cols (32 groups of 64) of K=8192.
    - Phase 1A: Computes per-row stream inverse RMS tg_inv[0..15] (64 bytes in TG mem).
      Each (y, sub) TG cooperatively writes its disjoint strip of y_out & xn (128-bit
      coalesced), and y in 0..3 computes inject row j=y (perfectly load-balanced!).
    - Phase 1B: Runs Metal 4 NAX 16x32x16 8-bit g64 down projection over its slice
      of stream s, computing xn on-the-fly from L1/L2-cached x+branch+nw+tg_inv so
      there is ZERO cross-TG synchronization needed! Writes parts[SK, M, 256] fp32.

  Launch 2 — omlx_hc_nax_up_tail (grid: (128, H/32=64, NZ)):
    - Single 8 KB union TG memory (act_smem[16*256] reused as mix_smem[4*8*32])!
    - RF=1 ALWAYS (grid.z = ceil(M/16)) -> ZERO register spills at M = 17..32!
    - Reduces SK=4*SPS partials + /4 + SiLU -> Metal 4 NAX 16x32x16 up projection
      (4 simdgroups = 4 streams, 32 hidden cols/TG) -> fused sigmoid gate + 4-stream
      mean + inject reduction.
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
# Launch 1: Fused norm + residual write + inject partials + NAX 16x32x16 down!
# Grid: (NSG * 32, R / 32, HC * SPS * NZ), Threadgroup: (NSG * 32, 1, 1)
#   y in 0..7 (R/32 = 8 N-tiles of 32)
#   z = m_tile * (HC * SPS) + s * SPS + sub
#   Each TG has NTHREADS = NSG * 32 (e.g. 128 for NSG=4, 64 for NSG=2).
# ---------------------------------------------------------------------------
_NORM_DOWN_V3_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int NTHREADS = NSG * 32;
    constexpr int GROUPS = K / 64;
    constexpr int STREAM_GROUPS = H / 64;       // 32 for H=2048
    constexpr int G_PER_SUB = STREAM_GROUPS / SPS;
    constexpr int N_TILES = R / 32;             // 8 for R=256
    constexpr int STRIP_TGS = N_TILES * SPS;    // 8 (SPS=1) or 16 (SPS=2)
    constexpr int STRIP_LEN = H / STRIP_TGS;    // 256 (SPS=1) or 128 (SPS=2)
    constexpr int SK = HC * SPS;

    const int tid = int(thread_index_in_threadgroup);
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const int y_tile = int(threadgroup_position_in_grid.y);
    const int z_idx = int(threadgroup_position_in_grid.z);

    const int m_tile = z_idx / SK;
    const int sk = z_idx % SK;
    const int s = sk / SPS;
    const int sub = sk % SPS;
    const int m0 = m_tile * 16;
    const int rows_here = min(16, M - m0);
    const int n0 = y_tile * 32;

    const ulong s_off = ulong(s) * ulong(H);
    const int strip_id = y_tile * SPS + sub;
    const int strip_k0 = strip_id * STRIP_LEN;

    // Phase 1A: Compute per-row stream inverse RMS tg_inv[0..rows_here-1],
    // cooperatively write disjoint strips of y_out & xn, and compute inject partials.
    threadgroup float tg_inv[16];
    threadgroup float tg_ss[NSG];
    const float eps_val = eps[0];

    for (int ml = 0; ml < rows_here; ++ml) {
        const int m = m0 + ml;
        const ulong row_s_base = ulong(m) * ulong(K) + s_off;
#if HAS_WRITE
        const float gf = float(gate[ulong(m) * ulong(HC) + ulong(s)]);
        const ulong row_b_base = ulong(m) * ulong(H);
#endif
        float ss = 0.0f;
        for (int k = tid * 4; k < H; k += NTHREADS * 4) {
            const vec<T, 4> xv = *(const device vec<T, 4>*)(x + row_s_base + ulong(k));
#if HAS_WRITE
            const vec<T, 4> bv = *(const device vec<T, 4>*)(branch + row_b_base + ulong(k));
            OMLX_NAX_UNROLL
            for (int c = 0; c < 4; ++c) {
                const float yv = float(T(float(xv[c]) + float(T(float(bv[c]) * gf))));
                ss = fma(yv, yv, ss);
            }
#else
            OMLX_NAX_UNROLL
            for (int c = 0; c < 4; ++c) {
                const float yv = float(xv[c]);
                ss = fma(yv, yv, ss);
            }
#endif
        }
        ss = simd_sum(ss);
        if (lane == 0u) tg_ss[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        OMLX_NAX_UNROLL
        for (int k = 0; k < NSG; ++k) tot += tg_ss[k];
        const float inv = metal::precise::rsqrt(tot / float(H) + eps_val);
        if (tid == 0) tg_inv[ml] = inv;

        // Cooperatively write this TG's disjoint strip [strip_k0 .. strip_k0 + STRIP_LEN - 1]
        for (int k = strip_k0 + tid * 4; k < strip_k0 + STRIP_LEN; k += NTHREADS * 4) {
            const vec<T, 4> xv = *(const device vec<T, 4>*)(x + row_s_base + ulong(k));
            const vec<T, 4> nwv = *(const device vec<T, 4>*)(nw + s_off + ulong(k));
            vec<T, 4> nv;
#if HAS_WRITE
            const vec<T, 4> bv = *(const device vec<T, 4>*)(branch + row_b_base + ulong(k));
            vec<T, 4> yv_out;
            OMLX_NAX_UNROLL
            for (int c = 0; c < 4; ++c) {
                const T yt = T(float(xv[c]) + float(T(float(bv[c]) * gf)));
                yv_out[c] = yt;
                nv[c] = T(float(yt) * inv * (1.0f + float(nwv[c])));
            }
            *(device vec<T, 4>*)(y_out + row_s_base + ulong(k)) = yv_out;
#else
            OMLX_NAX_UNROLL
            for (int c = 0; c < 4; ++c) {
                nv[c] = T(float(xv[c]) * inv * (1.0f + float(nwv[c])));
            }
#endif
            *(device vec<T, 4>*)(xn + row_s_base + ulong(k)) = nv;
        }

#if HAS_INJ
        // Load-balanced inject: y_tile in 0..3 and sub == 0 computes inject row j = y_tile!
        if (sub == 0 && y_tile < 4) {
            const int j = y_tile;
            const device uchar* iw_row = (const device uchar*)inj_w + ulong(j) * ulong(K) + s_off;
            const device T* is_row = inj_s + ulong(j) * ulong(GROUPS) + ulong(s * STREAM_GROUPS);
            const device T* ib_row = inj_b + ulong(j) * ulong(GROUPS) + ulong(s * STREAM_GROUPS);
            float ip = 0.0f;
            for (int k = tid * 4; k < H; k += NTHREADS * 4) {
                const vec<T, 4> xv = *(const device vec<T, 4>*)(x + row_s_base + ulong(k));
                const vec<T, 4> nwv = *(const device vec<T, 4>*)(nw + s_off + ulong(k));
                const uchar4 w4 = *(const device uchar4*)(iw_row + ulong(k));
                const int g_loc = k >> 6;
                const float sc = float(is_row[g_loc]);
                const float bi = float(ib_row[g_loc]);
#if HAS_WRITE
                const vec<T, 4> bv = *(const device vec<T, 4>*)(branch + row_b_base + ulong(k));
#endif
                float dot = 0.0f;
                float nsum = 0.0f;
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
#if HAS_WRITE
                    const T yt = T(float(xv[c]) + float(T(float(bv[c]) * gf)));
                    const float nf = float(T(float(yt) * inv * (1.0f + float(nwv[c]))));
#else
                    const float nf = float(T(float(xv[c]) * inv * (1.0f + float(nwv[c]))));
#endif
                    nsum += nf;
                    dot = fma(nf, float(w4[c]), dot);
                }
                ip += fma(sc, dot, bi * nsum);
            }
            ip = simd_sum(ip);
            if (lane == 0u) tg_ss[sg] = ip;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float itot = 0.0f;
                OMLX_NAX_UNROLL
                for (int k = 0; k < NSG; ++k) itot += tg_ss[k];
                inj_part[ulong(m) * ulong(HC * 4) + ulong(s) * 4ul + ulong(j)] = itot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1B: Metal 4 NAX 16x32x16 8-bit g64 down projection over stream s's sub-slice!
    // Computes xn on-the-fly from L1/L2-cached x (+ branch * gate) * tg_inv * (1 + nw).
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;

    Frag::dtype_frag_t<float> acc[2];
    acc[0] = Frag::dtype_frag_t<float>(0);
    acc[1] = Frag::dtype_frag_t<float>(0);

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

    const int ml0 = min(fm, rows_here - 1);
    const int ml1 = min(fm + 8, rows_here - 1);
    const int mr0 = m0 + ml0;
    const int mr1 = m0 + ml1;
    const float inv0 = tg_inv[ml0];
    const float inv1 = tg_inv[ml1];
    const device T* xrow0 = x + ulong(mr0) * ulong(K) + ulong(16 * q4);
    const device T* xrow1 = x + ulong(mr1) * ulong(K) + ulong(16 * q4);
    const device T* nw_ptr = nw + ulong(16 * q4);
#if HAS_WRITE
    const float g0 = float(gate[ulong(mr0) * ulong(HC) + ulong(s)]);
    const float g1 = float(gate[ulong(mr1) * ulong(HC) + ulong(s)]);
    const device T* brow0 = branch + ulong(mr0) * ulong(H) + ulong(16 * q4);
    const device T* brow1 = branch + ulong(mr1) * ulong(H) + ulong(16 * q4);
#endif

    const int g_start = s * STREAM_GROUPS + sub * G_PER_SUB;
    const int g_end = g_start + G_PER_SUB;
    for (int g = g_start + sg; g < g_end; g += NSG) {
        uint4 wv[2][2];
        float sc[2][2], bi[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *(const device uint4*)(wrow[f][i] + ulong(g) * 64ul);
                sc[f][i] = float(srow[f][i][g]);
                bi[f][i] = float(brow[f][i][g]);
            }
        }
        const int g_loc = g - s * STREAM_GROUPS;
        OMLX_NAX_UNROLL
        for (int j = 0; j < 4; ++j) {
            const ulong gk_off = ulong(64 * g + 4 * j);
            const vec<T, 4> nwv = *(const device vec<T, 4>*)(nw_ptr + gk_off);
            const vec<T, 4> xv0 = *(const device vec<T, 4>*)(xrow0 + gk_off);
            const vec<T, 4> xv1 = *(const device vec<T, 4>*)(xrow1 + gk_off);
#if HAS_WRITE
            const ulong bh_off = ulong(64 * g_loc + 4 * j);
            const vec<T, 4> bv0 = *(const device vec<T, 4>*)(brow0 + bh_off);
            const vec<T, 4> bv1 = *(const device vec<T, 4>*)(brow1 + bh_off);
#endif
            Frag::dtype_frag_t<T> A;
            OMLX_NAX_UNROLL
            for (int c = 0; c < 4; ++c) {
                const float nw1 = 1.0f + float(nwv[c]);
#if HAS_WRITE
                const float y0 = float(T(float(xv0[c]) + float(T(float(bv0[c]) * g0))));
                const float y1 = float(T(float(xv1[c]) + float(T(float(bv1[c]) * g1))));
#else
                const float y0 = float(xv0[c]);
                const float y1 = float(xv1[c]);
#endif
                A[c]     = T(y0 * inv0 * nw1);
                A[4 + c] = T(y1 * inv1 * nw1);
            }
            Frag::dtype_frag_t<T> B[2];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const uint word = wv[f][i][j];
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        B[f][4 * i + c] = static_cast<T>(fma(sc[f][i], float((word >> (8 * c)) & 0xFFu), bi[f][i]));
                    }
                }
            }
            Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
        }
    }

    if (NSG > 1) {
        threadgroup float red[(NSG > 1 ? NSG - 1 : 1) * 2 * 8 * 32];
        if (sg > 0) {
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int e = 0; e < 8; ++e)
                    red[(((sg - 1) * 2 + f) * 8 + e) * 32 + int(lane)] = acc[f][e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0) return;
        for (int k = 1; k < NSG; ++k)
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int e = 0; e < 8; ++e)
                    acc[f][e] += red[((((k - 1) * 2 + f) * 8 + e) * 32) + int(lane)];
    }

    const ulong sk_base = ulong(sk) * ulong(M * R);
    OMLX_NAX_UNROLL
    for (int i = 0; i < 2; ++i) {
        const int m = m0 + fm + 8 * i;
        if (m < M) {
            const ulong rb = sk_base + ulong(m) * ulong(R) + ulong(n0);
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f)
                for (int c = 0; c < 4; ++c)
                    parts[rb + ulong(f * 16 + fn + c)] = acc[f][4 * i + c];
        }
    }
"""

# ---------------------------------------------------------------------------
# Launch 2: Single 8 KB union TG mem (act_smem -> mix_smem!), RF=1 ALWAYS (grid.z = NZ)!
# Grid: (128, H / 32, NZ), Threadgroup: (128, 1, 1)
# ---------------------------------------------------------------------------
_UP_TAIL_V3_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = R / 64;

    const int tg_y = int(threadgroup_position_in_grid.y);
    const int m_tile = int(threadgroup_position_in_grid.z);
    const int m0 = m_tile * 16;
    const int rows_here = min(16, M - m0);
    const int h0 = tg_y * 32;
    const int tid = int(thread_index_in_threadgroup);
    const int sg = int(simdgroup_index_in_threadgroup); // stream s = 0..3
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;

    // 8 KB shared union: act[16 * 256] (8 KB) first, then mix[4 * 8 * 32] (4 KB)!
    union TgBuf {
        T act[16 * 256];
        float mix[4 * 8 * 32];
    };
    threadgroup TgBuf smem;

    const float inv_hc = 1.0f / float(HC);
    for (int ml = 0; ml < rows_here; ++ml) {
        const int m = m0 + ml;
        for (int r = tid; r < R; r += 128) {
            float sum = 0.0f;
            OMLX_NAX_UNROLL
            for (int sk = 0; sk < SK; ++sk) {
                sum += parts[(ulong(sk) * ulong(M) + ulong(m)) * ulong(R) + ulong(r)];
            }
            const float xd = float(T(sum)) * inv_hc;
            smem.act[ml * R + r] = T(xd * omlx_hc_sigmoid_f32(xd));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    Frag::dtype_frag_t<float> acc[2];
    acc[0] = Frag::dtype_frag_t<float>(0);
    acc[1] = Frag::dtype_frag_t<float>(0);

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

    const int ml0 = min(fm, rows_here - 1);
    const int ml1 = min(fm + 8, rows_here - 1);

    OMLX_NAX_UNROLL
    for (int g = 0; g < GROUPS; ++g) {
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
            Frag::dtype_frag_t<T> A;
            const int k_off0 = ml0 * R + 64 * g + 16 * q4 + 4 * j;
            const int k_off1 = ml1 * R + 64 * g + 16 * q4 + 4 * j;
            OMLX_NAX_UNROLL
            for (int c = 0; c < 4; ++c) {
                A[c]     = smem.act[k_off0 + c];
                A[4 + c] = smem.act[k_off1 + c];
            }
            Frag::mma(acc[0], acc[1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
        }
    }

    // Reuse smem as mix[4][8][32] after syncing all simdgroups out of smem.act!
    OMLX_NAX_UNROLL
    for (int i = 0; i < 2; ++i) {
        const int m_base = m0 + 8 * i;
        if (m_base >= M) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int m = m_base + fm;
        if (m < M) {
            const ulong xn_base = ulong(m) * ulong(K) + stream_row_base;
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2; ++f) {
                const int col_base = f * 16 + fn;
                const vec<T, 4> xnv = *(const device vec<T, 4>*)(xn + xn_base + ulong(col_base));
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    smem.mix[(sg * 8 + fm) * 32 + col_base + c] =
                        omlx_hc_sigmoid_f32(T(acc[f][4 * i + c])) * float(xnv[c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int rh = min(8, M - m_base);
        for (int idx = tid; idx < rh * 32; idx += 128) {
            const int m_loc = idx >> 5;
            const int col = idx & 31;
            const float sum4 =
                  smem.mix[(0 * 8 + m_loc) * 32 + col]
                + smem.mix[(1 * 8 + m_loc) * 32 + col]
                + smem.mix[(2 * 8 + m_loc) * 32 + col]
                + smem.mix[(3 * 8 + m_loc) * 32 + col];
            mixed[ulong(m_base + m_loc) * ulong(H) + ulong(h0 + col)] = T(sum4 * inv_hc);
        }
    }

#if HAS_INJ
    if (tg_y == 0 && m_tile == 0 && tid < M * 4) {
        const int m = tid >> 2;
        const int j = tid & 3;
        const ulong base = ulong(m) * ulong(HC * 4) + ulong(j);
        const float sum4 = inj_part[base] + inj_part[base + 4ul]
                         + inj_part[base + 8ul] + inj_part[base + 12ul];
        inj_out[ulong(m) * 4ul + ulong(j)] = T(2.0f * omlx_hc_sigmoid_f32(T(sum4) * T(inv_hc)));
    }
#endif
"""


@cache
def _norm_down_v3_kernel(has_write: bool, has_inj: bool):
    inputs = ["x"]
    if has_write:
        inputs += ["branch", "gate"]
    inputs += ["nw", "eps", "down_w", "down_s", "down_b"]
    if has_inj:
        inputs += ["inj_w", "inj_s", "inj_b"]
    outputs = []
    if has_write:
        outputs.append("y_out")
    outputs += ["xn", "parts"]
    if has_inj:
        outputs.append("inj_part")
    header = (
        NAX_TILE_HEADER
        + f"\n#define HAS_WRITE {int(has_write)}\n#define HAS_INJ {int(has_inj)}\n"
    )
    return mx.fast.metal_kernel(
        name=f"omlx_hc_nax_norm_down_v3_w{int(has_write)}_i{int(has_inj)}",
        input_names=inputs,
        output_names=outputs,
        header=header,
        source=_NORM_DOWN_V3_SRC,
        ensure_row_contiguous=True,
    )


@cache
def _up_tail_v3_kernel(has_inj: bool):
    inputs = ["parts", "up_w", "up_s", "up_b", "xn"]
    outputs = ["mixed"]
    if has_inj:
        inputs.append("inj_part")
        outputs.append("inj_out")
    header = NAX_TILE_HEADER + _SIGMOID_HEADER + f"\n#define HAS_INJ {int(has_inj)}\n"
    return mx.fast.metal_kernel(
        name=f"omlx_hc_nax_up_tail_v3_i{int(has_inj)}",
        input_names=inputs,
        output_names=outputs,
        header=header,
        source=_UP_TAIL_V3_SRC,
        ensure_row_contiguous=True,
    )


def hc_nax_v3_forward(module, hyper_input, write=None, *, sps: int = 1, nsg: int = 4):
    hc, hidden, lowrank = module.hc_count, module.hidden_size, module.hc_lowrank
    width = hc * hidden
    lead = hyper_input.shape[:-1]
    rows = hyper_input.size // width
    nz = (rows + 15) // 16
    sk = hc * sps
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

    # Launch 1: Fused norm + write + inject_part + NAX down
    l1_in = [flat]
    l1_shapes, l1_dtypes = [], []
    if has_write:
        branch, gate = write
        l1_in += [branch.reshape(rows, hidden), gate.reshape(rows, hc)]
        l1_shapes.append((rows, width))
        l1_dtypes.append(dtype)
    l1_in += [module.hc_norm.weight, eps, down.weight, down.scales, down.biases]
    l1_shapes += [(rows, width), (sk, rows, lowrank)]
    l1_dtypes += [dtype, mx.float32]
    if has_inj:
        l1_in += [inject.weight, inject.scales, inject.biases]
        l1_shapes.append((rows, hc, 4))
        l1_dtypes.append(mx.float32)

    l1_outs = _norm_down_v3_kernel(has_write, has_inj)(
        inputs=l1_in,
        template=[
            ("T", dtype), ("K", width), ("H", hidden), ("R", lowrank), ("HC", hc),
            ("M", rows), ("SPS", sps), ("NSG", nsg),
        ],
        grid=(nsg * 32, lowrank // 32, sk * nz),
        threadgroup=(nsg * 32, 1, 1),
        output_shapes=l1_shapes,
        output_dtypes=l1_dtypes,
    )
    idx = 0
    written = l1_outs[idx] if has_write else None
    if has_write: idx += 1
    xn = l1_outs[idx]; idx += 1
    parts = l1_outs[idx]; idx += 1
    inj_part = l1_outs[idx] if has_inj else None

    # Launch 2: Reduce SK partials + SiLU + NAX up + sigmoid + 4-stream mean + inject
    l2_in = [parts, up.weight, up.scales, up.biases, xn]
    l2_shapes, l2_dtypes = [(rows, hidden)], [dtype]
    if has_inj:
        l2_in.append(inj_part)
        l2_shapes.append((rows, hc))
        l2_dtypes.append(dtype)
    l2_outs = _up_tail_v3_kernel(has_inj)(
        inputs=l2_in,
        template=[
            ("T", dtype), ("K", width), ("H", hidden), ("R", lowrank), ("HC", hc),
            ("M", rows), ("SK", sk),
        ],
        grid=(128, hidden // 32, nz),
        threadgroup=(128, 1, 1),
        output_shapes=l2_shapes,
        output_dtypes=l2_dtypes,
    )
    mixed = l2_outs[0].reshape(*lead, hidden)
    passthrough = hyper_input if written is None else written.reshape(hyper_input.shape)
    if not has_inj:
        return mixed if written is None else (mixed, passthrough)
    return mixed, passthrough, l2_outs[1].reshape(*lead, hc)


if __name__ == "__main__":
    from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp import hc_fused, language
    from omlx.patches import qwen35_verify_qmm
    qwen35_verify_qmm.apply_verify_qmm_patch()

    # Warm GPU clock
    a = mx.random.normal((2048, 2048)).astype(mx.bfloat16)
    for _ in range(15): mx.eval(a @ a)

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
    bytes_tot = sum(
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

    # Sweep (sps, nsg) on TRUE SERIAL 80-site chain at M=8
    x8 = mx.random.normal((1, 8, W)).astype(mx.bfloat16)
    b8 = mx.random.normal((1, 8, H)).astype(mx.bfloat16)
    g8 = mx.random.uniform(0.0, 2.0, (1, 8, HC)).astype(mx.bfloat16)
    mx.eval(x8, b8, g8)

    def chain(step_fn, x0, b0, g0):
        x, b, g = x0, b0, g0
        for i in range(N_SITES):
            b, x, g = step_fn(sites[i], x, (b, g))
        return b, x, g

    print("=== TRUE SERIAL 80-site Sweep at M=8 (2-launch v3!) ===")
    best = (1e9, 1, 4)
    for sps in (1, 2):
        for nsg in (2, 4, 8):
            if (32 // sps) % nsg != 0:
                continue
            t = bench(lambda sps=sps, nsg=nsg: chain(lambda s, x, w: hc_nax_v3_forward(s, x, w, sps=sps, nsg=nsg), x8, b8, g8))
            print(f"  SPS={sps} NSG={nsg} (L1={8*4*sps} TGs): {t:.2f} ms ({bytes_tot/(t*1e6):.1f} GB/s)")
            if t < best[0]:
                best = (t, sps, nsg)
    _, bsps, bnsg = best
    print(f"--> Best: SPS={bsps}, NSG={bnsg}\n")

    print("=== TRUE SERIAL 80-SITE CHAIN (M=1..32, zero cross-site overlap!) ===")
    print(f"{'M':>3s} | {'fused':>7s} | {'ver_fwd':>7s} | {'v3 2-L':>7s} | {'vs fused':>8s} | {'vs ver':>7s} | {'GB/s':>6s} | {'max_diff':>8s}")
    print("-" * 78)
    for M in (1, 2, 4, 6, 8, 12, 16, 24, 32):
        x0 = mx.random.normal((1, M, W)).astype(mx.bfloat16)
        b0 = mx.random.normal((1, M, H)).astype(mx.bfloat16)
        g0 = mx.random.uniform(0.0, 2.0, (1, M, HC)).astype(mx.bfloat16)
        mx.eval(x0, b0, g0)

        t_f = bench(lambda: chain(lambda s, x, w: hc_fused.fused_forward(s, x, w), x0, b0, g0)) if M <= 16 else float("nan")
        def run_ver():
            qwen35_verify_qmm.set_verify_qmm_armed(True)
            try: return chain(lambda s, x, w: hc_fused.verify_forward(s, x, w), x0, b0, g0)
            finally: qwen35_verify_qmm.set_verify_qmm_armed(False)
        t_ver = bench(run_ver)
        t_v3 = bench(lambda: chain(lambda s, x, w: hc_nax_v3_forward(s, x, w, sps=bsps, nsg=bnsg), x0, b0, g0))

        # Parity check (both with write and without write!)
        r_ref = hc_fused.prefill_forward(sites[0], x0, (b0, g0), nax=False)
        r_new = hc_nax_v3_forward(sites[0], x0, (b0, g0), sps=bsps, nsg=bnsg)
        r_ref0 = hc_fused.prefill_forward(sites[0], x0, None, nax=False)
        r_new0 = hc_nax_v3_forward(sites[0], x0, None, sps=bsps, nsg=bnsg)
        mx.eval(r_ref, r_new, r_ref0, r_new0)
        md = max(
            max(mx.max(mx.abs((a - b).astype(mx.float32))).item() for a, b in zip(r_ref, r_new)),
            max(mx.max(mx.abs((a - b).astype(mx.float32))).item() for a, b in zip(r_ref0, r_new0)),
        )
        f_str = f"{t_f:5.2f}ms" if M <= 16 else " (>16) "
        sf_str = f"{t_f/t_v3:7.2f}x" if M <= 16 else "   --   "
        print(f"{M:3d} | {f_str} | {t_ver:5.2f}ms | {t_v3:5.2f}ms | {sf_str} | {t_ver/t_v3:6.2f}x | {bytes_tot/(t_v3*1e6):6.1f} | {md:8.5f}")
