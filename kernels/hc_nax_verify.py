# SPDX-License-Identifier: Apache-2.0
"""Prototype & 80-site cold-DRAM benchmark for Metal 4 NAX Hyper-Connection verify.

Target: Qwen4-35B-A3B-oQ4e-mtp (80 HC sites/forward = 359.3 MB cold DRAM):
  hc_count = 4, hidden_size = 2048 (width = 8192), hc_lowrank = 256
  input_mix_weight_down: [256, 8192] 8-bit group_size=64
  input_mix_weight_up:   [8192, 256] 8-bit group_size=64
  block_inject_weight:   [4, 8192]   8-bit group_size=64
  hc_norm:               [8192]      bfloat16 (1 + w)

3-launch zero-barrier-K-loop pipeline for M = 1..16 (RF=1) and M = 17..32 (RF=2):
  1. omlx_hc_nax_norm_inject(_write):
       128-bit coalesced residual write + per-stream RMSNorm + 8-bit g64 inject partials.
  2. omlx_hc_nax_down_splitk:
       Split-K Metal 4 NAX 16x32x16 8-bit g64 down projection (reads down ONCE for all M rows).
  3. omlx_hc_nax_up_tail:
       Fused split-K reduce + /4 + SiLU in TG mem -> Metal 4 NAX 16x32x16 8-bit g64 up
       projection (4 simdgroups = 4 streams, 32 hidden cols/TG) -> fused sigmoid gate +
       4-stream mean + inject reduction.
"""

from __future__ import annotations

from functools import cache
import time

import mlx.core as mx
import mlx.nn as nn

from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER

_SIGMOID_SILU_HEADER = r"""
template <typename U>
inline float omlx_hc_sigmoid_f32(U x) {
    float fx = float(x);
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(fx)));
    return (fx < 0.0f) ? y : (1.0f - y);
}
"""

# ---------------------------------------------------------------------------
# Launch 1: Vectorized 128-bit coalesced norm + optional residual write + inject
# Grid: (256, HC, M), Threadgroup: (256, 1, 1)
# For H=2048: 256 threads x 8 contiguous elems/thread = 2048.
# Every thread's 8 elements fall strictly inside ONE 64-element group g = t >> 3!
# ---------------------------------------------------------------------------
_NORM_INJECT_TEMPLATE = r"""
    const uint row = threadgroup_position_in_grid.z;
    const uint s = threadgroup_position_in_grid.y;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    constexpr int H_GROUPS = H / 64;
    const ulong base = ulong(row) * ulong(K) + ulong(s) * ulong(H) + ulong(t) * 8ul;
    const ulong w_off = ulong(s) * ulong(H) + ulong(t) * 8ul;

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
    for (int i = 0; i < 8; ++i) {
        ss = fma(yv[i], yv[i], ss);
    }
    ss = simd_sum(ss);
    threadgroup float tg_ss[8];
    if (lane == 0u) tg_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3]
              + tg_ss[4] + tg_ss[5] + tg_ss[6] + tg_ss[7];
    const float inv = metal::precise::rsqrt(tot / float(H) + eps[0]);

    vec<T, 4> nw0 = *(const device vec<T, 4>*)(nw + w_off);
    vec<T, 4> nw1 = *(const device vec<T, 4>*)(nw + w_off + 4ul);
    vec<T, 4> n0, n1;
    float nv[8];
    float nsum = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        const T v0 = T(yv[i] * inv * (1.0f + float(nw0[i])));
        const T v1 = T(yv[i + 4] * inv * (1.0f + float(nw1[i])));
        n0[i] = v0;
        n1[i] = v1;
        nv[i] = float(v0);
        nv[i + 4] = float(v1);
        nsum += nv[i] + nv[i + 4];
    }
    *(device vec<T, 4>*)(xn + base) = n0;
    *(device vec<T, 4>*)(xn + base + 4ul) = n1;

#if HAS_INJ
    // 8-bit group_size=64 inject projection over this stream slice [s*H .. (s+1)*H - 1]
    const uint g = s * uint(H_GROUPS) + (t >> 3);
    const ulong K_GROUPS = ulong(K / 64);
    const device uchar* iw_bytes = (const device uchar*)inj_w;
    threadgroup float tg_inj[8 * 4];
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const ulong row_w = ulong(j) * ulong(K) + w_off;
        const ulong row_g = ulong(j) * K_GROUPS + ulong(g);
        const uint2 packed = *(const device uint2*)(iw_bytes + row_w);
        const float sc = float(inj_s[row_g]);
        const float bi = float(inj_b[row_g]);
        float dot = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            dot = fma(nv[i], float((packed.x >> (8 * i)) & 0xFFu), dot);
            dot = fma(nv[i + 4], float((packed.y >> (8 * i)) & 0xFFu), dot);
        }
        float p = simd_sum(fma(sc, dot, bi * nsum));
        if (lane == 0u) tg_inj[sg * 4u + uint(j)] = p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 4u) {
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (int k = 0; k < 8; ++k) {
            acc += tg_inj[k * 4 + int(t)];
        }
        inj_part[ulong(row) * ulong(HC * 4) + ulong(s) * 4ul + ulong(t)] = acc;
    }
#endif
"""

# ---------------------------------------------------------------------------
# Launch 2: Split-K Metal 4 NAX 16x32x16 8-bit g64 down projection
# Input:  xn [M, K=8192] bf16, down_w [R=256, 8192] u8, down_s/b [256, 128] bf16
# Output: parts [SK, M, R=256] fp32
# Grid:   (NSG * 32, R / 32, SK), Threadgroup: (NSG * 32, 1, 1)
# RF = 1 for M <= 16, RF = 2 for M = 17..32
# ---------------------------------------------------------------------------
_DOWN_SPLITK_SRC = r"""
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
                        const float q = float((word >> (8 * c)) & 0xFFu);
                        B[f][4 * i + c] = static_cast<T>(fma(s[f][i], q, b[f][i]));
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
                    for (int c = 0; c < 4; ++c) {
                        A[4 * i + c] = xv[c];
                    }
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
# Launch 3: Fused split-K reduce + /4 + SiLU + Metal 4 NAX up + sigmoid + 4-stream mean + inject
# Grid: (128, H / 32, 1), Threadgroup: (128, 1, 1) -> 64 TGs, 4 simdgroups (sg = stream 0..3)
# Each TG computes 32 hidden columns across all 4 streams (128 rows of up)!
# ---------------------------------------------------------------------------
_UP_TAIL_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = R / 64;
    constexpr int BM = RF * 16;

    const int tg_y = int(threadgroup_position_in_grid.y);
    const int h0 = tg_y * 32;
    const int tid = int(thread_index_in_threadgroup);
    const int sg = int(simdgroup_index_in_threadgroup); // stream s = 0..3
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;

    // Step 1: Cooperatively reduce down_parts[SK, M, R] -> act_smem[BM, R] with /4 + SiLU
    threadgroup T act_smem[BM * R];
    const float inv_hc = 1.0f / float(HC);
    for (int m = 0; m < M; ++m) {
        for (int r = tid; r < R; r += 128) {
            float sum = 0.0f;
            OMLX_NAX_UNROLL
            for (int sk = 0; sk < SK; ++sk) {
                sum += parts[(ulong(sk) * ulong(M) + ulong(m)) * ulong(R) + ulong(r)];
            }
            // Match hc_fused: silu(T(down) / HC)
            const float x_d = float(T(sum)) * inv_hc;
            const float sig = omlx_hc_sigmoid_f32(x_d);
            act_smem[m * R + r] = T(x_d * sig);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Simdgroup sg runs Metal 4 NAX 16x32x16 for stream sg, hidden cols [h0 .. h0+31]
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
                        const float q = float((word >> (8 * c)) & 0xFFu);
                        B[f][4 * i + c] = static_cast<T>(fma(s[f][i], q, b[f][i]));
                    }
                }
            }
            OMLX_NAX_UNROLL
            for (int rf = 0; rf < RF; ++rf) {
                Frag::dtype_frag_t<T> A;
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const int m = min(rf * 16 + fm + 8 * i, M - 1);
                    const int k_off = m * R + 64 * g + 16 * q4 + 4 * j;
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        A[4 * i + c] = act_smem[k_off + c];
                    }
                }
                Frag::mma(acc[rf][0], acc[rf][1], A, metal::false_type{}, B[0], B[1], metal::true_type{});
            }
        }
    }

    // Step 3: Sigmoid gate * xn -> reduce across 4 streams in 8 KB TG mem -> write mixed[M, H]
    threadgroup float mix_smem[4 * 16 * 32];
    OMLX_NAX_UNROLL
    for (int rf = 0; rf < RF; ++rf) {
        if (rf > 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int m_loc = fm + 8 * i;
            const int m = rf * 16 + m_loc;
            if (m < M) {
                const ulong xn_base = ulong(m) * ulong(K) + stream_row_base;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2; ++f) {
                    const int col_base = f * 16 + fn;
                    const vec<T, 4> xnv = *(const device vec<T, 4>*)(xn + xn_base + ulong(col_base));
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        const float gval = omlx_hc_sigmoid_f32(T(acc[rf][f][4 * i + c]));
                        mix_smem[(sg * 16 + m_loc) * 32 + col_base + c] = gval * float(xnv[c]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 128 threads reduce 16 * 32 = 512 outputs (4 per thread)
        const int rows_in_tile = min(16, M - rf * 16);
        for (int idx = tid; idx < rows_in_tile * 32; idx += 128) {
            const int m_loc = idx >> 5;
            const int col = idx & 31;
            const int m = rf * 16 + m_loc;
            const float sum4 =
                  mix_smem[(0 * 16 + m_loc) * 32 + col]
                + mix_smem[(1 * 16 + m_loc) * 32 + col]
                + mix_smem[(2 * 16 + m_loc) * 32 + col]
                + mix_smem[(3 * 16 + m_loc) * 32 + col];
            mixed[ulong(m) * ulong(H) + ulong(h0 + col)] = T(sum4 * inv_hc);
        }
    }

#if HAS_INJ
    // Step 4: TG 0 finishes inject reduction: 2 * sigmoid(sum_s inj_part[m, s, j] / 4)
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


@cache
def _norm_inject_kernel(has_write: bool, has_inj: bool):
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
    header = (
        f"#define HAS_WRITE {1 if has_write else 0}\n"
        f"#define HAS_INJ {1 if has_inj else 0}\n"
    )
    name = f"omlx_hc_nax_norm_w{int(has_write)}_i{int(has_inj)}"
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=outputs,
        header=header,
        source=_NORM_INJECT_TEMPLATE,
        ensure_row_contiguous=True,
    )


@cache
def _down_splitk_kernel():
    return mx.fast.metal_kernel(
        name="omlx_hc_nax_down_splitk",
        input_names=["xn", "down_w", "down_s", "down_b"],
        output_names=["parts"],
        header=NAX_TILE_HEADER,
        source=_DOWN_SPLITK_SRC,
        ensure_row_contiguous=True,
    )


@cache
def _up_tail_kernel(has_inj: bool):
    inputs = ["parts", "up_w", "up_s", "up_b", "xn"]
    outputs = ["mixed"]
    if has_inj:
        inputs.append("inj_part")
        outputs.append("inj_out")
    header = (
        NAX_TILE_HEADER
        + _SIGMOID_SILU_HEADER
        + f"\n#define HAS_INJ {1 if has_inj else 0}\n"
    )
    return mx.fast.metal_kernel(
        name=f"omlx_hc_nax_up_tail_i{int(has_inj)}",
        input_names=inputs,
        output_names=outputs,
        header=header,
        source=_UP_TAIL_SRC,
        ensure_row_contiguous=True,
    )


def hc_nax_verify_forward(
    module,
    hyper_input: mx.array,
    write=None,
    *,
    sk: int = 8,
    nsg_down: int = 4,
):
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

    # Launch 1: norm + write + inject partials
    n_inputs = [flat]
    n_shapes = []
    n_dtypes = []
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

    n_outs = _norm_inject_kernel(has_write, has_inj)(
        inputs=n_inputs,
        template=[("T", dtype), ("K", width), ("H", hidden), ("HC", hc)],
        grid=(256, hc, rows),
        threadgroup=(256, 1, 1),
        output_shapes=n_shapes,
        output_dtypes=n_dtypes,
    )
    idx = 0
    written = None
    if has_write:
        written = n_outs[idx]
        idx += 1
    xn = n_outs[idx]
    idx += 1
    inj_part = n_outs[idx] if has_inj else None

    # Launch 2: Split-K Metal 4 NAX down projection
    parts = _down_splitk_kernel()(
        inputs=[xn, down.weight, down.scales, down.biases],
        template=[
            ("T", dtype),
            ("K", width),
            ("R", lowrank),
            ("M", rows),
            ("SK", sk),
            ("NSG", nsg_down),
            ("RF", rf),
        ],
        grid=(nsg_down * 32, lowrank // 32, sk),
        threadgroup=(nsg_down * 32, 1, 1),
        output_shapes=[(sk, rows, lowrank)],
        output_dtypes=[mx.float32],
    )[0]

    # Launch 3: Fused split-K reduce + SiLU + Metal 4 NAX up + sigmoid + 4-stream mean + inject
    u_inputs = [parts, up.weight, up.scales, up.biases, xn]
    u_shapes = [(rows, hidden)]
    u_dtypes = [dtype]
    if has_inj:
        u_inputs.append(inj_part)
        u_shapes.append((rows, hc))
        u_dtypes.append(dtype)

    u_outs = _up_tail_kernel(has_inj)(
        inputs=u_inputs,
        template=[
            ("T", dtype),
            ("K", width),
            ("H", hidden),
            ("R", lowrank),
            ("HC", hc),
            ("M", rows),
            ("SK", sk),
            ("RF", rf),
        ],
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

    HC, H, R, W = 4, 2048, 256, 8192
    N_SITES = 80
    mx.random.seed(0)

    class _FakeHC(nn.Module):
        def __init__(self):
            super().__init__()
            self.hc_count = HC
            self.hidden_size = H
            self.hc_lowrank = R
            self.hc_norm = language.Qwen4ExpRMSNorm(W, eps=1e-6)
            self.input_mix_weight_down = nn.QuantizedLinear.from_linear(
                nn.Linear(W, R, bias=False), group_size=64, bits=8
            )
            self.input_mix_weight_up = nn.QuantizedLinear.from_linear(
                nn.Linear(R, W, bias=False), group_size=64, bits=8
            )
            self.block_inject_weight = nn.QuantizedLinear.from_linear(
                nn.Linear(W, HC, bias=False), group_size=64, bits=8
            )

    sites = [_FakeHC() for _ in range(N_SITES)]
    for s in sites:
        s.set_dtype(mx.bfloat16)
    mx.eval([s.parameters() for s in sites])
    total_bytes = sum(
        s.input_mix_weight_down.weight.nbytes + s.input_mix_weight_down.scales.nbytes + s.input_mix_weight_down.biases.nbytes +
        s.input_mix_weight_up.weight.nbytes + s.input_mix_weight_up.scales.nbytes + s.input_mix_weight_up.biases.nbytes +
        s.block_inject_weight.weight.nbytes + s.block_inject_weight.scales.nbytes + s.block_inject_weight.biases.nbytes
        for s in sites
    )
    print(f"80 cold-DRAM HC sites = {total_bytes / 1e6:.1f} MB (307 GB/s roofline = {total_bytes / 307e6:.2f} ms)")

    def bench(fn, warmup=3, iters=9):
        for _ in range(warmup):
            mx.eval(fn())
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            mx.eval(fn())
            ts.append((time.perf_counter() - t0) * 1000)
        ts.sort()
        return ts[len(ts) // 2]

    # Sweep SK / NSG on M=8 first
    xs8 = [mx.random.normal((1, 8, W)).astype(mx.bfloat16) for _ in range(N_SITES)]
    br8 = [mx.random.normal((1, 8, H)).astype(mx.bfloat16) for _ in range(N_SITES)]
    gt8 = [mx.random.uniform(0.0, 2.0, (1, 8, HC)).astype(mx.bfloat16) for _ in range(N_SITES)]
    mx.eval(xs8, br8, gt8)
    print("\n=== Split-K / NSG Sweep at M=8 (80 sites) ===")
    best = (1e9, 8, 4)
    for sk in (4, 8, 16):
        for nsg in (2, 4):
            if (128 // sk) % nsg != 0:
                continue
            t = bench(lambda sk=sk, nsg=nsg: [hc_nax_verify_forward(sites[i], xs8[i], (br8[i], gt8[i]), sk=sk, nsg_down=nsg) for i in range(N_SITES)])
            print(f"  SK={sk:2d} NSG={nsg}: {t:.2f} ms ({total_bytes / (t * 1e6):.1f} GB/s)")
            if t < best[0]:
                best = (t, sk, nsg)
    _, best_sk, best_nsg = best
    print(f"--> Best config: SK={best_sk}, NSG={best_nsg}\n")

    print("=== Full 80-Site Cold-DRAM Comparison (with pending residual write) ===")
    print(f"{'M':>3s} | {'fused_fwd':>9s} | {'verify_fwd':>10s} | {'nax_hc':>8s} | {'vs fused':>8s} | {'vs ver':>7s} | {'GB/s':>6s} | {'max_diff':>8s}")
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
        t_new = bench(lambda: [hc_nax_verify_forward(sites[i], xs[i], (brs[i], gts[i]), sk=best_sk, nsg_down=best_nsg) for i in range(N_SITES)])

        # Check parity against canonical prefill_forward(nax=False) across first 4 sites
        max_d = 0.0
        for i in range(4):
            r_ref = hc_fused.prefill_forward(sites[i], xs[i], (brs[i], gts[i]), nax=False)
            r_new = hc_nax_verify_forward(sites[i], xs[i], (brs[i], gts[i]), sk=best_sk, nsg_down=best_nsg)
            mx.eval(r_ref, r_new)
            for a, b in zip(r_ref, r_new):
                max_d = max(max_d, mx.max(mx.abs((a - b).astype(mx.float32))).item())

        bw = total_bytes / (t_new * 1e6)
        f_str = f"{t_fused:7.2f}ms" if M <= 16 else "  (>16)  "
        vf_str = f"{t_fused / t_new:7.2f}x" if M <= 16 else "   --   "
        print(f"{M:3d} | {f_str} | {t_ver:8.2f}ms | {t_new:6.2f}ms | {vf_str} | {t_ver / t_new:6.2f}x | {bw:6.1f} | {max_d:8.5f}")
