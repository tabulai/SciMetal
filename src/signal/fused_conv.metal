// Metal kernels of the fused FFT convolution (fused_conv_gpu.cpp).
// Compiled with -std=metal3.1 -O2 -fno-fast-math -ffp-contract=off.
//
// Every threadgroup transforms 4096 complex points: W = 1 << log_w interleaved
// transforms of 4096 >> log_w points (4096 down to 256), 256 threads of 16
// points, radix 16 x 16 x (16 >> log_w). The forward transform decimates in
// frequency and leaves its bins in digit-reversed order; the inverse mirrors it
// and takes them in that order, so nothing is ever reordered. Threads exchange
// points through threadgroup memory one component at a time, which halves it
// to 16 KiB.
//
// Real samples use the right-angle convolution: with M = 4096 >> log_w points
// a block of 2 M real samples x becomes c[n] = (x[n] + i x[n + M]) t^n with
// t = exp(i pi / (2 M)), the M-point transforms of two such blocks are
// multiplied bin by bin, and conj(t^n) times the inverse transform holds the
// product's samples n and n + M as its real and imaginary part. That is exact
// for a cyclic convolution of length 2 M whose wrapped part changes sign, so a
// linear convolution that fits the block is not affected, and there are no
// special bins to untangle. t^n is folded into the first radix-16 step: it
// shifts every frequency by -1/4.
#include <metal_stdlib>
#include "fused_conv_kernels.h"
using namespace metal;

constant uint log_w [[function_constant(SM_FCONV_FC_LOG_W)]];
constant bool complex_data [[function_constant(SM_FCONV_FC_COMPLEX)]];
constant bool widen_out [[function_constant(SM_FCONV_FC_WIDEN)]];
constant uint tile_rows [[function_constant(SM_FCONV_FC_TILE_ROWS)]];
constant uint tile_cols [[function_constant(SM_FCONV_FC_TILE_COLS)]];
constant uint kernel_source [[function_constant(SM_FCONV_FC_KERNEL)]];
constant uint fold [[function_constant(SM_FCONV_FC_FOLD)]];
constant bool short_in [[function_constant(SM_FCONV_FC_SHORT_IN)]];
constant bool inside [[function_constant(SM_FCONV_FC_INSIDE)]];
constant bool pieces [[function_constant(SM_FCONV_FC_PIECES)]];
constant bool long_rows [[function_constant(SM_FCONV_FC_LONG_ROWS)]];

constant uint lane_mask = (1u << log_w) - 1u;
constant uint points = SM_FCONV_POINTS >> log_w;  // of one transform
constant uint legs = points / 16u;                // distance between a thread's points, in points

#define SM_UNROLL _Pragma("clang loop unroll(full)")
#define SM_GROUP_BARRIER threadgroup_barrier(mem_flags::mem_threadgroup)

static inline float2 fconv_mul(float2 a, float2 b) {
    return float2(fma(a.x, b.x, -(a.y * b.y)), fma(a.x, b.y, a.y * b.x));
}
static inline float2 fconv_mul_conj(float2 a, float2 b) {
    return float2(fma(a.x, b.x, a.y * b.y), fma(a.y, b.x, -(a.x * b.y)));
}
template <bool INV> static inline float2 fconv_twist(float2 a, float2 w) {
    return INV ? fconv_mul_conj(a, w) : fconv_mul(a, w);
}

// ---------------------------------------------------------------------------
// Butterflies. INV conjugates every root.

template <bool INV> static inline float2 fconv_minus_i(float2 a) { return INV ? float2(-a.y, a.x) : float2(a.y, -a.x); }

template <bool INV> static inline void fconv_radix4(thread float2& a, thread float2& b, thread float2& c, thread float2& d) {
    const float2 s0 = a + c, s1 = a - c, s2 = b + d, s3 = fconv_minus_i<INV>(b - d);
    a = s0 + s2;
    b = s1 + s3;
    c = s0 - s2;
    d = s1 - s3;
}
static inline void fconv_radix2(thread float2& a, thread float2& b) {
    const float2 s = a + b;
    b = a - b;
    a = s;
}
// a (-i)^u for u < 4
template <bool INV> static inline float2 fconv_quarter_turns(float2 a, uint u) {
    if ((u & 1u) != 0) a = fconv_minus_i<INV>(a);
    return (u & 2u) != 0 ? -a : a;
}

// a (c - i s)
template <bool INV> static inline float2 fconv_rotate(float2 a, float c, float s) {
    return INV ? float2(fma(a.x, c, -(a.y * s)), fma(a.y, c, a.x * s)) : float2(fma(a.x, c, a.y * s), fma(a.y, c, -(a.x * s)));
}
constant float cos_pi_8 = 0.923879532511286756f, sin_pi_8 = 0.382683432365089772f, sqrt_half = 0.707106781186547524f;
// a exp(-i pi / 4) and a exp(-3 i pi / 4)
template <bool INV> static inline float2 fconv_eighth(float2 a) {
    return sqrt_half * (INV ? float2(a.x - a.y, a.y + a.x) : float2(a.x + a.y, a.y - a.x));
}
template <bool INV> static inline float2 fconv_three_eighths(float2 a) {
    return sqrt_half * (INV ? float2(-a.x - a.y, a.x - a.y) : float2(a.y - a.x, -a.x - a.y));
}

template <bool INV> static inline void fconv_roots16(thread float2* x) {
    x[5] = fconv_rotate<INV>(x[5], cos_pi_8, sin_pi_8);
    x[6] = fconv_eighth<INV>(x[6]);
    x[7] = fconv_rotate<INV>(x[7], sin_pi_8, cos_pi_8);
    x[9] = fconv_eighth<INV>(x[9]);
    x[10] = fconv_minus_i<INV>(x[10]);
    x[11] = fconv_three_eighths<INV>(x[11]);
    x[13] = fconv_rotate<INV>(x[13], sin_pi_8, cos_pi_8);
    x[14] = fconv_three_eighths<INV>(x[14]);
    x[15] = fconv_rotate<INV>(x[15], -cos_pi_8, -sin_pi_8);
}
// Bin k of a 16-point transform sits at x[place16(k)].
static constexpr inline uint place16(uint k) { return 4u * (k & 3u) + (k >> 2); }

static inline void fconv_radix16(thread float2* x) {
    SM_UNROLL for (uint i = 0; i < 4; ++i) fconv_radix4<false>(x[i], x[i + 4], x[i + 8], x[i + 12]);
    fconv_roots16<false>(x);
    SM_UNROLL for (uint i = 0; i < 16; i += 4) fconv_radix4<false>(x[i], x[i + 1], x[i + 2], x[i + 3]);
}
static inline void fconv_inverse_radix16(thread float2* x) {
    SM_UNROLL for (uint i = 0; i < 16; i += 4) fconv_radix4<true>(x[i], x[i + 1], x[i + 2], x[i + 3]);
    fconv_roots16<true>(x);
    SM_UNROLL for (uint i = 0; i < 4; ++i) fconv_radix4<true>(x[i], x[i + 4], x[i + 8], x[i + 12]);
}

// The last step: transforms of 16 >> log_w points with stride W.
static inline void fconv_last(thread float2* x) {
    if (log_w == 0) {
        fconv_radix16(x);
    } else if (log_w == 1) {
        SM_UNROLL for (uint i = 0; i < 4; ++i) fconv_radix4<false>(x[i], x[i + 4], x[i + 8], x[i + 12]);
        SM_UNROLL for (uint i = 0; i < 2; ++i) {
            x[6 + i] = fconv_eighth<false>(x[6 + i]);
            x[10 + i] = fconv_minus_i<false>(x[10 + i]);
            x[14 + i] = fconv_three_eighths<false>(x[14 + i]);
        }
        SM_UNROLL for (uint i = 0; i < 16; i += 4) {
            fconv_radix2(x[i], x[i + 2]);
            fconv_radix2(x[i + 1], x[i + 3]);
        }
    } else if (log_w == 2) {
        SM_UNROLL for (uint i = 0; i < 4; ++i) fconv_radix4<false>(x[i], x[i + 4], x[i + 8], x[i + 12]);
    } else if (log_w == 3) {
        SM_UNROLL for (uint i = 0; i < 8; ++i) fconv_radix2(x[i], x[i + 8]);
    }
}
static inline void fconv_inverse_last(thread float2* x) {
    if (log_w == 0) {
        fconv_inverse_radix16(x);
    } else if (log_w == 1) {
        SM_UNROLL for (uint i = 0; i < 16; i += 4) {
            fconv_radix2(x[i], x[i + 2]);
            fconv_radix2(x[i + 1], x[i + 3]);
        }
        SM_UNROLL for (uint i = 0; i < 2; ++i) {
            x[6 + i] = fconv_eighth<true>(x[6 + i]);
            x[10 + i] = fconv_minus_i<true>(x[10 + i]);
            x[14 + i] = fconv_three_eighths<true>(x[14 + i]);
        }
        SM_UNROLL for (uint i = 0; i < 4; ++i) fconv_radix4<true>(x[i], x[i + 4], x[i + 8], x[i + 12]);
    } else if (log_w == 2) {
        SM_UNROLL for (uint i = 0; i < 4; ++i) fconv_radix4<true>(x[i], x[i + 4], x[i + 8], x[i + 12]);
    } else if (log_w == 3) {
        SM_UNROLL for (uint i = 0; i < 8; ++i) fconv_radix2(x[i], x[i + 8]);
    }
}

// Roots between two radix-16 steps for bin k = a + 4 b at x[4 a + b]: one from
// each half of the butterfly's table row.
template <bool INV> static inline void fconv_twiddle(thread float2* x, constant float2* row, bool shifted) {
    SM_UNROLL for (uint a = 0; a < 4; ++a) {
        if (a == 0 && !shifted) continue;
        const float2 w = row[a];
        SM_UNROLL for (uint b = 0; b < 4; ++b) x[4 * a + b] = fconv_twist<INV>(x[4 * a + b], w);
    }
    SM_UNROLL for (uint b = 1; b < 4; ++b) {
        const float2 w = row[3 + b];
        SM_UNROLL for (uint a = 0; a < 4; ++a) x[4 * a + b] = fconv_twist<INV>(x[4 * a + b], w);
    }
}

#define SM_FCONV_EXCHANGE(x, FROM, WRITE, TO, READ)                                      \
    {                                                                                    \
        float re_[16];                                                                   \
        SM_UNROLL for (uint q = 0; q < 16; ++q) group[WRITE] = x[FROM].x;                \
        SM_GROUP_BARRIER;                                                                \
        SM_UNROLL for (uint q = 0; q < 16; ++q) re_[q] = group[READ];                    \
        SM_GROUP_BARRIER;                                                                \
        SM_UNROLL for (uint q = 0; q < 16; ++q) group[WRITE] = x[FROM].y;                \
        SM_GROUP_BARRIER;                                                                \
        SM_UNROLL for (uint q = 0; q < 16; ++q) x[TO] = float2(re_[q], group[READ]);     \
    }

// x[q] holds point (t >> log_w) + q legs of transform t & lane_mask, already
// multiplied by the shift's root of q / 16. Afterwards x[s] holds slot s of
// thread t: see slot_lane and slot_bin.
static inline void fconv_forward(thread float2* x, threadgroup float* group, uint t, constant float2* outer,
                                 constant float2* inner, bool shifted) {
    const uint d = t >> 4, j = t & 15u;
    fconv_radix16(x);
    fconv_twiddle<false>(x, outer + 8 * (t & ~lane_mask), shifted);
    SM_FCONV_EXCHANGE(x, place16(q), (q << 8) + t, q, (d << 8) + (q << 4) + j)
    fconv_radix16(x);
    if (log_w == SM_FCONV_MAX_LOG_W) return;
    SM_GROUP_BARRIER;
    fconv_twiddle<false>(x, inner + 8 * (j & ~lane_mask), false);
    SM_FCONV_EXCHANGE(x, place16(q), (d << 8) + (q << 4) + j, q, (t << 4) + q)
    fconv_last(x);
}
// The mirror image, unnormalised: slots in, points out.
static inline void fconv_inverse(thread float2* x, threadgroup float* group, uint t, constant float2* outer,
                                 constant float2* inner, bool shifted) {
    const uint d = t >> 4, j = t & 15u;
    if (log_w != SM_FCONV_MAX_LOG_W) {
        fconv_inverse_last(x);
        SM_FCONV_EXCHANGE(x, q, (t << 4) + q, place16(q), (d << 8) + (q << 4) + j)
        SM_GROUP_BARRIER;
        fconv_twiddle<true>(x, inner + 8 * (j & ~lane_mask), false);
    }
    fconv_inverse_radix16(x);
    SM_FCONV_EXCHANGE(x, q, (d << 8) + (q << 4) + j, place16(q), (q << 8) + t)
    fconv_twiddle<true>(x, outer + 8 * (t & ~lane_mask), shifted);
    fconv_inverse_radix16(x);
}

// Slot s of thread t belongs to transform slot_lane(t, s) of the group and is
// at position slot_bin(t, s) of its (digit-reversed) list of bins. Both are sums
// of a part per thread and one per slot that share no bits.
static inline uint thread_lane(uint t) { return log_w == SM_FCONV_MAX_LOG_W ? (t & 15u) : 0u; }
static inline uint thread_bin(uint t) { return log_w == SM_FCONV_MAX_LOG_W ? (t & ~15u) : ((t << 4) >> log_w); }
static inline uint lane_of(uint s) { return log_w == SM_FCONV_MAX_LOG_W ? 0u : (s & lane_mask); }
static inline uint bin_of(uint s) { return log_w == SM_FCONV_MAX_LOG_W ? s : (s >> log_w); }
// The frequency at a position of that list.
static inline uint bin_frequency(uint bin) {
    if (log_w == SM_FCONV_MAX_LOG_W) return (bin >> 4) + 16u * (((bin >> 2) & 3u) | ((bin & 3u) << 2));
    const uint k0 = bin >> (8u - log_w), k1 = (bin >> (4u - log_w)) & 15u, r = bin & (15u >> log_w);
    const uint k2 = log_w == 0 ? ((r >> 2) | ((r & 3u) << 2)) : log_w == 1 ? ((r >> 1) | ((r & 1u) << 2)) : r;
    return k0 + 16u * k1 + 256u * k2;
}

// ---------------------------------------------------------------------------
// Samples.

static inline float2 fconv_pair(constant float* values, uint q) { return float2(values[2 * q], values[2 * q + 1]); }

static inline uint2 fconv_widen_u2(float value) { // finite values only
    const uint b = as_type<uint>(value), sign = b & 0x80000000u, e = (b >> 23) & 0xFFu;
    uint m = b & 0x007FFFFFu;
    uint hi = sign | ((e + 896u) << 20) | (m >> 3);
    if (__builtin_expect(e == 0u, 0)) {
        if (m == 0u) return uint2(0u, sign);
        const uint s = clz(m) - 8u;
        m = (m << s) & 0x007FFFFFu;
        hi = sign | ((897u - s) << 20) | (m >> 3);
    }
    return uint2(m << 29, hi);
}

// Loads a thread's 16 points: x[q] = samples i + q leg and, for real data, that
// plus m as the imaginary part. Samples outside [0, count) are zero; a reversed
// array is read from its end.
static inline void fconv_load(thread float2* x, device const float* src, int i, int leg, int m, int count, bool reversed) {
    if (inside && !reversed) {
        if (complex_data) {
            device const float2* at = (device const float2*)src + i;
            SM_UNROLL for (int q = 0; q < 16; ++q) x[q] = at[q * leg];
        } else {
            device const float* at = src + i;
            SM_UNROLL for (int q = 0; q < 16; ++q) x[q] = float2(at[q * leg], short_in ? 0.0f : at[q * leg + m]);
        }
        return;
    }
    SM_UNROLL for (int q = 0; q < 16; ++q) {
        const int k = i + q * leg, from = reversed ? count - 1 - k : k;
        const bool live = uint(k) < uint(count);
        if (complex_data) {
            x[q] = live ? ((device const float2*)src)[from] : float2(0.0f);
            if (reversed) x[q].y = -x[q].y;
        } else {
            x[q] = float2(live ? src[from] : 0.0f, 0.0f);
            if (!short_in && uint(k + m) < uint(count)) x[q].y = src[reversed ? from - m : from + m];
        }
    }
}
// Applies the shift's roots of the thread's 16 points.
static inline void fconv_shift(thread float2* x, constant float* edge) {
    if (complex_data) return;
    SM_UNROLL for (uint q = 0; q < 16; ++q) x[q] = short_in ? x[q].x * fconv_pair(edge, q) : fconv_mul(x[q], fconv_pair(edge, q));
}
// The reverse of fconv_load for a block's points n + q legs, which it skips if
// they (or, for the imaginary parts of real data, their distance `points` later)
// are among the block's first `lead` samples or outside [0, count).
static inline void fconv_store_real(device float* dst, float value, int i, int count, bool reversed) {
    if (uint(i) >= uint(count)) return;
    if (reversed) i = count - 1 - i;
    if (widen_out) ((device uint2*)dst)[i] = fconv_widen_u2(value);
    else dst[i] = value;
}
static inline void fconv_store_complex(device float* dst, float2 value, int i, int count, bool reversed) {
    if (uint(i) >= uint(count)) return;
    if (reversed) {
        i = count - 1 - i;
        value.y = -value.y;
    }
    if (widen_out) {
        const uint2 lo = fconv_widen_u2(value.x), hi = fconv_widen_u2(value.y);
        ((device uint4*)dst)[i] = uint4(lo.x, lo.y, hi.x, hi.y);
    } else {
        ((device float2*)dst)[i] = value;
    }
}
static inline void fconv_store(thread const float2* x, device float* dst, int i, int leg, int m, int n, int lead,
                               int count, bool reversed) {
    if (inside && !reversed && !complex_data) {
        if (widen_out) {
            device uint2* at = (device uint2*)dst + i;
            if (lead <= int(points)) {
                SM_UNROLL for (int q = 0; q < 16; ++q) {
                    if (n + q * int(legs) >= lead) at[q * leg] = fconv_widen_u2(x[q].x);
                    at[q * leg + m] = fconv_widen_u2(x[q].y);
                }
            } else {
                SM_UNROLL for (int q = 0; q < 16; ++q) {
                    if (n + q * int(legs) >= lead) at[q * leg] = fconv_widen_u2(x[q].x);
                    if (n + q * int(legs) + int(points) >= lead) at[q * leg + m] = fconv_widen_u2(x[q].y);
                }
            }
        } else {
            device float* at = dst + i;
            if (lead <= int(points)) {
                SM_UNROLL for (int q = 0; q < 16; ++q) {
                    if (n + q * int(legs) >= lead) at[q * leg] = x[q].x;
                    at[q * leg + m] = x[q].y;
                }
            } else {
                SM_UNROLL for (int q = 0; q < 16; ++q) {
                    if (n + q * int(legs) >= lead) at[q * leg] = x[q].x;
                    if (n + q * int(legs) + int(points) >= lead) at[q * leg + m] = x[q].y;
                }
            }
        }
        return;
    }
    SM_UNROLL for (int q = 0; q < 16; ++q) {
        const bool live = n + q * int(legs) >= lead;
        if (complex_data) {
            if (live) fconv_store_complex(dst, x[q], i + q * leg, count, reversed);
        } else {
            if (live) fconv_store_real(dst, x[q].x, i + q * leg, count, reversed);
            if (n + q * int(legs) + int(points) >= lead) fconv_store_real(dst, x[q].y, i + q * leg + m, count, reversed);
        }
    }
}

// Two threadgroups per core hide each other's memory latency if a thread stays
// within the registers that allow 512 of them.
#define SM_FCONV_KERNEL [[max_total_threads_per_threadgroup(2 * SM_FCONV_THREADS)]] kernel
#define SM_FCONV_SAMPLE_TABLE (complex_data ? SM_FCONV_TABLE_PLAIN : SM_FCONV_TABLE_REAL)

// ---------------------------------------------------------------------------
// One long axis and a short kernel: overlap-save, one threadgroup per W blocks.

SM_FCONV_KERNEL void sm_fconv_line_spectrum(constant SMFusedLineParams& p [[buffer(0)]],
                                            device const float* src [[buffer(1)]], device float2* dst [[buffer(2)]],
                                            constant float2* tables [[buffer(3)]],
                                            uint t [[thread_index_in_threadgroup]]) {
    threadgroup float group[SM_FCONV_POINTS];
    float2 x[16];
    fconv_load(x, src, int(t >> log_w), int(legs), int(points), p.in_count, (p.reverse & SM_FCONV_REVERSE_COLS) != 0);
    fconv_shift(x, p.edge_in);
    fconv_forward(x, group, t, tables + SM_FCONV_SAMPLE_TABLE, tables + SM_FCONV_TABLE_INNER, !complex_data);
    device float2* out = dst + thread_bin(t);
    SM_UNROLL for (uint s = 0; s < 16; ++s)
        if (thread_lane(t) + lane_of(s) == 0) out[bin_of(s)] = x[s];
}

SM_FCONV_KERNEL void sm_fconv_line(constant SMFusedLineParams& p [[buffer(0)]], device const float* src [[buffer(1)]],
                                   constant float2* spectrum [[buffer(2)]], device float* dst [[buffer(3)]],
                                   constant float2* tables [[buffer(4)]], uint g [[threadgroup_position_in_grid]],
                                   uint t [[thread_index_in_threadgroup]]) {
    threadgroup float group[SM_FCONV_POINTS];
    constant float2* outer = tables + SM_FCONV_SAMPLE_TABLE;
    constant float2* inner = tables + SM_FCONV_TABLE_INNER;
    const int n = int(t >> log_w), start = (int((g << log_w) + (t & lane_mask)) + int(p.first_block)) * p.step + n;
    float2 x[16];
    fconv_load(x, src, start + p.first, int(legs), int(points), p.in_count, false);
    fconv_shift(x, p.edge_in);
    fconv_forward(x, group, t, outer, inner, !complex_data);
    SM_GROUP_BARRIER;
    constant float2* bins = spectrum + thread_bin(t);
    if (log_w == 1u) {
        SM_UNROLL for (uint k = 0; k < 8; ++k) {
            const float2 b = bins[k];
            x[2 * k] = fconv_mul(x[2 * k], b);
            x[2 * k + 1] = fconv_mul(x[2 * k + 1], b);
        }
    } else if (log_w == 2u) {
        SM_UNROLL for (uint k = 0; k < 4; ++k) {
            const float2 b = bins[k];
            x[4 * k] = fconv_mul(x[4 * k], b);
            x[4 * k + 1] = fconv_mul(x[4 * k + 1], b);
            x[4 * k + 2] = fconv_mul(x[4 * k + 2], b);
            x[4 * k + 3] = fconv_mul(x[4 * k + 3], b);
        }
    } else {
        SM_UNROLL for (uint s = 0; s < 16; ++s) x[s] = fconv_mul(x[s], bins[bin_of(s)]);
    }
    fconv_inverse(x, group, t, outer, inner, !complex_data);
    SM_UNROLL for (uint q = 0; q < 16; ++q) x[q] = fconv_mul_conj(x[q], fconv_pair(p.edge_out, q));
    fconv_store(x, dst, start - p.lead, int(legs), int(points), n, p.lead, p.out_count, p.reverse != 0);
}

// ---------------------------------------------------------------------------
// Planes. Spectra live in tiles of (1 << tile_rows) x (1 << tile_cols) values
// so that both the pass along rows and the one along columns touch runs of
// consecutive bytes; the distance between rows of tiles is an odd number of
// pages, since power-of-two strides make a column's pages evict each other.

// Transforms of more points than a threadgroup holds. The bins 2 k + h of 8192
// points c are the 4096-point transform of (c[n] + (-1)^h c[n + 4096]) w^(h n),
// w = exp(-2 pi i / 8192), and the bins 4 k + u of 16384 points likewise: the
// transforms are independent, so the columns' forward and inverse passes still
// share a threadgroup. Undoing it takes one sum per value, of those transforms'
// results, which the pass that follows does as it loads. No pass follows the
// inverse rows. Their samples 2 m + h come from the bins k and k + 4096 instead,
// which are bins (k >> 1) and (k >> 1) + 2048 of the same forward half.

// Additive over parts of `row` and of `column` that share no bits.
static inline uint tile_at(uint row, uint column, uint stride) {
    return (row >> tile_rows) * stride + ((column >> tile_cols) << (tile_rows + tile_cols)) +
           ((row & ((1u << tile_rows) - 1u)) << tile_cols) + (column & ((1u << tile_cols) - 1u));
}

SM_FCONV_KERNEL void sm_fconv_rows(constant SMFusedRowsParams& p [[buffer(0)]], device const float* src [[buffer(1)]],
                                   device float2* dst [[buffer(2)]], constant float2* tables [[buffer(3)]],
                                   uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float group[SM_FCONV_POINTS];
    const uint row0 = (g.y + p.first_group) << log_w, row = row0 + (t & lane_mask);
    const bool live = row < uint(p.rows);
    const uint base = live ? uint((p.reverse & SM_FCONV_REVERSE_ROWS) != 0 ? p.rows - 1 - int(row) : int(row)) * uint(p.cols) : 0u;
    device const float* line = complex_data ? (device const float*)((device const float2*)src + base) : src + base;
    const int count = live || inside ? p.cols : 0;
    const bool reversed = (p.reverse & SM_FCONV_REVERSE_COLS) != 0;
    float2 x[16];
    if (long_rows) {
        const bool odd = g.x != 0;
        float2 y[16];
        fconv_load(x, line, p.first + int(t), int(legs), 2 * int(points), count, reversed);
        fconv_load(y, line, p.first + int(t + points), int(legs), 2 * int(points), count, reversed);
        SM_UNROLL for (uint q = 0; q < 16; ++q) {
            const float2 later = complex_data ? y[q] : fconv_eighth<true>(y[q]);
            x[q] = fconv_mul(odd ? x[q] - later : x[q] + later, fconv_pair(odd ? p.edge_odd : p.edge, q));
        }
        const uint table = complex_data ? (odd ? SM_FCONV_TABLE_ODD : SM_FCONV_TABLE_PLAIN)
                                        : (odd ? SM_FCONV_TABLE_REAL_ODD : SM_FCONV_TABLE_REAL_EVEN);
        fconv_forward(x, group, t, tables + table, tables + SM_FCONV_TABLE_INNER, true);
    } else {
        const int blk_in = p.first + int(g.x) * p.step;
        if (!inside && !reversed && !complex_data && !short_in && live && blk_in >= 0 && blk_in + 2 * int(points) <= count) {
            device const float* at = line + blk_in + int(t >> log_w);
            SM_UNROLL for (int q = 0; q < 16; ++q) x[q] = float2(at[q * int(legs)], at[q * int(legs) + int(points)]);
        } else {
            fconv_load(x, line, blk_in + int(t >> log_w), int(legs), int(points), count, reversed);
        }
        fconv_shift(x, p.edge);
        fconv_forward(x, group, t, tables + SM_FCONV_SAMPLE_TABLE, tables + SM_FCONV_TABLE_INNER, !complex_data);
    }
    const uint r = row0 + thread_lane(t);
    device float2* out = dst + tile_at(r, g.x * points + thread_bin(t), p.tile_stride);
    if (log_w <= 3u && tile_rows >= log_w && tile_cols >= 1u && r + (1u << log_w) <= uint(p.rows)) {
        const uint lanes_w = 1u << log_w;
        const uint pairs = 8u >> log_w;
        SM_UNROLL for (uint lane = 0; lane < lanes_w; ++lane) {
            SM_UNROLL for (uint k = 0; k < pairs; ++k) {
                const uint b2 = 2u * k;
                const uint s0 = (b2 << log_w) | lane;
                const uint off = ((b2 >> tile_cols) << (tile_rows + tile_cols)) + (lane << tile_cols) +
                                 (b2 & ((1u << tile_cols) - 1u));
                *(device float4*)(out + off) = float4(x[s0], x[s0 + lanes_w]);
            }
        }
    } else {
        SM_UNROLL for (uint s = 0; s < 16; ++s)
            if (r + lane_of(s) < uint(p.rows)) out[tile_at(lane_of(s), bin_of(s), p.tile_stride)] = x[s];
    }
}

// The product's value in row r of the result and a column of its spectrum.
static inline float2 fconv_unfold(constant SMFusedRowsParams& p, device const float2* src, uint r, uint column) {
    const uint full = r + uint(p.first_row), rb = full & (SM_FCONV_POINTS - 1u);
    if (fold == 2u && tile_cols == 0u) {
        const uint base = (rb >> tile_rows) * (2u * p.tile_stride) + (column << (tile_rows + 1u)) +
                          (rb & ((1u << tile_rows) - 1u));
        const float2 a = src[base], b = src[base + (1u << tile_rows)];
        return full >= SM_FCONV_POINTS ? (a - b) : (a + b);
    }
    const uint at = tile_at(rb, column, p.tile_stride);
    const uint turns = (full / SM_FCONV_POINTS) * (4u / fold);
    float2 sum = src[at];
    SM_UNROLL for (uint u = 1; u < fold; ++u) sum += fconv_quarter_turns<true>(src[u * p.fold_offset + at], (u * turns) & 3u);
    return sum;
}

SM_FCONV_KERNEL void sm_fconv_rows_inverse(constant SMFusedRowsParams& p [[buffer(0)]],
                                           device const float2* src [[buffer(1)]], device float* dst [[buffer(2)]],
                                           constant float2* tables [[buffer(3)]],
                                           uint2 g [[threadgroup_position_in_grid]],
                                           uint t [[thread_index_in_threadgroup]]) {
    threadgroup float group[SM_FCONV_POINTS];
    const uint gy = (fold == 2u && log_w == 0u && p.first_row == 0 && p.first_group == 0u && uint(p.rows) > SM_FCONV_POINTS)
                        ? ((g.y >> 1) | ((g.y & 1u) << 12))
                        : (g.y + p.first_group);
    const uint row0 = gy << log_w, row = row0 + (t & lane_mask);
    const uint r = row0 + thread_lane(t), column = g.x * points + thread_bin(t);
    float2 x[16];
    if (fold == 2u && log_w == 0u && tile_cols == 0u && p.first_row == 0) {
        if (r >= uint(p.rows)) return;
        const bool sub = r >= SM_FCONV_POINTS;
        const uint rb = r & (SM_FCONV_POINTS - 1u);
        const uint base_at = (rb >> tile_rows) * (2u * p.tile_stride) + (column << (tile_rows + 1u)) +
                             (rb & ((1u << tile_rows) - 1u));
        device const float2* src0 = src + base_at;
        device const float2* src1 = src0 + (1u << tile_rows);
        SM_UNROLL for (uint s = 0; s < 16; ++s) {
            const float2 a = src0[s << (tile_rows + 1u)], b = src1[s << (tile_rows + 1u)];
            x[s] = sub ? (a - b) : (a + b);
        }
    } else if (fold > 1) {
        SM_UNROLL for (uint s = 0; s < 16; ++s)
            x[s] = r + lane_of(s) < uint(p.rows) ? fconv_unfold(p, src, r + lane_of(s), column + bin_of(s)) : float2(0.0f);
    } else if (log_w <= 3u && tile_rows >= log_w && tile_cols >= 1u && r + (1u << log_w) <= uint(p.rows)) {
        device const float2* in = src + tile_at(r, column, p.tile_stride);
        const uint lanes_w = 1u << log_w;
        const uint pairs = 8u >> log_w;
        SM_UNROLL for (uint lane = 0; lane < lanes_w; ++lane) {
            SM_UNROLL for (uint k = 0; k < pairs; ++k) {
                const uint b2 = 2u * k;
                const uint s0 = (b2 << log_w) | lane;
                const uint off = ((b2 >> tile_cols) << (tile_rows + tile_cols)) + (lane << tile_cols) +
                                 (b2 & ((1u << tile_cols) - 1u));
                const float4 v = *(device const float4*)(in + off);
                x[s0] = v.xy;
                x[s0 + lanes_w] = v.zw;
            }
        }
    } else {
        device const float2* in = src + tile_at(r, column, p.tile_stride);
        SM_UNROLL for (uint s = 0; s < 16; ++s)
            x[s] = r + lane_of(s) < uint(p.rows) ? in[tile_at(lane_of(s), bin_of(s), p.tile_stride)] : float2(0.0f);
    }
    fconv_inverse(x, group, t, tables + SM_FCONV_SAMPLE_TABLE, tables + SM_FCONV_TABLE_INNER, !complex_data);
    if (row >= uint(p.rows)) return;
    SM_UNROLL for (uint q = 0; q < 16; ++q) x[q] = fconv_mul_conj(x[q], fconv_pair(p.edge, q));
    const uint base = uint((p.reverse & SM_FCONV_REVERSE_ROWS) != 0 ? p.rows - 1 - int(row) : int(row)) * uint(p.cols);
    const uint words = (complex_data ? 2u : 1u) * (widen_out ? 2u : 1u);
    const int n = int(t >> log_w);
    if (inside && !complex_data && p.reverse == 0u) {
        const int i = p.first + int(g.x) * p.step + n;
        if (widen_out) {
            device uint2* at = (device uint2*)(dst + base * words) + i;
            SM_UNROLL for (int q = 0; q < 16; ++q) {
                at[q * int(legs)] = fconv_widen_u2(x[q].x);
                if (i + q * int(legs) + int(points) < p.cols) at[q * int(legs) + int(points)] = fconv_widen_u2(x[q].y);
            }
        } else {
            device float* at = dst + base * words + i;
            SM_UNROLL for (int q = 0; q < 16; ++q) {
                at[q * int(legs)] = x[q].x;
                if (i + q * int(legs) + int(points) < p.cols) at[q * int(legs) + int(points)] = x[q].y;
            }
        }
        return;
    }
    const int blk_out = p.first + int(g.x) * p.step;
    if (!complex_data && p.reverse == 0u && p.lead <= int(points) &&
        blk_out + p.lead >= 0 && blk_out + 2 * int(points) <= p.cols) {
        const int i = blk_out + n;
        if (widen_out) {
            device uint2* at = (device uint2*)(dst + base * words) + i;
            SM_UNROLL for (int q = 0; q < 16; ++q) {
                if (n + q * int(legs) >= p.lead) at[q * int(legs)] = fconv_widen_u2(x[q].x);
                at[q * int(legs) + int(points)] = fconv_widen_u2(x[q].y);
            }
        } else {
            device float* at = dst + base * words + i;
            SM_UNROLL for (int q = 0; q < 16; ++q) {
                if (n + q * int(legs) >= p.lead) at[q * int(legs)] = x[q].x;
                at[q * int(legs) + int(points)] = x[q].y;
            }
        }
        return;
    }
    if (!complex_data && p.reverse == 0u && p.lead == 0 && g.x == 0u &&
        p.first <= 0 && p.first + int(legs) >= 0 && p.first + int(points) <= p.cols && p.cols <= int(points)) {
        const int i = p.first + n;
        if (widen_out) {
            device uint2* row_dst = (device uint2*)(dst + base * words);
            if (uint(i) < uint(p.cols)) row_dst[i] = fconv_widen_u2(x[0].x);
            if (uint(i + int(points)) < uint(p.cols)) row_dst[i + int(points)] = fconv_widen_u2(x[0].y);
            SM_UNROLL for (int q = 1; q < 16; ++q) row_dst[i + q * int(legs)] = fconv_widen_u2(x[q].x);
        } else {
            device float* row_dst = dst + base * words;
            if (uint(i) < uint(p.cols)) row_dst[i] = x[0].x;
            if (uint(i + int(points)) < uint(p.cols)) row_dst[i + int(points)] = x[0].y;
            SM_UNROLL for (int q = 1; q < 16; ++q) row_dst[i + q * int(legs)] = x[q].x;
        }
        return;
    }
    fconv_store(x, dst + base * words, p.first + int(g.x) * p.step + n, int(legs), int(points), n, p.lead, p.cols,
                p.reverse != 0);
}

// Paired fold==2 inverse rows: loads src0 & src1 ONCE per (r, r+4096) pair,
// halving strided product_ global reads and threadgroup count.
SM_FCONV_KERNEL void sm_fconv_rows_inverse_fold2_pair(constant SMFusedRowsParams& p [[buffer(0)]],
                                                      device const float2* src [[buffer(1)]],
                                                      device float* dst [[buffer(2)]],
                                                      constant float2* tables [[buffer(3)]],
                                                      uint g [[threadgroup_position_in_grid]],
                                                      uint t [[thread_index_in_threadgroup]]) {
    threadgroup float group[SM_FCONV_POINTS];
    const uint r = g + p.first_group;
    if (r >= uint(p.rows)) return;
    const uint column = thread_bin(t);
    const uint base_at = (r >> tile_rows) * (2u * p.tile_stride) + (column << (tile_rows + 1u)) +
                         (r & ((1u << tile_rows) - 1u));
    device const float2* src0 = src + base_at;
    device const float2* src1 = src0 + (1u << tile_rows);
    float2 x[16], y[16];
    SM_UNROLL for (uint s = 0; s < 16; ++s) {
        const float2 a = src0[s << (tile_rows + 1u)], b = src1[s << (tile_rows + 1u)];
        x[s] = a + b;
        y[s] = a - b;
    }
    constant float2* outer = tables + SM_FCONV_SAMPLE_TABLE;
    constant float2* inner = tables + SM_FCONV_TABLE_INNER;
    const uint words = (complex_data ? 2u : 1u) * (widen_out ? 2u : 1u);
    const int n = int(t);

    fconv_inverse(x, group, t, outer, inner, !complex_data);
    SM_UNROLL for (uint q = 0; q < 16; ++q) x[q] = fconv_mul_conj(x[q], fconv_pair(p.edge, q));
    {
        const uint base = r * uint(p.cols);
        if (inside && !complex_data && p.reverse == 0u) {
            const int i = p.first + n;
            if (widen_out) {
                device uint2* at = (device uint2*)(dst + base * words) + i;
                SM_UNROLL for (int q = 0; q < 16; ++q) {
                    at[q * int(legs)] = fconv_widen_u2(x[q].x);
                    if (i + q * int(legs) + int(points) < p.cols) at[q * int(legs) + int(points)] = fconv_widen_u2(x[q].y);
                }
            } else {
                device float* at = dst + base * words + i;
                SM_UNROLL for (int q = 0; q < 16; ++q) {
                    at[q * int(legs)] = x[q].x;
                    if (i + q * int(legs) + int(points) < p.cols) at[q * int(legs) + int(points)] = x[q].y;
                }
            }
        } else {
            fconv_store(x, dst + base * words, p.first + n, int(legs), int(points), n, p.lead, p.cols, p.reverse != 0);
        }
    }

    const uint r_hi = r + SM_FCONV_POINTS;
    if (r_hi >= uint(p.rows)) return;
    SM_GROUP_BARRIER;
    fconv_inverse(y, group, t, outer, inner, !complex_data);
    SM_UNROLL for (uint q = 0; q < 16; ++q) y[q] = fconv_mul_conj(y[q], fconv_pair(p.edge, q));
    {
        const uint base = r_hi * uint(p.cols);
        if (inside && !complex_data && p.reverse == 0u) {
            const int i = p.first + n;
            if (widen_out) {
                device uint2* at = (device uint2*)(dst + base * words) + i;
                SM_UNROLL for (int q = 0; q < 16; ++q) {
                    at[q * int(legs)] = fconv_widen_u2(y[q].x);
                    if (i + q * int(legs) + int(points) < p.cols) at[q * int(legs) + int(points)] = fconv_widen_u2(y[q].y);
                }
            } else {
                device float* at = dst + base * words + i;
                SM_UNROLL for (int q = 0; q < 16; ++q) {
                    at[q * int(legs)] = y[q].x;
                    if (i + q * int(legs) + int(points) < p.cols) at[q * int(legs) + int(points)] = y[q].y;
                }
            }
        } else {
            fconv_store(y, dst + base * words, p.first + n, int(legs), int(points), n, p.lead, p.cols, p.reverse != 0);
        }
    }
}

// Rows of 8192 points. One group transforms the even samples and then the odd
// ones, so that the bins are read once and neighbours are written together:
// two groups per row take twice as long.
SM_FCONV_KERNEL void sm_fconv_long_rows_inverse(constant SMFusedRowsParams& p [[buffer(0)]],
                                                device const float2* src [[buffer(1)]], device float* dst [[buffer(2)]],
                                                constant float2* tables [[buffer(3)]],
                                                uint g [[threadgroup_position_in_grid]],
                                                uint t [[thread_index_in_threadgroup]]) {
    threadgroup float group[SM_FCONV_POINTS];
    constant float2* outer = tables + SM_FCONV_SAMPLE_TABLE;
    constant float2* inner = tables + SM_FCONV_TABLE_INNER;
    const uint row = g + p.first_group;
    const uint low = (t >> 4) + 16u * (t & 15u); // the thread's bins are low + 256 k
    const uint base = ((low & 1u) << 12) | (((low >> 1) & 15u) << 8) | ((low >> 5) << 4);
    const float2 turn = tables[SM_FCONV_TABLE_ODD + 8u * low];
    float2 x[16], y[16];
    SM_UNROLL for (uint s = 0; s < 16; ++s) {
        const uint k = place16(s), at = base + ((k & 1u) << 7) + place16(k >> 1);
        const float2 a = fold > 1 ? fconv_unfold(p, src, row, at) : src[tile_at(row, at, p.tile_stride)];
        const float2 b = fold > 1 ? fconv_unfold(p, src, row, at + 2u) : src[tile_at(row, at + 2u, p.tile_stride)];
        x[s] = a + b;
        y[s] = fconv_mul_conj(fconv_mul_conj(a - b, fconv_pair(p.edge_odd, k)), turn);
    }
    fconv_inverse(x, group, t, outer, inner, !complex_data);
    SM_GROUP_BARRIER;
    fconv_inverse(y, group, t, outer, inner, !complex_data);
    const uint to = uint((p.reverse & SM_FCONV_REVERSE_ROWS) != 0 ? p.rows - 1 - int(row) : int(row)) * uint(p.cols);
    device float* out = dst + to * ((complex_data ? 2u : 1u) * (widen_out ? 2u : 1u));
    SM_UNROLL for (uint q = 0; q < 16; ++q) {
        const float2 u = fconv_mul_conj(x[q], fconv_pair(p.edge, q)), v = fconv_mul_conj(y[q], fconv_pair(p.edge, q));
        const int at = p.first + 2 * int(t + q * legs);
        if (complex_data) {
            fconv_store_complex(out, u, at, p.cols, p.reverse != 0);
            fconv_store_complex(out, v, at + 1, p.cols, p.reverse != 0);
        } else {
            fconv_store_real(out, u.x, at, p.cols, p.reverse != 0);
            fconv_store_real(out, v.x, at + 1, p.cols, p.reverse != 0);
            fconv_store_real(out, u.y, at + 2 * int(points), p.cols, p.reverse != 0);
            fconv_store_real(out, v.y, at + 2 * int(points) + 1, p.cols, p.reverse != 0);
        }
    }
}

// x[q] = the value `row + q legs` of a column of the tiled spectrum, zero outside [0, rows).
static inline void fconv_load_column(thread float2* x, device const float2* src, int row, uint column, int rows,
                                     uint stride) {
    if (inside) {
        device const float2* in = src + tile_at(uint(row), column, stride);
        SM_UNROLL for (uint q = 0; q < 16; ++q) x[q] = in[q * ((legs >> tile_rows) * stride)];
        return;
    }
    SM_UNROLL for (uint q = 0; q < 16; ++q) {
        const int r = row + int(q * legs);
        x[q] = uint(r) < uint(rows) ? src[tile_at(uint(r), column, stride)] : float2(0.0f);
    }
}

// What the bins 4 k + u of 16384 points (or those with even u of 8192) take from a column.
static inline void fconv_fold(thread float2* x, constant SMFusedColsParams& p, device const float2* src, int n, uint column,
                              int rows, uint stride, uint u) {
    if (pieces) {
        float2 y[16];
        fconv_load_column(y, src, n + int(points), column, rows, stride);
        SM_UNROLL for (uint q = 0; q < 16; ++q) x[q] += fconv_quarter_turns<false>(y[q], u);
    }
    if (u != 0) SM_UNROLL for (uint q = 0; q < 16; ++q) x[q] = fconv_mul(x[q], fconv_pair(p.edge_fold[u - 1u], q));
}

SM_FCONV_KERNEL void sm_fconv_cols_spectrum(constant SMFusedColsParams& p [[buffer(0)]],
                                            device const float2* src [[buffer(1)]], device float2* dst [[buffer(2)]],
                                            constant float2* tables [[buffer(3)]],
                                            uint2 g [[threadgroup_position_in_grid]],
                                            uint t [[thread_index_in_threadgroup]]) {
    threadgroup float group[SM_FCONV_POINTS];
    const uint col_g = fold > 1 ? g.y : g.x;
    const uint blk_g = fold > 1 ? g.x : 0u;
    const uint u = fold > 1 ? blk_g * (4u / fold) : 0u;
    constant float2* outer = tables + (u == 0 ? SM_FCONV_TABLE_PLAIN : u == 1 ? SM_FCONV_TABLE_QUARTER : u == 2 ? SM_FCONV_TABLE_ODD : SM_FCONV_TABLE_REAL);
    const uint column = (col_g << log_w) + (t & lane_mask);
    const int n = int(t >> log_w);
    float2 x[16];
    fconv_load_column(x, src, n, column, p.rows2, p.tile_stride2);
    if (fold > 1) fconv_fold(x, p, src, n, column, p.rows2, p.tile_stride2, u);
    fconv_forward(x, group, t, outer, tables + SM_FCONV_TABLE_INNER, u != 0);
    const uint spec_g = fold > 1 ? (col_g * fold + blk_g) : col_g;
    device float4* out4 = (device float4*)(dst + spec_g * SM_FCONV_POINTS);
    SM_UNROLL for (uint s = 0; s < 8; ++s) out4[s * SM_FCONV_THREADS + t] = float4(x[2 * s], x[2 * s + 1]);
}

SM_FCONV_KERNEL void sm_fconv_cols(constant SMFusedColsParams& p [[buffer(0)]], device const float2* first [[buffer(1)]],
                                   device const float2* second [[buffer(2)]], device float2* dst [[buffer(3)]],
                                   constant float2* tables [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                                   uint t [[thread_index_in_threadgroup]]) {
    threadgroup float group[SM_FCONV_POINTS];
    const uint col_g = (fold > 1 || kernel_source == SM_FCONV_KERNEL_STORED) ? g.y : g.x;
    const uint blk_g = (fold > 1 || kernel_source == SM_FCONV_KERNEL_STORED) ? g.x : g.y;
    const uint u = fold > 1 ? blk_g * (4u / fold) : 0u;
    constant float2* outer = tables + (u == 0 ? SM_FCONV_TABLE_PLAIN : u == 1 ? SM_FCONV_TABLE_QUARTER : u == 2 ? SM_FCONV_TABLE_ODD : SM_FCONV_TABLE_REAL);
    constant float2* inner = tables + SM_FCONV_TABLE_INNER;
    const uint column = (col_g << log_w) + (t & lane_mask);
    const int n = int(t >> log_w), start = (fold > 1 ? 0 : (int(blk_g) + int(p.first_block)) * p.step) + n;
    float2 x[16];
    fconv_load_column(x, first, start + p.first, column, p.rows1, p.tile_stride1);
    if (fold > 1) fconv_fold(x, p, first, n, column, p.rows1, p.tile_stride1, u);
    fconv_forward(x, group, t, outer, inner, u != 0);
    SM_GROUP_BARRIER;
    if (kernel_source == SM_FCONV_KERNEL_TRANSFORM) {
        float2 y[16];
        const uint column2 = ((col_g % p.kernel_groups) << log_w) + (t & lane_mask);
        fconv_load_column(y, second, n, column2, p.rows2, p.tile_stride2);
        if (fold > 1) fconv_fold(y, p, second, n, column2, p.rows2, p.tile_stride2, u);
        fconv_forward(y, group, t, outer, inner, u != 0);
        SM_GROUP_BARRIER;
        SM_UNROLL for (uint s = 0; s < 16; ++s) x[s] = fconv_mul(x[s], y[s]);
    } else {
        const uint spec_g = fold > 1 ? ((col_g % p.kernel_groups) * fold + blk_g) : (col_g % p.kernel_groups);
        device const float4* bins4 = (device const float4*)(second + spec_g * SM_FCONV_POINTS);
        SM_UNROLL for (uint s = 0; s < 8; ++s) {
            const float4 b = bins4[s * SM_FCONV_THREADS + t];
            x[2 * s] = fconv_mul(x[2 * s], b.xy);
            x[2 * s + 1] = fconv_mul(x[2 * s + 1], b.zw);
        }
    }
    fconv_inverse(x, group, t, outer, inner, u != 0);
    if (fold == 2u && tile_cols == 0u) {
        if (u != 0) SM_UNROLL for (uint q = 0; q < 16; ++q) x[q] = fconv_mul_conj(x[q], fconv_pair(p.edge_fold[u - 1u], q));
        const uint pair_stride = 2u * p.tile_stride_out;
        const uint base = (uint(n) >> tile_rows) * pair_stride + (column << (tile_rows + 1u)) +
                          (blk_g << tile_rows) + (uint(n) & ((1u << tile_rows) - 1u));
        device float2* out = dst + base;
        const uint q_step = (legs >> tile_rows) * pair_stride;
        SM_UNROLL for (uint q = 0; q < 16; ++q) out[q * q_step] = x[q];
        return;
    }
    if (fold > 1) {
        if (u != 0) SM_UNROLL for (uint q = 0; q < 16; ++q) x[q] = fconv_mul_conj(x[q], fconv_pair(p.edge_fold[u - 1u], q));
        device float2* out = dst + (blk_g * p.fold_offset + tile_at(uint(n), column, p.tile_stride_out));
        SM_UNROLL for (uint q = 0; q < 16; ++q) out[q * ((legs >> tile_rows) * p.tile_stride_out)] = x[q];
        return;
    }
    if (blk_g == 0u && p.first_block == 0u && p.lead == int(legs) && p.out_rows == int(15u * legs) && legs >= (1u << tile_rows)) {
        device float2* out = dst + tile_at(uint(n), column, p.tile_stride_out);
        const uint q_step = (legs >> tile_rows) * p.tile_stride_out;
        SM_UNROLL for (uint q = 1; q < 16; ++q) out[(q - 1u) * q_step] = x[q];
        return;
    }
    const int o = start - p.lead;
    SM_UNROLL for (uint q = 0; q < 16; ++q) {
        const int leg = int(q * legs), r = o + leg;
        if (n + leg >= p.lead && uint(r) < uint(p.out_rows)) dst[tile_at(uint(r), column, p.tile_stride_out)] = x[q];
    }
}

// ---------------------------------------------------------------------------
// One long axis and a long kernel: `points` rows of `length` points each. Split
// transforms the columns of an input, middle convolves the rows of both
// spectra, join transforms the columns back.

static inline float2 fconv_root(constant float2* roots, uint exponent) {
    const uint e = exponent & ((1u << SM_FCONV_ROOT_LOG) - 1u);
    return fconv_mul(roots[e & 4095u], roots[4096u + (e >> 12)]);
}
// Four times the frequency (shifted for real samples) at a position of the bins' list.
static inline uint fconv_quarter_frequency(uint bin) { return 4u * bin_frequency(bin) - (complex_data ? 0u : 1u); }

SM_FCONV_KERNEL void sm_fconv_split(constant SMFusedSplitParams& p [[buffer(0)]], device const float* src [[buffer(1)]],
                                    device float2* dst [[buffer(2)]], constant float2* tables [[buffer(3)]],
                                    constant float2* roots [[buffer(4)]], uint g [[threadgroup_position_in_grid]],
                                    uint t [[thread_index_in_threadgroup]]) {
    threadgroup float group[SM_FCONV_POINTS];
    float2 x[16];
    fconv_load(x, src, p.first + int((g << log_w) + (t & lane_mask) + (t >> log_w) * p.length), int(legs * p.length),
               int(p.block), p.count, p.reverse != 0);
    fconv_shift(x, p.edge);
    fconv_forward(x, group, t, tables + SM_FCONV_SAMPLE_TABLE, tables + SM_FCONV_TABLE_INNER, !complex_data);
    const uint column = (g << log_w) + thread_lane(t);
    device float2* out = dst + (thread_bin(t) * p.stride + column);
    SM_UNROLL for (uint s = 0; s < 16; ++s) {
        const uint k4 = fconv_quarter_frequency(thread_bin(t) + bin_of(s));
        out[bin_of(s) * p.stride + lane_of(s)] = fconv_mul(x[s], fconv_root(roots, (column + lane_of(s)) * k4 * p.root_scale));
    }
}

SM_FCONV_KERNEL void sm_fconv_middle(constant SMFusedSplitParams& p [[buffer(0)]], device float2* first [[buffer(1)]],
                                     device const float2* second [[buffer(2)]], constant float2* tables [[buffer(3)]],
                                     uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float group[SM_FCONV_POINTS];
    constant float2* outer = tables + SM_FCONV_TABLE_PLAIN;
    constant float2* inner = tables + SM_FCONV_TABLE_INNER;
    const uint at = ((g << log_w) + (t & lane_mask)) * p.stride + (t >> log_w);
    device float2* x_at = first + at;
    device const float2* y_at = second + at;
    float2 x[16], y[16];
    SM_UNROLL for (uint q = 0; q < 16; ++q) x[q] = x_at[q * legs];
    fconv_forward(x, group, t, outer, inner, false);
    SM_GROUP_BARRIER;
    SM_UNROLL for (uint q = 0; q < 16; ++q) y[q] = y_at[q * legs];
    fconv_forward(y, group, t, outer, inner, false);
    SM_GROUP_BARRIER;
    SM_UNROLL for (uint s = 0; s < 16; ++s) x[s] = fconv_mul(x[s], y[s]);
    fconv_inverse(x, group, t, outer, inner, false);
    SM_UNROLL for (uint q = 0; q < 16; ++q) x_at[q * legs] = x[q];
}

SM_FCONV_KERNEL void sm_fconv_join(constant SMFusedSplitParams& p [[buffer(0)]], device const float2* src [[buffer(1)]],
                                   device float* dst [[buffer(2)]], constant float2* tables [[buffer(3)]],
                                   constant float2* roots [[buffer(4)]], uint g [[threadgroup_position_in_grid]],
                                   uint t [[thread_index_in_threadgroup]]) {
    threadgroup float group[SM_FCONV_POINTS];
    const uint column = (g << log_w) + thread_lane(t);
    device const float2* in = src + (thread_bin(t) * p.stride + column);
    float2 x[16];
    SM_UNROLL for (uint s = 0; s < 16; ++s) {
        const uint k4 = fconv_quarter_frequency(thread_bin(t) + bin_of(s));
        x[s] = fconv_mul_conj(in[bin_of(s) * p.stride + lane_of(s)],
                              fconv_root(roots, (column + lane_of(s)) * k4 * p.root_scale));
    }
    fconv_inverse(x, group, t, tables + SM_FCONV_SAMPLE_TABLE, tables + SM_FCONV_TABLE_INNER, !complex_data);
    SM_UNROLL for (uint q = 0; q < 16; ++q) x[q] = fconv_mul_conj(x[q], fconv_pair(p.edge, q));
    fconv_store(x, dst, p.first + int((g << log_w) + (t & lane_mask) + (t >> log_w) * p.length), int(legs * p.length),
                int(p.block), 0, 0, p.count, p.reverse != 0);
}
