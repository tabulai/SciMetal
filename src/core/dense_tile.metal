// Tiled dense correlation of real 1-D to 3-D arrays.
// Compiled with -std=metal3.1 -O2 -fno-fast-math -ffp-contract=off.
//
// A threadgroup loads the input under its outputs once - tile plus apron - into
// threadgroup memory, resolving boundaries there, and every thread then
// computes four neighbouring outputs with float4 arithmetic. The per-pixel
// kernels in dense_correlate.metal read each input element from device memory
// once per tap instead. The arithmetic is theirs, tap by tap in the same order,
// so both produce the same bits.
#include <metal_stdlib>
#include "dense_tile_kernels.h"
using namespace metal;

constant uint tile_source [[function_constant(0)]];
constant uint tile_target [[function_constant(1)]];
constant bool tile_sparse [[function_constant(2)]];
constant uint block_rows [[function_constant(3)]]; // the window of sm_dense_block
constant uint block_columns [[function_constant(4)]];

static inline float4 tile_load4(device const uchar* src, int at) {
    if (tile_source == SM_TILE_U8) return float4(uchar4(*(device const packed_uchar4*)(src + at)));
    if (tile_source == SM_TILE_I8) return float4(char4(*(device const packed_char4*)(src + at)));
    if (tile_source == SM_TILE_U16)
        return float4(ushort4(*(device const packed_ushort4*)((device const ushort*)src + at)));
    if (tile_source == SM_TILE_I16)
        return float4(short4(*(device const packed_short4*)((device const short*)src + at)));
    return float4(*(device const packed_float4*)((device const float*)src + at));
}
static inline float tile_load(device const uchar* src, int at) {
    if (tile_source == SM_TILE_U8) return float(src[at]);
    if (tile_source == SM_TILE_I8) return float(((device const char*)src)[at]);
    if (tile_source == SM_TILE_U16) return float(((device const ushort*)src)[at]);
    if (tile_source == SM_TILE_I16) return float(((device const short*)src)[at]);
    return ((device const float*)src)[at];
}

// float -> double by its bits: this GPU has no float64. dst holds four
// little-endian doubles.
static inline void tile_widen(float4 value, thread uint4& low, thread uint4& high) {
    const uint4 bits = as_type<uint4>(value);
    const uint4 sign = bits & 0x80000000u, exponent = (bits >> 23) & 0xFFu;
    uint4 fraction = bits & 0x007FFFFFu;
    high = sign | ((exponent + 896u) << 20) | (fraction >> 3);
    if (any(exponent == 0u || exponent == 0xFFu)) { // zeros, subnormals, infinities, NaN
        const uint4 shift = clz(fraction) - 8u;
        const uint4 normal = (fraction << shift) & 0x007FFFFFu;
        const uint4 tiny = select(sign | ((897u - shift) << 20) | (normal >> 3), sign, fraction == 0u);
        const uint4 nonfinite = sign | 0x7FF00000u | select(uint4(0), uint4(0x00080000u), fraction != 0u) |
                                (fraction >> 3);
        high = select(select(high, tiny, exponent == 0u), nonfinite, exponent == 0xFFu);
        fraction = select(fraction, select(normal, uint4(0), fraction == 0u), exponent == 0u);
    }
    low = fraction << 29;
}

// cast_double_ndimage(..., dense_safe = true) of src/core/array.hpp.
static inline int4 tile_int32(float4 x) {
    int4 r = select(int4(x), int4(INT_MAX), x >= 2147483648.0f);
    r = select(r, int4(INT_MIN), x <= -2147483648.0f);
    return select(r, int4(0), isnan(x));
}
static inline int4 tile_small_unsigned(float4 x) { // only the low 8 or 16 bits count
    return select(tile_int32(x), -tile_int32(-x), x <= -1.0f);
}
static inline uint4 tile_uint32_magnitude(float4 x) {
    const uint4 r = select(uint4(x), uint4(UINT_MAX), x >= 4294967296.0f);
    return select(uint4(0), r, x >= 0.0f);
}
static inline uint4 tile_uint32(float4 x) {
    return select(tile_uint32_magnitude(x), 0u - tile_uint32_magnitude(-x), x <= -1.0f);
}

template <typename Packed, typename T, typename V>
static inline void tile_put(device uchar* dst, uint at, V value, uint count) {
    device T* target = (device T*)dst + at;
    if (count >= 4u) {
        *(device Packed*)target = Packed(value);
    } else {
        for (uint c = 0u; c < count; ++c) target[c] = value[c];
    }
}
// Stores the first `count` (1 to 4 or more) of four neighbouring results.
static inline void tile_store(device uchar* dst, uint at, float4 value, uint count) {
    if (tile_target == SM_TILE_F64) {
        uint4 low, high;
        tile_widen(value, low, high);
        device uint2* target = (device uint2*)dst + at;
        if (count >= 4u) {
            *(device packed_uint4*)target = packed_uint4(low.x, high.x, low.y, high.y);
            *(device packed_uint4*)(target + 2) = packed_uint4(low.z, high.z, low.w, high.w);
        } else {
            for (uint c = 0u; c < count; ++c) target[c] = uint2(low[c], high[c]);
        }
    } else if (tile_target == SM_TILE_U8) {
        tile_put<packed_uchar4, uchar>(dst, at, uchar4(tile_small_unsigned(value) & 0xFF), count);
    } else if (tile_target == SM_TILE_I8) {
        tile_put<packed_char4, char>(dst, at, as_type<char4>(uchar4(tile_int32(value) & 0xFF)), count);
    } else if (tile_target == SM_TILE_U16) {
        tile_put<packed_ushort4, ushort>(dst, at, ushort4(tile_small_unsigned(value) & 0xFFFF), count);
    } else if (tile_target == SM_TILE_I16) {
        tile_put<packed_short4, short>(dst, at, as_type<short4>(ushort4(tile_int32(value) & 0xFFFF)), count);
    } else if (tile_target == SM_TILE_U32) {
        tile_put<packed_uint4, uint>(dst, at, tile_uint32(value), count);
    } else if (tile_target == SM_TILE_I32) {
        tile_put<packed_int4, int>(dst, at, tile_int32(value), count);
    } else {
        tile_put<packed_float4, float>(dst, at, value, count);
    }
}

// The input position that extension position `at` of a line reads; -1 for the
// constant of mode 4. (sm_dense_extend of dense_correlate.metal.)
static inline int tile_extend(int at, int length, uint mode) {
    if (at >= 0 && at < length) return at;
    if (mode == 0u) return at < 0 ? 0 : length - 1; // nearest
    if (mode == 1u) {                               // wrap
        if (at >= -length && at < 0) return at + length;
        if (at >= length && at < 2 * length) return at - length;
        const int m = at % length;
        return m < 0 ? m + length : m;
    }
    if (mode == 2u) { // reflect
        if (at >= -length && at < 0) return -1 - at;
        if (at >= length && at < 2 * length) return 2 * length - 1 - at;
        const int period = 2 * length;
        int m = at % period;
        if (m < 0) m += period;
        return m < length ? m : period - 1 - m;
    }
    if (mode == 3u) { // mirror
        if (length == 1) return 0;
        if (at > -length && at < 0) return -at;
        if (at >= length && at <= 2 * length - 2) return 2 * length - 2 - at;
        const int period = 2 * length - 2;
        int m = at % period;
        if (m < 0) m += period;
        return m < length ? m : period - m;
    }
    return -1;
}

// The same for a column of an array whose pixels are `channels` columns wide.
static inline int tile_extend_column(int at, int width, uint mode, int channels) {
    if (channels == 1 || (at >= 0 && at < width)) return tile_extend(at, width, mode);
    const int pixel = at >= 0 ? at / channels : -((channels - 1 - at) / channels);
    const int found = tile_extend(pixel, width / channels, mode);
    return found < 0 ? -1 : (found - pixel) * channels + at;
}

// Copies the input under one chunk into the tile: tile_rows + chunk.rows - 1
// rows of p.pitch vectors, shared out over the threads.
static inline void tile_fill(constant SMDenseTileParams& p, SMDenseTileChunk chunk, device const uchar* src,
                             threadgroup float4* tile, int3 origin, uint thread_index) {
    const int height = int(p.in_shape[1]), width = int(p.in_shape[2]);
    const uint rows = p.tile_rows + chunk.rows - 1u, threads = p.tile_rows * p.tile_vectors;
    const int plane = tile_extend(origin.z + chunk.plane, int(p.in_shape[0]), p.mode[0]);
    const int top = origin.y + chunk.row, left = origin.x + p.column;
    const bool inside = plane >= 0 && top >= 0 && top + int(rows) <= height && left >= 0 &&
                        left + int(4u * p.pitch) <= width;
    for (uint k = thread_index; k < rows * p.pitch; k += threads) {
        const uint r = k / p.pitch;
        const int x = left + int(4u * (k - r * p.pitch));
        int y = top + int(r);
        float4 value = p.cval;
        if (inside) {
            value = tile_load4(src, (plane * height + y) * width + x);
        } else if (plane >= 0) {
            y = tile_extend(y, height, p.mode[1]);
            if (y >= 0) {
                const int line = (plane * height + y) * width;
                if (x >= 0 && x + 4 <= width) {
                    value = tile_load4(src, line + x);
                } else {
                    for (int c = 0; c < 4; ++c) {
                        const int q = tile_extend_column(x + c, width, p.mode[2], int(p.channels));
                        if (q >= 0) value[c] = tile_load(src, line + q);
                    }
                }
            }
        }
        tile[k] = value;
    }
}

template <uint vectors>
kernel void sm_dense_tile(constant SMDenseTileParams& p [[buffer(0)]], device const uchar* src [[buffer(1)]],
                          device uchar* dst [[buffer(2)]], constant SMDenseTileChunk* chunks [[buffer(3)]],
                          constant float* taps [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
                          uint3 thread_position [[thread_position_in_threadgroup]],
                          uint thread_index [[thread_index_in_threadgroup]]) {
    threadgroup float4 tile[vectors];
    const uint3 origin = uint3(4u * p.tile_vectors * group.x, p.first_row + p.tile_rows * group.y,
                               p.first_plane + group.z);
    threadgroup const float4* own = tile + thread_position.y * p.pitch + thread_position.x;
    const uint fours = p.columns / 4u, rest = p.columns % 4u;
    float4 sum = -0.0f; // fma(a, b, -0) is a * b, to the sign of a zero
    for (uint i = 0u; i < p.chunks; ++i) {
        const SMDenseTileChunk chunk = chunks[i];
        if (i != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        tile_fill(p, chunk, src, tile, int3(origin), thread_index);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tile_sparse) {
            constant SMDenseTileTap* list = (constant SMDenseTileTap*)taps;
            const uint end = chunks[i + 1u].begin;
            for (uint t = chunk.begin; t < end; ++t) {
                const SMDenseTileTap tap = list[t];
                sum = fma(float4(*(threadgroup const packed_float4*)((threadgroup const float*)own + tap.offset)),
                          tap.weight, sum);
            }
            continue;
        }
        constant float* w = taps + chunk.begin;
        for (uint r = 0u; r < chunk.rows; ++r) {
            threadgroup const float4* line = own + r * p.pitch;
            float4 a = line[0];
            for (uint c = 1u; c <= fours; ++c) {
                const float4 b = line[c], q = float4(*(constant packed_float4*)w);
                sum = fma(a, q.x, sum);
                sum = fma(float4(a.yzw, b.x), q.y, sum);
                sum = fma(float4(a.zw, b.xy), q.z, sum);
                sum = fma(float4(a.w, b.xyz), q.w, sum);
                a = b;
                w += 4;
            }
            if (rest > 0u) {
                sum = fma(a, w[0], sum);
                if (rest > 1u) {
                    const float4 b = line[fours + 1u];
                    sum = fma(float4(a.yzw, b.x), w[1], sum);
                    if (rest > 2u) sum = fma(float4(a.zw, b.xy), w[2], sum);
                }
                w += rest;
            }
        }
    }
    const uint x = origin.x + 4u * thread_position.x, y = origin.y + thread_position.y;
    if (x >= p.out_shape[2] || y >= p.out_shape[1]) return;
    tile_store(dst, (origin.z * p.out_shape[1] + y) * p.out_shape[2] + x, sum, p.out_shape[2] - x);
}

template [[host_name("sm_dense_tile_small")]] kernel void sm_dense_tile<SM_TILE_SMALL>(
    constant SMDenseTileParams&, device const uchar*, device uchar*, constant SMDenseTileChunk*, constant float*,
    uint3, uint3, uint);
template [[host_name("sm_dense_tile_large")]] kernel void sm_dense_tile<SM_TILE_LARGE>(
    constant SMDenseTileParams&, device const uchar*, device uchar*, constant SMDenseTileChunk*, constant float*,
    uint3, uint3, uint);

// One small complete window, compiled for its size. A thread computes 4 x 4
// outputs: it reads the rows under them once, as vectors, and keeps them and
// the weights in registers, so no tile is needed. Same arithmetic again.
//
// The shape of the row loop matters: with the loads behind a branch in each
// row they stay next to their use. Unrolled into one block they were all
// hoisted to its top, and windows from 9 x 9 up spilled and ran 2-6x slower.
kernel void sm_dense_block(constant SMDenseTileParams& p [[buffer(0)]], device const uchar* src [[buffer(1)]],
                           device uchar* dst [[buffer(2)]], constant SMDenseTileChunk* chunks [[buffer(3)]],
                           constant float* weights [[buffer(4)]], uint3 position [[thread_position_in_grid]]) {
    const uint x = 4u * position.x, y = p.first_row + 4u * position.y, z = p.first_plane + position.z;
    if (x >= p.out_shape[2] || y >= p.out_shape[1]) return;
    const int height = int(p.in_shape[1]), width = int(p.in_shape[2]);
    const int plane = tile_extend(int(z) + chunks[0].plane, int(p.in_shape[0]), p.mode[0]);
    const int top = int(y) + chunks[0].row, left = int(x) + p.column;
    const uint rows = block_rows + 3u, columns = block_columns + 3u, vectors = (columns + 3u) / 4u;
    const bool inside = plane >= 0 && top >= 0 && top + int(rows) <= height && left >= 0 &&
                        left + int(4u * vectors) <= width;
    int across[SM_BLOCK_MAX + 5] = {}; // input columns of a block at an edge
    if (!inside) {
        for (uint c = 0u; c < columns; ++c)
            across[c] = tile_extend_column(left + int(c), width, p.mode[2], int(p.channels));
    }
    float4 sum[4] = {-0.0f, -0.0f, -0.0f, -0.0f}; // as in sm_dense_tile
    for (uint r = 0u; r < rows; ++r) {
        float line[SM_BLOCK_MAX + 5];
        if (inside) {
            const int at = (plane * height + top + int(r)) * width + left;
            for (uint v = 0u; v < vectors; ++v) {
                const float4 four = tile_load4(src, at + int(4u * v));
                line[4u * v] = four.x;
                line[4u * v + 1u] = four.y;
                line[4u * v + 2u] = four.z;
                line[4u * v + 3u] = four.w;
            }
        } else {
            const int from = plane < 0 ? -1 : tile_extend(top + int(r), height, p.mode[1]);
            for (uint c = 0u; c < columns; ++c)
                line[c] = from < 0 || across[c] < 0 ? p.cval
                                                    : tile_load(src, (plane * height + from) * width + across[c]);
        }
        for (uint o = 0u; o < 4u; ++o) { // this row lies under window row r - o of output row o
            if (r < o || r - o >= block_rows) continue;
            for (uint c = 0u; c < block_columns; ++c)
                sum[o] = fma(float4(line[c], line[c + 1u], line[c + 2u], line[c + 3u]),
                             weights[(r - o) * block_columns + c], sum[o]);
        }
    }
    for (uint o = 0u; o < 4u && y + o < p.out_shape[1]; ++o)
        tile_store(dst, (z * p.out_shape[1] + y + o) * p.out_shape[2] + x, sum[o], p.out_shape[2] - x);
}

// =================================================================================================
// Strict bit-exact 2-D dense correlation kernels:
//   - sm_dense_strict_df + sm_dense_strict_fixup: verified Double-Float + zero-sync exact FP64 fixup
//     for float32 / uint8 / int8 / uint16 / int16 (100% bit-identical to SciPy _NI_Correlate).
//   - sm_dense_strict_fp64: branchless exact IEEE-754 binary64 (uint2) for float64 strict.
// =================================================================================================
namespace {
struct DDF {
    float hi;
    float lo;
};
inline DDF ddf_two_sum(float a, float b) {
    const float s = a + b;
    const float bb = s - a;
    return DDF{s, (a - (s - bb)) + (b - bb)};
}
inline DDF ddf_add_norenorm(DDF acc, DDF m) {
    const float s = acc.hi + m.hi;
    const float bb = s - acc.hi;
    const float e = (acc.hi - (s - bb)) + (m.hi - bb);
    return DDF{s, (e + acc.lo) + m.lo};
}
inline DDF ddf_renorm(DDF a) {
    const float hi = a.hi + a.lo;
    return DDF{hi, a.lo - (hi - a.hi)};
}
inline DDF ddf_mul_f(float x, float wh, float wl) {
    const float p = x * wh;
    return DDF{p, fma(x, wh, -p) + x * wl};
}
inline bool ddf_f32_safe(DDF s, float slack) {
    const uint bits = as_type<uint>(s.hi);
    const uint abits = bits & 0x7FFFFFFFu;
    if (abits < 0x0D800000u || abits > 0x7B800000u) return false;
    const float ulp = as_type<float>((abits & 0x7F800000u) - (23u << 23));
    const float hi_bound = 0.5f * ulp;
    const float lo_bound = ((abits & 0x007FFFFFu) == 0u) ? (0.25f * ulp) : hi_bound;
    const float signed_lo = ((bits & 0x80000000u) != 0u) ? -s.lo : s.lo;
    const float margin = slack * 1.02f;
    return (hi_bound - signed_lo > margin) && (lo_bound + signed_lo > margin);
}
inline bool ddf_int_safe(DDF s, float slack, thread int& out_i32) {
    if (!isfinite(s.hi) || !isfinite(s.lo) || fabs(s.hi) >= 8388608.0f) return false;
    const float t = trunc(s.hi);
    const float rem = (s.hi - t) + s.lo;
    const float margin = slack * 1.02f;
    out_i32 = int(t);
    if (t == 0.0f) return fabs(rem) < 1.0f - margin;
    if (t > 0.0f) return rem > margin && rem < 1.0f - margin;
    return rem < -margin && rem > -1.0f + margin;
}
inline void ddf_store_int(device uchar* p, uint at, int iv) {
    if (tile_target == SM_TILE_U8) p[at] = uchar(iv & 0xFF);
    else if (tile_target == SM_TILE_I8) ((device char*)p)[at] = char(iv & 0xFF);
    else if (tile_target == SM_TILE_U16) ((device ushort*)p)[at] = ushort(iv & 0xFFFF);
    else if (tile_target == SM_TILE_I16) ((device short*)p)[at] = short(iv & 0xFFFF);
}
inline uint2 df_widen_f32(float value) {
    const uint bits = as_type<uint>(value), magnitude = bits & 0x7FFFFFFFu, sign = bits & 0x80000000u;
    if (magnitude < 0x00800000u) {
        if (magnitude == 0u) return uint2(0u, sign);
        const uint top = 31u - clz(magnitude);
        const uint fraction = (magnitude << (23u - top)) & 0x007FFFFFu;
        return uint2(fraction << 29, sign | ((874u + top) << 20) | (fraction >> 3));
    }
    uint high = (magnitude >> 3) + 0x38000000u;
    if (magnitude >= 0x7F800000u) high = 0x7FF00000u | ((magnitude & 0x007FFFFFu) >> 3) | (magnitude > 0x7F800000u ? 0x00080000u : 0u);
    return uint2(bits << 29, sign | high);
}
inline uint2 df_check_fp64(uint2 v, thread uint& bad) {
    const uint ev = (v.y >> 20) & 0x7FFu;
    const bool sub = (ev == 0u) && (((v.y & 0xFFFFFu) | v.x) != 0u);
    bad |= uint(sub || ev == 0x7FFu);
    return v;
}
inline uint2 df_fp64_add_zero(uint2 a, uint2 b) {
    return uint2(0u, (a.y & b.y) & 0x80000000u);
}
inline uint2 df_fp64_fma_bl(uint2 a, SMDenseStrictW64Tap w, uint2 c, thread uint& bad) {
    const uint psign = (a.y & 0x80000000u) ^ w.sign;
    const uint ea = (a.y >> 20) & 0x7FFu;
    if (ea == 0u || w.exp == 0) {
        const uint ec = (c.y >> 20) & 0x7FFu;
        return ec == 0u ? df_fp64_add_zero(uint2(0u, psign), c) : c;
    }
    const uint ah = (a.y & 0xFFFFFu) | 0x100000u, al = a.x;
    const uint p0_lo = al * w.ml, p0_hi = mulhi(al, w.ml);
    const uint p1_lo = ah * w.ml, p1_hi = mulhi(ah, w.ml);
    const uint p2_lo = al * w.mh, p2_hi = mulhi(al, w.mh);
    const uint p3_lo = ah * w.mh, p3_hi = mulhi(ah, w.mh);
    uint mid_lo = p0_hi + p1_lo; uint c1 = uint(mid_lo < p0_hi);
    mid_lo += p2_lo; c1 += uint(mid_lo < p2_lo);
    uint top_lo = p1_hi + p2_hi; uint c2 = uint(top_lo < p1_hi);
    top_lo += p3_lo; c2 += uint(top_lo < p3_lo);
    top_lo += c1; c2 += uint(top_lo < c1);
    const uint top_hi = p3_hi + c2;
    int pexp = int(ea) + w.exp - 1023;
    ulong phi = (ulong(top_hi) << 32) | ulong(top_lo);
    ulong plo = (ulong(mid_lo) << 32) | ulong(p0_lo);
    if ((top_hi & 0x200u) != 0u) {
        pexp += 1;
        phi = (phi << 21) | (plo >> 43);
        plo <<= 21;
    } else {
        phi = (phi << 22) | (plo >> 42);
        plo <<= 22;
    }
    const uint ec = (c.y >> 20) & 0x7FFu;
    const uint csign = c.y & 0x80000000u;
    const ulong chi = ec == 0u ? 0ULL : ((((ulong(c.y & 0xFFFFFu) | 0x100000ULL) << 32) | ulong(c.x)) << 10);
    const int cexp = ec == 0u ? (pexp - 200) : int(ec);
    const bool p_gt = (ec == 0u) || (pexp > cexp) || (pexp == cexp && (phi > chi || (phi == chi && plo > 0ULL)));
    const ulong ahi = p_gt ? phi : chi, alo = p_gt ? plo : 0ULL;
    ulong bhi = p_gt ? chi : phi, blo = p_gt ? 0ULL : plo;
    int aexp = p_gt ? pexp : cexp;
    const uint diff = uint(p_gt ? (pexp - cexp) : (cexp - pexp));
    const uint asign = p_gt ? psign : csign;
    const bool ge64 = diff >= 64u, ge127 = diff >= 127u;
    const uint s64 = diff & 63u, inv64 = (64u - s64) & 63u;
    const bool snz = s64 != 0u;
    const ulong blo_lt = select(blo, (blo >> s64) | (bhi << inv64) | ulong((blo << inv64) != 0ULL), snz);
    const ulong bhi_lt = bhi >> s64;
    const ulong lost_ge = blo | select(0ULL, bhi << inv64, snz);
    const ulong blo_ge = (bhi >> s64) | ulong(lost_ge != 0ULL);
    const ulong blo_s = select(select(blo_lt, blo_ge, ge64), ulong((bhi | blo) != 0ULL), ge127);
    const ulong bhi_s = select(select(bhi_lt, 0ULL, ge64), 0ULL, ge127);
    bhi = select(bhi_s, 0ULL, ec == 0u);
    blo = select(blo_s, 0ULL, ec == 0u);

    const bool diff_sign = (psign != csign) && (ec != 0u);
    const ulong b_lo = select(blo, ~blo, diff_sign);
    const ulong b_hi = select(bhi, ~bhi, diff_sign);
    const ulong s0 = alo + b_lo;
    const ulong rlo_raw = s0 + ulong(diff_sign);
    const ulong carry_lo = ulong(s0 < alo) + ulong(rlo_raw < s0);
    const ulong rhi_raw = ahi + b_hi + carry_lo;

    const bool zero_res = (rhi_raw | rlo_raw) == 0ULL;
    const bool ovf = !diff_sign && ((rhi_raw >> 63) != 0ULL);
    const bool rhi_zero = (rhi_raw == 0ULL);
    const uint lz_h = select(uint(clz(rhi_raw)) - 1u, 0u, ovf || rhi_zero);
    const uint lz_l = uint(clz(rlo_raw));
    const ulong rhi_ov = rhi_raw >> 1;
    const ulong rlo_ov = (rhi_raw << 63) | (rlo_raw >> 1) | (rlo_raw & 1ULL);
    const bool lz_nz = lz_h != 0u;
    const uint inv_lh = (64u - lz_h) & 63u;
    const ulong rhi_lh = select(rhi_raw, (rhi_raw << lz_h) | (rlo_raw >> inv_lh), lz_nz);
    const ulong rlo_lh = rlo_raw << lz_h;
    const ulong rhi_zl = (rlo_raw << (lz_l & 63u)) >> 1;
    const ulong rhi = select(select(rhi_lh, rhi_zl, rhi_zero), rhi_ov, ovf);
    const ulong rlo = select(select(rlo_lh, 0ULL, rhi_zero), rlo_ov, ovf);
    aexp += select(select(-int(lz_h), -(int(lz_l) + 63), rhi_zero), 1, ovf);

    bad |= uint(!zero_res && (aexp <= 0 || aexp >= 0x7FE));
    const ulong q = rhi >> 10;
    const ulong rb = (rhi >> 9) & 1ULL;
    const ulong st = ulong(((rhi & 0x1FFULL) | rlo) != 0ULL);
    const ulong mant = q + (rb & (st | (q & 1ULL)));
    const uint2 res = uint2(uint(mant), asign | ((uint(aexp - 1) << 20) + uint(mant >> 32)));
    return select(res, uint2(0u, 0u), zero_res);
}
inline float df_fp64_to_f32(uint2 d, thread uint& bad) {
    const uint sign = d.y & 0x80000000u;
    const int exp = int((d.y >> 20) & 0x7FFu);
    if (exp == 0) return as_type<float>(sign);
    if (exp == 0x7FF) { bad = 1u; return 0.0f; }
    const int fexp = exp - 896;
    if (fexp <= 0 || fexp >= 255) { bad = 1u; return 0.0f; }
    const uint frac23 = ((d.y & 0xFFFFFu) << 3) | (d.x >> 29);
    const uint rem29 = d.x & 0x1FFFFFFFu;
    const uint rb = (rem29 >> 28) & 1u;
    const uint st = uint((rem29 & 0x0FFFFFFFu) != 0u);
    const uint inc = rb & (st | (frac23 & 1u));
    const uint res = sign | ((uint(fexp) << 23) + frac23 + inc);
    if (((res >> 23) & 0xFFu) == 0xFFu) { bad = 1u; return 0.0f; }
    return as_type<float>(res);
}
inline int df_fp64_to_i32(uint2 d, thread uint& bad) {
    const int exp = int((d.y >> 20) & 0x7FFu) - 1023;
    if (exp < 0) return 0;
    if (exp >= 30) { bad = 1u; return 0; }
    const ulong m = ((ulong(d.y & 0xFFFFFu) | 0x100000ULL) << 32) | ulong(d.x);
    const int mag = int(m >> uint(52 - exp));
    return (d.y & 0x80000000u) != 0u ? -mag : mag;
}
} // namespace

// Strict Engine A (2-D dense DF): TG (32, 8) -> 64 cols x 8 rows (2 cols/thread).
// Low static TG (4608 B for win<=9x9 -> 6+ TGs/core; 7040 B for win<=15x17 -> 4 TGs/core)
// and only 2 DF accumulators/thread for zero register spills.
template<uint TG_H, uint TG_W>
inline void dense_strict_df_impl(constant SMDenseStrictParams& p,
                                 device const uchar* src,
                                 device uchar* dst,
                                 constant SMDenseStrictDFTap* taps,
                                 device atomic_uint* fixup_hdr,
                                 device uint2* fixup_coords,
                                 threadgroup float* tg,
                                 threadgroup float* w_peaks,
                                 threadgroup uint* w_bads,
                                 uint3 group,
                                 uint3 lid) {
    constexpr uint TILE_W = 64u, TILE_H = 8u;

    const uint tx = lid.x, ty = lid.y;
    const uint x_base = group.x * TILE_W;
    const uint y_base = p.first_row + group.y * TILE_H;
    const uint tile_w_here = x_base < p.out_w ? min(TILE_W, p.out_w - x_base) : 0u;
    const uint tile_h_here = y_base < p.end_row ? min(TILE_H, p.end_row - y_base) : 0u;
    const uint tg_w = tile_w_here + p.win_w - 1u;
    const uint tg_h = tile_h_here + p.win_h - 1u;
    const int top = int(y_base) + p.start_y;
    const int left = int(x_base) + p.start_x;
    const int in_h = int(p.in_h), in_w = int(p.in_w);
    const bool all_inside = top >= 0 && top + int(tg_h) <= in_h && left >= 0 && left + int(tg_w) <= in_w;

    float lmax = 0.0f;
    uint lbad = 0u;
    if (tile_w_here > 0u && tile_h_here > 0u) {
        if (all_inside) {
            for (uint ly = ty; ly < tg_h; ly += 8u) {
                const int row_off = (top + int(ly)) * in_w + left;
                for (uint lx = tx; lx < tg_w; lx += 32u) {
                    const float v = tile_load(src, row_off + int(lx));
                    tg[ly * TG_W + lx] = v;
                    lmax = fmax(lmax, fabs(v));
                    lbad |= uint(!isfinite(v));
                }
            }
        } else {
            for (uint ly = ty; ly < tg_h; ly += 8u) {
                const int ry = tile_extend(top + int(ly), in_h, p.mode_y);
                for (uint lx = tx; lx < tg_w; lx += 32u) {
                    float v = p.cval_hi;
                    if (ry >= 0) {
                        const int rx = tile_extend(left + int(lx), in_w, p.mode_x);
                        if (rx >= 0) v = tile_load(src, ry * in_w + rx);
                    }
                    tg[ly * TG_W + lx] = v;
                    lmax = fmax(lmax, fabs(v));
                    lbad |= uint(!isfinite(v));
                }
            }
        }
    }
    const float smax = simd_max(lmax);
    const uint sbad = simd_or(lbad);
    if (tx == 0u) { w_peaks[ty] = smax; w_bads[ty] = sbad; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float peak = p.cval_mag;
    uint tile_bad = 0u;
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) { peak = fmax(peak, w_peaks[r]); tile_bad |= w_bads[r]; }
    const bool tile_ok = (tile_bad == 0u) && (peak <= 1e14f) && (peak * p.norm <= 1e14f);
    if (tile_w_here == 0u || tile_h_here == 0u) return;
    if (!tile_ok) {
        if (tx == 0u && ty == 0u) atomic_store_explicit(fixup_hdr + 1u, 1u, memory_order_relaxed);
        return;
    }
    const uint oy = y_base + ty;
    if (oy >= p.end_row) return;

    DDF s0 = {0.0f, 0.0f};
    DDF s1 = {0.0f, 0.0f};
    const uint nt = p.num_taps;
    for (uint t = 0u; t < nt; ++t) {
        const SMDenseStrictDFTap tp = taps[t];
        const uint base = (ty + uint(tp.dy)) * TG_W + uint(tp.dx) + tx;
        s0 = ddf_add_norenorm(s0, ddf_mul_f(tg[base], tp.w_hi, tp.w_lo));
        s1 = ddf_add_norenorm(s1, ddf_mul_f(tg[base + 32u], tp.w_hi, tp.w_lo));
        if ((t & 7u) == 7u) {
            s0 = ddf_renorm(s0);
            s1 = ddf_renorm(s1);
        }
    }
    const float slack = p.slack_coeff * peak + p.slack_floor;
    const uint out_row = oy * p.out_w;
    const DDF sums[2] = {ddf_two_sum(s0.hi, s0.lo), ddf_two_sum(s1.hi, s1.lo)};
#pragma unroll
    for (uint m = 0u; m < 2u; ++m) {
        const uint ox = x_base + tx + 32u * m;
        if (ox < p.out_w) {
            const DDF s = sums[m];
            bool ok = false;
            if (tile_target == SM_TILE_F32) {
                ((device float*)dst)[out_row + ox] = s.hi;
                ok = ddf_f32_safe(s, slack);
            } else {
                int iv = 0;
                ok = ddf_int_safe(s, slack, iv);
                ddf_store_int(dst, out_row + ox, iv);
            }
            if (!ok) {
                const uint idx = atomic_fetch_add_explicit(fixup_hdr, 1u, memory_order_relaxed);
                if (idx < p.max_fixups) fixup_coords[idx] = uint2(oy, ox);
                else atomic_store_explicit(fixup_hdr + 1u, 1u, memory_order_relaxed);
            }
        }
    }
}

kernel void sm_dense_strict_df(constant SMDenseStrictParams& p [[buffer(0)]],
                               device const uchar* src [[buffer(1)]],
                               device uchar* dst [[buffer(2)]],
                               constant SMDenseStrictDFTap* taps [[buffer(3)]],
                               device atomic_uint* fixup_hdr [[buffer(4)]],
                               device uint2* fixup_coords [[buffer(5)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float tg[16u * 72u];
    threadgroup float w_peaks[8u];
    threadgroup uint w_bads[8u];
    dense_strict_df_impl<16u, 72u>(p, src, dst, taps, fixup_hdr, fixup_coords, tg, w_peaks, w_bads, group, lid);
}

kernel void sm_dense_strict_df_wide(constant SMDenseStrictParams& p [[buffer(0)]],
                                    device const uchar* src [[buffer(1)]],
                                    device uchar* dst [[buffer(2)]],
                                    constant SMDenseStrictDFTap* taps [[buffer(3)]],
                                    device atomic_uint* fixup_hdr [[buffer(4)]],
                                    device uint2* fixup_coords [[buffer(5)]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float tg[22u * 80u];
    threadgroup float w_peaks[8u];
    threadgroup uint w_bads[8u];
    dense_strict_df_impl<22u, 80u>(p, src, dst, taps, fixup_hdr, fixup_coords, tg, w_peaks, w_bads, group, lid);
}

// Zero-sync exact IEEE-754 binary64 fixup for sm_dense_strict_df (dispatched across all 64 GPU cores).
kernel void sm_dense_strict_fixup(constant SMDenseStrictParams& p [[buffer(0)]],
                                  device const uchar* src [[buffer(1)]],
                                  device uchar* dst [[buffer(2)]],
                                  constant SMDenseStrictW64Tap* taps [[buffer(3)]],
                                  device atomic_uint* fixup_hdr [[buffer(4)]],
                                  device const uint2* fixup_coords [[buffer(5)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint grid_size [[threads_per_grid]]) {
    const uint ovf = atomic_load_explicit(fixup_hdr + 1u, memory_order_relaxed);
    const uint count = atomic_load_explicit(fixup_hdr, memory_order_relaxed);
    if (ovf != 0u || count == 0u) return;
    const uint n_items = min(count, p.max_fixups);
    const int in_h = int(p.in_h), in_w = int(p.in_w);
    const uint2 cval_u2 = uint2(p.cval_bits[0], p.cval_bits[1]);
    for (uint i = gid; i < n_items; i += grid_size) {
        const uint2 c = fixup_coords[i];
        const int oy = int(c.x), ox = int(c.y);
        uint2 acc = uint2(0u, 0u);
        uint bad = 0u;
        for (uint t = 0u; t < p.num_taps; ++t) {
            const SMDenseStrictW64Tap tp = taps[t];
            const int ry = tile_extend(oy + tp.coord_y, in_h, p.mode_y);
            const int rx = ry >= 0 ? tile_extend(ox + tp.coord_x, in_w, p.mode_x) : -1;
            const uint2 s = (ry >= 0 && rx >= 0) ? df_check_fp64(df_widen_f32(tile_load(src, ry * in_w + rx)), bad) : cval_u2;
            acc = df_fp64_fma_bl(s, tp, acc, bad);
        }
        const uint out_idx = c.x * p.out_w + c.y;
        if (tile_target == SM_TILE_F32) {
            const float fv = df_fp64_to_f32(acc, bad);
            if (!bad) ((device float*)dst)[out_idx] = fv;
        } else {
            const int iv = df_fp64_to_i32(acc, bad);
            if (!bad) ddf_store_int(dst, out_idx, iv);
        }
        if (bad != 0u) atomic_store_explicit(fixup_hdr + 1u, 1u, memory_order_relaxed);
    }
}

// Strict Engine B (2-D dense exact IEEE-754 binary64): TG (32, 8) -> 32 cols x 8 rows (1 pixel/thread).
// Static TG = 22 * 48 * 8 = 8448 B <= 16 KiB (covers win_h <= 15, win_w <= 17).
kernel void sm_dense_strict_fp64(constant SMDenseStrictParams& p [[buffer(0)]],
                                 device const uint2* src [[buffer(1)]],
                                 device uint2* dst [[buffer(2)]],
                                 constant SMDenseStrictW64Tap* taps [[buffer(3)]],
                                 device atomic_uint* fixup_hdr [[buffer(4)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint3 lid [[thread_position_in_threadgroup]]) {
    constexpr uint TILE_W = 32u, TILE_H = 8u, TG_H = 22u, TG_W = 48u;
    threadgroup uint2 tg[TG_H * TG_W];
    const uint tx = lid.x, ty = lid.y;
    const uint x_base = group.x * TILE_W;
    const uint y_base = p.first_row + group.y * TILE_H;
    const uint tile_w_here = x_base < p.out_w ? min(TILE_W, p.out_w - x_base) : 0u;
    const uint tile_h_here = y_base < p.end_row ? min(TILE_H, p.end_row - y_base) : 0u;
    const uint tg_w = tile_w_here + p.win_w - 1u;
    const uint tg_h = tile_h_here + p.win_h - 1u;
    const int top = int(y_base) + p.start_y;
    const int left = int(x_base) + p.start_x;
    const int in_h = int(p.in_h), in_w = int(p.in_w);
    const bool all_inside = top >= 0 && top + int(tg_h) <= in_h && left >= 0 && left + int(tg_w) <= in_w;
    const uint2 cval_u2 = uint2(p.cval_bits[0], p.cval_bits[1]);

    uint bad = 0u;
    if (tile_w_here > 0u && tile_h_here > 0u) {
        if (all_inside) {
            for (uint ly = ty; ly < tg_h; ly += 8u) {
                const int row_off = (top + int(ly)) * in_w + left;
                for (uint lx = tx; lx < tg_w; lx += 32u)
                    tg[ly * TG_W + lx] = df_check_fp64(src[row_off + int(lx)], bad);
            }
        } else {
            for (uint ly = ty; ly < tg_h; ly += 8u) {
                const int ry = tile_extend(top + int(ly), in_h, p.mode_y);
                for (uint lx = tx; lx < tg_w; lx += 32u) {
                    uint2 v = cval_u2;
                    if (ry >= 0) {
                        const int rx = tile_extend(left + int(lx), in_w, p.mode_x);
                        if (rx >= 0) v = src[ry * in_w + rx];
                    }
                    tg[ly * TG_W + lx] = df_check_fp64(v, bad);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint oy = y_base + ty, ox = x_base + tx;
    const bool valid = oy < p.end_row && ox < p.out_w;
    uint2 acc = uint2(0u, 0u);
    if (valid) {
        for (uint t = 0u; t < p.num_taps; ++t) {
            const SMDenseStrictW64Tap tp = taps[t];
            const uint ly = ty + uint(tp.coord_y - p.start_y);
            const uint lx = tx + uint(tp.coord_x - p.start_x);
            acc = df_fp64_fma_bl(tg[ly * TG_W + lx], tp, acc, bad);
        }
    }
    if (simd_or(bad) != 0u) {
        if (tx == 0u) atomic_store_explicit(fixup_hdr + 1u, 1u, memory_order_relaxed);
        return;
    }
    if (valid) dst[oy * p.out_w + ox] = acc;
}
