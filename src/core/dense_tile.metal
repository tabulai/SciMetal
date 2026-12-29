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
