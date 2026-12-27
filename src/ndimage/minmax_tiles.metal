// Tiled sliding minimum / maximum (contract in minmax_tiles_kernels.h).
#include <metal_stdlib>
#include "minmax_tiles_kernels.h"
using namespace metal;

constant uint tiles_op [[function_constant(0)]];
constant uint tiles_combine [[function_constant(1)]];
constant bool tiles_wide [[function_constant(2)]];
constant bool tiles_cval [[function_constant(3)]];
constant bool tiles_min = tiles_op != SM_NDIMAGE_TILES_MAX;
constant bool tiles_max = tiles_op != SM_NDIMAGE_TILES_MIN;

namespace {
// The position in [0, length) that an extended position repeats. The host keeps
// windows no longer than the line, so one reflection (or turn) is enough and
// this needs no branch and no division; the row loops below depend on that.
// Positions no output needs are clamped to the line.
struct Extension {
    int length, slope, below, above;
    Extension(uint n, uint mode) : length(int(n)) {
        slope = mode == 2u || mode == 3u ? -1 : 1;
        below = mode == 1u ? length : mode == 2u ? -1 : 0;
        above = mode == 1u ? -length : mode == 2u ? 2 * length - 1 : mode == 3u ? 2 * length - 2 : 0;
    }
    int at(int pos) const thread {
        const int folded = slope * pos + (pos < 0 ? below : above);
        return clamp(pos < 0 || pos >= length ? folded : pos, 0, length - 1);
    }
    bool off(int pos) const thread { return pos < 0 || pos >= length; }
};

// `a` precedes `b` in the window: it stays unless b is strictly better, and a
// NaN b never is.
template <bool Max, typename A> inline A pick(A a, A b) { return select(a, b, Max ? b > a : b < a); }

// A NaN that is not the window's first element is ignored.
template <bool Max> inline float ignore_nan(float v) { return isnan(v) ? (Max ? -INFINITY : INFINITY) : v; }
template <bool Max> inline ushort ignore_nan(ushort v) { return v; }
template <bool Max> inline short ignore_nan(short v) { return v; }
inline bool is_nan(float v) { return isnan(v); }
inline bool is_nan(ushort) { return false; }
inline bool is_nan(short) { return false; }
template <bool Max> inline float never(float) { return Max ? -INFINITY : INFINITY; }
template <bool Max> inline ushort never(ushort) { return Max ? 0 : 0xFFFF; }
template <bool Max> inline short never(short) { return Max ? short(-0x8000) : short(0x7FFF); }

inline float cval_as(constant SMNdimageTilesParams& p, float) { return p.cval; }
inline ushort cval_as(constant SMNdimageTilesParams& p, ushort) { return ushort(p.integer_cval); }
inline short cval_as(constant SMNdimageTilesParams& p, short) { return short(p.integer_cval); }

// The bits of double(as_type<float>(b)).
inline ulong widen(uint b) {
    const uint sign = b & 0x80000000u;
    const uint e = (b >> 23) & 0xFFu;
    uint m = b & 0x007FFFFFu;
    uint hi;
    if (e == 0xFFu) {
        hi = sign | 0x7FF00000u | (m != 0u ? 0x00080000u : 0u) | (m >> 3);
    } else if (e == 0u) {
        if (m == 0u) return ulong(sign) << 32;
        const uint s = clz(m) - 8u;
        m = (m << s) & 0x007FFFFFu;
        hi = sign | ((897u - s) << 20) | (m >> 3);
    } else {
        hi = sign | ((e + 896u) << 20) | (m >> 3);
    }
    return (ulong(hi) << 32) | ulong(m << 29);
}
template <typename S> inline void store(device S* dst, uint at, float v) {
    if (tiles_wide) reinterpret_cast<device ulong*>(dst)[at] = widen(as_type<uint>(v));
    else reinterpret_cast<device float*>(dst)[at] = v;
}
template <typename S> inline void store(device S* dst, uint at, ushort v) { dst[at] = S(v); }
template <typename S> inline void store(device S* dst, uint at, short v) { dst[at] = S(v); }

// Stores what tiles_combine makes of a window's minimum and maximum (the same
// value twice when only one is computed) and the operands at that element.
template <typename S, typename A>
inline void finish(device S* dst, device const S* operand_a, device const S* operand_b, uint at, A v, A hi) {
    if (tiles_combine == SM_NDIMAGE_TILES_V_MINUS_A) v = v - A(operand_a[at]);
    else if (tiles_combine == SM_NDIMAGE_TILES_A_MINUS_V) v = A(operand_a[at]) - v;
    else if (tiles_combine == SM_NDIMAGE_TILES_LAPLACE) v = ((A(operand_a[at]) + v) - A(operand_b[at])) - A(operand_b[at]);
    else if (tiles_combine == SM_NDIMAGE_TILES_RANGE) v = hi - v;
    else if (tiles_combine == SM_NDIMAGE_TILES_RANGE_LAPLACE) v = ((hi + v) - A(operand_a[at])) - A(operand_a[at]);
    store(dst, at, v);
}

// v[r][c] covers window columns [0, have): widens that to [0, size). Lane l of
// register c is column l + 32 c, and columns beyond the last register are
// unknown, so the last size - 1 columns end up meaningless.
template <bool Max, typename A, uint N, uint C>
inline void widen_window(thread A (&v)[N][C], uint size, uint lane) {
    for (uint have = 1u; have < min(size, 32u);) {
        const uint step = min(have, size - have);
        const bool same = lane + step < 32u; // else the next register's lane
        for (uint r = 0; r < N; ++r) {
            A turned[C];
            for (uint c = 0; c < C; ++c) turned[c] = simd_shuffle_rotate_down(v[r][c], ushort(step));
            for (uint c = 0; c < C; ++c) v[r][c] = pick<Max>(v[r][c], same || c + 1u == C ? turned[c] : turned[c + 1u]);
        }
        have += step;
    }
    if (size <= 32u) return;
    // [0, 32) is covered: further doublings move whole registers.
    uint have = 32u;
    if (size >= 64u) {
        for (uint r = 0; r < N; ++r)
            for (uint c = 0; c + 1u < C; ++c) v[r][c] = pick<Max>(v[r][c], v[r][c + 1u]);
        have = 64u;
    }
    if (C > 4u && size >= 128u) {
        for (uint r = 0; r < N; ++r)
            for (uint c = 0; c + 2u < C; ++c) v[r][c] = pick<Max>(v[r][c], v[r][c + 2u]);
        have = 128u;
    }
    if (C > 8u && size >= 256u) {
        for (uint r = 0; r < N; ++r)
            for (uint c = 0; c + 4u < C; ++c) v[r][c] = pick<Max>(v[r][c], v[r][c + 4u]);
        have = 256u;
    }
    const uint left = size - have;
    if (left == 0u) return;
    const uint turn = left & 31u;
    const bool same = lane + turn < 32u;
    for (uint r = 0; r < N; ++r) {
        A moved[C];
        for (uint c = 0; c < C; ++c) moved[c] = v[r][c];
        if (left & 32u) for (uint c = 0; c + 1u < C; ++c) moved[c] = moved[c + 1u];
        if (C > 4u && (left & 64u)) for (uint c = 0; c + 2u < C; ++c) moved[c] = moved[c + 2u];
        if (C > 8u && (left & 128u)) for (uint c = 0; c + 4u < C; ++c) moved[c] = moved[c + 4u];
        A turned[C];
        for (uint c = 0; c < C; ++c) turned[c] = simd_shuffle_rotate_down(moved[c], ushort(turn));
        for (uint c = 0; c < C; ++c) v[r][c] = pick<Max>(v[r][c], same || c + 1u == C ? turned[c] : turned[c + 1u]);
    }
}
} // namespace

template <typename S, typename A, uint N, uint C>
kernel void sm_ndimage_minmax_tiles(constant SMNdimageTilesParams& p [[buffer(0)]],
                                    device const S* source [[buffer(1)]],
                                    device const S* operand_a [[buffer(2)]],
                                    device const S* operand_b [[buffer(3)]],
                                    device S* dst [[buffer(4)]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint high [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint x0 = group.x * p.out_columns;
    const uint y0 = p.first_row + (group.y * p.groups_high + high) * N;
    if (x0 >= p.width || y0 >= p.end_row) return;
    const uint slice = (p.first_slice + group.z) * p.height * p.width;
    device const S* src = source + slice;
    const uint size_y = p.size_y, size_x = p.size_x;
    const A cval = cval_as(p, A(0));

    // The array column of every lane and register, the same for all rows.
    uint column[C];
    bool off[C];
    {
        const Extension along(p.width, p.mode_x);
        for (uint c = 0; c < C; ++c) {
            const int x = int(x0 + lane + 32u * c) - int(p.before_x);
            column[c] = uint(along.at(x));
            off[c] = tiles_cval && p.mode_x == 4u && along.off(x);
        }
    }
    const Extension down(p.height, p.mode_y);
    const int top = int(y0) - int(p.before_y);
#define SM_TILES_ROW(j)                                                                                  \
    const int row_ = top + int(j);                                                                       \
    const bool row_off = tiles_cval && p.mode_y == 4u && down.off(row_);                                 \
    device const S* row = src + uint(down.at(row_)) * p.width;
#define SM_TILES_AT(c) (tiles_cval ? select(A(row[column[c]]), cval, off[c] || row_off) : A(row[column[c]]))
#define SM_TILES_EACH for (uint c = 0; c < C; ++c)

    A first[N][C]; // window rows 0 ... N - 1: row r is the first of output row r's window
    for (uint r = 0; r < N; ++r) {
        SM_TILES_ROW(r)
        SM_TILES_EACH first[r][c] = SM_TILES_AT(c);
    }
    uint nan_rows[C]; // bit r: that first element is NaN, and so is the column's extremum
    SM_TILES_EACH {
        nan_rows[c] = 0u;
        for (uint r = 0; r < N; ++r) nan_rows[c] |= is_nan(first[r][c]) ? 1u << r : 0u;
    }

    A lo[N][C], hi[N][C];
    {
        // Rows N - 1 ... size_y - 1 are in every window; the rows before them
        // join from the bottom up, the rows after them from the top down.
        A lo_run[C], hi_run[C];
        SM_TILES_EACH {
            if (tiles_min) lo_run[c] = ignore_nan<false>(first[N - 1u][c]);
            if (tiles_max) hi_run[c] = ignore_nan<true>(first[N - 1u][c]);
        }
        for (uint j = N; j < size_y; ++j) {
            SM_TILES_ROW(j)
            SM_TILES_EACH {
                const A v = SM_TILES_AT(c);
                if (tiles_min) lo_run[c] = pick<false>(lo_run[c], v);
                if (tiles_max) hi_run[c] = pick<true>(hi_run[c], v);
            }
        }
        for (uint r = N; r-- > 0u;) SM_TILES_EACH {
            if (r + 1u < N) {
                if (tiles_min) lo_run[c] = pick<false>(ignore_nan<false>(first[r][c]), lo_run[c]);
                if (tiles_max) hi_run[c] = pick<true>(ignore_nan<true>(first[r][c]), hi_run[c]);
            }
            if (tiles_min) lo[r][c] = lo_run[c];
            if (tiles_max) hi[r][c] = hi_run[c];
        }
        A next[N][C];
        for (uint r = 1; r < N; ++r) {
            SM_TILES_ROW(size_y + r - 1u)
            SM_TILES_EACH next[r][c] = SM_TILES_AT(c);
        }
        for (uint r = 1; r < N; ++r) SM_TILES_EACH {
            if (tiles_min) {
                lo_run[c] = r == 1u ? ignore_nan<false>(next[r][c]) : pick<false>(lo_run[c], next[r][c]);
                lo[r][c] = pick<false>(lo[r][c], lo_run[c]);
            }
            if (tiles_max) {
                hi_run[c] = r == 1u ? ignore_nan<true>(next[r][c]) : pick<true>(hi_run[c], next[r][c]);
                hi[r][c] = pick<true>(hi[r][c], hi_run[c]);
            }
        }
    }

    if (size_x > 1u) {
        for (uint r = 0; r < N; ++r) SM_TILES_EACH {
            const bool drop = (nan_rows[c] >> r) & 1u; // never set for integers
            if (tiles_min) lo[r][c] = select(lo[r][c], never<false>(A(0)), drop);
            if (tiles_max) hi[r][c] = select(hi[r][c], never<true>(A(0)), drop);
        }
        if (tiles_min) widen_window<false>(lo, size_x, lane);
        if (tiles_max) widen_window<true>(hi, size_x, lane);
    }

    uint any_nan = 0u;
    for (uint r = 0; r < N; ++r) SM_TILES_EACH {
        const uint x = x0 + lane + 32u * c, y = y0 + r;
        if (lane + 32u * c >= p.out_columns || x >= p.width || y >= p.end_row) continue;
        finish(dst, operand_a, operand_b, slice + y * p.width + x, tiles_min ? lo[r][c] : hi[r][c], tiles_max ? hi[r][c] : lo[r][c]);
    }
    SM_TILES_EACH any_nan |= nan_rows[c];
    if (any_nan == 0u) return;
    // Windows that begin with a NaN give that NaN.
    for (uint r = 0; r < N; ++r) {
        SM_TILES_ROW(r)
        SM_TILES_EACH {
            const uint x = x0 + lane + 32u * c, y = y0 + r;
            if (((nan_rows[c] >> r) & 1u) == 0u || lane + 32u * c >= p.out_columns || x >= p.width || y >= p.end_row) continue;
            const A v = SM_TILES_AT(c);
            finish(dst, operand_a, operand_b, slice + y * p.width + x, v, v);
        }
    }
}

#define SM_TILES_KERNEL(tag, S, A, N, C)                                                                  \
    template [[host_name("sm_ndimage_minmax_" #tag "_" #N "x" #C)]] kernel void                           \
    sm_ndimage_minmax_tiles<S, A, N, C>(constant SMNdimageTilesParams&, device const S*, device const S*, \
                                        device const S*, device S*, uint3, uint, uint);
// The shapes minmax_tiles.cpp chooses from: long rows for windows along x only,
// tall single registers for windows along y only, compact tiles for both.
#define SM_TILES_SHAPES(tag, S, A)    \
    SM_TILES_KERNEL(tag, S, A, 1, 8)  \
    SM_TILES_KERNEL(tag, S, A, 1, 16) \
    SM_TILES_KERNEL(tag, S, A, 2, 4)  \
    SM_TILES_KERNEL(tag, S, A, 4, 4)  \
    SM_TILES_KERNEL(tag, S, A, 6, 2)  \
    SM_TILES_KERNEL(tag, S, A, 12, 1) \
    SM_TILES_KERNEL(tag, S, A, 20, 1)
SM_TILES_SHAPES(f32, float, float)
SM_TILES_SHAPES(u8, uchar, ushort)
SM_TILES_SHAPES(i8, char, short)
SM_TILES_SHAPES(u16, ushort, ushort)
SM_TILES_SHAPES(i16, short, short)
