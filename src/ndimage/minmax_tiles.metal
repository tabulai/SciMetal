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
// NaN b never is. A NaN a would stay, so the kernels keep it out.
template <bool Max, typename A> inline A pick(A a, A b) { return select(a, b, Max ? b > a : b < a); }
// The same where a may be a NaN, which loses, and b is none.
template <bool Max, typename A> inline A pick_first(A a, A b) { return select(b, a, Max ? a >= b : a <= b); }

inline bool is_nan(float v) { return isnan(v); }
inline bool is_nan(ushort) { return false; }
inline bool is_nan(short) { return false; }
// Loses against every element, or ties.
template <bool Max> inline float never(float) { return Max ? -INFINITY : INFINITY; }
template <bool Max> inline ushort never(ushort) { return Max ? 0 : 0xFFFF; }
template <bool Max> inline short never(short) { return Max ? short(-0x8000) : short(0x7FFF); }
template <bool Max, typename A> inline A ignore_nan(A v) { return is_nan(v) ? never<Max>(v) : v; }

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

// Reads window row `j` (0 is the top row of the first window) of all C columns
// and runs `use` for each with the element in v. Rows are read in ascending
// order. Inside, where every row exists, stepping to the next one is a single
// addition per column; that is most of the array, and it is what keeps the
// address arithmetic from costing more than the comparisons.
#define SM_TILES_READ(j, use)                                                  \
    {                                                                          \
        bool row_off = false;                                                  \
        if (!Inside) {                                                         \
            const int row = top + int(j);                                      \
            const uint start = uint(down.at(row)) * p.width;                   \
            row_off = tiles_cval && p.mode_y == 4u && down.off(row);           \
            for (uint c = 0; c < C; ++c) at[c] = start + column[c];            \
        }                                                                      \
        for (uint c = 0; c < C; ++c) {                                         \
            A v = A(src[at[c]]);                                               \
            if (tiles_cval) v = select(v, cval, off[c] || row_off);            \
            use;                                                               \
            if (Inside) at[c] += p.width;                                      \
        }                                                                      \
    }

// Folds each column over the N windows of size_y rows, ignoring NaNs. Returns
// true on lanes that may have met one (or infinities of both signs) among the
// windows' first elements.
template <bool Inside, typename S, typename A, uint N, uint C>
inline bool fold_rows(constant SMNdimageTilesParams& p, device const S* src, thread const Extension& down, int top,
                      thread const uint (&column)[C], thread const bool (&off)[C], A cval, thread A (&lo)[N][C],
                      thread A (&hi)[N][C]) {
    uint at[C];
    if (Inside) for (uint c = 0; c < C; ++c) at[c] = uint(top) * p.width + column[c];
    A first[N][C];
    for (uint r = 0; r < N; ++r) SM_TILES_READ(r, first[r][c] = v)
    // Rows N - 1 ... size_y - 1 are in every window; the rows before them join
    // from the bottom up, the rows after them from the top down.
    A lo_run[C], hi_run[C];
    for (uint c = 0; c < C; ++c) {
        if (tiles_min) lo_run[c] = ignore_nan<false>(first[N - 1u][c]);
        if (tiles_max) hi_run[c] = ignore_nan<true>(first[N - 1u][c]);
    }
    for (uint j = N; j < p.size_y; ++j)
        SM_TILES_READ(j, { if (tiles_min) lo_run[c] = pick<false>(lo_run[c], v); if (tiles_max) hi_run[c] = pick<true>(hi_run[c], v); })
    A sum = A(0);
    for (uint r = N; r-- > 0u;) {
        for (uint c = 0; c < C; ++c) {
            if (is_same_v<A, float>) sum += first[r][c];
            if (r + 1u < N) {
                if (tiles_min) lo_run[c] = pick_first<false>(first[r][c], lo_run[c]);
                if (tiles_max) hi_run[c] = pick_first<true>(first[r][c], hi_run[c]);
            }
            if (tiles_min) lo[r][c] = lo_run[c];
            if (tiles_max) hi[r][c] = hi_run[c];
        }
    }
    A next[N][C];
    for (uint r = 1; r < N; ++r) SM_TILES_READ(p.size_y + r - 1u, next[r][c] = v)
    for (uint r = 1; r < N; ++r) {
        for (uint c = 0; c < C; ++c) {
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
    return is_nan(sum);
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
    const A cval = cval_as(p, A(0));

    // The array column of every lane and register, the same for all rows.
    uint column[C];
    bool off[C];
    const Extension along(p.width, p.mode_x), down(p.height, p.mode_y);
    for (uint c = 0; c < C; ++c) {
        const int x = int(x0 + lane + 32u * c) - int(p.before_x);
        column[c] = uint(along.at(x));
        off[c] = tiles_cval && p.mode_x == 4u && along.off(x);
    }
    const int top = int(y0) - int(p.before_y);
    const bool inside = top >= 0 && top + int(N + p.size_y) - 1 <= int(p.height);

    A lo[N][C], hi[N][C];
    const bool doubtful = inside ? fold_rows<true>(p, src, down, top, column, off, cval, lo, hi)
                                 : fold_rows<false>(p, src, down, top, column, off, cval, lo, hi);
    // A column whose first element is NaN has the extremum NaN, which the
    // horizontal step ignores (and which returns at the end, see below).
    uint nan_rows[C];
    for (uint c = 0; c < C; ++c) nan_rows[c] = 0u;
    constexpr bool Inside = false;
    uint at[C];
    if (doubtful) {
        for (uint r = 0; r < N; ++r) SM_TILES_READ(r, {
            if (is_nan(v)) {
                nan_rows[c] |= 1u << r;
                if (tiles_min) lo[r][c] = never<false>(v);
                if (tiles_max) hi[r][c] = never<true>(v);
            }
        })
    }
    if (p.size_x > 1u) {
        if (tiles_min) widen_window<false>(lo, p.size_x, lane);
        if (tiles_max) widen_window<true>(hi, p.size_x, lane);
    }

    const uint rows = p.end_row - y0;
    for (uint c = 0; c < C; ++c) {
        const uint k = lane + 32u * c;
        if (k >= p.out_columns || x0 + k >= p.width) continue;
        uint to = slice + y0 * p.width + x0 + k;
        for (uint r = 0; r < N; ++r, to += p.width)
            if (r < rows) finish(dst, operand_a, operand_b, to, tiles_min ? lo[r][c] : hi[r][c], tiles_max ? hi[r][c] : lo[r][c]);
    }
    if (!doubtful) return;
    // Windows that begin with a NaN give that NaN.
    for (uint r = 0; r < N; ++r) SM_TILES_READ(r, {
        const uint k = lane + 32u * c;
        if (((nan_rows[c] >> r) & 1u) != 0u && k < p.out_columns && x0 + k < p.width && r < rows)
            finish(dst, operand_a, operand_b, slice + (y0 + r) * p.width + x0 + k, v, v);
    })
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
