// Tiled sliding minimum / maximum (contract in minmax_tiles_kernels.h).
#include <metal_stdlib>
#include "minmax_tiles_kernels.h"
using namespace metal;

constant uint tiles_op [[function_constant(0)]];
constant uint tiles_combine [[function_constant(1)]];
constant bool tiles_wide [[function_constant(2)]];
constant bool tiles_cval [[function_constant(3)]];
constant bool tiles_strided [[function_constant(4)]];
constant bool tiles_edges [[function_constant(5)]];
constant bool tiles_nans [[function_constant(6)]];
constant bool tiles_flat [[function_constant(7)]];
constant bool tiles_signed [[function_constant(8)]];
constant bool tiles_strict_f32 [[function_constant(9)]];
constant bool tiles_exact_fp [[function_constant(10)]];
constant bool tiles_min = tiles_op != SM_NDIMAGE_TILES_MAX;
constant bool tiles_max = tiles_op != SM_NDIMAGE_TILES_MIN;
constant bool tiles_reads_a = tiles_combine != SM_NDIMAGE_TILES_STORE && tiles_combine != SM_NDIMAGE_TILES_RANGE;
constant bool tiles_reads_b = tiles_combine == SM_NDIMAGE_TILES_LAPLACE;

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

// Bit-exact IEEE-754 float32 / float64 ordering & software rounded add/sub for strict GPU mode.
inline uint key32(uint u) { return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u); }
inline uint bits32(uint k) { return (k & 0x80000000u) != 0u ? (k & 0x7FFFFFFFu) : ~k; }
inline uint zkey32(uint u) {
    const uint z = (u == 0x80000000u) ? 0u : u;
    return (z & 0x80000000u) != 0u ? ~z : (z | 0x80000000u);
}
inline uint unorder32(uint v) { return tiles_signed ? v : bits32(v); }

inline ulong key64(ulong u) { return (u & 0x8000000000000000ul) != 0ul ? ~u : (u | 0x8000000000000000ul); }
inline ulong bits64(ulong k) { return (k & 0x8000000000000000ul) != 0ul ? (k & 0x7FFFFFFFFFFFFFFFul) : ~k; }
inline ulong zkey64(ulong u) {
    const ulong z = (u == 0x8000000000000000ul) ? 0ul : u;
    return (z & 0x8000000000000000ul) != 0ul ? ~z : (z | 0x8000000000000000ul);
}
inline ulong unorder64(ulong v) { return tiles_signed ? v : bits64(v); }

inline float  s_shfl_rot_down(float  v, ushort s) { return simd_shuffle_rotate_down(v, s); }
inline ushort s_shfl_rot_down(ushort v, ushort s) { return simd_shuffle_rotate_down(v, s); }
inline uint   s_shfl_rot_down(uint   v, ushort s) { return simd_shuffle_rotate_down(v, s); }
inline ulong  s_shfl_rot_down(ulong  v, ushort s) { return as_type<ulong>(simd_shuffle_rotate_down(as_type<uint2>(v), s)); }
inline float  s_shfl(float  v, ushort s) { return simd_shuffle(v, s); }
inline ushort s_shfl(ushort v, ushort s) { return simd_shuffle(v, s); }
inline uint   s_shfl(uint   v, ushort s) { return simd_shuffle(v, s); }
inline ulong  s_shfl(ulong  v, ushort s) { return as_type<ulong>(simd_shuffle(as_type<uint2>(v), s)); }

inline uint f32_add(uint a, uint b) {
    uint sa = a >> 31, sb = b >> 31;
    uint abs_a = a & 0x7FFFFFFFu;
    uint abs_b = b & 0x7FFFFFFFu;
    if (abs_a < abs_b) {
        uint t = a; a = b; b = t;
        t = sa; sa = sb; sb = t;
        t = abs_a; abs_a = abs_b; abs_b = t;
    }
    const uint ea = abs_a >> 23;
    const uint eb = abs_b >> 23;
    if (ea == 0xFFu) {
        if (abs_a > 0x7F800000u) return a | 0x00400000u;
        if (eb == 0xFFu && sa != sb) return 0x7FC00000u;
        return a;
    }
    if (abs_b == 0u) {
        if (abs_a == 0u) return (sa & sb) << 31;
        return a;
    }
    uint ma = (abs_a & 0x007FFFFFu) | (ea != 0u ? 0x00800000u : 0u);
    uint mb = (abs_b & 0x007FFFFFu) | (eb != 0u ? 0x00800000u : 0u);
    int exp_a = ea != 0u ? int(ea) : 1;
    const int exp_b = eb != 0u ? int(eb) : 1;
    ma <<= 3;
    mb <<= 3;
    const uint diff = uint(exp_a - exp_b);
    if (diff >= 27u) {
        mb = 1u;
    } else if (diff > 0u) {
        const uint sticky = (mb << (32u - diff)) != 0u ? 1u : 0u;
        mb = (mb >> diff) | sticky;
    }
    if (sa == sb) {
        uint m = ma + mb;
        if (ea == 0u && eb == 0u) {
            if (m < (1u << 26)) return (sa << 31) | (m >> 3);
            return (sa << 31) | (1u << 23) | ((m >> 3) & 0x007FFFFFu);
        }
        if (m >= (1u << 27)) {
            const uint sticky = m & 1u;
            m = (m >> 1) | sticky;
            exp_a += 1;
        }
        uint q = m >> 3;
        const uint grs = m & 7u;
        if (grs > 4u || (grs == 4u && (q & 1u) != 0u)) {
            q += 1u;
            if (q == (1u << 24)) {
                q >>= 1;
                exp_a += 1;
            }
        }
        if (exp_a >= 0xFF) return (sa << 31) | 0x7F800000u;
        return (sa << 31) | (uint(exp_a) << 23) | (q & 0x007FFFFFu);
    } else {
        if (abs_a == abs_b) return 0u;
        uint m = ma - mb;
        const int shift = int(clz(m)) - 5;
        if (shift > 0) {
            if (exp_a - shift >= 1) {
                m <<= uint(shift);
                exp_a -= shift;
            } else {
                m <<= uint(exp_a - 1);
                uint q = m >> 3;
                const uint grs = m & 7u;
                if (grs > 4u || (grs == 4u && (q & 1u) != 0u)) q += 1u;
                return (sa << 31) | q;
            }
        }
        uint q = m >> 3;
        const uint grs = m & 7u;
        if (grs > 4u || (grs == 4u && (q & 1u) != 0u)) {
            q += 1u;
            if (q == (1u << 24)) {
                q >>= 1;
                exp_a += 1;
            }
        }
        return (sa << 31) | (uint(exp_a) << 23) | (q & 0x007FFFFFu);
    }
}
inline uint f32_sub(uint a, uint b) { return f32_add(a, b ^ 0x80000000u); }

inline uint combined_f32(uint v, uint hi, uint a, uint b) {
    if (!tiles_exact_fp) {
        const float fv = as_type<float>(v), fhi = as_type<float>(hi), fa = as_type<float>(a), fb = as_type<float>(b);
        if (tiles_combine == SM_NDIMAGE_TILES_V_MINUS_A) return as_type<uint>(fv - fa);
        if (tiles_combine == SM_NDIMAGE_TILES_A_MINUS_V) return as_type<uint>(fa - fv);
        if (tiles_combine == SM_NDIMAGE_TILES_LAPLACE) return as_type<uint>(((fa + fv) - fb) - fb);
        if (tiles_combine == SM_NDIMAGE_TILES_RANGE) return as_type<uint>(fhi - fv);
        if (tiles_combine == SM_NDIMAGE_TILES_RANGE_LAPLACE) return as_type<uint>(((fhi + fv) - fa) - fa);
        return v;
    }
    if (tiles_combine == SM_NDIMAGE_TILES_V_MINUS_A) return f32_sub(v, a);
    if (tiles_combine == SM_NDIMAGE_TILES_A_MINUS_V) return f32_sub(a, v);
    if (tiles_combine == SM_NDIMAGE_TILES_LAPLACE) return f32_sub(f32_sub(f32_add(a, v), b), b);
    if (tiles_combine == SM_NDIMAGE_TILES_RANGE) return f32_sub(hi, v);
    if (tiles_combine == SM_NDIMAGE_TILES_RANGE_LAPLACE) return f32_sub(f32_sub(f32_add(hi, v), a), a);
    return v;
}

// `a` precedes `b` in the window: it stays unless b is strictly better, and a
// NaN b never is. Floats keep exact window-order signed-zero/NaN semantics via
// select; unsigned integer keys have total order and use hardware min/max/min3/max3.
template <bool Max> inline float pick(float a, float b) { return select(a, b, Max ? b > a : b < a); }
template <bool Max> inline ushort pick(ushort a, ushort b) { return Max ? max(a, b) : min(a, b); }
template <bool Max> inline uint pick(uint a, uint b) {
    if (tiles_strict_f32 && tiles_signed) return select(a, b, Max ? (zkey32(b) >= zkey32(a)) : (zkey32(b) <= zkey32(a)));
    return Max ? max(a, b) : min(a, b);
}
template <bool Max> inline ulong pick(ulong a, ulong b) {
    if (tiles_signed) return select(a, b, Max ? (zkey64(b) >= zkey64(a)) : (zkey64(b) <= zkey64(a)));
    return Max ? max(a, b) : min(a, b);
}
template <bool Max> inline float pick3(float a, float b, float c) { return pick<Max>(pick<Max>(a, b), c); }
template <bool Max> inline ushort pick3(ushort a, ushort b, ushort c) { return Max ? max3(a, b, c) : min3(a, b, c); }
template <bool Max> inline uint pick3(uint a, uint b, uint c) {
    if (tiles_strict_f32 && tiles_signed) return pick<Max>(pick<Max>(a, b), c);
    return Max ? max3(a, b, c) : min3(a, b, c);
}
template <bool Max> inline ulong pick3(ulong a, ulong b, ulong c) { return pick<Max>(pick<Max>(a, b), c); }
// The same where a may be a NaN, which loses, and b is none.
template <bool Max> inline float pick_first(float a, float b) { return select(b, a, Max ? a >= b : a <= b); }
template <bool Max> inline ushort pick_first(ushort a, ushort b) { return Max ? max(a, b) : min(a, b); }
template <bool Max> inline uint pick_first(uint a, uint b) { return pick<Max>(a, b); }
template <bool Max> inline ulong pick_first(ulong a, ulong b) { return pick<Max>(a, b); }

inline bool is_nan(float v) { return isnan(v); }
inline bool is_nan(ushort) { return false; }
inline bool is_nan(uint) { return false; }
inline bool is_nan(ulong) { return false; }
// Loses against every element, or ties.
template <bool Max> inline float never(float) { return Max ? -INFINITY : INFINITY; }
template <bool Max> inline ushort never(ushort) { return Max ? 0 : 0xFFFF; }
template <bool Max> inline uint never(uint) {
    if (tiles_strict_f32 && tiles_signed) return Max ? 0xFF800000u : 0x7F800000u;
    return Max ? 0u : ~0u;
}
template <bool Max> inline ulong never(ulong) {
    if (tiles_signed) return Max ? 0xFFF0000000000000ul : 0x7FF0000000000000ul;
    return Max ? 0ul : ~0ul;
}
template <bool Max, typename A> inline A ignore_nan(A v) { return tiles_nans && is_nan(v) ? never<Max>(v) : v; }

// An element as the filters compare it: signed integers, which share the
// kernels of the unsigned ones, have their sign bit flipped. Strict float32/64
// use order-preserving unsigned keys when no -0.0 exists, or raw bits with zkey when -0.0 exists.
inline float ordered(float v) { return v; }
inline ushort ordered(uchar v) { return tiles_signed ? v ^ 0x80 : v; }
inline ushort ordered(ushort v) { return tiles_signed ? v ^ 0x8000 : v; }
inline uint ordered(uint v) {
    if (tiles_strict_f32) return tiles_signed ? v : key32(v);
    return tiles_signed ? v ^ 0x80000000u : v;
}
inline ulong ordered(ulong v) { return tiles_signed ? v : key64(v); }
template <typename S> inline auto cval_as(constant SMNdimageTilesParams& p) { return ordered(S(p.integer_cval)); }
template <> inline auto cval_as<float>(constant SMNdimageTilesParams& p) { return p.cval; }
template <> inline auto cval_as<uint>(constant SMNdimageTilesParams& p) {
    return ordered(tiles_strict_f32 ? as_type<uint>(p.cval) : uint(p.integer_cval));
}
template <> inline auto cval_as<ulong>(constant SMNdimageTilesParams& p) {
    return ordered(ulong(p.cval_f64_lo) | (ulong(p.cval_f64_hi) << 32));
}

// The bits of double(as_type<float>(b)): branchless fast path for finite normal floats.
inline ulong widen_slow(uint b) {
    const uint sign = b & 0x80000000u;
    const uint e = (b >> 23) & 0xFFu;
    uint m = b & 0x007FFFFFu;
    if (e == 0xFFu) return (ulong(sign | 0x7FF00000u | (m != 0u ? 0x00080000u : 0u) | (m >> 3)) << 32) | ulong(m << 29);
    if (m == 0u) return ulong(sign) << 32;
    const uint s = clz(m) - 8u;
    m = (m << s) & 0x007FFFFFu;
    return (ulong(sign | ((897u - s) << 20) | (m >> 3)) << 32) | ulong(m << 29);
}
inline ulong widen(uint b) {
    const uint a = b & 0x7FFFFFFFu;
    if (a - 0x00800000u < 0x7F000000u)
        return (ulong((b & 0x80000000u) | ((a >> 3) + 0x38000000u)) << 32) | ulong(b << 29);
    return widen_slow(b);
}
// What tiles_combine makes of a window's minimum and maximum (the same value
// twice when only one is computed) and the operands at that element. W is the
// type of the arithmetic, unsigned for integers of 32 bits or more: it wraps.
template <typename W> inline W combined(W v, W hi, W a, W b) {
    if (tiles_combine == SM_NDIMAGE_TILES_V_MINUS_A) return W(v - a);
    if (tiles_combine == SM_NDIMAGE_TILES_A_MINUS_V) return W(a - v);
    if (tiles_combine == SM_NDIMAGE_TILES_LAPLACE) return W(W(W(a + v) - b) - b);
    if (tiles_combine == SM_NDIMAGE_TILES_RANGE) return W(hi - v);
    if (tiles_combine == SM_NDIMAGE_TILES_RANGE_LAPLACE) return W(W(W(hi + v) - a) - a);
    return v;
}
inline void store(device float* dst, uint at, float v, float hi, float a, float b) {
    const float r = combined(v, hi, a, b);
    if (tiles_wide) reinterpret_cast<device ulong*>(dst)[at] = widen(as_type<uint>(r));
    else dst[at] = r;
}
// Differences of 8 and 16 bits have the same low bits signed and unsigned.
inline void store(device uchar* dst, uint at, ushort v, ushort hi, uchar a, uchar b) {
    dst[at] = uchar(combined<ushort>(ordered(uchar(v)), ordered(uchar(hi)), a, b));
}
inline void store(device ushort* dst, uint at, ushort v, ushort hi, ushort a, ushort b) {
    dst[at] = combined(ordered(v), ordered(hi), a, b);
}
inline ulong extended(uint v) { return tiles_signed ? ulong(long(int(v))) : ulong(v); }
inline void store(device uint* dst, uint at, uint v, uint hi, uint a, uint b) {
    if (tiles_strict_f32) {
        dst[at] = combined_f32(unorder32(v), unorder32(hi), a, b);
        return;
    }
    v = ordered(v);
    hi = ordered(hi);
    if (tiles_wide) reinterpret_cast<device ulong*>(dst)[at] = combined(extended(v), extended(hi), extended(a), extended(b));
    else dst[at] = combined(v, hi, a, b);
}
inline void store(device ulong* dst, uint at, ulong v, ulong, ulong, ulong) {
    dst[at] = unorder64(v);
}
template <typename S, typename A>
inline void finish(device S* dst, device const S* operand_a, device const S* operand_b, uint at, A v, A hi) {
    store(dst, at, v, hi, tiles_reads_a ? operand_a[at] : S(0), tiles_reads_b ? operand_b[at] : S(0));
}

// v[r][c] covers window columns [0, have), `stride` elements apart: widens that
// to [0, size). Lane l of register c is column l + 32 c, and columns beyond the
// last register are unknown, so the last (size - 1) * stride columns end up
// meaningless.
template <bool Max, typename A, uint N, uint C>
inline void widen_window(thread A (&v)[N][C], uint size, uint stride, uint lane, uint rows = N) {
    uint have = 1u;
    while (have < size) {
        // Base-3 widening with hardware min3/max3 for 16/32-bit integer keys (single AGX instruction).
        if ((is_same<A, ushort>::value || (is_same<A, uint>::value && !(tiles_strict_f32 && tiles_signed))) &&
            have * 2u < size && have * 2u * stride < 32u) {
            const uint s1 = have * stride;
            const uint s2 = min(have * 2u, size - have) * stride;
            if (s2 < 32u) {
                have += min(have * 2u, size - have);
                const bool same1 = lane + s1 < 32u, same2 = lane + s2 < 32u;
                for (uint r = 0; r < rows; ++r) {
                    A t1[C], t2[C];
                    for (uint c = 0; c < C; ++c) {
                        t1[c] = s_shfl_rot_down(v[r][c], ushort(s1));
                        t2[c] = s_shfl_rot_down(v[r][c], ushort(s2));
                    }
                    for (uint c = 0; c < C; ++c) {
                        const A v1 = same1 || c + 1u == C ? t1[c] : t1[c + 1u];
                        const A v2 = same2 || c + 1u == C ? t2[c] : t2[c + 1u];
                        v[r][c] = pick3<Max>(v[r][c], v1, v2);
                    }
                }
                continue;
            }
        }
        const uint step = min(have, size - have), shift = step * stride;
        if (shift >= 32u) break;
        have += step;
        const bool same = lane + shift < 32u; // else the next register's lane
        for (uint r = 0; r < rows; ++r) {
            A turned[C];
            for (uint c = 0; c < C; ++c) turned[c] = s_shfl_rot_down(v[r][c], ushort(shift));
            for (uint c = 0; c < C; ++c) v[r][c] = pick<Max>(v[r][c], same || c + 1u == C ? turned[c] : turned[c + 1u]);
        }
    }
    // Longer steps also move whole registers.
    while (have < size) {
        const uint step = min(have, size - have), shift = step * stride, turn = shift & 31u;
        have += step;
        const bool same = lane + turn < 32u;
        for (uint r = 0; r < rows; ++r) {
            A moved[C];
            for (uint c = 0; c < C; ++c) moved[c] = v[r][c];
            if (shift & 32u) for (uint c = 0; c + 1u < C; ++c) moved[c] = moved[c + 1u];
            if (C > 2u && (shift & 64u)) for (uint c = 0; c + 2u < C; ++c) moved[c] = moved[c + 2u];
            if (C > 4u && (shift & 128u)) for (uint c = 0; c + 4u < C; ++c) moved[c] = moved[c + 4u];
            if (C > 8u && (shift & 256u)) for (uint c = 0; c + 8u < C; ++c) moved[c] = moved[c + 8u];
            if (turn != 0u) {
                A turned[C];
                for (uint c = 0; c < C; ++c) turned[c] = s_shfl_rot_down(moved[c], ushort(turn));
                for (uint c = 0; c < C; ++c) moved[c] = same || c + 1u == C ? turned[c] : turned[c + 1u];
            }
            for (uint c = 0; c < C; ++c) v[r][c] = pick<Max>(v[r][c], moved[c]);
        }
    }
}

// The array column of every lane and register, which is the same for all rows,
// for a tile whose first output is column x0; `off` where it lies off the array
// and reads cval.
template <uint C>
inline void place_columns(constant SMNdimageTilesParams& p, uint x0, uint lane, uint before, thread uint (&column)[C],
                          thread bool (&off)[C]) {
    const Extension along(tiles_strided ? p.pixels : p.width, p.mode_x);
    for (uint c = 0; c < C; ++c) {
        const uint element = x0 + lane + 32u * c;
        const uint pixel = tiles_strided ? mulhi(element, p.stride_reciprocal) : element;
        const int x = int(pixel) - int(before);
        column[c] = uint(along.at(x));
        if (tiles_strided) column[c] = column[c] * p.stride_x + (element - pixel * p.stride_x);
        off[c] = tiles_cval && p.mode_x == 4u && along.off(x);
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
            A v = ordered(src[at[c]]);                                         \
            if (tiles_cval) v = select(v, cval, off[c] || row_off);            \
            use;                                                               \
            if (Inside) at[c] += p.width;                                      \
        }                                                                      \
    }

// Folds each column over the N windows of size_y rows, N or more unless they
// are single rows, ignoring NaNs. Uses lo (or hi when max-only) in-place for
// the initial N rows and folds trailing rows on the fly -> cuts register
// pressure 2x-3x (zero first[N][C] and next[N][C] arrays!).
template <bool Inside, typename S, typename A, uint N, uint C>
inline bool fold_rows(constant SMNdimageTilesParams& p, device const S* src, thread const Extension& down, int top,
                      thread const uint (&column)[C], thread const bool (&off)[C], A cval, thread A (&lo)[N][C],
                      thread A (&hi)[N][C]) {
    uint at[C];
    if (Inside) for (uint c = 0; c < C; ++c) at[c] = uint(top) * p.width + column[c];
    for (uint r = 0; r < N; ++r) SM_TILES_READ(r, { if (tiles_min) lo[r][c] = v; else hi[r][c] = v; })
    A sum = A(0);
    if (tiles_flat) {
        for (uint r = 0; r < N; ++r)
            for (uint c = 0; c < C; ++c) {
                const A f = tiles_min ? lo[r][c] : hi[r][c];
                if (tiles_nans) sum += f;
                if (tiles_min) lo[r][c] = ignore_nan<false>(f);
                if (tiles_max) hi[r][c] = ignore_nan<true>(f);
            }
        return tiles_nans && is_nan(sum);
    }
    // Rows N - 1 ... size_y - 1 are in every window; the rows before them join
    // from the bottom up, the rows after them from the top down.
    A lo_run[C], hi_run[C];
    for (uint c = 0; c < C; ++c) {
        const A f = tiles_min ? lo[N - 1u][c] : hi[N - 1u][c];
        if (tiles_min) lo_run[c] = ignore_nan<false>(f);
        if (tiles_max) hi_run[c] = ignore_nan<true>(f);
    }
    uint j = N;
    if (Inside && !tiles_nans) {
        for (; j + 1u < p.size_y; j += 2u) {
            for (uint c = 0; c < C; ++c) {
                A v0 = ordered(src[at[c]]);
                A v1 = ordered(src[at[c] + p.width]);
                if (tiles_cval) {
                    v0 = select(v0, cval, off[c]);
                    v1 = select(v1, cval, off[c]);
                }
                if (tiles_min) lo_run[c] = pick3<false>(lo_run[c], v0, v1);
                if (tiles_max) hi_run[c] = pick3<true>(hi_run[c], v0, v1);
                at[c] += 2u * p.width;
            }
        }
    }
    for (; j < p.size_y; ++j)
        SM_TILES_READ(j, { if (tiles_min) lo_run[c] = pick<false>(lo_run[c], v); if (tiles_max) hi_run[c] = pick<true>(hi_run[c], v); })
    for (uint r = N; r-- > 0u;) {
        for (uint c = 0; c < C; ++c) {
            const A f = tiles_min ? lo[r][c] : hi[r][c];
            if (tiles_nans) sum += f;
            if (r + 1u < N) {
                if (tiles_min) lo_run[c] = pick_first<false>(f, lo_run[c]);
                if (tiles_max) hi_run[c] = pick_first<true>(f, hi_run[c]);
            }
            if (tiles_min) lo[r][c] = lo_run[c];
            if (tiles_max) hi[r][c] = hi_run[c];
        }
    }
    for (uint r = 1; r < N; ++r) {
        SM_TILES_READ(p.size_y + r - 1u, {
            if (tiles_min) {
                lo_run[c] = r == 1u ? ignore_nan<false>(v) : pick<false>(lo_run[c], v);
                lo[r][c] = pick<false>(lo[r][c], lo_run[c]);
            }
            if (tiles_max) {
                hi_run[c] = r == 1u ? ignore_nan<true>(v) : pick<true>(hi_run[c], v);
                hi[r][c] = pick<true>(hi[r][c], hi_run[c]);
            }
        })
    }
    return tiles_nans && is_nan(sum);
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
    const uint x0 = p.first_column + group.x * p.out_columns;
    const uint y0 = p.first_row + (group.y * p.groups_high + high) * N;
    if (x0 >= p.end_column || y0 >= p.end_row) return;
    const uint slice = (p.first_slice + group.z) * p.height * p.width;
    device const S* src = source + slice;
    const A cval = cval_as<S>(p);

    uint column[C];
    bool off[C];
    place_columns(p, x0, lane, p.before_x, column, off);
    const Extension down(p.height, p.mode_y);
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
        const uint stride = tiles_strided ? p.stride_x : 1u;
        if (tiles_min) widen_window<false>(lo, p.size_x, stride, lane);
        if (tiles_max) widen_window<true>(hi, p.size_x, stride, lane);
    }

    const uint rows = p.end_row - y0;
    for (uint c = 0; c < C; ++c) {
        const uint k = lane + 32u * c;
        if (k >= p.out_columns || x0 + k >= p.end_column) continue;
        uint to = slice + y0 * p.width + x0 + k;
        for (uint r = 0; r < N; ++r, to += p.width)
            if (r < rows) finish(dst, operand_a, operand_b, to, tiles_min ? lo[r][c] : hi[r][c], tiles_max ? hi[r][c] : lo[r][c]);
    }
    if (!doubtful) return;
    // Windows that begin with a NaN give that NaN.
    for (uint r = 0; r < N; ++r) SM_TILES_READ(r, {
        const uint k = lane + 32u * c;
        if (((nan_rows[c] >> r) & 1u) != 0u && k < p.out_columns && x0 + k < p.end_column && r < rows)
            finish(dst, operand_a, operand_b, slice + (y0 + r) * p.width + x0 + k, v, v);
    })
}

#define SM_TILES_KERNEL(tag, S, A, N, C)                                                                  \
    template [[host_name("sm_ndimage_minmax_" #tag "_" #N "x" #C)]] kernel void                           \
    sm_ndimage_minmax_tiles<S, A, N, C>(constant SMNdimageTilesParams&, device const S*, device const S*, \
                                        device const S*, device S*, uint3, uint, uint);
// The shapes minmax_tiles.cpp chooses from.
#define SM_TILES_SHAPES(tag, S, A)    \
    SM_TILES_KERNEL(tag, S, A, 1, 8)  \
    SM_TILES_KERNEL(tag, S, A, 1, 16) \
    SM_TILES_KERNEL(tag, S, A, 2, 4)  \
    SM_TILES_KERNEL(tag, S, A, 3, 4)  \
    SM_TILES_KERNEL(tag, S, A, 4, 4)  \
    SM_TILES_KERNEL(tag, S, A, 4, 2)  \
    SM_TILES_KERNEL(tag, S, A, 7, 2)  \
    SM_TILES_KERNEL(tag, S, A, 12, 2) \
    SM_TILES_KERNEL(tag, S, A, 20, 1)
SM_TILES_SHAPES(f32, float, float)
SM_TILES_SHAPES(u8, uchar, ushort)
SM_TILES_SHAPES(u16, ushort, ushort)
SM_TILES_SHAPES(u32, uint, uint)
SM_TILES_SHAPES(f64, ulong, ulong)

// --- Tall windows ----------------------------------------------------------
namespace {
// The extremum this pipeline is for; not SM_NDIMAGE_TILES_BOTH.
template <typename A> inline A pick_one(A a, A b) { return tiles_min ? pick<false>(a, b) : pick<true>(a, b); }

// Folds each column over the windows of a SIMD group's N rows, r = 0 ... N - 1.
// The rows from the threadgroup's first window on are cut into blocks of N.
// Window r of group `high` is the end of block `high`, from its row r on, then
// whole blocks, whose extrema the groups share through `totals`, then the
// beginning of one more block. So a group reads two blocks and a few rows, and
// its part of the blocks below the last group's, however tall the windows are.
template <bool Inside, typename S, typename A, uint N, uint C>
inline void fold_blocks(constant SMNdimageTilesParams& p, device const S* src, thread const Extension& down, int first,
                        thread const uint (&column)[C], thread const bool (&off)[C], A cval, uint high, uint lane,
                        threadgroup A (&totals)[SM_NDIMAGE_TILES_BLOCKS(C)][32u * C], thread A (&w)[N][C]) {
    const uint whole = (p.size_y - 1u) / N, past = (p.size_y - 1u) % N;
    int top = first + int(high * N);
    uint at[C];
    if (Inside) for (uint c = 0; c < C; ++c) at[c] = uint(top) * p.width + column[c];
    for (uint r = 0; r < N; ++r) SM_TILES_READ(r, w[r][c] = v)
    for (uint r = N - 1u; r-- > 0u;)
        for (uint c = 0; c < C; ++c) w[r][c] = pick_one(w[r][c], w[r + 1u][c]);
    for (uint c = 0; c < C; ++c) totals[high][lane + 32u * c] = w[0][c];
    A run[C];
    for (uint k = p.groups_high + high; k < p.groups_high + whole; k += p.groups_high) {
        top = first + int(k * N);
        if (Inside) for (uint c = 0; c < C; ++c) at[c] = uint(top) * p.width + column[c];
        for (uint r = 0; r < N; ++r) SM_TILES_READ(r, run[c] = r == 0u ? v : pick_one(run[c], v))
        for (uint c = 0; c < C; ++c) totals[k][lane + 32u * c] = run[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    A middle[C], longer[C]; // whole blocks: `whole` - 1 of them, or one more
    const A id = tiles_min ? never<false>(A(0)) : never<true>(A(0));
    for (uint c = 0; c < C; ++c) {
        const uint t = lane + 32u * c;
        middle[c] = whole > 1u ? totals[high + 1u][t] : id;
        for (uint k = high + 2u; k < high + whole; ++k) middle[c] = pick_one(middle[c], totals[k][t]);
        longer[c] = pick_one(middle[c], totals[high + whole][t]);
        run[c] = id;
    }
    top = first + int((high + whole) * N);
    if (Inside) for (uint c = 0; c < C; ++c) at[c] = uint(top) * p.width + column[c];
    for (uint j = 0; j < past; ++j) SM_TILES_READ(j, run[c] = pick_one(run[c], v))
    for (uint r = 0; r < N; ++r) {
        const bool next = r + past == N; // the window's last row enters another block
        const bool begins = next || r + past == 0u;
        SM_TILES_READ(past + r, {
            run[c] = begins ? v : pick_one(run[c], v);
            if (next) middle[c] = longer[c];
            w[r][c] = pick_one(pick_one(w[r][c], middle[c]), run[c]);
        })
    }
}
} // namespace

template <typename S, typename A, uint N, uint C>
kernel void sm_ndimage_minmax_blocks(constant SMNdimageTilesParams& p [[buffer(0)]],
                                     device const S* source [[buffer(1)]],
                                     device const S* operand_a [[buffer(2)]],
                                     device const S* operand_b [[buffer(3)]],
                                     device S* dst [[buffer(4)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint high [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup A totals[SM_NDIMAGE_TILES_BLOCKS(C)][32u * C];
    const uint x0 = p.first_column + group.x * p.out_columns, first_row = p.first_row + group.y * p.groups_high * N;
    if (x0 >= p.end_column) return; // the whole threadgroup; groups without rows still have blocks to fold
    const uint slice = (p.first_slice + group.z) * p.height * p.width;
    const A cval = cval_as<S>(p);
    uint column[C];
    bool off[C];
    place_columns(p, x0, lane, p.before_x, column, off);
    const Extension down(p.height, p.mode_y);
    const int first = int(first_row) - int(p.before_y);
    A w[N][C];
    if (first >= 0 && first + int(p.groups_high * N + p.size_y) - 1 <= int(p.height))
        fold_blocks<true>(p, source + slice, down, first, column, off, cval, high, lane, totals, w);
    else
        fold_blocks<false>(p, source + slice, down, first, column, off, cval, high, lane, totals, w);
    if (p.size_x > 1u) {
        const uint stride = tiles_strided ? p.stride_x : 1u;
        if (tiles_min) widen_window<false>(w, p.size_x, stride, lane);
        else widen_window<true>(w, p.size_x, stride, lane);
    }
    const uint y0 = first_row + high * N;
    for (uint c = 0; c < C; ++c) {
        const uint k = lane + 32u * c;
        if (k >= p.out_columns || x0 + k >= p.end_column) continue;
        uint to = slice + y0 * p.width + x0 + k;
        for (uint r = 0; r < N; ++r, to += p.width)
            if (y0 + r < p.end_row) finish(dst, operand_a, operand_b, to, w[r][c], w[r][c]);
    }
}

#define SM_BLOCKS_KERNEL(tag, S, A, N, C)                                                                  \
    template [[host_name("sm_ndimage_minmax_blocks_" #tag "_" #N "x" #C)]] kernel void                     \
    sm_ndimage_minmax_blocks<S, A, N, C>(constant SMNdimageTilesParams&, device const S*, device const S*, \
                                         device const S*, device S*, uint3, uint, uint);
#define SM_BLOCKS_SHAPES(tag, S, A)    \
    SM_BLOCKS_KERNEL(tag, S, A, 8, 1)  \
    SM_BLOCKS_KERNEL(tag, S, A, 16, 1) \
    SM_BLOCKS_KERNEL(tag, S, A, 8, 3)
SM_BLOCKS_SHAPES(f32, float, float)
SM_BLOCKS_SHAPES(u8, uchar, ushort)
SM_BLOCKS_SHAPES(u16, ushort, ushort)
SM_BLOCKS_SHAPES(u32, uint, uint)
SM_BLOCKS_SHAPES(f64, ulong, ulong)

// --- Openings and closings in one dispatch ---------------------------------

namespace {
// v[r][c] covers window rows [0, Have): widens that to [0, Size) for the rows
// that have them all below. Every index is known to the compiler, which keeps
// v in registers.
template <bool Max, uint Size, uint Rows, uint Have, typename A, uint R, uint C>
inline enable_if_t<(Have >= Size)> widen_down(thread A (&)[R][C]) {}
template <bool Max, uint Size, uint Rows, uint Have, typename A, uint R, uint C>
inline enable_if_t<(Have < Size)> widen_down(thread A (&v)[R][C]) {
    constexpr uint step = Have < Size - Have ? Have : Size - Have;
    for (uint r = 0; r + step < Rows; ++r)
        for (uint c = 0; c < C; ++c) v[r][c] = pick<Max>(v[r][c], v[r + step][c]);
    widen_down<Max, Size, Rows - step, Have + step>(v);
}
// One filter over the first Rows rows of v, leaving Rows - Size + 1.
template <bool Max, uint Size, uint Rows, typename A, uint R, uint C>
inline void filter_tile(thread A (&v)[R][C], uint size_x, uint stride, uint lane) {
    widen_down<Max, Size, Rows, 1u>(v);
    if (size_x > 1u) widen_window<Max>(v, size_x, stride, lane, Rows - Size + 1u);
}
} // namespace

template <typename S, typename A, uint N, uint C, uint Size>
kernel void sm_ndimage_minmax_chain(constant SMNdimageTilesParams& p [[buffer(0)]],
                                    device const S* source [[buffer(1)]],
                                    device const S* operand_a [[buffer(2)]],
                                    device const S* operand_b [[buffer(3)]],
                                    device S* dst [[buffer(4)]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint high [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint between = N + Size - 1u, rows = between + Size - 1u;
    uint x0 = p.first_column + group.x * p.out_columns;
    uint y0 = p.first_row + (group.y * p.groups_high + high) * N;
    if (x0 >= p.end_column || y0 >= p.end_row) return;
    // Moved back, the last tiles hold the results that positions beyond the
    // array repeat.
    const uint back_x = max(x0 + p.out_columns, p.width) - p.width;
    const uint back_y = tiles_edges ? max(y0 + N, p.height) - p.height : 0u;
    x0 -= back_x;
    y0 -= back_y;
    const uint slice = (p.first_slice + group.z) * p.height * p.width, stride = tiles_strided ? p.stride_x : 1u;
    device const S* src = source + slice;
    const A cval = cval_as<S>(p);

    uint column[C], at[C];
    bool off[C];
    place_columns(p, x0, lane, p.before_x + p.before_x2, column, off);
    const Extension along(tiles_strided ? p.pixels : p.width, p.mode_x), down(p.height, p.mode_y);
    const int top = int(y0) - int(p.before_y + p.before_y2);
    A w[rows][C];
    if (tiles_edges) {
        constexpr bool Inside = false;
        for (uint r = 0; r < rows; ++r) SM_TILES_READ(r, w[r][c] = v)
    } else {
        constexpr bool Inside = true;
        for (uint c = 0; c < C; ++c) at[c] = uint(top) * p.width + column[c];
        for (uint r = 0; r < rows; ++r) SM_TILES_READ(r, w[r][c] = v)
    }
    if (tiles_op == SM_NDIMAGE_TILES_OPEN) filter_tile<false, Size, rows>(w, p.size_x, stride, lane);
    else filter_tile<true, Size, rows>(w, p.size_x, stride, lane);

    // For the second filter, positions off the array repeat results of the
    // first one, not its input. (Windows that wrap around make no difference.)
    if (tiles_edges && p.mode_y != 1u) {
        const int y1 = int(y0) - int(p.before_y2);
        for (uint r = 0; r < between; ++r) {
            if (!down.off(y1 + int(r))) continue;
            const uint from = uint(down.at(y1 + int(r)) - y1);
            for (uint c = 0; c < C; ++c) {
                A v = cval;
                if (!tiles_cval || p.mode_y != 4u)
                    for (uint q = 0; q < between; ++q) v = select(v, w[q][c], q == from);
                w[r][c] = v;
            }
        }
    }
    const int x1 = int(x0) - int(p.before_x2 * stride);
    if (p.mode_x != 1u && (x1 < 0 || x1 + int(p.out_columns + (p.size_x - 1u) * stride) > int(p.width))) {
        // Less than 32 columns from there, so in this register or next to it.
        for (uint c = 0; c < C; ++c) {
            const uint element = x0 + lane + 32u * c;
            const int x = int(tiles_strided ? mulhi(element, p.stride_reciprocal) : element) - int(p.before_x2);
            const int there = int(lane) + (along.at(x) - x) * int(stride);
            const ushort from = ushort(uint(there) & 31u);
            const bool constant_there = tiles_cval && p.mode_x == 4u && along.off(x);
            for (uint r = 0; r < between; ++r) {
                A v = s_shfl(w[r][c], from);
                if (c > 0u) v = select(v, s_shfl(w[r][c - 1u], from), there < 0);
                if (c + 1u < C) v = select(v, s_shfl(w[r][c + 1u], from), there > 31);
                w[r][c] = select(v, cval, constant_there);
            }
        }
    }
    if (tiles_op == SM_NDIMAGE_TILES_OPEN) filter_tile<true, Size, between>(w, p.size_x, stride, lane);
    else filter_tile<false, Size, between>(w, p.size_x, stride, lane);

    uint to = slice + y0 * p.width + x0 + lane;
    for (uint r = 0; r < N; ++r, to += p.width) {
        if (r < back_y || y0 + r >= p.end_row) continue;
        for (uint c = 0; c < C; ++c) {
            const uint k = lane + 32u * c;
            if (k >= back_x && k < p.out_columns && x0 + k < p.end_column) finish(dst, operand_a, operand_b, to + 32u * c, w[r][c], w[r][c]);
        }
    }
}

#define SM_CHAIN_KERNEL(tag, S, A, N, C, Size)                                                                  \
    template [[host_name("sm_ndimage_minmax_chain_" #tag "_" #N "x" #C "_" #Size)]] kernel void                 \
    sm_ndimage_minmax_chain<S, A, N, C, Size>(constant SMNdimageTilesParams&, device const S*, device const S*, \
                                              device const S*, device S*, uint3, uint, uint);
#define SM_CHAIN_SHAPES(tag, S, A)       \
    SM_CHAIN_KERNEL(tag, S, A, 1, 8, 1)  \
    SM_CHAIN_KERNEL(tag, S, A, 4, 4, 1)  \
    SM_CHAIN_KERNEL(tag, S, A, 4, 2, 3)  \
    SM_CHAIN_KERNEL(tag, S, A, 4, 2, 5)  \
    SM_CHAIN_KERNEL(tag, S, A, 4, 2, 7)
SM_CHAIN_SHAPES(f32, float, float)
SM_CHAIN_SHAPES(u8, uchar, ushort)
SM_CHAIN_SHAPES(u16, ushort, ushort)
SM_CHAIN_SHAPES(u32, uint, uint)
SM_CHAIN_SHAPES(f64, ulong, ulong)

// Wide horizontal-only hierarchical TG kernel (size_y == 1, 32 <= size_x <= 384):
// 256 threads x 4 cols = 1024 cols/TG, 5.25 KiB TG (high occupancy), ~4.5 picks/pixel, exact window order.
template <typename S, typename A>
kernel void sm_ndimage_minmax_vhrow(constant SMNdimageTilesParams& p [[buffer(0)]],
                                    device const S* source [[buffer(1)]],
                                    device const S* operand_a [[buffer(2)]],
                                    device const S* operand_b [[buffer(3)]],
                                    device S* dst [[buffer(4)]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup A tg[1024];
    threadgroup A sub4[256];
    threadgroup A sub16[64];
    const uint x0 = p.first_column + group.x * p.out_columns;
    const uint y = p.first_row + group.y;
    if (x0 >= p.end_column || y >= p.end_row) return;
    const uint slice = (p.first_slice + group.z) * p.height * p.width;
    const uint row_off = slice + y * p.width;
    device const S* src = source + row_off;
    const A cval = cval_as<S>(p);
    const Extension along(p.width, p.mode_x);
    const int base_x = int(x0) - int(p.before_x);
    const bool inside_x = base_x >= 0 && base_x + 1024 <= int(p.width);

    if (inside_x) {
        for (uint q = 0; q < 4u; ++q) {
            const uint idx = q * 256u + tid;
            tg[idx] = ordered(src[uint(base_x) + idx]);
        }
    } else {
        for (uint q = 0; q < 4u; ++q) {
            const uint idx = q * 256u + tid;
            const int cx = base_x + int(idx);
            const bool off = tiles_cval && p.mode_x == 4u && along.off(cx);
            tg[idx] = off ? cval : ordered(src[uint(along.at(cx))]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint p0 = tid * 4u;
    const A a0 = tg[p0], a1 = tg[p0 + 1u], a2 = tg[p0 + 2u], a3 = tg[p0 + 3u];
    const A s3 = a3;
    const A s2 = pick_one(a2, s3);
    const A s1 = pick_one(a1, s2);
    const A s0 = pick_one(a0, s1);
    sub4[tid] = s0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const uint b = tid * 4u;
        sub16[tid] = pick_one(pick_one(sub4[b], sub4[b + 1u]), pick_one(sub4[b + 2u], sub4[b + 3u]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p0 >= p.out_columns || x0 + p0 >= p.end_column) return;
    const uint sx = p.size_x;
    const uint end0 = p0 + sx;
    uint pos = p0 + 4u;
    A mid = sub4[pos >> 2];
    pos += 4u;
    while ((pos & 15u) != 0u && pos + 4u <= end0) {
        mid = pick_one(mid, sub4[pos >> 2]);
        pos += 4u;
    }
    while (pos + 16u <= end0) {
        mid = pick_one(mid, sub16[pos >> 4]);
        pos += 16u;
    }
    while (pos + 4u <= end0) {
        mid = pick_one(mid, sub4[pos >> 2]);
        pos += 4u;
    }
    while (pos < end0) {
        mid = pick_one(mid, tg[pos]);
        ++pos;
    }

    const uint lim = min(p.out_columns, p.end_column - x0);
    const uint to = row_off + x0 + p0;
    const A r0 = pick_one(s0, mid);
    finish(dst, operand_a, operand_b, to, r0, r0);
    if (p0 + 1u < lim) {
        const A t1 = tg[end0];
        const A r1 = pick_one(pick_one(s1, mid), t1);
        finish(dst, operand_a, operand_b, to + 1u, r1, r1);
        if (p0 + 2u < lim) {
            const A t2 = pick_one(t1, tg[end0 + 1u]);
            const A r2 = pick_one(pick_one(s2, mid), t2);
            finish(dst, operand_a, operand_b, to + 2u, r2, r2);
            if (p0 + 3u < lim) {
                const A t3 = pick_one(t2, tg[end0 + 2u]);
                const A r3 = pick_one(pick_one(s3, mid), t3);
                finish(dst, operand_a, operand_b, to + 3u, r3, r3);
            }
        }
    }
}

#define SM_VH_KERNELS(tag, S, A)                                                                               \
    template [[host_name("sm_ndimage_minmax_vhrow_" #tag "_256x4")]] kernel void                               \
    sm_ndimage_minmax_vhrow<S, A>(constant SMNdimageTilesParams&, device const S*, device const S*,            \
                                  device const S*, device S*, uint3, uint);
SM_VH_KERNELS(f32, float, float)
SM_VH_KERNELS(u8, uchar, ushort)
SM_VH_KERNELS(u16, ushort, ushort)
SM_VH_KERNELS(u32, uint, uint)
SM_VH_KERNELS(f64, ulong, ulong)
