// The block FIR kernels of the linear filters (fir_kernels.h).
//
// A window kept in an array would live in stack memory, several times slower
// than the filter itself. A recursive struct of scalars stays in registers.
#include <metal_stdlib>
#include "fir_kernels.h"
using namespace metal;

constant uint fir_kind [[function_constant(0)]];
constant uint fir_kind2 [[function_constant(1)]];
constant uint fir_form [[function_constant(2)]];
constant bool fir_wide [[function_constant(3)]];
constant bool fir_two_sources = fir_form == SM_FIR_FORM_MERGE || fir_form == SM_FIR_FORM_NORM || fir_form == SM_FIR_FORM_SQUARES;
constant bool fir_two = fir_two_sources || fir_form == SM_FIR_FORM_SPLIT;     // two filters
constant bool fir_addend = fir_form == SM_FIR_FORM_ADD || fir_form == SM_FIR_FORM_ROOT; // b is not filtered

namespace {
template <uint M> struct Reg {
    Reg<M - 1> rest;
    float x;
};
template <> struct Reg<0> {};
template <uint I, uint M> struct At {
    static float get(thread const Reg<M>& r) { return At<I, M - 1>::get(r.rest); }
    static void set(thread Reg<M>& r, float v) { At<I, M - 1>::set(r.rest, v); }
};
template <uint I> struct At<I, I + 1> {
    static float get(thread const Reg<I + 1>& r) { return r.x; }
    static void set(thread Reg<I + 1>& r, float v) { r.x = v; }
};

// Loads COUNT samples, `step` elements apart, into registers I0, I0 + 1, ...
template <uint M, uint I0, uint COUNT> struct Load {
    static void run(thread Reg<M>& r, device const float* p, int step) {
        Load<M, I0, COUNT - 1>::run(r, p, step);
        At<I0 + COUNT - 1, M>::set(r, p[int(COUNT - 1) * step]);
    }
};
template <uint M, uint I0> struct Load<M, I0, 0> {
    static void run(thread Reg<M>&, device const float*, int) {}
};
// The same for adjacent samples, four at a time.
template <uint M, uint I0, uint COUNT> struct LoadRow {
    static void run(thread Reg<M>& r, device const float* p) {
        const float4 v = float4(*(device const packed_float4*)p);
        At<I0, M>::set(r, v.x);
        At<I0 + 1, M>::set(r, v.y);
        At<I0 + 2, M>::set(r, v.z);
        At<I0 + 3, M>::set(r, v.w);
        LoadRow<M, I0 + 4, COUNT - 4>::run(r, p + 4);
    }
};
template <uint M, uint I0> struct LoadRow<M, I0, 3> {
    static void run(thread Reg<M>& r, device const float* p) {
        const float3 v = float3(*(device const packed_float3*)p);
        At<I0, M>::set(r, v.x);
        At<I0 + 1, M>::set(r, v.y);
        At<I0 + 2, M>::set(r, v.z);
    }
};
template <uint M, uint I0> struct LoadRow<M, I0, 2> {
    static void run(thread Reg<M>& r, device const float* p) {
        const float2 v = float2(*(device const packed_float2*)p);
        At<I0, M>::set(r, v.x);
        At<I0 + 1, M>::set(r, v.y);
    }
};
template <uint M, uint I0> struct LoadRow<M, I0, 1> {
    static void run(thread Reg<M>& r, device const float* p) { At<I0, M>::set(r, *p); }
};
template <uint M, uint I0> struct LoadRow<M, I0, 0> {
    static void run(thread Reg<M>&, device const float*) {}
};

// The line a block reads from.
struct Line {
    device const float* start;
    int step, length;
    uint mode;
    float cval;
    bool inside; // the block needs no sample from beyond the ends
};
// The sample at a position up to `length` beyond either end. (Farther ones
// only pad a block: any value will do, but it must come from the line.)
inline float sample(thread const Line& line, int at) {
    const int n = line.length;
    if (at < 0 || at >= n) {
        const bool low = at < 0;
        switch (line.mode) {
        case 0u: at = low ? 0 : n - 1; break;                // nearest
        case 1u: at = low ? at + n : at - n; break;          // wrap
        case 2u: at = low ? -1 - at : 2 * n - 1 - at; break; // reflect
        case 3u: at = low ? -at : 2 * n - 2 - at; break;     // mirror
        default: return line.cval;
        }
        at = clamp(at, 0, n - 1);
    }
    return line.start[long(at) * line.step];
}
template <uint M, uint I0, uint COUNT> struct LoadMapped {
    static void run(thread Reg<M>& r, thread const Line& line, int at) {
        LoadMapped<M, I0, COUNT - 1>::run(r, line, at);
        At<I0 + COUNT - 1, M>::set(r, sample(line, at + int(COUNT) - 1));
    }
};
template <uint M, uint I0> struct LoadMapped<M, I0, 0> {
    static void run(thread Reg<M>&, thread const Line&, int) {}
};
// COUNT samples from position `at` on, which `p` points to if they are inside.
template <bool ROWS, uint I0, uint COUNT, uint M>
void load(thread Reg<M>& r, thread const Line& line, device const float* p, int at) {
    if (!line.inside) LoadMapped<M, I0, COUNT>::run(r, line, at);
    else if (ROWS) LoadRow<M, I0, COUNT>::run(r, p);
    else Load<M, I0, COUNT>::run(r, p, line.step);
}

// Register I takes the value of register I + D, for I < COUNT; and the reverse.
template <uint M, uint D, uint COUNT> struct Lower {
    static void run(thread Reg<M>& r) {
        Lower<M, D, COUNT - 1>::run(r);
        At<COUNT - 1, M>::set(r, At<COUNT - 1 + D, M>::get(r));
    }
};
template <uint M, uint D> struct Lower<M, D, 0> { static void run(thread Reg<M>&) {} };
template <uint M, uint D, uint COUNT> struct Raise {
    static void run(thread Reg<M>& r) {
        At<COUNT - 1 + D, M>::set(r, At<COUNT - 1, M>::get(r));
        Raise<M, D, COUNT - 1>::run(r);
    }
};
template <uint M, uint D> struct Raise<M, D, 0> { static void run(thread Reg<M>&) {} };

// The first tap: samples times weight, added to what the sums start from.
template <uint K, uint I> struct Scale {
    static void run(thread Reg<K>& r, float w, float start) {
        Scale<K, I - 1>::run(r, w, start);
        At<I - 1, K>::set(r, fma(At<I - 1, K>::get(r), w, start));
    }
};
template <uint K> struct Scale<K, 0> { static void run(thread Reg<K>&, float, float) {} };

inline float fold(uint kind, float below, float above) {
    return kind == SM_NDIMAGE_SYMMETRY_EVEN ? below + above : below - above;
}

// D pairs of taps for each of K outputs, the farthest first: w[i] weighs the
// samples D - i steps beyond the ones already summed last. Pair i of output k
// is below[k + i] and above[k + D - 1 - i]. Only the last `count` pairs count.
template <uint K, uint D, uint k, uint i> struct Pairs {
    static float run(uint kind, thread const Reg<K + D - 1>& below, thread const Reg<K + D - 1>& above,
                     thread const float* w, float sum, uint count) {
        sum = Pairs<K, D, k, i - 1>::run(kind, below, above, w, sum, count);
        const float next = fma(fold(kind, At<k + i - 1, K + D - 1>::get(below), At<k + D - i, K + D - 1>::get(above)),
                               w[i - 1], sum);
        return D - i < count ? next : sum;
    }
    static float all(uint kind, thread const Reg<K + D - 1>& below, thread const Reg<K + D - 1>& above,
                     thread const float* w, float sum) {
        sum = Pairs<K, D, k, i - 1>::all(kind, below, above, w, sum);
        return fma(fold(kind, At<k + i - 1, K + D - 1>::get(below), At<k + D - i, K + D - 1>::get(above)), w[i - 1], sum);
    }
};
template <uint K, uint D, uint k> struct Pairs<K, D, k, 0> {
    static float run(uint, thread const Reg<K + D - 1>&, thread const Reg<K + D - 1>&, thread const float*, float sum, uint) { return sum; }
    static float all(uint, thread const Reg<K + D - 1>&, thread const Reg<K + D - 1>&, thread const float*, float sum) { return sum; }
};
template <uint K, uint D, uint k> struct PairStep {
    static void run(uint kind, thread const Reg<K + D - 1>& below, thread const Reg<K + D - 1>& above,
                    thread const float* w, thread Reg<K>& sums, uint count) {
        PairStep<K, D, k - 1>::run(kind, below, above, w, sums, count);
        At<k - 1, K>::set(sums, Pairs<K, D, k - 1, D>::run(kind, below, above, w, At<k - 1, K>::get(sums), count));
    }
    static void all(uint kind, thread const Reg<K + D - 1>& below, thread const Reg<K + D - 1>& above,
                    thread const float* w, thread Reg<K>& sums) {
        PairStep<K, D, k - 1>::all(kind, below, above, w, sums);
        At<k - 1, K>::set(sums, Pairs<K, D, k - 1, D>::all(kind, below, above, w, At<k - 1, K>::get(sums)));
    }
};
template <uint K, uint D> struct PairStep<K, D, 0> {
    static void run(uint, thread const Reg<K + D - 1>&, thread const Reg<K + D - 1>&, thread const float*, thread Reg<K>&, uint) {}
    static void all(uint, thread const Reg<K + D - 1>&, thread const Reg<K + D - 1>&, thread const float*, thread Reg<K>&) {}
};

// D single taps in ascending order: w[i] weighs window[k + i]. The first `count` count.
template <uint K, uint D, uint k, uint i> struct Taps {
    static float run(thread const Reg<K + D - 1>& window, thread const float* w, float sum, uint count) {
        sum = Taps<K, D, k, i - 1>::run(window, w, sum, count);
        const float next = fma(At<k + i - 1, K + D - 1>::get(window), w[i - 1], sum);
        return i <= count ? next : sum;
    }
    static float all(thread const Reg<K + D - 1>& window, thread const float* w, float sum) {
        sum = Taps<K, D, k, i - 1>::all(window, w, sum);
        return fma(At<k + i - 1, K + D - 1>::get(window), w[i - 1], sum);
    }
};
template <uint K, uint D, uint k> struct Taps<K, D, k, 0> {
    static float run(thread const Reg<K + D - 1>&, thread const float*, float sum, uint) { return sum; }
    static float all(thread const Reg<K + D - 1>&, thread const float*, float sum) { return sum; }
};
template <uint K, uint D, uint k> struct TapStep {
    static void run(thread const Reg<K + D - 1>& window, thread const float* w, thread Reg<K>& sums, uint count) {
        TapStep<K, D, k - 1>::run(window, w, sums, count);
        At<k - 1, K>::set(sums, Taps<K, D, k - 1, D>::run(window, w, At<k - 1, K>::get(sums), count));
    }
    static void all(thread const Reg<K + D - 1>& window, thread const float* w, thread Reg<K>& sums) {
        TapStep<K, D, k - 1>::all(window, w, sums);
        At<k - 1, K>::set(sums, Taps<K, D, k - 1, D>::all(window, w, At<k - 1, K>::get(sums)));
    }
};
template <uint K, uint D> struct TapStep<K, D, 0> {
    static void run(thread const Reg<K + D - 1>&, thread const float*, thread Reg<K>&, uint) {}
    static void all(thread const Reg<K + D - 1>&, thread const float*, thread Reg<K>&) {}
};

template <uint D> void load_weights(thread float* w, constant float* from) {
#pragma unroll
    for (uint i = 0; i < D; ++i) w[i] = from[i];
}

// The exact widening of a float32 as the two words of a double. Metal
// arithmetic produces no subnormals; one passed through unchanged is kept.
inline uint2 widen(float value) {
    const uint bits = as_type<uint>(value), magnitude = bits & 0x7FFFFFFFu, sign = bits & 0x80000000u;
    if (magnitude < 0x00800000u) { // zero or subnormal: magnitude * 2^-149
        if (magnitude == 0u) return uint2(0u, sign);
        const uint top = 31u - clz(magnitude);
        const uint fraction = (magnitude << (23u - top)) & 0x007FFFFFu;
        return uint2(fraction << 29, sign | ((874u + top) << 20) | (fraction >> 3));
    }
    uint high = (magnitude >> 3) + 0x38000000u;
    if (magnitude >= 0x7F800000u) high = 0x7FF00000u | ((magnitude & 0x007FFFFFu) >> 3) | (magnitude > 0x7F800000u ? 0x00080000u : 0u);
    return uint2(bits << 29, sign | high);
}

inline void store(device float* p, ulong at, float value, bool wide) {
    if (wide) *(device uint2*)(p + 2 * at) = widen(value);
    else p[at] = value;
}
// The first `count` outputs, `step` elements apart from element `at` on.
template <uint K, uint k> struct Store {
    static void run(thread const Reg<K>& r, device float* p, ulong at, ulong step, uint count, bool wide) {
        Store<K, k - 1>::run(r, p, at, step, count, wide);
        if (k <= count) store(p, at + (k - 1) * step, At<k - 1, K>::get(r), wide);
    }
};
template <uint K> struct Store<K, 0> {
    static void run(thread const Reg<K>&, device float*, ulong, ulong, uint, bool) {}
};
template <uint K, uint k> struct StoreRow { // k a multiple of 4
    static void run(thread const Reg<K>& r, device float* p, bool wide) {
        StoreRow<K, k - 4>::run(r, p, wide);
        const float4 v = float4(At<k - 4, K>::get(r), At<k - 3, K>::get(r), At<k - 2, K>::get(r), At<k - 1, K>::get(r));
        if (wide) {
            device packed_uint4* q = (device packed_uint4*)(p + 2 * (k - 4));
            q[0] = packed_uint4(uint4(widen(v.x), widen(v.y)));
            q[1] = packed_uint4(uint4(widen(v.z), widen(v.w)));
        } else *(device packed_float4*)(p + (k - 4)) = packed_float4(v);
    }
};
template <uint K> struct StoreRow<K, 0> {
    static void run(thread const Reg<K>&, device float*, bool) {}
};
template <bool ROWS, uint K> void store(thread const Reg<K>& r, device float* p, ulong at, int step, uint count, bool wide) {
    if (ROWS && count == K) StoreRow<K, K>::run(r, p + (wide ? 2 * at : at), wide);
    else Store<K, K>::run(r, p, at, ulong(step), count, wide);
}
// What the form makes of F(a) and G(b), or of F(a) and b.
inline float combine(float x, float y) {
    switch (fir_form) {
    case SM_FIR_FORM_ADD:
    case SM_FIR_FORM_MERGE: return x + y;
    case SM_FIR_FORM_NORM: return sqrt(x * x + y * y);
    case SM_FIR_FORM_SQUARES: return x * x + y * y;
    case SM_FIR_FORM_ROOT: return sqrt(x * x + y);
    default: return x;
    }
}
template <uint K, uint k> struct Combine {
    static void run(thread Reg<K>& a, thread const Reg<K>& b) {
        Combine<K, k - 1>::run(a, b);
        At<k - 1, K>::set(a, combine(At<k - 1, K>::get(a), At<k - 1, K>::get(b)));
    }
};
template <uint K> struct Combine<K, 0> { static void run(thread Reg<K>&, thread const Reg<K>&) {} };

struct Buffers {
    device const float* a;
    device const float* b;
    device float* d;
    device float* e;
    constant float* weights;
};

// The buffers as if each held the whole array. A double takes two floats.
inline Buffers whole(constant SMNdimageFirParams& p, device const float* a, device const float* b, device float* d,
                     device float* e, constant float* weights) {
    return Buffers{a - ulong(p.skip[0]), b - ulong(p.skip[1]), d - ulong(p.skip[2]) * (fir_wide ? 2ul : 1ul),
                   e - ulong(p.skip[3]), weights};
}

// `count` outputs from `position` on, of the line that starts at element `line`.
template <bool ROWS, uint K, uint D>
void fir(constant SMNdimageFirParams& p, Buffers at, ulong line, int position, uint count) {
    const int step = ROWS ? 1 : int(p.source_stride), n = int(p.length), taps = int(p.taps);
    const int out_step = ROWS ? 1 : int(p.stride);
    const int first = position - int(p.before); // the first sample of the first output
    const ulong out = line + ulong(position) * ulong(out_step);
    constant float* const w = at.weights + p.weights[0];
    constant float* const w2 = at.weights + p.weights[1];
    Line from{at.a + line, step, n, p.mode, p.cval, false};
    float tap[D];
    Reg<K> sums, sums2;

    if (fir_kind == SM_NDIMAGE_SYMMETRY_NONE) {
        const int rounded = (taps - 1 + int(D) - 1) / int(D) * int(D);
        from.inside = first >= 0 && first + int(K) + rounded <= n;
        device const float* s = from.start + long(first) * step;
        load<ROWS, 0, K>(sums, from, s + long(taps - 1) * step, first + taps - 1);
        Scale<K, K>::run(sums, w[taps - 1], w[taps]);
        Reg<K + D - 1> window;
        load<ROWS, 0, K - 1>(window, from, s, first);
        s += long(K - 1) * step;
        for (int j = 0; j < taps - 1; j += int(D), s += long(D) * step) {
            load<ROWS, K - 1, D>(window, from, s, first + int(K) - 1 + j);
            load_weights<D>(tap, w + j);
            if (j + int(D) <= taps - 1) TapStep<K, D, K>::all(window, tap, sums);
            else TapStep<K, D, K>::run(window, tap, sums, uint(taps - 1 - j));
            Lower<K + D - 1, D, K - 1>::run(window);
        }
        if (fir_addend) {
            const Line more{at.b + line, out_step, n, p.mode, p.cval, position + int(K) <= n};
            load<ROWS, 0, K>(sums2, more, at.b + out, position);
            Combine<K, K>::run(sums, sums2);
        }
        store<ROWS>(sums, at.d, out, out_step, count, fir_wide);
        return;
    }

    const int radius = taps / 2, rounded = (radius + int(D) - 1) / int(D) * int(D), centre = first + radius;
    from.inside = centre >= rounded && centre + int(K) + rounded <= n;
    const Line from2{at.b + line, step, n, p.mode, p.cval2, from.inside};
    device const float* s = from.start + long(centre) * step;
    device const float* t = from2.start + long(centre) * step;
    load<ROWS, 0, K>(sums, from, s, centre);
    if (fir_two) {
        if (fir_two_sources) load<ROWS, 0, K>(sums2, from2, t, centre);
        else sums2 = sums;
        Scale<K, K>::run(sums2, w2[radius], w2[taps]);
    }
    Scale<K, K>::run(sums, w[radius], w[taps]);
    // below holds the samples from `reach` steps before the outputs upwards, above
    // those up to `reach` steps behind them; both close in on the outputs.
    int reach = rounded;
    Reg<K + D - 1> below, above, below2, above2;
    load<ROWS, 0, K - 1>(below, from, s - long(reach) * step, centre - reach);
    load<ROWS, D, K - 1>(above, from, s + long(reach + 1) * step, centre + reach + 1);
    if (fir_two_sources) {
        load<ROWS, 0, K - 1>(below2, from2, t - long(reach) * step, centre - reach);
        load<ROWS, D, K - 1>(above2, from2, t + long(reach + 1) * step, centre + reach + 1);
    }
    long low = long(int(K) - 1 - reach) * step, high = long(reach - int(D) + 1) * step;
    const long move = long(D) * step;
    for (; reach > 0; reach -= int(D), low += move, high -= move) {
        const bool all = reach <= radius; // only the first step may have pairs to spare
        const uint pairs = uint(radius + int(D) - reach);
        load<ROWS, K - 1, D>(below, from, s + low, centre + int(K) - 1 - reach);
        load<ROWS, 0, D>(above, from, s + high, centre + reach - int(D) + 1);
        load_weights<D>(tap, w + radius - reach);
        if (all) PairStep<K, D, K>::all(fir_kind, below, above, tap, sums);
        else PairStep<K, D, K>::run(fir_kind, below, above, tap, sums, pairs);
        if (fir_two) {
            load_weights<D>(tap, w2 + radius - reach);
            if (fir_two_sources) {
                load<ROWS, K - 1, D>(below2, from2, t + low, centre + int(K) - 1 - reach);
                load<ROWS, 0, D>(above2, from2, t + high, centre + reach - int(D) + 1);
                if (all) PairStep<K, D, K>::all(fir_kind2, below2, above2, tap, sums2);
                else PairStep<K, D, K>::run(fir_kind2, below2, above2, tap, sums2, pairs);
                Lower<K + D - 1, D, K - 1>::run(below2);
                Raise<K + D - 1, D, K - 1>::run(above2);
            } else if (all) PairStep<K, D, K>::all(fir_kind2, below, above, tap, sums2);
            else PairStep<K, D, K>::run(fir_kind2, below, above, tap, sums2, pairs);
        }
        Lower<K + D - 1, D, K - 1>::run(below);
        Raise<K + D - 1, D, K - 1>::run(above);
    }
    if (fir_addend) {
        const Line more{at.b + line, out_step, n, p.mode, p.cval, position + int(K) <= n};
        load<ROWS, 0, K>(sums2, more, at.b + out, position);
    }
    if (fir_addend || fir_two_sources) Combine<K, K>::run(sums, sums2);
    store<ROWS>(sums, at.d, out, out_step, count, fir_wide);
    if (fir_form == SM_FIR_FORM_SPLIT) store<ROWS>(sums2, at.e, out, out_step, count, false);
}
} // namespace

#define SM_FIR_COLUMNS(name, K, D)                                                                                     \
    kernel void name(constant SMNdimageFirParams& p [[buffer(0)]], device const float* a [[buffer(1)]],                \
                     device const float* b [[buffer(2)]], device float* d [[buffer(3)]], device float* e [[buffer(4)]], \
                     constant float* weights [[buffer(5)]], uint3 at [[thread_position_in_grid]]) {                    \
        const uint position = p.first + at.y * K;                                                                      \
        if (at.x >= p.width || position >= p.end) return;                                                              \
        const ulong line = ulong(p.first_z + at.z) * p.length * p.stride + at.x;                                       \
        fir<false, K, D>(p, whole(p, a, b, d, e, weights), line, int(position), min(uint(K), p.end - position));   \
    }
#define SM_FIR_ROWS(name, K, D)                                                                                        \
    kernel void name(constant SMNdimageFirParams& p [[buffer(0)]], device const float* a [[buffer(1)]],                \
                     device const float* b [[buffer(2)]], device float* d [[buffer(3)]], device float* e [[buffer(4)]], \
                     constant float* weights [[buffer(5)]], uint2 at [[thread_position_in_grid]]) {                    \
        const uint position = at.x * K, row = p.first + at.y;                                                          \
        if (position >= p.length || row >= p.end) return;                                                              \
        fir<true, K, D>(p, whole(p, a, b, d, e, weights), ulong(row) * p.length, int(position),                        \
                        min(uint(K), p.length - position));                                                       \
    }
SM_FIR_COLUMNS(sm_ndimage_fir_columns, 8, 4)
SM_FIR_ROWS(sm_ndimage_fir_rows, 4, 4)
