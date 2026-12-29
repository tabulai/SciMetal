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
constant uint fir_dst_type [[function_constant(3)]];
constant uint fir_src_type [[function_constant(4)]];
constant uint fir_kind_x [[function_constant(5)]];
constant uint fir_kind_x2 [[function_constant(6)]];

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

inline float load_src(device const uchar* raw, int idx) {
    if (fir_src_type == SM_FIR_TYPE_U8) return float(raw[idx]);
    if (fir_src_type == SM_FIR_TYPE_I8) return float(((device const char*)raw)[idx]);
    if (fir_src_type == SM_FIR_TYPE_U16) return float(((device const ushort*)raw)[idx]);
    if (fir_src_type == SM_FIR_TYPE_I16) return float(((device const short*)raw)[idx]);
    return ((device const float*)raw)[idx];
}
inline float4 load_src4(device const uchar* raw, int idx) {
    if (fir_src_type == SM_FIR_TYPE_U8) return float4(uchar4(*(device const packed_uchar4*)(raw + idx)));
    if (fir_src_type == SM_FIR_TYPE_I8) return float4(char4(*(device const packed_char4*)((device const char*)raw + idx)));
    if (fir_src_type == SM_FIR_TYPE_U16) return float4(ushort4(*(device const packed_ushort4*)((device const ushort*)raw + idx)));
    if (fir_src_type == SM_FIR_TYPE_I16) return float4(short4(*(device const packed_short4*)((device const short*)raw + idx)));
    return float4(*(device const packed_float4*)((device const float*)raw + idx));
}
inline float3 load_src3(device const uchar* raw, int idx) {
    if (fir_src_type == SM_FIR_TYPE_U8) return float3(uchar3(*(device const packed_uchar3*)(raw + idx)));
    if (fir_src_type == SM_FIR_TYPE_I8) return float3(char3(*(device const packed_char3*)((device const char*)raw + idx)));
    if (fir_src_type == SM_FIR_TYPE_U16) return float3(ushort3(*(device const packed_ushort3*)((device const ushort*)raw + idx)));
    if (fir_src_type == SM_FIR_TYPE_I16) return float3(short3(*(device const packed_short3*)((device const short*)raw + idx)));
    return float3(*(device const packed_float3*)((device const float*)raw + idx));
}

template <bool TYPED>
inline float load1(device const uchar* raw, int idx) {
    return TYPED ? load_src(raw, idx) : ((device const float*)raw)[idx];
}
template <bool TYPED>
inline float3 load3(device const uchar* raw, int idx) {
    return TYPED ? load_src3(raw, idx) : float3(*(device const packed_float3*)((device const float*)raw + idx));
}
template <bool TYPED>
inline float4 load4(device const uchar* raw, int idx) {
    return TYPED ? load_src4(raw, idx) : float4(*(device const packed_float4*)((device const float*)raw + idx));
}

// Loads COUNT samples, `step` elements apart, into registers I0, I0 + 1, ...
template <bool TYPED, uint M, uint I0, uint COUNT> struct Load {
    static void run(thread Reg<M>& r, device const uchar* base, int offset, int step) {
        Load<TYPED, M, I0, COUNT - 1>::run(r, base, offset, step);
        At<I0 + COUNT - 1, M>::set(r, load1<TYPED>(base, offset + int(COUNT - 1) * step));
    }
};
template <bool TYPED, uint M, uint I0> struct Load<TYPED, M, I0, 0> {
    static void run(thread Reg<M>&, device const uchar*, int, int) {}
};
// The same for adjacent samples, four at a time.
template <bool TYPED, uint M, uint I0, uint COUNT> struct LoadRow {
    static void run(thread Reg<M>& r, device const uchar* base, int offset) {
        const float4 v = load4<TYPED>(base, offset);
        At<I0, M>::set(r, v.x);
        At<I0 + 1, M>::set(r, v.y);
        At<I0 + 2, M>::set(r, v.z);
        At<I0 + 3, M>::set(r, v.w);
        LoadRow<TYPED, M, I0 + 4, COUNT - 4>::run(r, base, offset + 4);
    }
};
template <bool TYPED, uint M, uint I0> struct LoadRow<TYPED, M, I0, 3> {
    static void run(thread Reg<M>& r, device const uchar* base, int offset) {
        const float3 v = load3<TYPED>(base, offset);
        At<I0, M>::set(r, v.x);
        At<I0 + 1, M>::set(r, v.y);
        At<I0 + 2, M>::set(r, v.z);
    }
};
template <bool TYPED, uint M, uint I0> struct LoadRow<TYPED, M, I0, 2> {
    static void run(thread Reg<M>& r, device const uchar* base, int offset) {
        At<I0, M>::set(r, load1<TYPED>(base, offset));
        At<I0 + 1, M>::set(r, load1<TYPED>(base, offset + 1));
    }
};
template <bool TYPED, uint M, uint I0> struct LoadRow<TYPED, M, I0, 1> {
    static void run(thread Reg<M>& r, device const uchar* base, int offset) {
        At<I0, M>::set(r, load1<TYPED>(base, offset));
    }
};
template <bool TYPED, uint M, uint I0> struct LoadRow<TYPED, M, I0, 0> {
    static void run(thread Reg<M>&, device const uchar*, int) {}
};

// The line a block reads from.
template <bool TYPED>
struct Line {
    device const uchar* base;
    int start, step, length;
    uint mode;
    float cval;
    bool inside; // the block needs no sample from beyond the ends
};

inline int extend_1d(int at, int n, uint mode) {
    if (at >= 0 && at < n) return at;
    const bool low = at < 0;
    switch (mode) {
    case 0u: at = low ? 0 : n - 1; break;                // nearest
    case 1u: at = low ? at + n : at - n; break;          // wrap
    case 2u: at = low ? -1 - at : 2 * n - 1 - at; break; // reflect
    case 3u: at = low ? -at : 2 * n - 2 - at; break;     // mirror
    default: return -1;
    }
    return clamp(at, 0, n - 1);
}

template <bool TYPED>
inline float sample(thread const Line<TYPED>& line, int at) {
    const int q = extend_1d(at, line.length, line.mode);
    if (q < 0) return line.cval;
    return load1<TYPED>(line.base, line.start + q * line.step);
}
template <bool TYPED, uint M, uint I0, uint COUNT> struct LoadMapped {
    static void run(thread Reg<M>& r, thread const Line<TYPED>& line, int at) {
        LoadMapped<TYPED, M, I0, COUNT - 1>::run(r, line, at);
        At<I0 + COUNT - 1, M>::set(r, sample(line, at + int(COUNT) - 1));
    }
};
template <bool TYPED, uint M, uint I0> struct LoadMapped<TYPED, M, I0, 0> {
    static void run(thread Reg<M>&, thread const Line<TYPED>&, int) {}
};
template <bool ROWS, uint I0, uint COUNT, bool TYPED, uint M>
void load(thread Reg<M>& r, thread const Line<TYPED>& line, int offset, int at) {
    if (!line.inside) LoadMapped<TYPED, M, I0, COUNT>::run(r, line, at);
    else if (ROWS) LoadRow<TYPED, M, I0, COUNT>::run(r, line.base, offset);
    else Load<TYPED, M, I0, COUNT>::run(r, line.base, offset, line.step);
}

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

// Shared-load dual PairStep for SPLIT (handles both matching and mixed EVEN/ODD symmetries).
template <uint K, uint D, uint k, uint i> struct DualPairs {
    static void run(uint kind1, uint kind2, thread const Reg<K + D - 1>& below, thread const Reg<K + D - 1>& above,
                    thread const float* w1, thread const float* w2, thread float& s1, thread float& s2, uint count) {
        DualPairs<K, D, k, i - 1>::run(kind1, kind2, below, above, w1, w2, s1, s2, count);
        const float b = At<k + i - 1, K + D - 1>::get(below), a = At<k + D - i, K + D - 1>::get(above);
        const float p1 = fold(kind1, b, a);
        const float p2 = kind1 == kind2 ? p1 : fold(kind2, b, a);
        const float n1 = fma(p1, w1[i - 1], s1);
        const float n2 = fma(p2, w2[i - 1], s2);
        s1 = D - i < count ? n1 : s1;
        s2 = D - i < count ? n2 : s2;
    }
    static void all(uint kind1, uint kind2, thread const Reg<K + D - 1>& below, thread const Reg<K + D - 1>& above,
                    thread const float* w1, thread const float* w2, thread float& s1, thread float& s2) {
        DualPairs<K, D, k, i - 1>::all(kind1, kind2, below, above, w1, w2, s1, s2);
        const float b = At<k + i - 1, K + D - 1>::get(below), a = At<k + D - i, K + D - 1>::get(above);
        const float p1 = fold(kind1, b, a);
        const float p2 = kind1 == kind2 ? p1 : fold(kind2, b, a);
        s1 = fma(p1, w1[i - 1], s1);
        s2 = fma(p2, w2[i - 1], s2);
    }
};
template <uint K, uint D, uint k> struct DualPairs<K, D, k, 0> {
    static void run(uint, uint, thread const Reg<K + D - 1>&, thread const Reg<K + D - 1>&,
                    thread const float*, thread const float*, thread float&, thread float&, uint) {}
    static void all(uint, uint, thread const Reg<K + D - 1>&, thread const Reg<K + D - 1>&,
                    thread const float*, thread const float*, thread float&, thread float&) {}
};
template <uint K, uint D, uint k> struct DualPairStep {
    static void run(uint kind1, uint kind2, thread const Reg<K + D - 1>& below, thread const Reg<K + D - 1>& above,
                    thread const float* w1, thread const float* w2, thread Reg<K>& sums1, thread Reg<K>& sums2, uint count) {
        DualPairStep<K, D, k - 1>::run(kind1, kind2, below, above, w1, w2, sums1, sums2, count);
        float s1 = At<k - 1, K>::get(sums1), s2 = At<k - 1, K>::get(sums2);
        DualPairs<K, D, k - 1, D>::run(kind1, kind2, below, above, w1, w2, s1, s2, count);
        At<k - 1, K>::set(sums1, s1);
        At<k - 1, K>::set(sums2, s2);
    }
    static void all(uint kind1, uint kind2, thread const Reg<K + D - 1>& below, thread const Reg<K + D - 1>& above,
                    thread const float* w1, thread const float* w2, thread Reg<K>& sums1, thread Reg<K>& sums2) {
        DualPairStep<K, D, k - 1>::all(kind1, kind2, below, above, w1, w2, sums1, sums2);
        float s1 = At<k - 1, K>::get(sums1), s2 = At<k - 1, K>::get(sums2);
        DualPairs<K, D, k - 1, D>::all(kind1, kind2, below, above, w1, w2, s1, s2);
        At<k - 1, K>::set(sums1, s1);
        At<k - 1, K>::set(sums2, s2);
    }
};
template <uint K, uint D> struct DualPairStep<K, D, 0> {
    static void run(uint, uint, thread const Reg<K + D - 1>&, thread const Reg<K + D - 1>&,
                    thread const float*, thread const float*, thread Reg<K>&, thread Reg<K>&, uint) {}
    static void all(uint, uint, thread const Reg<K + D - 1>&, thread const Reg<K + D - 1>&,
                    thread const float*, thread const float*, thread Reg<K>&, thread Reg<K>&) {}
};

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

inline uint2 widen(float value) {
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

inline int fir_int32(float x) {
    int r = select(int(x), INT_MAX, x >= 2147483648.0f);
    r = select(r, INT_MIN, x <= -2147483648.0f);
    return select(r, 0, isnan(x));
}
inline int4 fir_int32_4(float4 x) {
    int4 r = select(int4(x), int4(INT_MAX), x >= 2147483648.0f);
    r = select(r, int4(INT_MIN), x <= -2147483648.0f);
    return select(r, int4(0), isnan(x));
}
inline uint fir_uint32(float x) {
    const uint r = select(uint(x), UINT_MAX, x >= 4294967296.0f);
    return select(0u, r, x >= 0.0f);
}
inline uint4 fir_uint32_4(float4 x) {
    const uint4 r = select(uint4(x), uint4(UINT_MAX), x >= 4294967296.0f);
    return select(uint4(0u), r, x >= 0.0f);
}

inline void store_typed(device uchar* p, uint at, float value) {
    if (fir_dst_type == SM_FIR_TYPE_F32) ((device float*)p)[at] = value;
    else if (fir_dst_type == SM_FIR_TYPE_F64) ((device uint2*)p)[at] = widen(value);
    else if (fir_dst_type == SM_FIR_TYPE_U8) p[at] = uchar(fir_int32(value) & 0xFF);
    else if (fir_dst_type == SM_FIR_TYPE_I8) ((device char*)p)[at] = char(fir_int32(value) & 0xFF);
    else if (fir_dst_type == SM_FIR_TYPE_U16) ((device ushort*)p)[at] = ushort(fir_int32(value) & 0xFFFF);
    else if (fir_dst_type == SM_FIR_TYPE_I16) ((device short*)p)[at] = short(fir_int32(value) & 0xFFFF);
    else if (fir_dst_type == SM_FIR_TYPE_I32) ((device int*)p)[at] = fir_int32(value);
    else if (fir_dst_type == SM_FIR_TYPE_U32) ((device uint*)p)[at] = fir_uint32(value);
}
inline void store_typed4(device uchar* p, uint at, float4 v) {
    if (fir_dst_type == SM_FIR_TYPE_F32) {
        *(device packed_float4*)((device float*)p + at) = packed_float4(v);
    } else if (fir_dst_type == SM_FIR_TYPE_F64) {
        device packed_uint4* q = (device packed_uint4*)((device uint2*)p + at);
        q[0] = packed_uint4(uint4(widen(v.x), widen(v.y)));
        q[1] = packed_uint4(uint4(widen(v.z), widen(v.w)));
    } else if (fir_dst_type == SM_FIR_TYPE_U8) {
        *(device packed_uchar4*)(p + at) = packed_uchar4(uchar4(fir_int32_4(v) & 0xFF));
    } else if (fir_dst_type == SM_FIR_TYPE_I8) {
        *(device packed_char4*)((device char*)p + at) = packed_char4(as_type<char4>(uchar4(fir_int32_4(v) & 0xFF)));
    } else if (fir_dst_type == SM_FIR_TYPE_U16) {
        *(device packed_ushort4*)((device ushort*)p + at) = packed_ushort4(ushort4(fir_int32_4(v) & 0xFFFF));
    } else if (fir_dst_type == SM_FIR_TYPE_I16) {
        *(device packed_short4*)((device short*)p + at) = packed_short4(as_type<short4>(ushort4(fir_int32_4(v) & 0xFFFF)));
    } else if (fir_dst_type == SM_FIR_TYPE_I32) {
        *(device packed_int4*)((device int*)p + at) = packed_int4(fir_int32_4(v));
    } else if (fir_dst_type == SM_FIR_TYPE_U32) {
        *(device packed_uint4*)((device uint*)p + at) = packed_uint4(fir_uint32_4(v));
    }
}

template <bool TYPED, uint K, uint k> struct Store {
    static void run(thread const Reg<K>& r, device uchar* p, uint at, uint step, uint count) {
        Store<TYPED, K, k - 1>::run(r, p, at, step, count);
        if (k <= count) {
            if (TYPED) store_typed(p, at + (k - 1u) * step, At<k - 1, K>::get(r));
            else ((device float*)p)[at + (k - 1u) * step] = At<k - 1, K>::get(r);
        }
    }
};
template <bool TYPED, uint K> struct Store<TYPED, K, 0> {
    static void run(thread const Reg<K>&, device uchar*, uint, uint, uint) {}
};
template <bool TYPED, uint K, uint k> struct StoreRow {
    static void run(thread const Reg<K>& r, device uchar* p, uint at) {
        StoreRow<TYPED, K, k - 4>::run(r, p, at);
        const float4 v = float4(At<k - 4, K>::get(r), At<k - 3, K>::get(r), At<k - 2, K>::get(r), At<k - 1, K>::get(r));
        if (TYPED) store_typed4(p, at + (k - 4u), v);
        else *(device packed_float4*)((device float*)p + at + (k - 4u)) = packed_float4(v);
    }
};
template <bool TYPED, uint K> struct StoreRow<TYPED, K, 0> {
    static void run(thread const Reg<K>&, device uchar*, uint) {}
};
template <bool ROWS, bool TYPED, uint K> void store_out(thread const Reg<K>& r, device uchar* p, uint at, uint step, uint count) {
    if (ROWS && count == K) StoreRow<TYPED, K, K>::run(r, p, at);
    else Store<TYPED, K, K>::run(r, p, at, step, count);
}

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
    device const uchar* a;
    device const uchar* b;
    device uchar* d;
    device uchar* e;
    constant float* weights;
    uint skip[4];
};

template <bool ROWS, uint K, uint D>
void fir(constant SMNdimageFirParams& p, Buffers at, uint line, int position, uint count) {
    const int step = ROWS ? 1 : int(p.source_stride), n = int(p.length), taps = int(p.taps);
    const uint out_step = ROWS ? 1u : p.stride;
    const int first = position - int(p.before);
    const int out_a = int(line - at.skip[0]);
    const int out_b = int(line - at.skip[1]);
    const uint out_d = line + uint(position) * out_step - at.skip[2];
    const uint out_e = line + uint(position) * out_step - at.skip[3];
    constant float* const w = at.weights + p.weights[0];
    constant float* const w2 = at.weights + p.weights[1];
    Line<true> from{at.a, out_a, step, n, p.mode, p.cval, false};
    float tap[D];
    Reg<K> sums, sums2;

    if (fir_kind == SM_NDIMAGE_SYMMETRY_NONE) {
        const int rounded = (taps - 1 + int(D) - 1) / int(D) * int(D);
        from.inside = first >= 0 && first + int(K) + rounded <= n;
        int s = from.start + first * step;
        load<ROWS, 0, K>(sums, from, s + (taps - 1) * step, first + taps - 1);
        Scale<K, K>::run(sums, w[taps - 1], w[taps]);
        Reg<K + D - 1> window;
        load<ROWS, 0, K - 1>(window, from, s, first);
        s += (int(K) - 1) * step;
        for (int j = 0; j < taps - 1; j += int(D), s += int(D) * step) {
            load<ROWS, K - 1, D>(window, from, s, first + int(K) - 1 + j);
            load_weights<D>(tap, w + j);
            if (j + int(D) <= taps - 1) TapStep<K, D, K>::all(window, tap, sums);
            else TapStep<K, D, K>::run(window, tap, sums, uint(taps - 1 - j));
            Lower<K + D - 1, D, K - 1>::run(window);
        }
        if (fir_addend) {
            const Line<false> more{at.b, out_b, int(out_step), n, p.mode, p.cval, position + int(K) <= n};
            load<ROWS, 0, K>(sums2, more, out_b + position * int(out_step), position);
            Combine<K, K>::run(sums, sums2);
        }
        store_out<ROWS, true>(sums, at.d, out_d, out_step, count);
        return;
    }

    const int radius = taps / 2, rounded = (radius + int(D) - 1) / int(D) * int(D), centre = first + radius;
    from.inside = centre >= rounded && centre + int(K) + rounded <= n;
    const Line<false> from2{at.b, out_b, step, n, p.mode, p.cval2, from.inside};
    const int s = from.start + centre * step;
    const int t = from2.start + centre * step;
    load<ROWS, 0, K>(sums, from, s, centre);
    if (fir_two) {
        if (fir_two_sources) load<ROWS, 0, K>(sums2, from2, t, centre);
        else sums2 = sums;
        Scale<K, K>::run(sums2, w2[radius], w2[taps]);
    }
    Scale<K, K>::run(sums, w[radius], w[taps]);
    int reach = rounded;
    Reg<K + D - 1> below, above, below2, above2;
    load<ROWS, 0, K - 1>(below, from, s - reach * step, centre - reach);
    load<ROWS, D, K - 1>(above, from, s + (reach + 1) * step, centre + reach + 1);
    if (fir_two_sources) {
        load<ROWS, 0, K - 1>(below2, from2, t - reach * step, centre - reach);
        load<ROWS, D, K - 1>(above2, from2, t + (reach + 1) * step, centre + reach + 1);
    }
    int low = (int(K) - 1 - reach) * step, high = (reach - int(D) + 1) * step;
    const int move = int(D) * step;
    for (; reach > 0; reach -= int(D), low += move, high -= move) {
        const bool all = reach <= radius;
        const uint pairs = uint(radius + int(D) - reach);
        load<ROWS, K - 1, D>(below, from, s + low, centre + int(K) - 1 - reach);
        load<ROWS, 0, D>(above, from, s + high, centre + reach - int(D) + 1);
        load_weights<D>(tap, w + radius - reach);
        if (fir_form == SM_FIR_FORM_SPLIT) {
            float tap2[D];
            load_weights<D>(tap2, w2 + radius - reach);
            if (all) DualPairStep<K, D, K>::all(fir_kind, fir_kind2, below, above, tap, tap2, sums, sums2);
            else DualPairStep<K, D, K>::run(fir_kind, fir_kind2, below, above, tap, tap2, sums, sums2, pairs);
        } else {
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
        }
        Lower<K + D - 1, D, K - 1>::run(below);
        Raise<K + D - 1, D, K - 1>::run(above);
    }
    if (fir_addend) {
        const Line<false> more{at.b, out_b, int(out_step), n, p.mode, p.cval, position + int(K) <= n};
        load<ROWS, 0, K>(sums2, more, out_b + position * int(out_step), position);
    }
    if (fir_addend || fir_two_sources) Combine<K, K>::run(sums, sums2);
    store_out<ROWS, true>(sums, at.d, out_d, out_step, count);
    if (fir_form == SM_FIR_FORM_SPLIT) store_out<ROWS, false>(sums2, at.e, out_e, out_step, count);
}
} // namespace

#define SM_FIR_COLUMNS(name, K, D)                                                                                     \
    kernel void name(constant SMNdimageFirParams& p [[buffer(0)]], device const uchar* a [[buffer(1)]],                \
                     device const uchar* b [[buffer(2)]], device uchar* d [[buffer(3)]], device uchar* e [[buffer(4)]], \
                     constant float* weights [[buffer(5)]], uint3 at [[thread_position_in_grid]]) {                    \
        const uint position = p.first + at.y * K;                                                                      \
        if (at.x >= p.width || position >= p.end) return;                                                              \
        const uint line = (p.first_z + at.z) * p.length * p.stride + at.x;                                             \
        const Buffers buf{a, b, d, e, weights, {p.skip[0], p.skip[1], p.skip[2], p.skip[3]}};                          \
        fir<false, K, D>(p, buf, line, int(position), min(uint(K), p.end - position));                                 \
    }
#define SM_FIR_ROWS(name, K, D)                                                                                        \
    kernel void name(constant SMNdimageFirParams& p [[buffer(0)]], device const uchar* a [[buffer(1)]],                \
                     device const uchar* b [[buffer(2)]], device uchar* d [[buffer(3)]], device uchar* e [[buffer(4)]], \
                     constant float* weights [[buffer(5)]], uint2 at [[thread_position_in_grid]]) {                    \
        const uint position = at.x * K, row = p.first + at.y;                                                          \
        if (position >= p.length || row >= p.end) return;                                                              \
        const Buffers buf{a, b, d, e, weights, {p.skip[0], p.skip[1], p.skip[2], p.skip[3]}};                          \
        fir<true, K, D>(p, buf, row * p.length, int(position), min(uint(K), p.length - position));                     \
    }
SM_FIR_COLUMNS(sm_ndimage_fir_columns, 8, 4)
SM_FIR_ROWS(sm_ndimage_fir_rows, 4, 4)
SM_FIR_ROWS(sm_ndimage_fir_rows8, 8, 4)

// Helper: evaluate 1-D FIR at N positions spaced by `pos_stride` in threadgroup memory,
// matching the exact FMA summation order of `fir()` and `filters_cpu_fir.cpp` bit-for-bit!
template <uint N>
inline void eval_tgN(uint kind, threadgroup const float* base, uint tap_stride, uint pos_stride,
                     uint taps, constant float* w, thread float (&out)[N]) {
    if (kind == SM_NDIMAGE_SYMMETRY_NONE) {
        const float wlast = w[taps - 1u], wstart = w[taps];
        const uint last_off = (taps - 1u) * tap_stride;
#pragma unroll
        for (uint m = 0u; m < N; ++m) out[m] = fma(base[m * pos_stride + last_off], wlast, wstart);
        for (uint j = 0u; j + 1u < taps; ++j) {
            const float wj = w[j];
            const uint off = j * tap_stride;
#pragma unroll
            for (uint m = 0u; m < N; ++m) out[m] = fma(base[m * pos_stride + off], wj, out[m]);
        }
    } else {
        const uint radius = taps / 2u;
        const float wc = w[radius], wstart = w[taps];
        const uint c_off = radius * tap_stride;
#pragma unroll
        for (uint m = 0u; m < N; ++m) out[m] = fma(base[m * pos_stride + c_off], wc, wstart);
        for (uint j = 0u; j < radius; ++j) {
            const float wj = w[j];
            const uint lo = j * tap_stride;
            const uint hi = (taps - 1u - j) * tap_stride;
#pragma unroll
            for (uint m = 0u; m < N; ++m) {
                const uint pm = m * pos_stride;
                out[m] = fma(fold(kind, base[pm + lo], base[pm + hi]), wj, out[m]);
            }
        }
    }
}

inline void eval_tg4(uint kind, threadgroup const float* base, uint tap_stride, uint pos_stride,
                     uint taps, constant float* w, thread float (&out)[4]) {
    eval_tgN<4u>(kind, base, tap_stride, pos_stride, taps, w, out);
}

// Dual symmetric/antisymmetric evaluation sharing every TG load (for SM_FIR_FORM_SPLIT).
inline void eval_tg4_dual(uint kind1, uint kind2, threadgroup const float* base, uint tap_stride, uint pos_stride,
                          uint taps, constant float* w1, constant float* w2,
                          thread float (&out1)[4], thread float (&out2)[4]) {
    if (kind1 == SM_NDIMAGE_SYMMETRY_NONE || kind2 == SM_NDIMAGE_SYMMETRY_NONE) {
        eval_tg4(kind1, base, tap_stride, pos_stride, taps, w1, out1);
        eval_tg4(kind2, base, tap_stride, pos_stride, taps, w2, out2);
        return;
    }
    const uint radius = taps / 2u;
    const float wc1 = w1[radius], ws1 = w1[taps];
    const float wc2 = w2[radius], ws2 = w2[taps];
    const uint c_off = radius * tap_stride;
#pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        const float c = base[m * pos_stride + c_off];
        out1[m] = fma(c, wc1, ws1);
        out2[m] = fma(c, wc2, ws2);
    }
    for (uint j = 0u; j < radius; ++j) {
        const float wj1 = w1[j], wj2 = w2[j];
        const uint lo = j * tap_stride;
        const uint hi = (taps - 1u - j) * tap_stride;
#pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            const uint pm = m * pos_stride;
            const float b = base[pm + lo], a = base[pm + hi];
            const float f1 = fold(kind1, b, a);
            out1[m] = fma(f1, wj1, out1[m]);
            out2[m] = fma(kind1 == kind2 ? f1 : fold(kind2, b, a), wj2, out2[m]);
        }
    }
}

// Coalesced TG-shared row FIR kernel: threadgroup (32, 8, 1) computes 128 cols x 8 rows (4 cols/thread).
// Thread tx computes cols tx, tx+32, tx+64, tx+96 -> 100% coalesced loads & stores, 0 TG bank conflicts, ~16 regs!
template <uint PITCH>
kernel void sm_ndimage_fir_rows_tg(constant SMNdimageFirParams& p [[buffer(0)]], device const uchar* a [[buffer(1)]],
                                   device const uchar* b [[buffer(2)]], device uchar* d [[buffer(3)]],
                                   device uchar* e [[buffer(4)]], constant float* weights [[buffer(5)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint3 lid [[thread_position_in_threadgroup]]) {
    constexpr uint TILE_W = 128u;
    threadgroup float tg[8u * PITCH];

    const uint tx = lid.x, ty = lid.y;
    const uint row = p.first + group.y * 8u + ty;
    const uint x_base = group.x * TILE_W;
    const bool valid_row = row < p.end;
    const uint tile_w_here = x_base < p.length ? min(TILE_W, p.length - x_base) : 0u;
    const uint tg_w = tile_w_here + p.taps - 1u;
    const uint line = row * p.length;
    const int in_a = int(line - p.skip[0]);
    const int in_b = int(line - p.skip[1]);
    const uint out_d = line - p.skip[2];
    const uint out_e = line - p.skip[3];
    const int first_x = int(x_base) - int(p.before);
    const bool all_inside = first_x >= 0 && first_x + int(tg_w) <= int(p.length);
    threadgroup float* row_tg = tg + ty * PITCH;

    if (valid_row && tile_w_here > 0u) {
        if (all_inside) {
            for (uint lx = tx; lx < tg_w; lx += 32u)
                row_tg[lx] = load_src(a, in_a + first_x + int(lx));
        } else {
            for (uint lx = tx; lx < tg_w; lx += 32u) {
                const int sx = first_x + int(lx);
                float v;
                if (sx >= 0 && sx < int(p.length)) v = load_src(a, in_a + sx);
                else {
                    const int q = extend_1d(sx, int(p.length), p.mode);
                    v = q < 0 ? p.cval : load_src(a, in_a + q);
                }
                row_tg[lx] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constant float* const w1 = weights + p.weights[0];
    constant float* const w2 = weights + p.weights[1];
    float sums[4], sums2[4];
    if (valid_row && tile_w_here > 0u) {
        if (fir_form == SM_FIR_FORM_SPLIT) {
            eval_tg4_dual(fir_kind, fir_kind2, row_tg + tx, 1u, 32u, p.taps, w1, w2, sums, sums2);
        } else {
            eval_tg4(fir_kind, row_tg + tx, 1u, 32u, p.taps, w1, sums);
        }
    }

    if (fir_two_sources) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_row && tile_w_here > 0u) {
            if (all_inside) {
                for (uint lx = tx; lx < tg_w; lx += 32u)
                    row_tg[lx] = ((device const float*)b)[in_b + first_x + int(lx)];
            } else {
                for (uint lx = tx; lx < tg_w; lx += 32u) {
                    const int sx = first_x + int(lx);
                    float v;
                    if (sx >= 0 && sx < int(p.length)) v = ((device const float*)b)[in_b + sx];
                    else {
                        const int q = extend_1d(sx, int(p.length), p.mode);
                        v = q < 0 ? p.cval2 : ((device const float*)b)[in_b + q];
                    }
                    row_tg[lx] = v;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_row && tile_w_here > 0u) {
            eval_tg4(fir_kind2, row_tg + tx, 1u, 32u, p.taps, w2, sums2);
        }
    }

    if (!valid_row || tile_w_here == 0u) return;
#pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        const uint ox = x_base + tx + 32u * m;
        if (ox < p.length) {
            float res = sums[m];
            if (fir_addend) res = combine(res, ((device const float*)b)[in_b + int(ox)]);
            else if (fir_two_sources) res = combine(res, sums2[m]);
            store_typed(d, out_d + ox, res);
            if (fir_form == SM_FIR_FORM_SPLIT) ((device float*)e)[out_e + ox] = sums2[m];
        }
    }
}

template [[host_name("sm_ndimage_fir_rows_tg192")]] kernel void sm_ndimage_fir_rows_tg<192u>(
    constant SMNdimageFirParams&, device const uchar*, device const uchar*, device uchar*, device uchar*,
    constant float*, uint3, uint3);
template [[host_name("sm_ndimage_fir_rows_tg256")]] kernel void sm_ndimage_fir_rows_tg<256u>(
    constant SMNdimageFirParams&, device const uchar*, device const uchar*, device uchar*, device uchar*,
    constant float*, uint3, uint3);

// Coalesced TG-shared column/Z FIR kernel: threadgroup (32, 8, 1) computes 32 cols x 32 rows (4 rows/thread).
// Every input row/plane is loaded ONCE cooperatively across 32 contiguous columns -> 0 L1D thrash, ~16 regs!
template <uint MAX_H>
kernel void sm_ndimage_fir_cols_tg(constant SMNdimageFirParams& p [[buffer(0)]], device const uchar* a [[buffer(1)]],
                                   device const uchar* b [[buffer(2)]], device uchar* d [[buffer(3)]],
                                   device uchar* e [[buffer(4)]], constant float* weights [[buffer(5)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint3 lid [[thread_position_in_threadgroup]]) {
    constexpr uint TILE_H = 32u;
    threadgroup float tg[MAX_H * 32u];

    const uint tx = lid.x, ty = lid.y;
    const uint ox = group.x * 32u + tx;
    const uint y_base = p.first + group.y * TILE_H;
    const uint tile_h_here = y_base < p.end ? min(TILE_H, p.end - y_base) : 0u;
    const uint tg_h = tile_h_here + p.taps - 1u;
    const bool valid_x = ox < p.width && tile_h_here > 0u;
    const uint line = (p.first_z + group.z) * p.length * p.stride + ox;
    const int in_a = int(line - p.skip[0]);
    const int in_b = int(line - p.skip[1]);
    const uint out_d = line - p.skip[2];
    const uint out_e = line - p.skip[3];
    const int first_y = int(y_base) - int(p.before);
    const bool all_inside = first_y >= 0 && first_y + int(tg_h) <= int(p.length);
    const int step_a = int(p.source_stride);
    const int step_b = int(p.stride);

    if (valid_x) {
        if (all_inside) {
            for (uint ly = ty; ly < tg_h; ly += 8u)
                tg[ly * 32u + tx] = load_src(a, in_a + (first_y + int(ly)) * step_a);
        } else {
            for (uint ly = ty; ly < tg_h; ly += 8u) {
                const int sy = first_y + int(ly);
                float v;
                if (sy >= 0 && sy < int(p.length)) v = load_src(a, in_a + sy * step_a);
                else {
                    const int q = extend_1d(sy, int(p.length), p.mode);
                    v = q < 0 ? p.cval : load_src(a, in_a + q * step_a);
                }
                tg[ly * 32u + tx] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constant float* const w1 = weights + p.weights[0];
    constant float* const w2 = weights + p.weights[1];
    float sums[4], sums2[4];
    if (valid_x) {
        if (fir_form == SM_FIR_FORM_SPLIT) {
            eval_tg4_dual(fir_kind, fir_kind2, tg + ty * 32u + tx, 32u, 8u * 32u, p.taps, w1, w2, sums, sums2);
        } else {
            eval_tg4(fir_kind, tg + ty * 32u + tx, 32u, 8u * 32u, p.taps, w1, sums);
        }
    }

    if (fir_two_sources) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_x) {
            if (all_inside) {
                for (uint ly = ty; ly < tg_h; ly += 8u)
                    tg[ly * 32u + tx] = ((device const float*)b)[in_b + (first_y + int(ly)) * step_b];
            } else {
                for (uint ly = ty; ly < tg_h; ly += 8u) {
                    const int sy = first_y + int(ly);
                    float v;
                    if (sy >= 0 && sy < int(p.length)) v = ((device const float*)b)[in_b + sy * step_b];
                    else {
                        const int q = extend_1d(sy, int(p.length), p.mode);
                        v = q < 0 ? p.cval2 : ((device const float*)b)[in_b + q * step_b];
                    }
                    tg[ly * 32u + tx] = v;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_x) {
            eval_tg4(fir_kind2, tg + ty * 32u + tx, 32u, 8u * 32u, p.taps, w2, sums2);
        }
    }

    if (!valid_x) return;
#pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        const uint oy = y_base + ty + 8u * m;
        if (oy < p.end) {
            float res = sums[m];
            if (fir_addend) res = combine(res, ((device const float*)b)[in_b + int(oy) * step_b]);
            else if (fir_two_sources) res = combine(res, sums2[m]);
            store_typed(d, out_d + oy * p.stride, res);
            if (fir_form == SM_FIR_FORM_SPLIT) ((device float*)e)[out_e + oy * p.stride] = sums2[m];
        }
    }
}

template [[host_name("sm_ndimage_fir_cols_tg64")]] kernel void sm_ndimage_fir_cols_tg<64u>(
    constant SMNdimageFirParams&, device const uchar*, device const uchar*, device uchar*, device uchar*,
    constant float*, uint3, uint3);
template [[host_name("sm_ndimage_fir_cols_tg128")]] kernel void sm_ndimage_fir_cols_tg<128u>(
    constant SMNdimageFirParams&, device const uchar*, device const uchar*, device uchar*, device uchar*,
    constant float*, uint3, uint3);

// Single-pass fused 2-D additive FIR (`down(a) + across(a)`, SM_FIR_FORM_ADD = 2-D laplace).
// Threadgroup: (32, 8, 1) computing 32 cols x 64 rows (8 rows/thread), taps_x,y <= 9.
// Static TG memory: 72 * 41 * 4 = 11,808 bytes (<= 16 KiB limit).
kernel void sm_ndimage_fir_2d_add(constant SMNdimageFir2DParams& p [[buffer(0)]], device const uchar* src [[buffer(1)]],
                                  device uchar* dst [[buffer(2)]], constant float* weights [[buffer(3)]],
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint3 lid [[thread_position_in_threadgroup]]) {
    constexpr uint TILE_W = 32u, TILE_H = 64u, K = 8u;
    constexpr uint MAX_H = TILE_H + SM_FIR_2D_ADD_MAX_TAPS - 1u; // 72
    constexpr uint MAX_W = TILE_W + SM_FIR_2D_ADD_MAX_TAPS;      // 41 (odd)
    threadgroup float tg[MAX_H * MAX_W];

    const uint tx = lid.x, ty = lid.y;
    const uint x_group = group.x * TILE_W;
    const uint y_group = p.first_y + group.y * TILE_H;
    const uint tile_w_here = min(TILE_W, p.width - x_group);
    const uint tile_h_here = min(TILE_H, p.end_y - y_group);
    const uint tg_w = tile_w_here + p.taps_x - 1u;
    const uint tg_h = tile_h_here + p.taps_y - 1u;
    const uint tg_pitch = tg_w | 1u;
    const uint z = p.first_z + group.z;
    const int plane_a = int(z * p.height * p.source_stride - p.skip_a);
    const uint bx = p.before_x, by = p.before_y;

    // Load interior + vertical apron (at col in [bx, bx+tile_w_here)) + horizontal apron (at row in [by, by+tile_h_here)).
    for (uint ly = ty; ly < tg_h; ly += 8u) {
        const int sy = int(y_group) - int(by) + int(ly);
        const bool y_in_tile = ly >= by && ly < by + tile_h_here;
        const int qy = (sy >= 0 && sy < int(p.height)) ? sy : extend_1d(sy, int(p.height), p.mode_y);
        for (uint lx = tx; lx < tg_w; lx += TILE_W) {
            const bool x_in_tile = lx >= bx && lx < bx + tile_w_here;
            if (!x_in_tile && !y_in_tile) continue; // corners never read by 2-D additive stencil
            const int sx = int(x_group) - int(bx) + int(lx);
            float val;
            if (!x_in_tile) {
                // Horizontal apron: use mode_x / cval_x on valid tile row sy (clamped if past end_y)
                if (sy < 0 || sy >= int(p.height)) {
                    val = 0.0f;
                } else if (p.mode_x == 4u && (sx < 0 || sx >= int(p.width))) {
                    val = p.cval_x;
                } else {
                    const int qx = (sx >= 0 && sx < int(p.width)) ? sx : extend_1d(sx, int(p.width), p.mode_x);
                    val = load_src(src, plane_a + sy * int(p.source_stride) + qx);
                }
            } else {
                // Interior or vertical apron: use mode_y / cval_y on valid column sx
                if (sx < 0 || sx >= int(p.width)) {
                    val = 0.0f;
                } else if (qy < 0) {
                    val = p.cval_y;
                } else {
                    val = load_src(src, plane_a + qy * int(p.source_stride) + sx);
                }
            }
            tg[ly * tg_pitch + lx] = val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ox = x_group + tx, y_pos = y_group + ty * K;
    if (ox >= p.width || y_pos >= p.end_y) return;

    constant float* const wy = weights + p.weights_y[0];
    constant float* const wx = weights + p.weights_x[0];
    const uint taps_y = p.taps_y, taps_x = p.taps_x;
    float vy[K], hx[K];
    const uint col_tg = bx + tx;
    const uint row0_tg = ty * K;

    if (fir_kind == SM_NDIMAGE_SYMMETRY_NONE) {
        const float wlast = wy[taps_y - 1u], wstart = wy[taps_y];
#pragma unroll
        for (uint r = 0u; r < K; ++r) vy[r] = fma(tg[(row0_tg + r + taps_y - 1u) * tg_pitch + col_tg], wlast, wstart);
        for (uint j = 0u; j + 1u < taps_y; ++j) {
            const float wj = wy[j];
#pragma unroll
            for (uint r = 0u; r < K; ++r) vy[r] = fma(tg[(row0_tg + r + j) * tg_pitch + col_tg], wj, vy[r]);
        }
    } else {
        const uint ry = taps_y / 2u;
        const float wc = wy[ry], wstart = wy[taps_y];
#pragma unroll
        for (uint r = 0u; r < K; ++r) vy[r] = fma(tg[(row0_tg + r + ry) * tg_pitch + col_tg], wc, wstart);
        for (uint j = 0u; j < ry; ++j) {
            const float wj = wy[j];
            const uint hi = taps_y - 1u - j;
#pragma unroll
            for (uint r = 0u; r < K; ++r)
                vy[r] = fma(fold(fir_kind, tg[(row0_tg + r + j) * tg_pitch + col_tg],
                                 tg[(row0_tg + r + hi) * tg_pitch + col_tg]), wj, vy[r]);
        }
    }

    threadgroup const float* hrow = tg + (by + row0_tg) * tg_pitch + tx;
    if (fir_kind_x == SM_NDIMAGE_SYMMETRY_NONE) {
        const float wlast = wx[taps_x - 1u], wstart = wx[taps_x];
#pragma unroll
        for (uint r = 0u; r < K; ++r) hx[r] = fma(hrow[r * tg_pitch + taps_x - 1u], wlast, wstart);
        for (uint j = 0u; j + 1u < taps_x; ++j) {
            const float wj = wx[j];
#pragma unroll
            for (uint r = 0u; r < K; ++r) hx[r] = fma(hrow[r * tg_pitch + j], wj, hx[r]);
        }
    } else {
        const uint rx = taps_x / 2u;
        const float wc = wx[rx], wstart = wx[taps_x];
#pragma unroll
        for (uint r = 0u; r < K; ++r) hx[r] = fma(hrow[r * tg_pitch + rx], wc, wstart);
        for (uint j = 0u; j < rx; ++j) {
            const float wj = wx[j];
            const uint hi = taps_x - 1u - j;
#pragma unroll
            for (uint r = 0u; r < K; ++r) {
                const uint off = r * tg_pitch;
                hx[r] = fma(fold(fir_kind_x, hrow[off + j], hrow[off + hi]), wj, hx[r]);
            }
        }
    }

    const uint out_base = z * p.height * p.width + y_pos * p.width + ox - p.skip_d;
    const uint count = min(K, p.end_y - y_pos);
#pragma unroll
    for (uint r = 0u; r < K; ++r) {
        if (r < count) store_typed(dst, out_base + r * p.width, hx[r] + vy[r]);
    }
}

inline float load_y_ext(device const uchar* src, int col_base, int sy, int height, int step_y, uint mode_y, float cval_y) {
    if (sy >= 0 && sy < height) return load_src(src, col_base + sy * step_y);
    const int qy = extend_1d(sy, height, mode_y);
    return qy < 0 ? cval_y : load_src(src, col_base + qy * step_y);
}

// Single-pass fused 2-D separable FIR (`across(down(src))`, SM_FIR_FORM_ONE).
// Computes vertical pass into TG memory ONLY (no vertical halo in TG!) using 2-row sliding
// register reuse (halving L1D vertical loads!), then runs bank-conflict-free coalesced horizontal pass!
// Threadgroup: (32, 8, 1) -> 128 cols x 16 rows (8 outputs/thread).
// Static TG memory: 16 * 160 * 4 = 10,240 bytes (10 KiB <= 16 KiB limit, taps_x,y <= 33).
kernel void sm_ndimage_fir_2d_sep(constant SMNdimageFir2DParams& p [[buffer(0)]], device const uchar* src [[buffer(1)]],
                                  device uchar* dst [[buffer(2)]], constant float* weights [[buffer(3)]],
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint3 lid [[thread_position_in_threadgroup]]) {
    constexpr uint TILE_W = 128u, TILE_H = 16u, PITCH = 160u; // 128 + 33 - 1 = 160
    threadgroup float tg[TILE_H * PITCH];

    const uint tx = lid.x, ty = lid.y;
    const uint x_base = group.x * TILE_W;
    const uint y_base = p.first_y + group.y * TILE_H;
    const uint tile_w_here = x_base < p.width ? min(TILE_W, p.width - x_base) : 0u;
    const uint tg_w = tile_w_here + p.taps_x - 1u;
    const uint r0 = 2u * ty, r1 = r0 + 1u;
    const uint y0 = y_base + r0, y1 = y0 + 1u;
    const bool valid0 = y0 < p.end_y && tile_w_here > 0u;
    const bool valid1 = y1 < p.end_y && tile_w_here > 0u;
    const uint z = p.first_z + group.z;
    const int plane_a = int(z * p.height * p.source_stride - p.skip_a);
    const int step_y = int(p.source_stride);
    const int first_y = int(y0) - int(p.before_y);
    const int taps_y = int(p.taps_y);
    const bool y_inside = valid0 && valid1 && first_y >= 0 && first_y + taps_y < int(p.height);
    const int first_x = int(x_base) - int(p.before_x);
    constant float* const wy = weights + p.weights_y[0];
    constant float* const wx = weights + p.weights_x[0];
    threadgroup float* const tg0 = tg + r0 * PITCH;
    threadgroup float* const tg1 = tg + r1 * PITCH;

    if (valid0) {
        for (uint lx = tx; lx < tg_w; lx += 32u) {
            const int sx = first_x + int(lx);
            int qx = sx;
            if (sx < 0 || sx >= int(p.width)) {
                if (p.mode_x == 4u) {
                    tg0[lx] = p.cval_x;
                    if (valid1) tg1[lx] = p.cval_x;
                    continue;
                }
                qx = extend_1d(sx, int(p.width), p.mode_x);
            }
            const int col_base = plane_a + qx;
            float s0, s1;
            if (y_inside) {
                if (fir_kind == SM_NDIMAGE_SYMMETRY_NONE) {
                    const float wlast = wy[taps_y - 1], wstart = wy[taps_y];
                    s0 = fma(load_src(src, col_base + (first_y + taps_y - 1) * step_y), wlast, wstart);
                    s1 = fma(load_src(src, col_base + (first_y + taps_y) * step_y), wlast, wstart);
                    if (taps_y > 1) {
                        float prev = load_src(src, col_base + first_y * step_y);
                        for (int j = 0; j + 1 < taps_y; ++j) {
                            const float nxt = load_src(src, col_base + (first_y + j + 1) * step_y);
                            const float wj = wy[j];
                            s0 = fma(prev, wj, s0);
                            s1 = fma(nxt, wj, s1);
                            prev = nxt;
                        }
                    }
                } else {
                    const int ry = taps_y / 2;
                    const float wc = wy[ry], wstart = wy[taps_y];
                    s0 = fma(load_src(src, col_base + (first_y + ry) * step_y), wc, wstart);
                    s1 = fma(load_src(src, col_base + (first_y + ry + 1) * step_y), wc, wstart);
                    if (ry > 0) {
                        float b0 = load_src(src, col_base + first_y * step_y);
                        float a1 = load_src(src, col_base + (first_y + taps_y) * step_y);
                        for (int j = 0; j < ry; ++j) {
                            const float b1 = load_src(src, col_base + (first_y + j + 1) * step_y);
                            const float a0 = load_src(src, col_base + (first_y + taps_y - 1 - j) * step_y);
                            const float wj = wy[j];
                            s0 = fma(fold(fir_kind, b0, a0), wj, s0);
                            s1 = fma(fold(fir_kind, b1, a1), wj, s1);
                            b0 = b1;
                            a1 = a0;
                        }
                    }
                }
            } else {
                const int h = int(p.height);
                if (fir_kind == SM_NDIMAGE_SYMMETRY_NONE) {
                    const float wlast = wy[taps_y - 1], wstart = wy[taps_y];
                    s0 = fma(load_y_ext(src, col_base, first_y + taps_y - 1, h, step_y, p.mode_y, p.cval_y), wlast, wstart);
                    s1 = valid1 ? fma(load_y_ext(src, col_base, first_y + taps_y, h, step_y, p.mode_y, p.cval_y), wlast, wstart) : 0.0f;
                    if (taps_y > 1) {
                        float prev = load_y_ext(src, col_base, first_y, h, step_y, p.mode_y, p.cval_y);
                        for (int j = 0; j + 1 < taps_y; ++j) {
                            const float nxt = load_y_ext(src, col_base, first_y + j + 1, h, step_y, p.mode_y, p.cval_y);
                            const float wj = wy[j];
                            s0 = fma(prev, wj, s0);
                            if (valid1) s1 = fma(nxt, wj, s1);
                            prev = nxt;
                        }
                    }
                } else {
                    const int ry = taps_y / 2;
                    const float wc = wy[ry], wstart = wy[taps_y];
                    s0 = fma(load_y_ext(src, col_base, first_y + ry, h, step_y, p.mode_y, p.cval_y), wc, wstart);
                    s1 = valid1 ? fma(load_y_ext(src, col_base, first_y + ry + 1, h, step_y, p.mode_y, p.cval_y), wc, wstart) : 0.0f;
                    if (ry > 0) {
                        float b0 = load_y_ext(src, col_base, first_y, h, step_y, p.mode_y, p.cval_y);
                        float a1 = valid1 ? load_y_ext(src, col_base, first_y + taps_y, h, step_y, p.mode_y, p.cval_y) : 0.0f;
                        for (int j = 0; j < ry; ++j) {
                            const float b1 = load_y_ext(src, col_base, first_y + j + 1, h, step_y, p.mode_y, p.cval_y);
                            const float a0 = load_y_ext(src, col_base, first_y + taps_y - 1 - j, h, step_y, p.mode_y, p.cval_y);
                            const float wj = wy[j];
                            s0 = fma(fold(fir_kind, b0, a0), wj, s0);
                            if (valid1) s1 = fma(fold(fir_kind, b1, a1), wj, s1);
                            b0 = b1;
                            a1 = a0;
                        }
                    }
                }
            }
            tg0[lx] = s0;
            if (valid1) tg1[lx] = s1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!valid0) return;
    float h0[4];
    eval_tg4(fir_kind_x, tg0 + tx, 1u, 32u, p.taps_x, wx, h0);
    const uint out0 = z * p.height * p.width + y0 * p.width - p.skip_d;
#pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        const uint ox = x_base + tx + 32u * m;
        if (ox < p.width) store_typed(dst, out0 + ox, h0[m]);
    }
    if (valid1) {
        float h1[4];
        eval_tg4(fir_kind_x, tg1 + tx, 1u, 32u, p.taps_x, wx, h1);
        const uint out1 = out0 + p.width;
#pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            const uint ox = x_base + tx + 32u * m;
            if (ox < p.width) store_typed(dst, out1 + ox, h1[m]);
        }
    }
}

// True 2-D TG-tiled single-pass separable FIR (`across(down(src))`, SM_FIR_FORM_ONE).
// Loads input tile + (Y, X) halo ONCE into TG memory, runs vertical FIR into registers,
// writes back to TG, then runs horizontal FIR and stores — zero global temp buffer and
// exact same FMA summation order as `fir()` and `filters_cpu_fir.cpp`!
//   tile9:  TILE_H=16, TG_H=24, PITCH=73 ->  7,008 B TG (<= 8 KiB, 4 TGs/core, taps <= 9)
//   tile17: TILE_H=32, TG_H=48, PITCH=81 -> 15,552 B TG (<= 16 KiB, taps <= 17)
template <uint TILE_H, uint TG_H, uint PITCH>
inline void fir_2d_tile_impl(constant SMNdimageFir2DParams& p, device const uchar* src,
                             device uchar* dst, constant float* weights,
                             threadgroup float* tg, uint3 group, uint3 lid) {
    constexpr uint TILE_W = 64u;
    constexpr uint R = TILE_H / 8u;
    const uint tx = lid.x, ty = lid.y;
    const uint x_base = group.x * TILE_W;
    const uint y_base = p.first_y + group.y * TILE_H;
    const uint tile_w_here = x_base < p.width ? min(TILE_W, p.width - x_base) : 0u;
    const uint tile_h_here = y_base < p.end_y ? min(TILE_H, p.end_y - y_base) : 0u;
    const uint tg_w = tile_w_here + p.taps_x - 1u;
    const uint tg_h = tile_h_here + p.taps_y - 1u;
    const uint z = p.first_z + group.z;
    const int plane_a = int(z * p.height * p.source_stride - p.skip_a);
    const int step_y = int(p.source_stride);
    const int first_x = int(x_base) - int(p.before_x);
    const int first_y = int(y_base) - int(p.before_y);
    const int h_int = int(p.height), w_int = int(p.width);
    const bool all_inside = first_x >= 0 && first_x + int(tg_w) <= w_int &&
                            first_y >= 0 && first_y + int(tg_h) <= h_int;

    if (tile_w_here > 0u && tile_h_here > 0u) {
        if (all_inside) {
            for (uint ly = ty; ly < tg_h; ly += 8u) {
                const int row_off = plane_a + (first_y + int(ly)) * step_y + first_x;
                for (uint lx = tx; lx < tg_w; lx += 32u)
                    tg[ly * PITCH + lx] = load_src(src, row_off + int(lx));
            }
        } else {
            for (uint ly = ty; ly < tg_h; ly += 8u) {
                const int sy = first_y + int(ly);
                const int qy = (sy >= 0 && sy < h_int) ? sy : extend_1d(sy, h_int, p.mode_y);
                for (uint lx = tx; lx < tg_w; lx += 32u) {
                    const int sx = first_x + int(lx);
                    float val = p.cval_y;
                    if (qy >= 0) {
                        if (sx >= 0 && sx < w_int) {
                            val = load_src(src, plane_a + qy * step_y + sx);
                        } else if (p.mode_x != 4u) {
                            const int qx = extend_1d(sx, w_int, p.mode_x);
                            val = load_src(src, plane_a + qy * step_y + qx);
                        }
                    }
                    tg[ly * PITCH + lx] = val;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constant float* const wy = weights + p.weights_y[0];
    constant float* const wx = weights + p.weights_x[0];
    float v[3][R];
    if (tile_w_here > 0u && tile_h_here > 0u) {
#pragma unroll
        for (uint c = 0u; c < 3u; ++c) {
            const uint lx = tx + 32u * c;
            if (lx < tg_w) {
                const int sx = first_x + int(lx);
                if (p.mode_x == 4u && (sx < 0 || sx >= w_int)) {
#pragma unroll
                    for (uint m = 0u; m < R; ++m) v[c][m] = p.cval_x;
                } else {
                    eval_tgN<R>(fir_kind, tg + ty * PITCH + lx, PITCH, 8u * PITCH, p.taps_y, wy, v[c]);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile_w_here > 0u && tile_h_here > 0u) {
#pragma unroll
        for (uint c = 0u; c < 3u; ++c) {
            const uint lx = tx + 32u * c;
            if (lx < tg_w) {
#pragma unroll
                for (uint m = 0u; m < R; ++m) {
                    const uint ly = ty + 8u * m;
                    if (ly < tile_h_here) tg[ly * PITCH + lx] = v[c][m];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile_w_here == 0u || tile_h_here == 0u) return;
    const uint out_plane = z * p.height * p.width - p.skip_d;
#pragma unroll
    for (uint m = 0u; m < R; ++m) {
        const uint ly = ty + 8u * m;
        const uint oy = y_base + ly;
        if (oy < p.end_y) {
            float hr[2];
            eval_tgN<2u>(fir_kind_x, tg + ly * PITCH + tx, 1u, 32u, p.taps_x, wx, hr);
            const uint out_row = out_plane + oy * p.width;
            const uint ox0 = x_base + tx;
            if (ox0 < p.width) store_typed(dst, out_row + ox0, hr[0]);
            const uint ox1 = ox0 + 32u;
            if (ox1 < p.width) store_typed(dst, out_row + ox1, hr[1]);
        }
    }
}

kernel void sm_ndimage_fir_2d_tile9(constant SMNdimageFir2DParams& p [[buffer(0)]], device const uchar* src [[buffer(1)]],
                                    device uchar* dst [[buffer(2)]], constant float* weights [[buffer(3)]],
                                    uint3 group [[threadgroup_position_in_grid]],
                                    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float tg[24u * 73u];
    fir_2d_tile_impl<16u, 24u, 73u>(p, src, dst, weights, tg, group, lid);
}

kernel void sm_ndimage_fir_2d_tile17(constant SMNdimageFir2DParams& p [[buffer(0)]], device const uchar* src [[buffer(1)]],
                                     device uchar* dst [[buffer(2)]], constant float* weights [[buffer(3)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float tg[48u * 81u];
    fir_2d_tile_impl<32u, 48u, 81u>(p, src, dst, weights, tg, group, lid);
}

// Single-pass fused 2-D dual separable FIR (`combine(fx1(fy1(src)), fx2(fy2(src)))`).
// Handles gaussian_laplace (MERGE) and gaussian_gradient_magnitude (NORM) in ONE pass with ZERO temp buffers!
// Threadgroup: (32, 8, 1) -> 128 cols x 8 rows (4 outputs/thread).
// Static TG memory: 2 * 8 * 160 * 4 = 10,240 bytes (10 KiB <= 16 KiB limit, taps_x,y <= 33).
kernel void sm_ndimage_fir_2d_dual(constant SMNdimageFir2DParams& p [[buffer(0)]], device const uchar* src [[buffer(1)]],
                                   device uchar* dst [[buffer(2)]], constant float* weights [[buffer(3)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint3 lid [[thread_position_in_threadgroup]]) {
    constexpr uint TILE_W = 128u, TILE_H = 8u, PITCH = 160u;
    threadgroup float tg0[TILE_H * PITCH];
    threadgroup float tg1[TILE_H * PITCH];

    const uint tx = lid.x, ty = lid.y;
    const uint x_base = group.x * TILE_W;
    const uint y = p.first_y + group.y * TILE_H + ty;
    const uint tile_w_here = x_base < p.width ? min(TILE_W, p.width - x_base) : 0u;
    const uint tg_w = tile_w_here + p.taps_x - 1u;
    const bool valid = y < p.end_y && tile_w_here > 0u;
    const uint z = p.first_z + group.z;
    const int plane_a = int(z * p.height * p.source_stride - p.skip_a);
    const int step_y = int(p.source_stride);
    const int first_y = int(y) - int(p.before_y);
    const int taps_y = int(p.taps_y);
    const bool y_inside = valid && first_y >= 0 && first_y + taps_y <= int(p.height);
    const int first_x = int(x_base) - int(p.before_x);
    constant float* const wy0 = weights + p.weights_y[0];
    constant float* const wy1 = weights + p.weights_y[1];
    constant float* const wx0 = weights + p.weights_x[0];
    constant float* const wx1 = weights + p.weights_x[1];
    threadgroup float* const row0 = tg0 + ty * PITCH;
    threadgroup float* const row1 = tg1 + ty * PITCH;

    if (valid) {
        const int ry = taps_y / 2;
        const float wc0 = wy0[ry], ws0 = wy0[taps_y];
        const float wc1 = wy1[ry], ws1 = wy1[taps_y];
        for (uint lx = tx; lx < tg_w; lx += 32u) {
            const int sx = first_x + int(lx);
            int qx = sx;
            if (sx < 0 || sx >= int(p.width)) {
                if (p.mode_x == 4u) {
                    row0[lx] = p.cval_x;
                    row1[lx] = p.cval_x2;
                    continue;
                }
                qx = extend_1d(sx, int(p.width), p.mode_x);
            }
            const int col_base = plane_a + qx;
            float s0, s1;
            if (y_inside) {
                const float c = load_src(src, col_base + (first_y + ry) * step_y);
                s0 = fma(c, wc0, ws0);
                s1 = fma(c, wc1, ws1);
                for (int j = 0; j < ry; ++j) {
                    const float b = load_src(src, col_base + (first_y + j) * step_y);
                    const float a = load_src(src, col_base + (first_y + taps_y - 1 - j) * step_y);
                    const float f0 = fold(fir_kind, b, a);
                    s0 = fma(f0, wy0[j], s0);
                    s1 = fma(fir_kind == fir_kind2 ? f0 : fold(fir_kind2, b, a), wy1[j], s1);
                }
            } else {
                const int h = int(p.height);
                const float c = load_y_ext(src, col_base, first_y + ry, h, step_y, p.mode_y, p.cval_y);
                s0 = fma(c, wc0, ws0);
                s1 = fma(c, wc1, ws1);
                for (int j = 0; j < ry; ++j) {
                    const float b = load_y_ext(src, col_base, first_y + j, h, step_y, p.mode_y, p.cval_y);
                    const float a = load_y_ext(src, col_base, first_y + taps_y - 1 - j, h, step_y, p.mode_y, p.cval_y);
                    const float f0 = fold(fir_kind, b, a);
                    s0 = fma(f0, wy0[j], s0);
                    s1 = fma(fir_kind == fir_kind2 ? f0 : fold(fir_kind2, b, a), wy1[j], s1);
                }
            }
            row0[lx] = s0;
            row1[lx] = s1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!valid) return;
    float h0[4], h1[4];
    eval_tg4(fir_kind_x, row0 + tx, 1u, 32u, p.taps_x, wx0, h0);
    eval_tg4(fir_kind_x2, row1 + tx, 1u, 32u, p.taps_x, wx1, h1);
    const uint out_base = z * p.height * p.width + y * p.width - p.skip_d;
#pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        const uint ox = x_base + tx + 32u * m;
        if (ox < p.width) {
            const float res = (fir_form == SM_FIR_FORM_NORM) ? sqrt(h0[m] * h0[m] + h1[m] * h1[m]) : (h0[m] + h1[m]);
            store_typed(dst, out_base + ox, res);
        }
    }
}

// =================================================================================================
// Strict bit-exact kernels:
//   1. Engine A (f32/u8/i8/u16/i16): verified Double-Float (DF) + zero-sync exact FP64 GPU fixup
//   2. Engine B (f64): branchless exact IEEE-754 binary64 (uint2)
// =================================================================================================

namespace {
struct DF {
    float hi;
    float lo;
};

inline DF df_two_sum(float a, float b) {
    const float s = a + b;
    const float bb = s - a;
    return DF{s, (a - (s - bb)) + (b - bb)};
}
inline DF df_add_norenorm(DF acc, DF m) {
    const float s = acc.hi + m.hi;
    const float bb = s - acc.hi;
    const float e = (acc.hi - (s - bb)) + (m.hi - bb);
    return DF{s, (e + acc.lo) + m.lo};
}
inline DF df_renorm(DF a) {
    return df_two_sum(a.hi, a.lo);
}
inline DF df_mul_f(float x, DF w) {
    const float p = x * w.hi;
    return DF{p, fma(x, w.hi, -p) + x * w.lo};
}
inline DF df_mul_df(DF a, DF w) {
    const float p = a.hi * w.hi;
    return DF{p, fma(a.hi, w.hi, -p) + fma(a.hi, w.lo, a.lo * w.hi)};
}
inline DF df_load_w(constant SMNdimageFirDFWeight* w, uint idx) {
    const SMNdimageFirDFWeight v = w[idx];
    return DF{v.hi, v.lo};
}

// Exact check: is static_cast<float>(exact_double) guaranteed bit-identical to s.hi?
// Requires s to be QuickTwoSum-renormalized.
inline bool df_f32_safe(DF s, float slack) {
    const uint bits = as_type<uint>(s.hi);
    const uint abits = bits & 0x7FFFFFFFu;
    // Reject zero (signed-zero ambiguity), subnormals/tiny (< 2^-100), huge (> 2^120), Inf/NaN.
    if (abits < 0x0D800000u || abits > 0x7B800000u) return false;
    const float ulp = as_type<float>((abits & 0x7F800000u) - (23u << 23));
    const float hi_bound = 0.5f * ulp;
    const float lo_bound = ((abits & 0x007FFFFFu) == 0u) ? (0.25f * ulp) : hi_bound;
    const float signed_lo = ((bits & 0x80000000u) != 0u) ? -s.lo : s.lo;
    const float margin = slack * 1.02f;
    return (hi_bound - signed_lo > margin) && (lo_bound + signed_lo > margin);
}

// Exact check: is cast_double_ndimage<OutT>(exact_double, false) guaranteed bit-identical to int(trunc(s.hi))?
inline bool df_int_safe(DF s, float slack, thread int& out_i32) {
    if (!isfinite(s.hi) || !isfinite(s.lo) || fabs(s.hi) >= 8388608.0f) return false;
    const float t = trunc(s.hi);
    const float rem = (s.hi - t) + s.lo;
    const float margin = slack * 1.02f;
    out_i32 = int(t);
    if (t == 0.0f) return fabs(rem) < 1.0f - margin;
    if (t > 0.0f) return rem > margin && rem < 1.0f - margin;
    return rem < -margin && rem > -1.0f + margin;
}

inline void store_strict_int(device uchar* p, uint at, int iv) {
    if (fir_dst_type == SM_FIR_TYPE_U8) p[at] = uchar(iv & 0xFF);
    else if (fir_dst_type == SM_FIR_TYPE_I8) ((device char*)p)[at] = char(iv & 0xFF);
    else if (fir_dst_type == SM_FIR_TYPE_U16) ((device ushort*)p)[at] = ushort(iv & 0xFFFF);
    else if (fir_dst_type == SM_FIR_TYPE_I16) ((device short*)p)[at] = short(iv & 0xFFFF);
}

inline int wrap_strict_int(int iv) {
    if (fir_dst_type == SM_FIR_TYPE_U8) return iv & 0xFF;
    if (fir_dst_type == SM_FIR_TYPE_I8) return int(char(iv & 0xFF));
    if (fir_dst_type == SM_FIR_TYPE_U16) return iv & 0xFFFF;
    return int(short(iv & 0xFFFF));
}

inline void record_fixup(device atomic_uint* hdr_u32, device uint2* coords, uint pass_slot, uint max_fixups, uint2 coord) {
    device atomic_uint* cnt_ptr = hdr_u32 + pass_slot * 4u;
    device atomic_uint* ovf_ptr = cnt_ptr + 1u;
    const uint idx = atomic_fetch_add_explicit(cnt_ptr, 1u, memory_order_relaxed);
    if (idx < max_fixups) coords[pass_slot * max_fixups + idx] = coord;
    else atomic_store_explicit(ovf_ptr, 1u, memory_order_relaxed);
}

inline void mark_overflow(device atomic_uint* hdr_u32, uint pass_slot) {
    atomic_store_explicit(hdr_u32 + pass_slot * 4u + 1u, 1u, memory_order_relaxed);
}

// Evaluate 1-D DF FIR at 4 positions spaced by `pos_stride` in TG memory, renorming every 4 taps.
inline void eval_tg4_df(uint kind, threadgroup const float* base, uint tap_stride, uint pos_stride,
                        uint taps, constant SMNdimageFirDFWeight* w, thread DF (&out)[4]) {
    if (kind == SM_NDIMAGE_SYMMETRY_NONE) {
        const DF wlast = df_load_w(w, taps - 1u);
        const uint last_off = (taps - 1u) * tap_stride;
#pragma unroll
        for (uint m = 0u; m < 4u; ++m) out[m] = df_mul_f(base[m * pos_stride + last_off], wlast);
        for (uint j = 0u; j + 1u < taps; ++j) {
            const DF wj = df_load_w(w, j);
            const uint off = j * tap_stride;
#pragma unroll
            for (uint m = 0u; m < 4u; ++m) out[m] = df_add_norenorm(out[m], df_mul_f(base[m * pos_stride + off], wj));
            if ((j & 3u) == 3u) {
#pragma unroll
                for (uint m = 0u; m < 4u; ++m) out[m] = df_renorm(out[m]);
            }
        }
#pragma unroll
        for (uint m = 0u; m < 4u; ++m) out[m] = df_two_sum(out[m].hi, out[m].lo);
    } else {
        const uint radius = taps / 2u;
        const DF wc = df_load_w(w, radius);
        const uint c_off = radius * tap_stride;
#pragma unroll
        for (uint m = 0u; m < 4u; ++m) out[m] = df_mul_f(base[m * pos_stride + c_off], wc);
        const bool is_odd = (kind == SM_NDIMAGE_SYMMETRY_ODD);
        for (uint j = 0u; j < radius; ++j) {
            const DF wj = df_load_w(w, j);
            const uint lo = j * tap_stride;
            const uint hi = (taps - 1u - j) * tap_stride;
#pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                const uint pm = m * pos_stride;
                const float bv = base[pm + lo];
                const float av = is_odd ? -base[pm + hi] : base[pm + hi];
                out[m] = df_add_norenorm(out[m], df_mul_df(df_two_sum(bv, av), wj));
            }
            if ((j & 3u) == 3u) {
#pragma unroll
                for (uint m = 0u; m < 4u; ++m) out[m] = df_renorm(out[m]);
            }
        }
#pragma unroll
        for (uint m = 0u; m < 4u; ++m) out[m] = df_two_sum(out[m].hi, out[m].lo);
    }
}

inline void eval_tg4_df_dual(uint kind1, uint kind2, threadgroup const float* base, uint tap_stride, uint pos_stride,
                             uint taps, constant SMNdimageFirDFWeight* w1, constant SMNdimageFirDFWeight* w2,
                             thread DF (&out1)[4], thread DF (&out2)[4]) {
    if (kind1 == SM_NDIMAGE_SYMMETRY_NONE || kind2 == SM_NDIMAGE_SYMMETRY_NONE) {
        eval_tg4_df(kind1, base, tap_stride, pos_stride, taps, w1, out1);
        eval_tg4_df(kind2, base, tap_stride, pos_stride, taps, w2, out2);
        return;
    }
    const uint radius = taps / 2u;
    const DF wc1 = df_load_w(w1, radius), wc2 = df_load_w(w2, radius);
    const uint c_off = radius * tap_stride;
#pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        const float c = base[m * pos_stride + c_off];
        out1[m] = df_mul_f(c, wc1);
        out2[m] = df_mul_f(c, wc2);
    }
    const bool odd1 = (kind1 == SM_NDIMAGE_SYMMETRY_ODD);
    const bool odd2 = (kind2 == SM_NDIMAGE_SYMMETRY_ODD);
    for (uint j = 0u; j < radius; ++j) {
        const DF wj1 = df_load_w(w1, j), wj2 = df_load_w(w2, j);
        const uint lo = j * tap_stride;
        const uint hi = (taps - 1u - j) * tap_stride;
#pragma unroll
        for (uint m = 0u; m < 4u; ++m) {
            const uint pm = m * pos_stride;
            const float bv = base[pm + lo], av = base[pm + hi];
            const DF p1 = df_two_sum(bv, odd1 ? -av : av);
            const DF p2 = (kind1 == kind2) ? p1 : df_two_sum(bv, odd2 ? -av : av);
            out1[m] = df_add_norenorm(out1[m], df_mul_df(p1, wj1));
            out2[m] = df_add_norenorm(out2[m], df_mul_df(p2, wj2));
        }
        if ((j & 3u) == 3u) {
#pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                out1[m] = df_renorm(out1[m]);
                out2[m] = df_renorm(out2[m]);
            }
        }
    }
#pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        out1[m] = df_two_sum(out1[m].hi, out1[m].lo);
        out2[m] = df_two_sum(out2[m].hi, out2[m].lo);
    }
}

// Verify and store strict DF output(s) for one pixel, recording fixup coord if uncertain.
inline void emit_strict_df(DF s0, DF s1, float slack0, float slack1, bool tile_ok,
                           device const uchar* b, int b_idx, device uchar* d, uint d_idx,
                           device uchar* e, uint e_idx, uint2 coord,
                           device atomic_uint* hdr_u32, device uint2* fixup_coords,
                           uint pass_slot, uint max_fixups) {
    if (fir_dst_type == SM_FIR_TYPE_F32) {
        if (fir_form == SM_FIR_FORM_ONE) {
            ((device float*)d)[d_idx] = s0.hi;
            if (!tile_ok || !df_f32_safe(s0, slack0))
                record_fixup(hdr_u32, fixup_coords, pass_slot, max_fixups, coord);
        } else if (fir_form == SM_FIR_FORM_SPLIT) {
            ((device float*)d)[d_idx] = s0.hi;
            ((device float*)e)[e_idx] = s1.hi;
            if (!tile_ok || !df_f32_safe(s0, slack0))
                record_fixup(hdr_u32, fixup_coords, pass_slot, max_fixups, coord);
            if (!tile_ok || !df_f32_safe(s1, slack1))
                record_fixup(hdr_u32, fixup_coords, pass_slot, max_fixups, uint2(coord.x, coord.y | 0x80000000u));
        } else if (fir_form == SM_FIR_FORM_ADD) {
            const float bv = ((device const float*)b)[b_idx];
            ((device float*)d)[d_idx] = s0.hi + bv;
            if (!tile_ok || !df_f32_safe(s0, slack0))
                record_fixup(hdr_u32, fixup_coords, pass_slot, max_fixups, coord);
        } else if (fir_form == SM_FIR_FORM_MERGE) {
            ((device float*)d)[d_idx] = s0.hi + s1.hi;
            if (!tile_ok || !df_f32_safe(s0, slack0) || !df_f32_safe(s1, slack1))
                record_fixup(hdr_u32, fixup_coords, pass_slot, max_fixups, coord);
        } else if (fir_form == SM_FIR_FORM_NORM) {
            ((device float*)d)[d_idx] = sqrt(s0.hi * s0.hi + s1.hi * s1.hi);
            if (!tile_ok || !df_f32_safe(s0, slack0) || !df_f32_safe(s1, slack1))
                record_fixup(hdr_u32, fixup_coords, pass_slot, max_fixups, coord);
        }
    } else {
        int i0 = 0, i1 = 0;
        const bool ok0 = tile_ok && df_int_safe(s0, slack0, i0);
        if (fir_form == SM_FIR_FORM_ONE) {
            store_strict_int(d, d_idx, i0);
            if (!ok0) record_fixup(hdr_u32, fixup_coords, pass_slot, max_fixups, coord);
        } else if (fir_form == SM_FIR_FORM_SPLIT) {
            const bool ok1 = tile_ok && df_int_safe(s1, slack1, i1);
            store_strict_int(d, d_idx, i0);
            store_strict_int(e, e_idx, i1);
            if (!ok0) record_fixup(hdr_u32, fixup_coords, pass_slot, max_fixups, coord);
            if (!ok1) record_fixup(hdr_u32, fixup_coords, pass_slot, max_fixups, uint2(coord.x, coord.y | 0x80000000u));
        } else if (fir_form == SM_FIR_FORM_MERGE) {
            const bool ok1 = tile_ok && df_int_safe(s1, slack1, i1);
            store_strict_int(d, d_idx, wrap_strict_int(i0) + wrap_strict_int(i1));
            if (!ok0 || !ok1) record_fixup(hdr_u32, fixup_coords, pass_slot, max_fixups, coord);
        } else {
            mark_overflow(hdr_u32, pass_slot);
        }
    }
}

// =================================================================================================
// Exact IEEE-754 Binary64 (uint2) arithmetic — 100% round-to-nearest-even for normal finite + +/-0.0.
// Sets `bad = 1u` if any input/intermediate hits subnormal, Inf, or NaN (triggers clean CPU fallback).
// =================================================================================================
inline uint2 fp64_check_input(uint2 v, thread uint& bad) {
    const uint ev = (v.y >> 20) & 0x7FFu;
    const bool sub = (ev == 0u) && (((v.y & 0xFFFFFu) | v.x) != 0u);
    bad |= uint(sub || ev == 0x7FFu);
    return v;
}

inline uint2 fp64_add_bl(uint2 a, uint2 b, thread uint& bad) {
    const uint am = a.y & 0x7FFFFFFFu, bm = b.y & 0x7FFFFFFFu;
    const bool sw = (am < bm) || (am == bm && a.x < b.x);
    const uint2 A = select(a, b, sw);
    const uint2 B = select(b, a, sw);
    const uint ea = (A.y >> 20) & 0x7FFu;
    const uint eb = (B.y >> 20) & 0x7FFu;
    const uint sign_a = A.y & 0x80000000u;
    const bool diff_sign = ((A.y ^ B.y) & 0x80000000u) != 0u;

    const uint ah = (((A.y & 0xFFFFFu) | 0x100000u) << 3) | (A.x >> 29);
    const uint al = A.x << 3;
    const uint bh0 = (((B.y & 0xFFFFFu) | 0x100000u) << 3) | (B.x >> 29);
    const uint bl0 = B.x << 3;

    const uint diff = ea - eb;
    const uint d32 = diff & 31u;
    const uint inv32 = (32u - d32) & 31u;
    const bool ge32 = diff >= 32u;
    const bool nz = d32 != 0u;
    const uint bl_lt = select(bl0, (bl0 >> d32) | (bh0 << inv32) | uint((bl0 << inv32) != 0u), nz);
    const uint bh_lt = bh0 >> d32;
    const uint lost_ge = bl0 | select(0u, bh0 << inv32, nz);
    const uint bl_ge = (bh0 >> d32) | uint(lost_ge != 0u);
    const uint bl_s = select(select(bl_lt, bl_ge, ge32), 1u, diff >= 56u);
    const uint bh_s = select(select(bh_lt, 0u, ge32), 0u, diff >= 56u);
    const uint bh = select(bh_s, 0u, eb == 0u);
    const uint bl = select(bl_s, 0u, eb == 0u);

    const uint b_lo = select(bl, ~bl, diff_sign);
    const uint b_hi = select(bh, ~bh, diff_sign);
    const uint s0 = al + b_lo;
    const uint rl_raw = s0 + uint(diff_sign);
    const uint carry_lo = uint(s0 < al) + uint(rl_raw < s0);
    const uint rh_raw = ah + b_hi + carry_lo;

    const bool ovf = !diff_sign && (rh_raw >= 0x01000000u);
    const bool zero_res = (rh_raw | rl_raw) == 0u;
    const bool rh_zero = (rh_raw == 0u);
    const uint lz_h = select(clz(rh_raw) - 8u, 0u, ovf || rh_zero);
    const uint lz_l = clz(rl_raw);

    const uint rh_ov = rh_raw >> 1;
    const uint rl_ov = (rl_raw >> 1) | (rh_raw << 31) | (rl_raw & 1u);
    const bool sh_nz = lz_h != 0u;
    const uint inv_lh = (32u - lz_h) & 31u;
    const uint rh_lh = select(rh_raw, (rh_raw << lz_h) | (rl_raw >> inv_lh), sh_nz);
    const uint rl_lh = rl_raw << lz_h;
    const uint tmp_l = rl_raw << (lz_l & 31u);
    const uint rh_zl = tmp_l >> 8;
    const uint rl_zl = tmp_l << 24;

    const uint rh = select(select(rh_lh, rh_zl, rh_zero), rh_ov, ovf);
    const uint rl = select(select(rl_lh, rl_zl, rh_zero), rl_ov, ovf);
    const int exp = int(ea) + select(select(-int(lz_h), -(int(lz_l) + 24), rh_zero), 1, ovf);

    bad |= uint(ea != 0u && !zero_res && (exp <= 0 || exp >= 0x7FE));
    const uint inc = uint(((rl & 4u) != 0u) && (((rl & 3u) != 0u) || ((rl & 8u) != 0u)));
    const uint lo = (rl >> 3) | (rh << 29);
    const uint lo_r = lo + inc;
    const uint hi_r = (rh >> 3) + uint(lo_r < lo);
    const uint2 res = uint2(lo_r, sign_a | ((uint(exp - 1) << 20) + hi_r));
    const uint2 both_zero = uint2(0u, (A.y & B.y) & 0x80000000u);
    return select(select(res, uint2(0u, 0u), zero_res), both_zero, ea == 0u);
}

inline uint2 fp64_mul_bl(uint2 a, SMNdimageFirW64 w, thread uint& bad) {
    const uint sign = (a.y & 0x80000000u) ^ w.sign;
    const uint ea = (a.y >> 20) & 0x7FFu;
    const uint ah = (a.y & 0xFFFFFu) | 0x100000u;
    const uint al = a.x;

    const uint p0_lo = al * w.ml;
    const uint p0_hi = mulhi(al, w.ml);
    const uint p1_lo = ah * w.ml;
    const uint p1_hi = mulhi(ah, w.ml);
    const uint p2_lo = al * w.mh;
    const uint p2_hi = mulhi(al, w.mh);
    const uint p3_lo = ah * w.mh;
    const uint p3_hi = mulhi(ah, w.mh);

    uint mid_lo = p0_hi + p1_lo;
    uint c1 = uint(mid_lo < p0_hi);
    mid_lo += p2_lo;
    c1 += uint(mid_lo < p2_lo);

    uint top_lo = p1_hi + p2_hi;
    uint c2 = uint(top_lo < p1_hi);
    top_lo += p3_lo;
    c2 += uint(top_lo < p3_lo);
    top_lo += c1;
    c2 += uint(top_lo < c1);
    const uint top_hi = p3_hi + c2;

    const bool bit41 = (top_hi & 0x200u) != 0u;
    const uint sh_l = select(12u, 11u, bit41);
    const uint sh_r = select(20u, 21u, bit41);
    const uint qh = (top_hi << sh_l) | (top_lo >> sh_r);
    const uint ql = (top_lo << sh_l) | (mid_lo >> sh_r);
    const uint rb = (mid_lo >> (sh_r - 1u)) & 1u;
    const uint st = uint(((mid_lo & select(0x7FFFFu, 0xFFFFFu, bit41)) | p0_lo) != 0u);
    const uint inc = rb & (st | (ql & 1u));
    const uint lo_r = ql + inc;
    const uint hi_r = qh + uint(lo_r < ql);
    const int exp = int(ea) + w.exp - 1023 + int(bit41);
    const bool is_zero = (ea == 0u) || (w.exp == 0);
    bad |= uint(!is_zero && (exp <= 0 || exp >= 0x7FE));
    const uint2 res = uint2(lo_r, sign | ((uint(exp - 1) << 20) + hi_r));
    return select(res, uint2(0u, sign), is_zero);
}

inline uint2 fp64_fma_u32(uint2 a, SMNdimageFirW64 w, uint2 c, thread uint& bad) {
    const uint psign = (a.y & 0x80000000u) ^ w.sign;
    const uint ea = (a.y >> 20) & 0x7FFu;
    if (ea == 0u || w.exp == 0) return fp64_add_bl(uint2(0u, psign), c, bad);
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
    const bool ge64 = diff >= 64u;
    const bool ge127 = diff >= 127u;
    const uint s64 = diff & 63u;
    const uint inv64 = (64u - s64) & 63u;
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

inline float fp64_to_f32_exact(uint2 d, thread uint& bad) {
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

inline int fp64_to_i32_exact(uint2 d, thread uint& bad) {
    const int exp = int((d.y >> 20) & 0x7FFu) - 1023;
    if (exp < 0) return 0;
    if (exp >= 30) { bad = 1u; return 0; }
    const ulong m = ((ulong(d.y & 0xFFFFFu) | 0x100000ULL) << 32) | ulong(d.x);
    const int mag = int(m >> uint(52 - exp));
    return (d.y & 0x80000000u) != 0u ? -mag : mag;
}

inline uint2 load_strict_fp64_sample(device const uchar* raw, int base, int pos, int step, int n,
                                     uint mode, uint2 cval_u2, thread uint& bad) {
    if (pos >= 0 && pos < n) return fp64_check_input(widen(load_src(raw, base + pos * step)), bad);
    const int q = extend_1d(pos, n, mode);
    if (q < 0) return fp64_check_input(cval_u2, bad);
    return fp64_check_input(widen(load_src(raw, base + q * step)), bad);
}

inline uint2 eval_pixel_fp64_exact(uint kind, device const uchar* raw, int base, int first, int step,
                                   int n, uint mode, uint2 cval_u2, uint taps,
                                   constant SMNdimageFirW64* w, thread uint& bad) {
    if (kind == SM_NDIMAGE_SYMMETRY_NONE) {
        const uint2 last = load_strict_fp64_sample(raw, base, first + int(taps) - 1, step, n, mode, cval_u2, bad);
        uint2 acc = fp64_mul_bl(last, w[taps - 1u], bad);
        for (uint j = 0u; j + 1u < taps; ++j) {
            const uint2 s = load_strict_fp64_sample(raw, base, first + int(j), step, n, mode, cval_u2, bad);
            acc = fp64_fma_u32(s, w[j], acc, bad);
        }
        return acc;
    }
    const uint half_taps = taps / 2u;
    const uint unfused = half_taps >= 10u ? (half_taps & ~7u) : 0u;
    const bool is_odd = (kind == SM_NDIMAGE_SYMMETRY_ODD);
    const uint2 ctr = load_strict_fp64_sample(raw, base, first + int(half_taps), step, n, mode, cval_u2, bad);
    uint2 acc = fp64_mul_bl(ctr, w[half_taps], bad);
    for (uint k = 0u; k < unfused; ++k) {
        const uint2 lo = load_strict_fp64_sample(raw, base, first + int(k), step, n, mode, cval_u2, bad);
        uint2 hi = load_strict_fp64_sample(raw, base, first + int(taps - 1u - k), step, n, mode, cval_u2, bad);
        if (is_odd) hi.y ^= 0x80000000u;
        const uint2 ps = fp64_add_bl(lo, hi, bad);
        acc = fp64_add_bl(acc, fp64_mul_bl(ps, w[k], bad), bad);
    }
    for (uint k = unfused; k < half_taps; ++k) {
        const uint2 lo = load_strict_fp64_sample(raw, base, first + int(k), step, n, mode, cval_u2, bad);
        uint2 hi = load_strict_fp64_sample(raw, base, first + int(taps - 1u - k), step, n, mode, cval_u2, bad);
        if (is_odd) hi.y ^= 0x80000000u;
        const uint2 ps = fp64_add_bl(lo, hi, bad);
        acc = fp64_fma_u32(ps, w[k], acc, bad);
    }
    return acc;
}
} // namespace

// Engine A (rows): TG-shared Double-Float row kernel (32, 8) -> 128 cols x 8 rows (4 cols/thread).
template <uint PITCH>
kernel void sm_ndimage_fir_rows_df(constant SMNdimageFirStrictParams& p [[buffer(0)]],
                                   device const uchar* a [[buffer(1)]],
                                   device const uchar* b [[buffer(2)]],
                                   device uchar* d [[buffer(3)]],
                                   device uchar* e [[buffer(4)]],
                                   constant SMNdimageFirDFWeight* weights [[buffer(5)]],
                                   device atomic_uint* fixup_hdr [[buffer(6)]],
                                   device uint2* fixup_coords [[buffer(7)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint3 lid [[thread_position_in_threadgroup]]) {
    constexpr uint TILE_W = 128u;
    threadgroup float tg[8u * PITCH];
    threadgroup float row_peaks[8u];
    threadgroup uint row_bads[8u];

    const uint tx = lid.x, ty = lid.y;
    const uint row = p.first + group.y * 8u + ty;
    const uint x_base = group.x * TILE_W;
    const bool valid_row = row < p.end;
    const uint tile_w_here = x_base < p.length ? min(TILE_W, p.length - x_base) : 0u;
    const uint tg_w = tile_w_here + p.taps - 1u;
    const uint line = row * p.length;
    const int in_a = int(line - p.skip[0]);
    const int in_b = int(line - p.skip[1]);
    const uint out_d = line - p.skip[2];
    const uint out_e = line - p.skip[3];
    const int first_x = int(x_base) - int(p.before);
    const bool all_inside = first_x >= 0 && first_x + int(tg_w) <= int(p.length);
    threadgroup float* row_tg = tg + ty * PITCH;

    float lmax = 0.0f;
    uint lbad = 0u;
    if (valid_row && tile_w_here > 0u) {
        if (all_inside) {
            for (uint lx = tx; lx < tg_w; lx += 32u) {
                const float v = load_src(a, in_a + first_x + int(lx));
                row_tg[lx] = v;
                lmax = fmax(lmax, fabs(v));
                lbad |= uint(!isfinite(v));
            }
        } else {
            for (uint lx = tx; lx < tg_w; lx += 32u) {
                const int sx = first_x + int(lx);
                float v;
                if (sx >= 0 && sx < int(p.length)) v = load_src(a, in_a + sx);
                else {
                    const int q = extend_1d(sx, int(p.length), p.mode);
                    v = q < 0 ? p.cval_hi : load_src(a, in_a + q);
                }
                row_tg[lx] = v;
                lmax = fmax(lmax, fabs(v));
                lbad |= uint(!isfinite(v));
            }
        }
    }
    const float rmax0 = simd_max(lmax);
    const uint rbad0 = simd_or(lbad);
    if (tx == 0u) { row_peaks[ty] = rmax0; row_bads[ty] = rbad0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float peak0 = fmax(row_peaks[ty], p.cval_mag);
    const bool ok_tile0 = (row_bads[ty] == 0u) && (peak0 <= 1e14f) && (peak0 * p.norm[0] <= 1e14f);
    const float slack0 = p.slack_coeff[0] * peak0 + p.slack_floor;
    float slack1 = p.slack_coeff[1] * peak0 + p.slack_floor;
    bool ok_tile1 = (row_bads[ty] == 0u) && (peak0 <= 1e14f) && (peak0 * p.norm[1] <= 1e14f);

    constant SMNdimageFirDFWeight* const w1 = weights + p.w_off[0];
    constant SMNdimageFirDFWeight* const w2 = weights + p.w_off[1];
    DF sums[4], sums2[4];
    if (valid_row && tile_w_here > 0u) {
        if (fir_form == SM_FIR_FORM_SPLIT) {
            eval_tg4_df_dual(fir_kind, fir_kind2, row_tg + tx, 1u, 32u, p.taps, w1, w2, sums, sums2);
        } else {
            eval_tg4_df(fir_kind, row_tg + tx, 1u, 32u, p.taps, w1, sums);
        }
    }

    if (fir_two_sources) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lmax2 = 0.0f;
        uint lbad2 = 0u;
        if (valid_row && tile_w_here > 0u) {
            if (all_inside) {
                for (uint lx = tx; lx < tg_w; lx += 32u) {
                    const float v = load_src(b, in_b + first_x + int(lx));
                    row_tg[lx] = v;
                    lmax2 = fmax(lmax2, fabs(v));
                    lbad2 |= uint(!isfinite(v));
                }
            } else {
                for (uint lx = tx; lx < tg_w; lx += 32u) {
                    const int sx = first_x + int(lx);
                    float v;
                    if (sx >= 0 && sx < int(p.length)) v = load_src(b, in_b + sx);
                    else {
                        const int q = extend_1d(sx, int(p.length), p.mode);
                        v = q < 0 ? p.cval2_hi : load_src(b, in_b + q);
                    }
                    row_tg[lx] = v;
                    lmax2 = fmax(lmax2, fabs(v));
                    lbad2 |= uint(!isfinite(v));
                }
            }
        }
        const float rmax1 = simd_max(lmax2);
        const uint rbad1 = simd_or(lbad2);
        if (tx == 0u) { row_peaks[ty] = rmax1; row_bads[ty] = rbad1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float peak1 = fmax(row_peaks[ty], p.cval_mag);
        ok_tile1 = (row_bads[ty] == 0u) && (peak1 <= 1e14f) && (peak1 * p.norm[1] <= 1e14f);
        slack1 = p.slack_coeff[1] * peak1 + p.slack_floor;
        if (valid_row && tile_w_here > 0u) {
            eval_tg4_df(fir_kind2, row_tg + tx, 1u, 32u, p.taps, w2, sums2);
        }
    }

    if (!valid_row || tile_w_here == 0u) return;
    const bool tile_ok = (fir_two || fir_two_sources) ? (ok_tile0 && ok_tile1) : ok_tile0;
    if (!tile_ok) {
        if (tx == 0u) mark_overflow(fixup_hdr, p.pass_slot);
        return;
    }
#pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        const uint ox = x_base + tx + 32u * m;
        if (ox < p.length) {
            emit_strict_df(sums[m], sums2[m], slack0, slack1, true, b, in_b + int(ox),
                           d, out_d + ox, e, out_e + ox, uint2(row, ox),
                           fixup_hdr, fixup_coords, p.pass_slot, p.max_fixups);
        }
    }
}

template [[host_name("sm_ndimage_fir_rows_df192")]] kernel void sm_ndimage_fir_rows_df<192u>(
    constant SMNdimageFirStrictParams&, device const uchar*, device const uchar*, device uchar*, device uchar*,
    constant SMNdimageFirDFWeight*, device atomic_uint*, device uint2*, uint3, uint3);
template [[host_name("sm_ndimage_fir_rows_df256")]] kernel void sm_ndimage_fir_rows_df<256u>(
    constant SMNdimageFirStrictParams&, device const uchar*, device const uchar*, device uchar*, device uchar*,
    constant SMNdimageFirDFWeight*, device atomic_uint*, device uint2*, uint3, uint3);

// Engine A (columns/Z): TG-shared Double-Float column kernel (32, 8) -> 32 cols x 32 rows (4 rows/thread).
template <uint MAX_H>
kernel void sm_ndimage_fir_cols_df(constant SMNdimageFirStrictParams& p [[buffer(0)]],
                                   device const uchar* a [[buffer(1)]],
                                   device const uchar* b [[buffer(2)]],
                                   device uchar* d [[buffer(3)]],
                                   device uchar* e [[buffer(4)]],
                                   constant SMNdimageFirDFWeight* weights [[buffer(5)]],
                                   device atomic_uint* fixup_hdr [[buffer(6)]],
                                   device uint2* fixup_coords [[buffer(7)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint3 lid [[thread_position_in_threadgroup]]) {
    constexpr uint TILE_H = 32u;
    threadgroup float tg[MAX_H * 32u];
    threadgroup float col_peaks[32u];
    threadgroup uint col_bads[32u];

    const uint tx = lid.x, ty = lid.y;
    const uint ox = group.x * 32u + tx;
    const uint y_base = p.first + group.y * TILE_H;
    const uint tile_h_here = y_base < p.end ? min(TILE_H, p.end - y_base) : 0u;
    const uint tg_h = tile_h_here + p.taps - 1u;
    const bool valid_x = ox < p.width && tile_h_here > 0u;
    const uint z = p.first_z + group.z;
    const uint in_line_a = z * p.length * p.source_stride + ox;
    const uint line = z * p.length * p.stride + ox;
    const int in_a = int(in_line_a - p.skip[0]);
    const int in_b = int(line - p.skip[1]);
    const uint out_d = line - p.skip[2];
    const uint out_e = line - p.skip[3];
    const int first_y = int(y_base) - int(p.before);
    const bool all_inside = first_y >= 0 && first_y + int(tg_h) <= int(p.length);
    const int step_a = int(p.source_stride);
    const int step = int(p.stride);

    float lmax = 0.0f;
    uint lbad = 0u;
    if (valid_x) {
        if (all_inside) {
            for (uint ly = ty; ly < tg_h; ly += 8u) {
                const float v = load_src(a, in_a + (first_y + int(ly)) * step_a);
                tg[ly * 32u + tx] = v;
                lmax = fmax(lmax, fabs(v));
                lbad |= uint(!isfinite(v));
            }
        } else {
            for (uint ly = ty; ly < tg_h; ly += 8u) {
                const int sy = first_y + int(ly);
                float v;
                if (sy >= 0 && sy < int(p.length)) v = load_src(a, in_a + sy * step_a);
                else {
                    const int q = extend_1d(sy, int(p.length), p.mode);
                    v = q < 0 ? p.cval_hi : load_src(a, in_a + q * step_a);
                }
                tg[ly * 32u + tx] = v;
                lmax = fmax(lmax, fabs(v));
                lbad |= uint(!isfinite(v));
            }
        }
    }
    const float wmax = simd_max(lmax);
    const uint wbad = simd_or(lbad);
    if (tx == 0u) { col_peaks[ty] = wmax; col_bads[ty] = wbad; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float peak0 = p.cval_mag;
    uint tile_bad0 = 0u;
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) { peak0 = fmax(peak0, col_peaks[r]); tile_bad0 |= col_bads[r]; }
    const bool ok_tile0 = (tile_bad0 == 0u) && (peak0 <= 1e14f) && (peak0 * p.norm[0] <= 1e14f);
    const float slack0 = p.slack_coeff[0] * peak0 + p.slack_floor;
    float slack1 = p.slack_coeff[1] * peak0 + p.slack_floor;
    bool ok_tile1 = (tile_bad0 == 0u) && (peak0 <= 1e14f) && (peak0 * p.norm[1] <= 1e14f);

    constant SMNdimageFirDFWeight* const w1 = weights + p.w_off[0];
    constant SMNdimageFirDFWeight* const w2 = weights + p.w_off[1];
    DF sums[4], sums2[4];
    if (valid_x) {
        if (fir_form == SM_FIR_FORM_SPLIT) {
            eval_tg4_df_dual(fir_kind, fir_kind2, tg + ty * 32u + tx, 32u, 8u * 32u, p.taps, w1, w2, sums, sums2);
        } else {
            eval_tg4_df(fir_kind, tg + ty * 32u + tx, 32u, 8u * 32u, p.taps, w1, sums);
        }
    }

    if (fir_two_sources) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float lmax2 = 0.0f;
        uint lbad2 = 0u;
        if (valid_x) {
            if (all_inside) {
                for (uint ly = ty; ly < tg_h; ly += 8u) {
                    const float v = load_src(b, in_b + (first_y + int(ly)) * step);
                    tg[ly * 32u + tx] = v;
                    lmax2 = fmax(lmax2, fabs(v));
                    lbad2 |= uint(!isfinite(v));
                }
            } else {
                for (uint ly = ty; ly < tg_h; ly += 8u) {
                    const int sy = first_y + int(ly);
                    float v;
                    if (sy >= 0 && sy < int(p.length)) v = load_src(b, in_b + sy * step);
                    else {
                        const int q = extend_1d(sy, int(p.length), p.mode);
                        v = q < 0 ? p.cval2_hi : load_src(b, in_b + q * step);
                    }
                    tg[ly * 32u + tx] = v;
                    lmax2 = fmax(lmax2, fabs(v));
                    lbad2 |= uint(!isfinite(v));
                }
            }
        }
        const float wmax2 = simd_max(lmax2);
        const uint wbad2 = simd_or(lbad2);
        if (tx == 0u) { col_peaks[ty] = wmax2; col_bads[ty] = wbad2; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float peak1 = p.cval_mag;
        uint tile_bad1 = 0u;
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) { peak1 = fmax(peak1, col_peaks[r]); tile_bad1 |= col_bads[r]; }
        ok_tile1 = (tile_bad1 == 0u) && (peak1 <= 1e14f) && (peak1 * p.norm[1] <= 1e14f);
        slack1 = p.slack_coeff[1] * peak1 + p.slack_floor;
        if (valid_x) {
            eval_tg4_df(fir_kind2, tg + ty * 32u + tx, 32u, 8u * 32u, p.taps, w2, sums2);
        }
    }

    if (!valid_x) return;
    const bool tile_ok = (fir_two || fir_two_sources) ? (ok_tile0 && ok_tile1) : ok_tile0;
    if (!tile_ok) {
        if (tx == 0u && ty == 0u) mark_overflow(fixup_hdr, p.pass_slot);
        return;
    }
#pragma unroll
    for (uint m = 0u; m < 4u; ++m) {
        const uint oy = y_base + ty + 8u * m;
        if (oy < p.end) {
            emit_strict_df(sums[m], sums2[m], slack0, slack1, true, b, in_b + int(oy) * step,
                           d, out_d + oy * p.stride, e, out_e + oy * p.stride,
                           uint2(z * p.length + oy, ox),
                           fixup_hdr, fixup_coords, p.pass_slot, p.max_fixups);
        }
    }
}

template [[host_name("sm_ndimage_fir_cols_df64")]] kernel void sm_ndimage_fir_cols_df<64u>(
    constant SMNdimageFirStrictParams&, device const uchar*, device const uchar*, device uchar*, device uchar*,
    constant SMNdimageFirDFWeight*, device atomic_uint*, device uint2*, uint3, uint3);
template [[host_name("sm_ndimage_fir_cols_df124")]] kernel void sm_ndimage_fir_cols_df<124u>(
    constant SMNdimageFirStrictParams&, device const uchar*, device const uchar*, device uchar*, device uchar*,
    constant SMNdimageFirDFWeight*, device atomic_uint*, device uint2*, uint3, uint3);

// Zero-sync GPU exact IEEE-754 binary64 fixup kernel for Engine A.
// Dispatched across ALL 64 GPU cores (e.g. 64 groups x 128 threads = 8192 threads); exits in ~3 us when count == 0!
// Function constant 5 (`fir_kind_x`): 1 = rows, 0 = cols.
kernel void sm_ndimage_fir_fixup_fp64(constant SMNdimageFirStrictParams& p [[buffer(0)]],
                                      device const uchar* a [[buffer(1)]],
                                      device const uchar* b [[buffer(2)]],
                                      device uchar* d [[buffer(3)]],
                                      device uchar* e [[buffer(4)]],
                                      constant SMNdimageFirW64* weights [[buffer(5)]],
                                      device atomic_uint* fixup_hdr [[buffer(6)]],
                                      device const uint2* fixup_coords [[buffer(7)]],
                                      uint gid [[thread_position_in_grid]],
                                      uint grid_size [[threads_per_grid]]) {
    const uint ovf = atomic_load_explicit(fixup_hdr + p.pass_slot * 4u + 1u, memory_order_relaxed);
    const uint count = atomic_load_explicit(fixup_hdr + p.pass_slot * 4u, memory_order_relaxed);
    if (ovf != 0u || count == 0u) return;
    const uint n_items = min(count, p.max_fixups);
    const bool is_rows = (fir_kind_x != 0u);
    const uint2 cval0 = uint2(p.cval_bits[0], p.cval_bits[1]);
    const uint2 cval1 = uint2(p.cval_bits[2], p.cval_bits[3]);
    constant SMNdimageFirW64* const w0 = weights + p.w_off[0];
    constant SMNdimageFirW64* const w1 = weights + p.w_off[1];
    const int n = int(p.length);
    const int step_a = is_rows ? 1 : int(p.source_stride);
    const int step = is_rows ? 1 : int(p.stride);

    for (uint i = gid; i < n_items; i += grid_size) {
        const uint2 raw_c = fixup_coords[p.pass_slot * p.max_fixups + i];
        const bool is_second = (raw_c.y & 0x80000000u) != 0u;
        const uint c1 = raw_c.y & 0x7FFFFFFFu;
        uint in_line_a, line, pos;
        if (is_rows) {
            in_line_a = line = raw_c.x * p.length;
            pos = c1;
        } else {
            const uint z = raw_c.x / p.length;
            pos = raw_c.x - z * p.length;
            in_line_a = z * p.length * p.source_stride + c1;
            line = z * p.length * p.stride + c1;
        }
        const int in_a = int(in_line_a - p.skip[0]);
        const int in_b = int(line - p.skip[1]);
        const uint out_d = line + pos * uint(step) - p.skip[2];
        const uint out_e = line + pos * uint(step) - p.skip[3];
        const int first = int(pos) - int(p.before);
        uint bad = 0u;

        if (fir_form == SM_FIR_FORM_SPLIT) {
            const uint2 acc = is_second
                ? eval_pixel_fp64_exact(fir_kind2, a, in_a, first, step_a, n, p.mode, cval0, p.taps, w1, bad)
                : eval_pixel_fp64_exact(fir_kind, a, in_a, first, step_a, n, p.mode, cval0, p.taps, w0, bad);
            if (fir_dst_type == SM_FIR_TYPE_F32) {
                const float fv = fp64_to_f32_exact(acc, bad);
                if (!bad) {
                    if (is_second) ((device float*)e)[out_e] = fv;
                    else ((device float*)d)[out_d] = fv;
                }
            } else {
                const int iv = fp64_to_i32_exact(acc, bad);
                if (!bad) {
                    if (is_second) store_strict_int(e, out_e, iv);
                    else store_strict_int(d, out_d, iv);
                }
            }
        } else if (fir_form == SM_FIR_FORM_ONE || fir_form == SM_FIR_FORM_ADD) {
            const uint2 acc = eval_pixel_fp64_exact(fir_kind, a, in_a, first, step_a, n, p.mode, cval0, p.taps, w0, bad);
            if (fir_dst_type == SM_FIR_TYPE_F32) {
                float fv = fp64_to_f32_exact(acc, bad);
                if (fir_form == SM_FIR_FORM_ADD) fv = fv + ((device const float*)b)[in_b + int(pos) * step];
                if (!bad) ((device float*)d)[out_d] = fv;
            } else {
                const int iv = fp64_to_i32_exact(acc, bad);
                if (!bad) store_strict_int(d, out_d, iv);
            }
        } else if (fir_form == SM_FIR_FORM_MERGE || fir_form == SM_FIR_FORM_NORM) {
            const uint2 acc0 = eval_pixel_fp64_exact(fir_kind, a, in_a, first, step_a, n, p.mode, cval0, p.taps, w0, bad);
            const uint2 acc1 = eval_pixel_fp64_exact(fir_kind2, b, in_b, first, step, n, p.mode, cval1, p.taps, w1, bad);
            if (fir_dst_type == SM_FIR_TYPE_F32) {
                const float f0 = fp64_to_f32_exact(acc0, bad);
                const float f1 = fp64_to_f32_exact(acc1, bad);
                if (!bad) {
                    ((device float*)d)[out_d] = (fir_form == SM_FIR_FORM_NORM) ? sqrt(f0 * f0 + f1 * f1) : (f0 + f1);
                }
            } else {
                const int i0 = fp64_to_i32_exact(acc0, bad);
                const int i1 = fp64_to_i32_exact(acc1, bad);
                if (!bad) store_strict_int(d, out_d, wrap_strict_int(i0) + wrap_strict_int(i1));
            }
        }
        if (bad != 0u) mark_overflow(fixup_hdr, p.pass_slot);
    }
}

// Resets fixup_hdr[0..SM_FIR_STRICT_MAX_SLOTS-1].count = 0 between bands (preserving sticky overflow!).
kernel void sm_ndimage_fir_reset_counts(device atomic_uint* fixup_hdr [[buffer(1)]],
                                        uint lid [[thread_index_in_threadgroup]]) {
    if (lid < SM_FIR_STRICT_MAX_SLOTS) {
        atomic_store_explicit(fixup_hdr + lid * 4u, 0u, memory_order_relaxed);
    }
}

// =================================================================================================
// Engine B (float64 strict): Branchless exact IEEE-754 Binary64 GPU kernels (rows + cols).
// Function constant 5 (`fir_kind_x`): 0 = pure unfused, 1 = pure fused, 2 = mixed unfused+fused.
// =================================================================================================
inline uint2 eval_tg_fp64(uint kind, uint fmode, threadgroup const uint2* base, uint tap_stride,
                          uint taps, constant SMNdimageFirW64* w, thread uint& bad) {
    if (kind == SM_NDIMAGE_SYMMETRY_NONE) {
        uint2 acc = fp64_mul_bl(base[(taps - 1u) * tap_stride], w[taps - 1u], bad);
        for (uint j = 0u; j + 1u < taps; ++j)
            acc = fp64_fma_u32(base[j * tap_stride], w[j], acc, bad);
        return acc;
    }
    const uint half_taps = taps / 2u;
    const bool is_odd = (kind == SM_NDIMAGE_SYMMETRY_ODD);
    uint2 acc = fp64_mul_bl(base[half_taps * tap_stride], w[half_taps], bad);
    if (fmode == 0u) {
        for (uint k = 0u; k < half_taps; ++k) {
            const uint2 lo = base[k * tap_stride];
            uint2 hi = base[(taps - 1u - k) * tap_stride];
            if (is_odd) hi.y ^= 0x80000000u;
            const uint2 ps = fp64_add_bl(lo, hi, bad);
            acc = fp64_add_bl(acc, fp64_mul_bl(ps, w[k], bad), bad);
        }
    } else if (fmode == 1u) {
        for (uint k = 0u; k < half_taps; ++k) {
            const uint2 lo = base[k * tap_stride];
            uint2 hi = base[(taps - 1u - k) * tap_stride];
            if (is_odd) hi.y ^= 0x80000000u;
            const uint2 ps = fp64_add_bl(lo, hi, bad);
            acc = fp64_fma_u32(ps, w[k], acc, bad);
        }
    } else {
        const uint unfused = half_taps >= 10u ? (half_taps & ~7u) : 0u;
        for (uint k = 0u; k < unfused; ++k) {
            const uint2 lo = base[k * tap_stride];
            uint2 hi = base[(taps - 1u - k) * tap_stride];
            if (is_odd) hi.y ^= 0x80000000u;
            const uint2 ps = fp64_add_bl(lo, hi, bad);
            acc = fp64_add_bl(acc, fp64_mul_bl(ps, w[k], bad), bad);
        }
        for (uint k = unfused; k < half_taps; ++k) {
            const uint2 lo = base[k * tap_stride];
            uint2 hi = base[(taps - 1u - k) * tap_stride];
            if (is_odd) hi.y ^= 0x80000000u;
            const uint2 ps = fp64_add_bl(lo, hi, bad);
            acc = fp64_fma_u32(ps, w[k], acc, bad);
        }
    }
    return acc;
}

// Rows FP64: TG (64, 4) -> 64 cols x 4 rows, static TG = 4 * 160 * 8 = 5120 B (taps <= 97).
kernel void sm_ndimage_fir_rows_fp64(constant SMNdimageFirStrictParams& p [[buffer(0)]],
                                     device const uint2* a [[buffer(1)]],
                                     device const uint2* b [[buffer(2)]],
                                     device uint2* d [[buffer(3)]],
                                     device uint2* e [[buffer(4)]],
                                     constant SMNdimageFirW64* weights [[buffer(5)]],
                                     device atomic_uint* fixup_hdr [[buffer(6)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint3 lid [[thread_position_in_threadgroup]]) {
    constexpr uint TILE_W = 64u, PITCH = 160u;
    threadgroup uint2 tg[4u * PITCH];
    const uint tx = lid.x, ty = lid.y;
    const uint row = p.first + group.y * 4u + ty;
    const uint x_base = group.x * TILE_W;
    const bool valid_row = row < p.end;
    const uint tile_w_here = x_base < p.length ? min(TILE_W, p.length - x_base) : 0u;
    const uint tg_w = tile_w_here + p.taps - 1u;
    const uint line = row * p.length;
    const int in_a = int(line - p.skip[0]);
    const int in_b = int(line - p.skip[1]);
    const uint out_d = line - p.skip[2];
    const uint out_e = line - p.skip[3];
    const int first_x = int(x_base) - int(p.before);
    const bool all_inside = first_x >= 0 && first_x + int(tg_w) <= int(p.length);
    const uint2 cval0 = uint2(p.cval_bits[0], p.cval_bits[1]);
    const uint2 cval1 = uint2(p.cval_bits[2], p.cval_bits[3]);
    threadgroup uint2* row_tg = tg + ty * PITCH;

    uint bad = 0u;
    if (valid_row && tile_w_here > 0u) {
        if (all_inside) {
            for (uint lx = tx; lx < tg_w; lx += 64u)
                row_tg[lx] = fp64_check_input(a[in_a + first_x + int(lx)], bad);
        } else {
            for (uint lx = tx; lx < tg_w; lx += 64u) {
                const int sx = first_x + int(lx);
                uint2 v;
                if (sx >= 0 && sx < int(p.length)) v = a[in_a + sx];
                else {
                    const int q = extend_1d(sx, int(p.length), p.mode);
                    v = q < 0 ? cval0 : a[in_a + q];
                }
                row_tg[lx] = fp64_check_input(v, bad);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constant SMNdimageFirW64* const w0 = weights + p.w_off[0];
    constant SMNdimageFirW64* const w1 = weights + p.w_off[1];
    uint2 r0 = uint2(0u, 0u), r1 = uint2(0u, 0u);
    const uint ox = x_base + tx;
    const bool valid_px = valid_row && ox < p.length;
    if (valid_px) {
        r0 = eval_tg_fp64(fir_kind, fir_kind_x, row_tg + tx, 1u, p.taps, w0, bad);
        if (fir_form == SM_FIR_FORM_SPLIT) {
            r1 = eval_tg_fp64(fir_kind2, fir_kind_x, row_tg + tx, 1u, p.taps, w1, bad);
        }
    }
    if (fir_two_sources) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_row && tile_w_here > 0u) {
            if (all_inside) {
                for (uint lx = tx; lx < tg_w; lx += 64u)
                    row_tg[lx] = fp64_check_input(b[in_b + first_x + int(lx)], bad);
            } else {
                for (uint lx = tx; lx < tg_w; lx += 64u) {
                    const int sx = first_x + int(lx);
                    uint2 v;
                    if (sx >= 0 && sx < int(p.length)) v = b[in_b + sx];
                    else {
                        const int q = extend_1d(sx, int(p.length), p.mode);
                        v = q < 0 ? cval1 : b[in_b + q];
                    }
                    row_tg[lx] = fp64_check_input(v, bad);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_px) {
            r1 = eval_tg_fp64(fir_kind2, fir_kind_x, row_tg + tx, 1u, p.taps, w1, bad);
        }
    }
    if (simd_or(bad) != 0u) {
        if ((tx & 31u) == 0u) mark_overflow(fixup_hdr, p.pass_slot);
        return;
    }
    if (!valid_px) return;
    if (fir_form == SM_FIR_FORM_ONE) {
        d[out_d + ox] = r0;
    } else if (fir_form == SM_FIR_FORM_SPLIT) {
        d[out_d + ox] = r0;
        e[out_e + ox] = r1;
    } else if (fir_form == SM_FIR_FORM_MERGE) {
        const uint2 sum = fp64_add_bl(r0, r1, bad);
        if (bad != 0u) mark_overflow(fixup_hdr, p.pass_slot);
        else d[out_d + ox] = sum;
    }
}

// Cols FP64: TG (16, 16) -> 16 cols x 16 rows (1 row/thread, zero register spill!), static TG = 96 * 16 * 8 = 12288 B (taps <= 81).
kernel void sm_ndimage_fir_cols_fp64(constant SMNdimageFirStrictParams& p [[buffer(0)]],
                                     device const uint2* a [[buffer(1)]],
                                     device const uint2* b [[buffer(2)]],
                                     device uint2* d [[buffer(3)]],
                                     device uint2* e [[buffer(4)]],
                                     constant SMNdimageFirW64* weights [[buffer(5)]],
                                     device atomic_uint* fixup_hdr [[buffer(6)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint3 lid [[thread_position_in_threadgroup]]) {
    constexpr uint TILE_W = 16u, TILE_H = 16u, MAX_H = 96u;
    threadgroup uint2 tg[MAX_H * TILE_W];
    const uint tx = lid.x, ty = lid.y; // (16, 16)
    const uint ox = group.x * TILE_W + tx;
    const uint y_base = p.first + group.y * TILE_H;
    const uint tile_h_here = y_base < p.end ? min(TILE_H, p.end - y_base) : 0u;
    const uint tg_h = tile_h_here + p.taps - 1u;
    const bool valid_x = ox < p.width && tile_h_here > 0u;
    const uint z = p.first_z + group.z;
    const uint in_line_a = z * p.length * p.source_stride + ox;
    const uint line = z * p.length * p.stride + ox;
    const int in_a = int(in_line_a - p.skip[0]);
    const int in_b = int(line - p.skip[1]);
    const uint out_d = line - p.skip[2];
    const uint out_e = line - p.skip[3];
    const int first_y = int(y_base) - int(p.before);
    const bool all_inside = first_y >= 0 && first_y + int(tg_h) <= int(p.length);
    const int step_a = int(p.source_stride);
    const int step = int(p.stride);
    const uint2 cval0 = uint2(p.cval_bits[0], p.cval_bits[1]);
    const uint2 cval1 = uint2(p.cval_bits[2], p.cval_bits[3]);

    uint bad = 0u;
    if (valid_x) {
        if (all_inside) {
            for (uint ly = ty; ly < tg_h; ly += 16u)
                tg[ly * TILE_W + tx] = fp64_check_input(a[in_a + (first_y + int(ly)) * step_a], bad);
        } else {
            for (uint ly = ty; ly < tg_h; ly += 16u) {
                const int sy = first_y + int(ly);
                uint2 v;
                if (sy >= 0 && sy < int(p.length)) v = a[in_a + sy * step_a];
                else {
                    const int q = extend_1d(sy, int(p.length), p.mode);
                    v = q < 0 ? cval0 : a[in_a + q * step_a];
                }
                tg[ly * TILE_W + tx] = fp64_check_input(v, bad);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constant SMNdimageFirW64* const w0 = weights + p.w_off[0];
    constant SMNdimageFirW64* const w1 = weights + p.w_off[1];
    uint2 r0 = uint2(0u, 0u), r1 = uint2(0u, 0u);
    const uint oy = y_base + ty;
    const bool valid_px = valid_x && oy < p.end;
    if (valid_px) {
        r0 = eval_tg_fp64(fir_kind, fir_kind_x, tg + ty * TILE_W + tx, TILE_W, p.taps, w0, bad);
        if (fir_form == SM_FIR_FORM_SPLIT)
            r1 = eval_tg_fp64(fir_kind2, fir_kind_x, tg + ty * TILE_W + tx, TILE_W, p.taps, w1, bad);
    }
    if (fir_two_sources) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_x) {
            if (all_inside) {
                for (uint ly = ty; ly < tg_h; ly += 16u)
                    tg[ly * TILE_W + tx] = fp64_check_input(b[in_b + (first_y + int(ly)) * step], bad);
            } else {
                for (uint ly = ty; ly < tg_h; ly += 16u) {
                    const int sy = first_y + int(ly);
                    uint2 v;
                    if (sy >= 0 && sy < int(p.length)) v = b[in_b + sy * step];
                    else {
                        const int q = extend_1d(sy, int(p.length), p.mode);
                        v = q < 0 ? cval1 : b[in_b + q * step];
                    }
                    tg[ly * TILE_W + tx] = fp64_check_input(v, bad);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_px) r1 = eval_tg_fp64(fir_kind2, fir_kind_x, tg + ty * TILE_W + tx, TILE_W, p.taps, w1, bad);
    }
    if (simd_or(bad) != 0u) {
        if (tx == 0u && (ty & 1u) == 0u) mark_overflow(fixup_hdr, p.pass_slot);
        return;
    }
    if (!valid_px) return;
    if (fir_form == SM_FIR_FORM_ONE) d[out_d + oy * p.stride] = r0;
    else if (fir_form == SM_FIR_FORM_SPLIT) { d[out_d + oy * p.stride] = r0; e[out_e + oy * p.stride] = r1; }
    else if (fir_form == SM_FIR_FORM_MERGE) {
        const uint2 s = fp64_add_bl(r0, r1, bad);
        if (bad != 0u) mark_overflow(fixup_hdr, p.pass_slot);
        else d[out_d + oy * p.stride] = s;
    }
}
