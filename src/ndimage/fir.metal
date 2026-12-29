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

// Helper: evaluate 1-D FIR at 4 positions spaced by `step_pos` in threadgroup memory,
// matching the exact FMA summation order of `fir()` and `filters_cpu_fir.cpp` bit-for-bit!
inline void eval_tg4(uint kind, threadgroup const float* base, uint tap_stride, uint pos_stride,
                     uint taps, constant float* w, thread float (&out)[4]) {
    if (kind == SM_NDIMAGE_SYMMETRY_NONE) {
        const float wlast = w[taps - 1u], wstart = w[taps];
        const uint last_off = (taps - 1u) * tap_stride;
#pragma unroll
        for (uint m = 0u; m < 4u; ++m) out[m] = fma(base[m * pos_stride + last_off], wlast, wstart);
        for (uint j = 0u; j + 1u < taps; ++j) {
            const float wj = w[j];
            const uint off = j * tap_stride;
#pragma unroll
            for (uint m = 0u; m < 4u; ++m) out[m] = fma(base[m * pos_stride + off], wj, out[m]);
        }
    } else {
        const uint radius = taps / 2u;
        const float wc = w[radius], wstart = w[taps];
        const uint c_off = radius * tap_stride;
#pragma unroll
        for (uint m = 0u; m < 4u; ++m) out[m] = fma(base[m * pos_stride + c_off], wc, wstart);
        for (uint j = 0u; j < radius; ++j) {
            const float wj = w[j];
            const uint lo = j * tap_stride;
            const uint hi = (taps - 1u - j) * tap_stride;
#pragma unroll
            for (uint m = 0u; m < 4u; ++m) {
                const uint pm = m * pos_stride;
                out[m] = fma(fold(kind, base[pm + lo], base[pm + hi]), wj, out[m]);
            }
        }
    }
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
