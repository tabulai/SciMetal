// Metal kernels for signal FFT/OA convolution and direct reverse+conj.
// Compiled with -std=metal3.1 -O2 -fno-fast-math -ffp-contract=off.
#include <metal_stdlib>
#include "signal_kernels.h"
using namespace metal;

static inline ulong sm_signal_widen(uint b) {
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

static inline void sm_signal_store(device float* dst, uint index, float value) { dst[index] = value; }
static inline void sm_signal_store(device ulong* dst, uint index, float value) {
    dst[index] = sm_signal_widen(as_type<uint>(value));
}
static inline void sm_signal_store(device float2* dst, uint index, float2 value) { dst[index] = value; }
static inline void sm_signal_store(device ulong2* dst, uint index, float2 value) {
    dst[index] = ulong2(sm_signal_widen(as_type<uint>(value.x)),
                        sm_signal_widen(as_type<uint>(value.y)));
}

static inline float2 sm_signal_cmul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

static inline bool sm_signal_pad_lookup(constant SMSignalPadParams& p, uint gid, thread uint& out_in_idx) {
    if (p.ndim == 1u) {
        const uint fl = p.fft_len[0];
        uint pos;
        if (p.nsteps[0] == 1u && p.step[0] == fl) {
            if (gid >= p.in_shape[0]) return false;
            pos = gid;
        } else {
            const uint blk = gid / fl;
            const uint loc = gid - blk * fl;
            if (loc >= p.step[0]) return false;
            pos = blk * p.step[0] + loc;
            if (pos >= p.in_shape[0]) return false;
        }
        if (p.reverse_mask & 1u) pos = (p.in_shape[0] - 1u) - pos;
        out_in_idx = pos;
        return true;
    }
    uint rem = gid;
    uint in_idx = 0u;
    for (uint d = 0u; d < p.ndim; ++d) {
        const uint s = p.dst_stride[d];
        const uint c = (d + 1u == p.ndim) ? rem : rem / s;
        rem -= c * s;
        const uint fl = p.fft_len[d];
        uint pos;
        if (p.nsteps[d] == 1u && p.step[d] == fl) {
            if (c >= p.in_shape[d]) return false;
            pos = c;
        } else {
            const uint blk = c / fl;
            const uint loc = c - blk * fl;
            if (loc >= p.step[d]) return false;
            pos = blk * p.step[d] + loc;
            if (pos >= p.in_shape[d]) return false;
        }
        if (p.reverse_mask & (1u << d)) pos = (p.in_shape[d] - 1u) - pos;
        in_idx += pos * p.in_stride[d];
    }
    out_in_idx = in_idx;
    return true;
}

kernel void sm_signal_fft_pad_f32_f32(constant SMSignalPadParams& p [[buffer(0)]],
                                      device const float* src [[buffer(1)]],
                                      device float* dst [[buffer(2)]],
                                      device atomic_uint* nf_flag [[buffer(3)]],
                                      uint gid [[thread_position_in_grid]]) {
    if (gid >= p.dst_elements) return;
    uint in_idx = 0u;
    float v = 0.0f;
    if (sm_signal_pad_lookup(p, gid, in_idx)) {
        v = src[in_idx];
        if (!isfinite(v)) atomic_fetch_or_explicit(nf_flag, 1u, memory_order_relaxed);
    }
    dst[gid] = v;
}

kernel void sm_signal_fft_pad_f32_c64(constant SMSignalPadParams& p [[buffer(0)]],
                                      device const float* src [[buffer(1)]],
                                      device float2* dst [[buffer(2)]],
                                      device atomic_uint* nf_flag [[buffer(3)]],
                                      uint gid [[thread_position_in_grid]]) {
    if (gid >= p.dst_elements) return;
    uint in_idx = 0u;
    float v = 0.0f;
    if (sm_signal_pad_lookup(p, gid, in_idx)) {
        v = src[in_idx];
        if (!isfinite(v)) atomic_fetch_or_explicit(nf_flag, 1u, memory_order_relaxed);
    }
    dst[gid] = float2(v, 0.0f);
}

kernel void sm_signal_fft_pad_c64_c64(constant SMSignalPadParams& p [[buffer(0)]],
                                      device const float2* src [[buffer(1)]],
                                      device float2* dst [[buffer(2)]],
                                      device atomic_uint* nf_flag [[buffer(3)]],
                                      uint gid [[thread_position_in_grid]]) {
    if (gid >= p.dst_elements) return;
    uint in_idx = 0u;
    float2 v = float2(0.0f, 0.0f);
    if (sm_signal_pad_lookup(p, gid, in_idx)) {
        v = src[in_idx];
        if (!isfinite(v.x) || !isfinite(v.y)) atomic_fetch_or_explicit(nf_flag, 1u, memory_order_relaxed);
        if (p.flags & SM_SIGNAL_PAD_CONJ) v.y = -v.y;
    }
    dst[gid] = v;
}

kernel void sm_signal_spectral_mul_inplace(constant SMSignalMulInplaceParams& p [[buffer(0)]],
                                           device float2* a [[buffer(1)]],
                                           device const float2* b [[buffer(2)]],
                                           device atomic_uint* nf_flag [[buffer(3)]],
                                           uint gid [[thread_position_in_grid]]) {
    if (gid >= p.elements) return;
    const float2 prod = sm_signal_cmul(a[gid], b[gid]);
    if (!isfinite(prod.x) || !isfinite(prod.y)) atomic_fetch_or_explicit(nf_flag, 2u, memory_order_relaxed);
    a[gid] = prod;
}

kernel void sm_signal_spectral_mul_broadcast_inplace(constant SMSignalMulBroadcastParams& p [[buffer(0)]],
                                                     device float2* a [[buffer(1)]],
                                                     device const float2* b [[buffer(2)]],
                                                     device atomic_uint* nf_flag [[buffer(3)]],
                                                     uint gid [[thread_position_in_grid]]) {
    if (gid >= p.elements) return;
    uint rem = gid;
    uint ib = 0u;
    for (uint d = 0u; d < p.ndim; ++d) {
        const uint s = p.out_stride[d];
        const uint c = (d + 1u == p.ndim) ? rem : rem / s;
        rem -= c * s;
        ib += c * p.b_stride[d];
    }
    const float2 prod = sm_signal_cmul(a[gid], b[ib]);
    if (!isfinite(prod.x) || !isfinite(prod.y)) atomic_fetch_or_explicit(nf_flag, 2u, memory_order_relaxed);
    a[gid] = prod;
}

kernel void sm_signal_spectral_mul_broadcast(constant SMSignalMulBroadcastParams& p [[buffer(0)]],
                                             device const float2* a [[buffer(1)]],
                                             device const float2* b [[buffer(2)]],
                                             device float2* out [[buffer(3)]],
                                             device atomic_uint* nf_flag [[buffer(4)]],
                                             uint gid [[thread_position_in_grid]]) {
    if (gid >= p.elements) return;
    uint rem = gid;
    uint ia = 0u;
    uint ib = 0u;
    for (uint d = 0u; d < p.ndim; ++d) {
        const uint s = p.out_stride[d];
        const uint c = (d + 1u == p.ndim) ? rem : rem / s;
        rem -= c * s;
        ia += c * p.a_stride[d];
        ib += c * p.b_stride[d];
    }
    const float2 prod = sm_signal_cmul(a[ia], b[ib]);
    if (!isfinite(prod.x) || !isfinite(prod.y)) atomic_fetch_or_explicit(nf_flag, 2u, memory_order_relaxed);
    out[gid] = prod;
}

template <typename SrcT>
static inline SrcT sm_signal_combine_eval(constant SMSignalCombineParams& p,
                                          device const SrcT* src,
                                          uint gid) {
    const uint rev_mask = p.flags >> 8u;
    uint base_idx = 0u;
    int split_deltas[8];
    uint num_active = 0u;

    if (p.ndim == 1u) {
        const uint c = (rev_mask & 1u) ? ((p.out_shape[0] - 1u) - gid) : gid;
        const uint q = p.crop_start[0] + c;
        if (p.nsteps[0] == 1u) {
            base_idx = q * p.conv_stride[0];
        } else {
            const uint b_hi = min(q / p.step[0], p.nsteps[0] - 1u);
            const uint l_hi = q - b_hi * p.step[0];
            base_idx = b_hi * p.block_stride[0] + l_hi * p.conv_stride[0];
            if (b_hi > 0u && l_hi + p.step[0] < p.block_size[0]) {
                const uint alt = (b_hi - 1u) * p.block_stride[0] + (l_hi + p.step[0]) * p.conv_stride[0];
                split_deltas[0] = int(alt) - int(base_idx);
                num_active = 1u;
            }
        }
    } else {
        uint rem = gid;
        for (uint d = 0u; d < p.ndim; ++d) {
            const uint s = p.out_stride[d];
            uint c = (d + 1u == p.ndim) ? rem : rem / s;
            rem -= c * s;
            if (rev_mask & (1u << d)) c = (p.out_shape[d] - 1u) - c;
            const uint q = p.crop_start[d] + c;
            if (p.nsteps[d] == 1u) {
                base_idx += q * p.conv_stride[d];
            } else {
                const uint b_hi = min(q / p.step[d], p.nsteps[d] - 1u);
                const uint l_hi = q - b_hi * p.step[d];
                const uint off0 = b_hi * p.block_stride[d] + l_hi * p.conv_stride[d];
                base_idx += off0;
                if (b_hi > 0u && l_hi + p.step[d] < p.block_size[d]) {
                    const uint off1 = (b_hi - 1u) * p.block_stride[d] + (l_hi + p.step[d]) * p.conv_stride[d];
                    split_deltas[num_active++] = int(off1) - int(off0);
                }
            }
        }
    }

    SrcT acc = src[base_idx];
    if (num_active == 1u) {
        acc += src[uint(int(base_idx) + split_deltas[0])];
    } else if (num_active > 1u) {
        const uint total_combos = 1u << num_active;
        for (uint mask = 1u; mask < total_combos; ++mask) {
            int idx = int(base_idx);
            for (uint j = 0u; j < num_active; ++j) {
                if (mask & (1u << j)) idx += split_deltas[j];
            }
            acc += src[uint(idx)];
        }
    }
    return acc * p.scale;
}

kernel void sm_signal_oa_combine_r_f32(constant SMSignalCombineParams& p [[buffer(0)]],
                                       device const float* src [[buffer(1)]],
                                       device float* dst [[buffer(2)]],
                                       device atomic_uint* nf_flag [[buffer(3)]],
                                       uint gid [[thread_position_in_grid]]) {
    if (gid >= p.out_elements) return;
    const float v = sm_signal_combine_eval<float>(p, src, gid);
    if (!isfinite(v)) atomic_fetch_or_explicit(nf_flag, 4u, memory_order_relaxed);
    sm_signal_store(dst, gid, v);
}

kernel void sm_signal_oa_combine_r_f64(constant SMSignalCombineParams& p [[buffer(0)]],
                                       device const float* src [[buffer(1)]],
                                       device ulong* dst [[buffer(2)]],
                                       device atomic_uint* nf_flag [[buffer(3)]],
                                       uint gid [[thread_position_in_grid]]) {
    if (gid >= p.out_elements) return;
    const float v = sm_signal_combine_eval<float>(p, src, gid);
    if (!isfinite(v)) atomic_fetch_or_explicit(nf_flag, 4u, memory_order_relaxed);
    sm_signal_store(dst, gid, v);
}

kernel void sm_signal_oa_combine_c_f32(constant SMSignalCombineParams& p [[buffer(0)]],
                                       device const float2* src [[buffer(1)]],
                                       device float* dst [[buffer(2)]],
                                       device atomic_uint* nf_flag [[buffer(3)]],
                                       uint gid [[thread_position_in_grid]]) {
    if (gid >= p.out_elements) return;
    const float v = sm_signal_combine_eval<float2>(p, src, gid).x;
    if (!isfinite(v)) atomic_fetch_or_explicit(nf_flag, 4u, memory_order_relaxed);
    sm_signal_store(dst, gid, v);
}

kernel void sm_signal_oa_combine_c_f64(constant SMSignalCombineParams& p [[buffer(0)]],
                                       device const float2* src [[buffer(1)]],
                                       device ulong* dst [[buffer(2)]],
                                       device atomic_uint* nf_flag [[buffer(3)]],
                                       uint gid [[thread_position_in_grid]]) {
    if (gid >= p.out_elements) return;
    const float v = sm_signal_combine_eval<float2>(p, src, gid).x;
    if (!isfinite(v)) atomic_fetch_or_explicit(nf_flag, 4u, memory_order_relaxed);
    sm_signal_store(dst, gid, v);
}

kernel void sm_signal_oa_combine_c_c64(constant SMSignalCombineParams& p [[buffer(0)]],
                                       device const float2* src [[buffer(1)]],
                                       device float2* dst [[buffer(2)]],
                                       device atomic_uint* nf_flag [[buffer(3)]],
                                       uint gid [[thread_position_in_grid]]) {
    if (gid >= p.out_elements) return;
    float2 v = sm_signal_combine_eval<float2>(p, src, gid);
    if (!isfinite(v.x) || !isfinite(v.y)) atomic_fetch_or_explicit(nf_flag, 4u, memory_order_relaxed);
    if (p.flags & SM_SIGNAL_COMBINE_REV_CONJ) v.y = -v.y;
    sm_signal_store(dst, gid, v);
}

kernel void sm_signal_oa_combine_c_c128(constant SMSignalCombineParams& p [[buffer(0)]],
                                        device const float2* src [[buffer(1)]],
                                        device ulong2* dst [[buffer(2)]],
                                        device atomic_uint* nf_flag [[buffer(3)]],
                                        uint gid [[thread_position_in_grid]]) {
    if (gid >= p.out_elements) return;
    float2 v = sm_signal_combine_eval<float2>(p, src, gid);
    if (!isfinite(v.x) || !isfinite(v.y)) atomic_fetch_or_explicit(nf_flag, 4u, memory_order_relaxed);
    if (p.flags & SM_SIGNAL_COMBINE_REV_CONJ) v.y = -v.y;
    sm_signal_store(dst, gid, v);
}

kernel void sm_signal_rev_conj_f32(constant SMSignalRevConjParams& p [[buffer(0)]],
                                   device const float* src [[buffer(1)]],
                                   device float* dst [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid >= p.elements) return;
    dst[gid] = src[(p.elements - 1u) - gid];
}

kernel void sm_signal_rev_conj_f64(constant SMSignalRevConjParams& p [[buffer(0)]],
                                   device const ulong* src [[buffer(1)]],
                                   device ulong* dst [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid >= p.elements) return;
    dst[gid] = src[(p.elements - 1u) - gid];
}

kernel void sm_signal_rev_conj_c64(constant SMSignalRevConjParams& p [[buffer(0)]],
                                   device const float2* src [[buffer(1)]],
                                   device float2* dst [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]]) {
    if (gid >= p.elements) return;
    float2 v = src[(p.elements - 1u) - gid];
    if (p.conj) v.y = -v.y;
    dst[gid] = v;
}

kernel void sm_signal_rev_conj_c128(constant SMSignalRevConjParams& p [[buffer(0)]],
                                    device const ulong2* src [[buffer(1)]],
                                    device ulong2* dst [[buffer(2)]],
                                    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.elements) return;
    ulong2 v = src[(p.elements - 1u) - gid];
    if (p.conj) v.y ^= 0x8000000000000000ul;
    dst[gid] = v;
}

kernel void sm_signal_check_finite_f32(constant SMSignalFiniteParams& p [[buffer(0)]],
                                       device const float* src [[buffer(1)]],
                                       device atomic_uint* nf_flag [[buffer(2)]],
                                       uint gid [[thread_position_in_grid]],
                                       uint grid_size [[threads_per_grid]]) {
    for (ulong i = ulong(gid); i < p.count; i += ulong(grid_size)) {
        if (!isfinite(src[i])) {
            atomic_fetch_or_explicit(nf_flag, 4u, memory_order_relaxed);
            return;
        }
    }
}

kernel void sm_signal_sos_response(constant SMSignalSOSParams& p [[buffer(0)]],
                                   constant const float* sos [[buffer(1)]],
                                   device const float2* phase [[buffer(2)]],
                                   device float2* response [[buffer(3)]],
                                   device atomic_uint* invalid [[buffer(4)]],
                                   uint i [[thread_position_in_grid]]) {
    if (i >= p.points) return;
    float2 z = phase[i];
    float2 h(1, 0);
    float cancellation_error = 0;
    float denominator_condition = 0;
    for (uint j = 0; j < p.sections; ++j) {
        constant const float* a = sos + 6*j;
        float2 num = sm_signal_cmul(float2(a[1], 0) + a[2]*z, z) + float2(a[0], 0);
        float2 den = sm_signal_cmul(float2(a[4], 0) + a[5]*z, z) + float2(1, 0);
        float scale = max(abs(den.x), abs(den.y));
        // Near poles, small errors in polynomial evaluation can dominate the response.
        float den_sum = 1 + abs(a[4]) + abs(a[5]);
        if (scale <= 0x1p-12f * den_sum || !all(isfinite(z))) {
            atomic_store_explicit(invalid, 1u, memory_order_relaxed);
            return;
        }
        // Errors in the phase or coefficients add across the product in
        // relative terms. A repeated near-pole section can be inaccurate
        // even though each individual denominator passes the local guard.
        denominator_condition += den_sum / scale;
        if (denominator_condition > 512.f) {
            atomic_store_explicit(invalid, 1u, memory_order_relaxed);
            return;
        }
        // Normalize the denominator before forming its squared magnitude.
        den /= scale;
        float2 quotient = sm_signal_cmul(num/scale, float2(den.x, -den.y)) / dot(den, den);
        float previous_gain = max(abs(h.x), abs(h.y));
        float num_size = max(abs(num.x), abs(num.y));
        float coefficient_sum = abs(a[0]) + abs(a[1]) + abs(a[2]);
        // A legitimate stopband can have near-zero numerators. Track a
        // conservative absolute rounding error there and propagate it through
        // subsequent sections; large later gains can make a deep notch unsafe.
        if (cancellation_error != 0)
            cancellation_error *= abs(quotient.x) + abs(quotient.y);
        if (num_size < 0x1p-12f * coefficient_sum)
            cancellation_error += previous_gain * (0x1p-20f * coefficient_sum / scale);
        h = sm_signal_cmul(h, quotient);
        float gain = max(abs(h.x), abs(h.y));
        if (!all(isfinite(h)) || gain > 0x1p100f || (gain > 0 && gain < 0x1p-100f)
            || (gain == 0 && previous_gain != 0 && num_size != 0)) {
            atomic_store_explicit(invalid, 1u, memory_order_relaxed);
            return;
        }
    }
    if (!isfinite(cancellation_error) || cancellation_error > 5e-6f * (1 + max(abs(h.x), abs(h.y)))) {
        atomic_store_explicit(invalid, 1u, memory_order_relaxed);
        return;
    }
    response[i] = h;
}
