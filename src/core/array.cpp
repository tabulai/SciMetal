#if defined(SM_ENABLE_METAL)
#include "../runtime/metal_compute.hpp"
#endif
#include "array.hpp"
#include "sm/detail/parallel.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <mutex>
#include <cstdio>
#include <cstring>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace sm::detail::array {
namespace {
uint64_t scalars_per_element(uint32_t dtype) { return is_complex(dtype) ? 2 : 1; }
// Byte-based parallel grain: keep < 128 KiB on 1 P-core (< 3.5 us, avoiding
// thread-wakeup latency on tiny arrays) while >= 2 MiB saturates all 16 P-cores.
constexpr uint64_t min_bytes_per_lane = uint64_t{128} << 10;
// Output byte threshold above which non-temporal streaming stores (stnp) avoid
// Read-For-Ownership traffic and keep CPU L2 clean for downstream GPU reads.
constexpr uint64_t stream_store_threshold = uint64_t{512} << 10;
constexpr uint64_t stream_load_threshold = uint64_t{2} << 20;

inline uint64_t grain_for(uint64_t elem_bytes) noexcept {
    return std::max<uint64_t>(1024, min_bytes_per_lane / std::max<uint64_t>(elem_bytes, 1));
}

struct alignas(128) LaneStats {
    double max_finite = 0.0;
    double max_magnitude = 0.0;
    bool has_nonfinite = false;
    bool inexact_int = false;
};

// Largest finite double that does NOT round to infinity in IEEE float32 is
// strictly less than the midpoint 0x1.ffffffp127 between FLT_MAX and 2^128.
constexpr double float32_overflow_threshold = 0x1.ffffffp127;
// Exact representable integer magnitude bound in IEEE float32: |x| < 2^24.
constexpr int64_t float32_exact_int_limit = int64_t{1} << 24;
constexpr uint64_t float32_exact_uint_limit = uint64_t{1} << 24;

#if defined(__ARM_NEON)
inline void stnp_u8(void* p, uint8x16_t a, uint8x16_t b) noexcept {
    __asm__("stnp %q1, %q2, [%0]" : : "r"(p), "w"(a), "w"(b) : "memory");
}
inline void stnp_f32(void* p, float32x4_t a, float32x4_t b) noexcept {
    __asm__("stnp %q1, %q2, [%0]" : : "r"(p), "w"(a), "w"(b) : "memory");
}
inline void stnp_f64(void* p, float64x2_t a, float64x2_t b) noexcept {
    __asm__("stnp %q1, %q2, [%0]" : : "r"(p), "w"(a), "w"(b) : "memory");
}
inline void ldnp_u8(const void* p, uint8x16_t& a, uint8x16_t& b) noexcept {
    __asm__("ldnp %q0, %q1, [%2]" : "=w"(a), "=w"(b) : "r"(p), "m"(*static_cast<const uint8_t(*)[32]>(p)));
}
inline void ldnp_f32(const void* p, float32x4_t& a, float32x4_t& b) noexcept {
    __asm__("ldnp %q0, %q1, [%2]" : "=w"(a), "=w"(b) : "r"(p), "m"(*static_cast<const uint8_t(*)[32]>(p)));
}
inline void ldnp_f64(const void* p, float64x2_t& a, float64x2_t& b) noexcept {
    __asm__("ldnp %q0, %q1, [%2]" : "=w"(a), "=w"(b) : "r"(p), "m"(*static_cast<const uint8_t(*)[32]>(p)));
}
inline void store_f32x4_pair(float* out, float32x4_t a, float32x4_t b, bool stream_out) noexcept {
    if (stream_out) {
        stnp_f32(out, a, b);
    } else {
        vst1q_f32(out, a);
        vst1q_f32(out + 4, b);
    }
}
inline void store_f64x2_pair(double* out, float64x2_t a, float64x2_t b, bool stream_out) noexcept {
    if (stream_out) {
        stnp_f64(out, a, b);
    } else {
        vst1q_f64(out, a);
        vst1q_f64(out + 2, b);
    }
}
#endif

template<class T>
void int_to_float32_lane(const T* __restrict__ in, float* __restrict__ out, uint64_t count,
                         ConvertReport* report, LaneStats& stats, bool stream_out = false) {
    uint64_t i = 0;
#if defined(__ARM_NEON)
    if constexpr (std::is_same_v<T, uint8_t>) {
        uint32_t max_u = 0u;
        if (stream_out) {
            const uintptr_t mis = reinterpret_cast<uintptr_t>(out) & 31u;
            if (mis && (mis % 4u) == 0 && count >= 16) {
                const uint64_t head = (32u - mis) / 4u;
                for (; i < head; ++i) {
                    const uint8_t x = in[i];
                    out[i] = static_cast<float>(x);
                    if (report && x > max_u) max_u = x;
                }
            }
        }
        uint8x16_t vmax = vdupq_n_u8(static_cast<uint8_t>(max_u));
        for (; i + 16 <= count; i += 16) {
            const uint8x16_t v = vld1q_u8(in + i);
            if (report) vmax = vmaxq_u8(vmax, v);
            const uint16x8_t lo16 = vmovl_u8(vget_low_u8(v));
            const uint16x8_t hi16 = vmovl_u8(vget_high_u8(v));
            store_f32x4_pair(out + i, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))),
                             vcvtq_f32_u32(vmovl_high_u16(lo16)), stream_out);
            store_f32x4_pair(out + i + 8, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))),
                             vcvtq_f32_u32(vmovl_high_u16(hi16)), stream_out);
        }
        if (report) max_u = std::max(max_u, static_cast<uint32_t>(vmaxvq_u8(vmax)));
        for (; i < count; ++i) {
            const uint8_t x = in[i];
            out[i] = static_cast<float>(x);
            if (report && x > max_u) max_u = x;
        }
        if (report) stats.max_finite = stats.max_magnitude = static_cast<double>(max_u);
        return;
    } else if constexpr (std::is_same_v<T, int8_t>) {
        uint32_t max_u = 0u;
        if (stream_out) {
            const uintptr_t mis = reinterpret_cast<uintptr_t>(out) & 31u;
            if (mis && (mis % 4u) == 0 && count >= 16) {
                const uint64_t head = (32u - mis) / 4u;
                for (; i < head; ++i) {
                    const int8_t x = in[i];
                    out[i] = static_cast<float>(x);
                    if (report) {
                        const uint32_t mag = x < 0 ? (0u - static_cast<uint32_t>(static_cast<int32_t>(x)))
                                                   : static_cast<uint32_t>(static_cast<int32_t>(x));
                        if (mag > max_u) max_u = mag;
                    }
                }
            }
        }
        uint8x16_t vmax = vdupq_n_u8(0);
        for (; i + 16 <= count; i += 16) {
            const int8x16_t v = vld1q_s8(in + i);
            if (report) vmax = vmaxq_u8(vmax, vreinterpretq_u8_s8(vabsq_s8(v)));
            const int16x8_t lo16 = vmovl_s8(vget_low_s8(v));
            const int16x8_t hi16 = vmovl_s8(vget_high_s8(v));
            store_f32x4_pair(out + i, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),
                             vcvtq_f32_s32(vmovl_high_s16(lo16)), stream_out);
            store_f32x4_pair(out + i + 8, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),
                             vcvtq_f32_s32(vmovl_high_s16(hi16)), stream_out);
        }
        if (report) max_u = std::max(max_u, static_cast<uint32_t>(vmaxvq_u8(vmax)));
        for (; i < count; ++i) {
            const int8_t x = in[i];
            out[i] = static_cast<float>(x);
            if (report) {
                const uint32_t mag = x < 0 ? (0u - static_cast<uint32_t>(static_cast<int32_t>(x)))
                                           : static_cast<uint32_t>(static_cast<int32_t>(x));
                if (mag > max_u) max_u = mag;
            }
        }
        if (report) stats.max_finite = stats.max_magnitude = static_cast<double>(max_u);
        return;
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        uint32_t max_u = 0u;
        if (stream_out) {
            const uintptr_t mis = reinterpret_cast<uintptr_t>(out) & 31u;
            if (mis && (mis % 4u) == 0 && count >= 16) {
                const uint64_t head = (32u - mis) / 4u;
                for (; i < head; ++i) {
                    const uint16_t x = in[i];
                    out[i] = static_cast<float>(x);
                    if (report && x > max_u) max_u = x;
                }
            }
        }
        uint16x8_t vmax = vdupq_n_u16(0);
        for (; i + 8 <= count; i += 8) {
            const uint16x8_t v = vld1q_u16(in + i);
            if (report) vmax = vmaxq_u16(vmax, v);
            store_f32x4_pair(out + i, vcvtq_f32_u32(vmovl_u16(vget_low_u16(v))),
                             vcvtq_f32_u32(vmovl_high_u16(v)), stream_out);
        }
        if (report) max_u = std::max(max_u, static_cast<uint32_t>(vmaxvq_u16(vmax)));
        for (; i < count; ++i) {
            const uint16_t x = in[i];
            out[i] = static_cast<float>(x);
            if (report && x > max_u) max_u = x;
        }
        if (report) stats.max_finite = stats.max_magnitude = static_cast<double>(max_u);
        return;
    } else if constexpr (std::is_same_v<T, int16_t>) {
        uint32_t max_u = 0u;
        if (stream_out) {
            const uintptr_t mis = reinterpret_cast<uintptr_t>(out) & 31u;
            if (mis && (mis % 4u) == 0 && count >= 16) {
                const uint64_t head = (32u - mis) / 4u;
                for (; i < head; ++i) {
                    const int16_t x = in[i];
                    out[i] = static_cast<float>(x);
                    if (report) {
                        const uint32_t mag = x < 0 ? (0u - static_cast<uint32_t>(static_cast<int32_t>(x)))
                                                   : static_cast<uint32_t>(static_cast<int32_t>(x));
                        if (mag > max_u) max_u = mag;
                    }
                }
            }
        }
        uint16x8_t vmax = vdupq_n_u16(0);
        for (; i + 8 <= count; i += 8) {
            const int16x8_t v = vld1q_s16(in + i);
            if (report) vmax = vmaxq_u16(vmax, vreinterpretq_u16_s16(vabsq_s16(v)));
            store_f32x4_pair(out + i, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))),
                             vcvtq_f32_s32(vmovl_high_s16(v)), stream_out);
        }
        if (report) max_u = std::max(max_u, static_cast<uint32_t>(vmaxvq_u16(vmax)));
        for (; i < count; ++i) {
            const int16_t x = in[i];
            out[i] = static_cast<float>(x);
            if (report) {
                const uint32_t mag = x < 0 ? (0u - static_cast<uint32_t>(static_cast<int32_t>(x)))
                                           : static_cast<uint32_t>(static_cast<int32_t>(x));
                if (mag > max_u) max_u = mag;
            }
        }
        if (report) stats.max_finite = stats.max_magnitude = static_cast<double>(max_u);
        return;
    } else if constexpr (std::is_same_v<T, int32_t>) {
        uint32_t max_u = 0u;
        if (stream_out) {
            const uintptr_t mis = reinterpret_cast<uintptr_t>(out) & 31u;
            if (mis && (mis % 4u) == 0 && count >= 16) {
                const uint64_t head = (32u - mis) / 4u;
                for (; i < head; ++i) {
                    const int32_t x = in[i];
                    out[i] = static_cast<float>(x);
                    if (report) {
                        const uint32_t mag = x < 0 ? (0u - static_cast<uint32_t>(x)) : static_cast<uint32_t>(x);
                        if (mag > max_u) max_u = mag;
                    }
                }
            }
        }
        uint32x4_t vmax0 = vdupq_n_u32(0), vmax1 = vmax0;
        for (; i + 8 <= count; i += 8) {
            const int32x4_t v0 = vld1q_s32(in + i);
            const int32x4_t v1 = vld1q_s32(in + i + 4);
            store_f32x4_pair(out + i, vcvtq_f32_s32(v0), vcvtq_f32_s32(v1), stream_out);
            if (report) {
                vmax0 = vmaxq_u32(vmax0, vreinterpretq_u32_s32(vabsq_s32(v0)));
                vmax1 = vmaxq_u32(vmax1, vreinterpretq_u32_s32(vabsq_s32(v1)));
            }
        }
        if (report) max_u = std::max(max_u, vmaxvq_u32(vmaxq_u32(vmax0, vmax1)));
        for (; i < count; ++i) {
            const int32_t x = in[i];
            out[i] = static_cast<float>(x);
            if (report) {
                const uint32_t mag = x < 0 ? (0u - static_cast<uint32_t>(x)) : static_cast<uint32_t>(x);
                if (mag > max_u) max_u = mag;
            }
        }
        if (report) {
            stats.max_finite = stats.max_magnitude = static_cast<double>(max_u);
            stats.inexact_int = max_u >= static_cast<uint32_t>(float32_exact_int_limit);
        }
        return;
    } else if constexpr (std::is_same_v<T, uint32_t>) {
        uint32_t max_u = 0u;
        if (stream_out) {
            const uintptr_t mis = reinterpret_cast<uintptr_t>(out) & 31u;
            if (mis && (mis % 4u) == 0 && count >= 16) {
                const uint64_t head = (32u - mis) / 4u;
                for (; i < head; ++i) {
                    const uint32_t x = in[i];
                    out[i] = static_cast<float>(x);
                    if (report && x > max_u) max_u = x;
                }
            }
        }
        uint32x4_t vmax0 = vdupq_n_u32(0), vmax1 = vmax0;
        for (; i + 8 <= count; i += 8) {
            const uint32x4_t v0 = vld1q_u32(in + i);
            const uint32x4_t v1 = vld1q_u32(in + i + 4);
            store_f32x4_pair(out + i, vcvtq_f32_u32(v0), vcvtq_f32_u32(v1), stream_out);
            if (report) {
                vmax0 = vmaxq_u32(vmax0, v0);
                vmax1 = vmaxq_u32(vmax1, v1);
            }
        }
        if (report) max_u = std::max(max_u, vmaxvq_u32(vmaxq_u32(vmax0, vmax1)));
        for (; i < count; ++i) {
            const uint32_t x = in[i];
            out[i] = static_cast<float>(x);
            if (report && x > max_u) max_u = x;
        }
        if (report) {
            stats.max_finite = stats.max_magnitude = static_cast<double>(max_u);
            stats.inexact_int = max_u >= static_cast<uint32_t>(float32_exact_uint_limit);
        }
        return;
    }
#else
    (void)stream_out;
#endif
    if (!report) {
        for (; i < count; ++i) out[i] = static_cast<float>(in[i]);
        return;
    }
    if constexpr (sizeof(T) <= 2) {
        uint32_t max_u = 0;
        for (; i < count; ++i) {
            const T x = in[i];
            out[i] = static_cast<float>(x);
            uint32_t mag;
            if constexpr (std::is_signed_v<T>) {
                mag = x < 0 ? (0u - static_cast<uint32_t>(static_cast<int32_t>(x)))
                            : static_cast<uint32_t>(static_cast<int32_t>(x));
            } else {
                mag = static_cast<uint32_t>(x);
            }
            if (mag > max_u) max_u = mag;
        }
        const double dm = static_cast<double>(max_u);
        stats.max_finite = dm;
        stats.max_magnitude = dm;
    } else if constexpr (std::is_signed_v<T>) {
        double max_fin = 0.0;
        bool inexact = false;
        for (; i < count; ++i) {
            const T x = in[i];
            out[i] = static_cast<float>(x);
            if (x >= static_cast<T>(float32_exact_int_limit) || x <= -static_cast<T>(float32_exact_int_limit)) {
                inexact = true;
            }
            const double dx = static_cast<double>(x);
            const double ax = dx < 0.0 ? -dx : dx;
            if (ax > max_fin) max_fin = ax;
        }
        stats.max_finite = max_fin;
        stats.max_magnitude = max_fin;
        stats.inexact_int = inexact;
    } else {
        double max_fin = 0.0;
        bool inexact = false;
        for (; i < count; ++i) {
            const T x = in[i];
            out[i] = static_cast<float>(x);
            if (x >= static_cast<T>(float32_exact_uint_limit)) {
                inexact = true;
            }
            const double ax = static_cast<double>(x);
            if (ax > max_fin) max_fin = ax;
        }
        stats.max_finite = max_fin;
        stats.max_magnitude = max_fin;
        stats.inexact_int = inexact;
    }
}

#if defined(__ARM_NEON)
// Streaming 128-byte cache-line copy using stnp (and ldnp for huge inputs)
// so writing into Metal shared buffers avoids RFO and skips dirtying CPU L2.
inline void stream_copy_bytes(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, uint64_t bytes,
                              bool stream_in) noexcept {
    uint64_t i = 0;
    const uintptr_t mis = reinterpret_cast<uintptr_t>(dst) & 31u;
    if (mis && bytes >= 64) {
        const uint64_t head = 32u - mis;
        std::memcpy(dst, src, head);
        i = head;
    }
    if (stream_in) {
        for (; i + 128 <= bytes; i += 128) {
            uint8x16_t v0, v1, v2, v3, v4, v5, v6, v7;
            ldnp_u8(src + i, v0, v1);
            ldnp_u8(src + i + 32, v2, v3);
            ldnp_u8(src + i + 64, v4, v5);
            ldnp_u8(src + i + 96, v6, v7);
            stnp_u8(dst + i, v0, v1);
            stnp_u8(dst + i + 32, v2, v3);
            stnp_u8(dst + i + 64, v4, v5);
            stnp_u8(dst + i + 96, v6, v7);
        }
    } else {
        for (; i + 128 <= bytes; i += 128) {
            const uint8x16x4_t a = vld1q_u8_x4(src + i);
            const uint8x16x4_t b = vld1q_u8_x4(src + i + 64);
            stnp_u8(dst + i, a.val[0], a.val[1]);
            stnp_u8(dst + i + 32, a.val[2], a.val[3]);
            stnp_u8(dst + i + 64, b.val[0], b.val[1]);
            stnp_u8(dst + i + 96, b.val[2], b.val[3]);
        }
    }
    if (i < bytes) std::memcpy(dst + i, src + i, bytes - i);
}

// Fast block-wise copy/narrow + peak scan using vmaxq alone (half the FP ops
// of tracking vmaxnmq + vmaxq). If a block's vmaxq is finite (< INFINITY, false
// for both +-Inf and qNaN/sNaN), every element in that 4096-scalar block was
// finite and vmaxq is its exact peak; otherwise exact scalar scan handles only
// that block without re-writing output.
inline void scan_nonfinite_block(const float* in, uint64_t count, double& max_fin, double& max_mag,
                                 bool& has_nonfinite) noexcept {
    for (uint64_t i = 0; i < count; ++i) {
        const double ax = std::fabs(static_cast<double>(in[i]));
        if (std::isfinite(ax)) {
            if (ax > max_fin) max_fin = ax;
            if (ax > max_mag) max_mag = ax;
        } else {
            has_nonfinite = true;
            if (std::isinf(ax)) max_mag = INFINITY;
        }
    }
}
inline void scan_nonfinite_block(const double* in, uint64_t count, double& max_fin, double& max_mag,
                                 bool& has_nonfinite) noexcept {
    for (uint64_t i = 0; i < count; ++i) {
        const double ax = std::fabs(in[i]);
        if (std::isfinite(ax)) {
            if (ax > max_fin) max_fin = ax;
            if (ax > max_mag) max_mag = ax;
        } else {
            has_nonfinite = true;
            if (std::isinf(ax)) max_mag = INFINITY;
        }
    }
}

void copy_f32_measured(const float* __restrict__ in, float* __restrict__ out, uint64_t count, LaneStats& stats,
                       bool stream_out, bool stream_in) noexcept {
    double max_fin = 0.0, max_mag = 0.0;
    bool has_nonfinite = false;
    uint64_t pos = 0;
    if (stream_out) {
        const uintptr_t mis = reinterpret_cast<uintptr_t>(out) & 31u;
        if (mis && (mis % 4u) == 0 && count >= 16) {
            const uint64_t head = (32u - mis) / 4u;
            for (; pos < head; ++pos) out[pos] = in[pos];
            scan_nonfinite_block(in, head, max_fin, max_mag, has_nonfinite);
        }
    }
    constexpr uint64_t block = 4096;
    while (pos + 32 <= count) {
        const uint64_t end = std::min(count, pos + block);
        const uint64_t vec_end = pos + ((end - pos) & ~uint64_t{31});
        float32x4_t m0 = vdupq_n_f32(0.0f), m1 = m0, m2 = m0, m3 = m0;
        for (uint64_t i = pos; i < vec_end; i += 32) {
            float32x4_t v0, v1, v2, v3, v4, v5, v6, v7;
            if (stream_in) {
                ldnp_f32(in + i, v0, v1);
                ldnp_f32(in + i + 8, v2, v3);
                ldnp_f32(in + i + 16, v4, v5);
                ldnp_f32(in + i + 24, v6, v7);
            } else {
                const float32x4x4_t a = vld1q_f32_x4(in + i);
                const float32x4x4_t b = vld1q_f32_x4(in + i + 16);
                v0 = a.val[0]; v1 = a.val[1]; v2 = a.val[2]; v3 = a.val[3];
                v4 = b.val[0]; v5 = b.val[1]; v6 = b.val[2]; v7 = b.val[3];
            }
            if (stream_out) {
                stnp_f32(out + i, v0, v1);
                stnp_f32(out + i + 8, v2, v3);
                stnp_f32(out + i + 16, v4, v5);
                stnp_f32(out + i + 24, v6, v7);
            } else {
                const float32x4x4_t o0 = {{v0, v1, v2, v3}};
                const float32x4x4_t o1 = {{v4, v5, v6, v7}};
                vst1q_f32_x4(out + i, o0);
                vst1q_f32_x4(out + i + 16, o1);
            }
            m0 = vmaxq_f32(m0, vmaxq_f32(vabsq_f32(v0), vabsq_f32(v4)));
            m1 = vmaxq_f32(m1, vmaxq_f32(vabsq_f32(v1), vabsq_f32(v5)));
            m2 = vmaxq_f32(m2, vmaxq_f32(vabsq_f32(v2), vabsq_f32(v6)));
            m3 = vmaxq_f32(m3, vmaxq_f32(vabsq_f32(v3), vabsq_f32(v7)));
        }
        const float peak = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        if (peak < INFINITY) {
            const double dp = static_cast<double>(peak);
            if (dp > max_fin) max_fin = dp;
            if (dp > max_mag) max_mag = dp;
        } else {
            scan_nonfinite_block(in + pos, vec_end - pos, max_fin, max_mag, has_nonfinite);
        }
        pos = vec_end;
    }
    if (pos < count) {
        for (uint64_t i = pos; i < count; ++i) out[i] = in[i];
        scan_nonfinite_block(in + pos, count - pos, max_fin, max_mag, has_nonfinite);
    }
    stats = {max_fin, max_mag, has_nonfinite, false};
}

void narrow_f64_measured(const double* __restrict__ in, float* __restrict__ out, uint64_t count, LaneStats& stats,
                         bool stream_out, bool stream_in) noexcept {
    double max_fin = 0.0, max_mag = 0.0;
    bool has_nonfinite = false;
    uint64_t pos = 0;
    if (stream_out) {
        const uintptr_t mis = reinterpret_cast<uintptr_t>(out) & 31u;
        if (mis && (mis % 4u) == 0 && count >= 16) {
            const uint64_t head = (32u - mis) / 4u;
            for (; pos < head; ++pos) out[pos] = static_cast<float>(in[pos]);
            scan_nonfinite_block(in, head, max_fin, max_mag, has_nonfinite);
        }
    }
    constexpr uint64_t block = 4096;
    while (pos + 16 <= count) {
        const uint64_t end = std::min(count, pos + block);
        const uint64_t vec_end = pos + ((end - pos) & ~uint64_t{15});
        float64x2_t m0 = vdupq_n_f64(0.0), m1 = m0, m2 = m0, m3 = m0;
        for (uint64_t i = pos; i < vec_end; i += 16) {
            float64x2_t d0, d1, d2, d3, d4, d5, d6, d7;
            if (stream_in) {
                ldnp_f64(in + i, d0, d1);
                ldnp_f64(in + i + 4, d2, d3);
                ldnp_f64(in + i + 8, d4, d5);
                ldnp_f64(in + i + 12, d6, d7);
            } else {
                const float64x2x4_t a = vld1q_f64_x4(in + i);
                const float64x2x4_t b = vld1q_f64_x4(in + i + 8);
                d0 = a.val[0]; d1 = a.val[1]; d2 = a.val[2]; d3 = a.val[3];
                d4 = b.val[0]; d5 = b.val[1]; d6 = b.val[2]; d7 = b.val[3];
            }
            const float32x4_t f0 = vcvt_high_f32_f64(vcvt_f32_f64(d0), d1);
            const float32x4_t f1 = vcvt_high_f32_f64(vcvt_f32_f64(d2), d3);
            const float32x4_t f2 = vcvt_high_f32_f64(vcvt_f32_f64(d4), d5);
            const float32x4_t f3 = vcvt_high_f32_f64(vcvt_f32_f64(d6), d7);
            if (stream_out) {
                stnp_f32(out + i, f0, f1);
                stnp_f32(out + i + 8, f2, f3);
            } else {
                const float32x4x4_t o0 = {{f0, f1, f2, f3}};
                vst1q_f32_x4(out + i, o0);
            }
            m0 = vmaxq_f64(m0, vmaxq_f64(vabsq_f64(d0), vabsq_f64(d4)));
            m1 = vmaxq_f64(m1, vmaxq_f64(vabsq_f64(d1), vabsq_f64(d5)));
            m2 = vmaxq_f64(m2, vmaxq_f64(vabsq_f64(d2), vabsq_f64(d6)));
            m3 = vmaxq_f64(m3, vmaxq_f64(vabsq_f64(d3), vabsq_f64(d7)));
        }
        const double peak = vmaxvq_f64(vmaxq_f64(vmaxq_f64(m0, m1), vmaxq_f64(m2, m3)));
        if (peak < INFINITY) {
            if (peak > max_fin) max_fin = peak;
            if (peak > max_mag) max_mag = peak;
        } else {
            scan_nonfinite_block(in + pos, vec_end - pos, max_fin, max_mag, has_nonfinite);
        }
        pos = vec_end;
    }
    if (pos < count) {
        for (uint64_t i = pos; i < count; ++i) out[i] = static_cast<float>(in[i]);
        scan_nonfinite_block(in + pos, count - pos, max_fin, max_mag, has_nonfinite);
    }
    stats = {max_fin, max_mag, has_nonfinite, false};
}

void narrow_f64_plain(const double* __restrict__ in, float* __restrict__ out, uint64_t count, bool stream_out,
                      bool stream_in) noexcept {
    uint64_t i = 0;
    if (stream_out) {
        const uintptr_t mis = reinterpret_cast<uintptr_t>(out) & 31u;
        if (mis && (mis % 4u) == 0 && count >= 16) {
            const uint64_t head = (32u - mis) / 4u;
            for (; i < head; ++i) out[i] = static_cast<float>(in[i]);
        }
    }
    for (; i + 16 <= count; i += 16) {
        float64x2_t d0, d1, d2, d3, d4, d5, d6, d7;
        if (stream_in) {
            ldnp_f64(in + i, d0, d1);
            ldnp_f64(in + i + 4, d2, d3);
            ldnp_f64(in + i + 8, d4, d5);
            ldnp_f64(in + i + 12, d6, d7);
        } else {
            const float64x2x4_t a = vld1q_f64_x4(in + i);
            const float64x2x4_t b = vld1q_f64_x4(in + i + 8);
            d0 = a.val[0]; d1 = a.val[1]; d2 = a.val[2]; d3 = a.val[3];
            d4 = b.val[0]; d5 = b.val[1]; d6 = b.val[2]; d7 = b.val[3];
        }
        const float32x4_t f0 = vcvt_high_f32_f64(vcvt_f32_f64(d0), d1);
        const float32x4_t f1 = vcvt_high_f32_f64(vcvt_f32_f64(d2), d3);
        const float32x4_t f2 = vcvt_high_f32_f64(vcvt_f32_f64(d4), d5);
        const float32x4_t f3 = vcvt_high_f32_f64(vcvt_f32_f64(d6), d7);
        if (stream_out) {
            stnp_f32(out + i, f0, f1);
            stnp_f32(out + i + 8, f2, f3);
        } else {
            const float32x4x4_t o0 = {{f0, f1, f2, f3}};
            vst1q_f32_x4(out + i, o0);
        }
    }
    for (; i < count; ++i) out[i] = static_cast<float>(in[i]);
}

void widen_f32_plain(const float* __restrict__ in, double* __restrict__ out, uint64_t count, bool stream_out,
                     bool stream_in) noexcept {
    uint64_t i = 0;
    if (stream_out) {
        const uintptr_t mis = reinterpret_cast<uintptr_t>(out) & 31u;
        if (mis && (mis % 8u) == 0 && count >= 8) {
            const uint64_t head = (32u - mis) / 8u;
            for (; i < head; ++i) out[i] = static_cast<double>(in[i]);
        }
    }
    for (; i + 16 <= count; i += 16) {
        float32x4_t f0, f1, f2, f3;
        if (stream_in) {
            ldnp_f32(in + i, f0, f1);
            ldnp_f32(in + i + 8, f2, f3);
        } else {
            const float32x4x4_t v = vld1q_f32_x4(in + i);
            f0 = v.val[0]; f1 = v.val[1]; f2 = v.val[2]; f3 = v.val[3];
        }
        const float64x2_t d0 = vcvt_f64_f32(vget_low_f32(f0));
        const float64x2_t d1 = vcvt_high_f64_f32(f0);
        const float64x2_t d2 = vcvt_f64_f32(vget_low_f32(f1));
        const float64x2_t d3 = vcvt_high_f64_f32(f1);
        const float64x2_t d4 = vcvt_f64_f32(vget_low_f32(f2));
        const float64x2_t d5 = vcvt_high_f64_f32(f2);
        const float64x2_t d6 = vcvt_f64_f32(vget_low_f32(f3));
        const float64x2_t d7 = vcvt_high_f64_f32(f3);
        if (stream_out) {
            stnp_f64(out + i, d0, d1);
            stnp_f64(out + i + 4, d2, d3);
            stnp_f64(out + i + 8, d4, d5);
            stnp_f64(out + i + 12, d6, d7);
        } else {
            const float64x2x4_t o0 = {{d0, d1, d2, d3}};
            const float64x2x4_t o1 = {{d4, d5, d6, d7}};
            vst1q_f64_x4(out + i, o0);
            vst1q_f64_x4(out + i + 8, o1);
        }
    }
    for (; i < count; ++i) out[i] = static_cast<double>(in[i]);
}
#endif

// Keeps the low 32 bits; false if some value needs more.
template<class Wide, class Narrow>
bool narrow_integers(const Wide* __restrict__ in, Narrow* __restrict__ out, uint64_t count) {
    Wide lost = 0;
    for (uint64_t i = 0; i < count; ++i) {
        out[i] = static_cast<Narrow>(in[i]);
        lost |= in[i] ^ static_cast<Wide>(out[i]);
    }
    return lost == 0;
}

void convert_int_or_bool_to_float32_slice(const void* src, uint32_t src_dtype, float* __restrict__ out,
                                          uint64_t begin, uint64_t count, ConvertReport* report, LaneStats& st,
                                          bool stream_out = false) {
    switch (src_dtype) {
    case SM_BOOL: {
        const uint8_t* __restrict__ in = static_cast<const uint8_t*>(src) + begin;
        uint64_t i = 0;
        uint8_t any = 0;
#if defined(__ARM_NEON)
        if (stream_out) {
            const uintptr_t mis = reinterpret_cast<uintptr_t>(out) & 31u;
            if (mis && (mis % 4u) == 0 && count >= 16) {
                const uint64_t head = (32u - mis) / 4u;
                for (; i < head; ++i) {
                    const uint8_t v = in[i] ? uint8_t{1} : uint8_t{0};
                    any |= v;
                    out[i] = static_cast<float>(v);
                }
            }
        }
        const uint8x16_t ones = vdupq_n_u8(1);
        uint8x16_t vany = vdupq_n_u8(any);
        for (; i + 16 <= count; i += 16) {
            const uint8x16_t raw = vld1q_u8(in + i);
            const uint8x16_t b = vandq_u8(vtstq_u8(raw, raw), ones);
            vany = vorrq_u8(vany, b);
            const uint16x8_t lo16 = vmovl_u8(vget_low_u8(b));
            const uint16x8_t hi16 = vmovl_u8(vget_high_u8(b));
            store_f32x4_pair(out + i, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))),
                             vcvtq_f32_u32(vmovl_high_u16(lo16)), stream_out);
            store_f32x4_pair(out + i + 8, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))),
                             vcvtq_f32_u32(vmovl_high_u16(hi16)), stream_out);
        }
        any |= vmaxvq_u8(vany);
#else
        (void)stream_out;
#endif
        for (; i < count; ++i) {
            const uint8_t v = in[i] ? uint8_t{1} : uint8_t{0};
            any |= v;
            out[i] = static_cast<float>(v);
        }
        st.max_finite = any ? 1.0 : 0.0;
        st.max_magnitude = st.max_finite;
        break;
    }
    case SM_INT8: int_to_float32_lane(static_cast<const int8_t*>(src) + begin, out, count, report, st, stream_out); break;
    case SM_INT16: int_to_float32_lane(static_cast<const int16_t*>(src) + begin, out, count, report, st, stream_out); break;
    case SM_INT32: int_to_float32_lane(static_cast<const int32_t*>(src) + begin, out, count, report, st, stream_out); break;
    case SM_INT64: int_to_float32_lane(static_cast<const int64_t*>(src) + begin, out, count, report, st, stream_out); break;
    case SM_UINT8: int_to_float32_lane(static_cast<const uint8_t*>(src) + begin, out, count, report, st, stream_out); break;
    case SM_UINT16: int_to_float32_lane(static_cast<const uint16_t*>(src) + begin, out, count, report, st, stream_out); break;
    case SM_UINT32: int_to_float32_lane(static_cast<const uint32_t*>(src) + begin, out, count, report, st, stream_out); break;
    case SM_UINT64: int_to_float32_lane(static_cast<const uint64_t*>(src) + begin, out, count, report, st, stream_out); break;
    default: break;
    }
}

void convert_int_or_bool_to_float32(const void* src, uint32_t src_dtype, float* dst, uint64_t elements,
                                    ConvertReport* report) {
    LaneStats lane_stats[parallel::max_lanes] = {};
    const bool stream_out = elements * sizeof(float) >= stream_store_threshold;
    const uint64_t grain = grain_for(std::max<uint64_t>(dtype_size(src_dtype), sizeof(float)));
    parallel::parallel_for(elements, grain, [&](unsigned lane, uint64_t begin, uint64_t end) {
        convert_int_or_bool_to_float32_slice(src, src_dtype, dst + begin, begin, end - begin, report, lane_stats[lane],
                                             stream_out);
    });
    if (report) {
        for (unsigned lane = 0; lane < parallel::max_lanes; ++lane) {
            if (lane_stats[lane].max_finite > report->max_finite) report->max_finite = lane_stats[lane].max_finite;
            if (lane_stats[lane].max_magnitude > report->max_magnitude)
                report->max_magnitude = lane_stats[lane].max_magnitude;
            report->inexact_int = report->inexact_int || lane_stats[lane].inexact_int;
        }
    }
}

void int_or_bool_to_float64_slice(const void* src, uint32_t src_dtype, double* dst, uint64_t begin, uint64_t count,
                                  bool stream_out = false) {
#if !defined(__ARM_NEON)
    (void)stream_out;
#endif
    switch (src_dtype) {
    case SM_BOOL: {
        const uint8_t* in = static_cast<const uint8_t*>(src) + begin;
        uint64_t i = 0;
#if defined(__ARM_NEON)
        const uint8x16_t ones = vdupq_n_u8(1);
        for (; i + 16 <= count; i += 16) {
            const uint8x16_t raw = vld1q_u8(in + i);
            const uint8x16_t b = vandq_u8(vtstq_u8(raw, raw), ones);
            const uint16x8_t lo16 = vmovl_u8(vget_low_u8(b));
            const uint16x8_t hi16 = vmovl_u8(vget_high_u8(b));
            const float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
            const float32x4_t f1 = vcvtq_f32_u32(vmovl_high_u16(lo16));
            const float32x4_t f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
            const float32x4_t f3 = vcvtq_f32_u32(vmovl_high_u16(hi16));
            store_f64x2_pair(dst + i, vcvt_f64_f32(vget_low_f32(f0)), vcvt_high_f64_f32(f0), stream_out);
            store_f64x2_pair(dst + i + 4, vcvt_f64_f32(vget_low_f32(f1)), vcvt_high_f64_f32(f1), stream_out);
            store_f64x2_pair(dst + i + 8, vcvt_f64_f32(vget_low_f32(f2)), vcvt_high_f64_f32(f2), stream_out);
            store_f64x2_pair(dst + i + 12, vcvt_f64_f32(vget_low_f32(f3)), vcvt_high_f64_f32(f3), stream_out);
        }
#endif
        for (; i < count; ++i) dst[i] = in[i] ? 1.0 : 0.0;
        break;
    }
    case SM_INT8: {
        const int8_t* in = static_cast<const int8_t*>(src) + begin;
        uint64_t i = 0;
#if defined(__ARM_NEON)
        for (; i + 16 <= count; i += 16) {
            const int8x16_t v = vld1q_s8(in + i);
            const int16x8_t lo16 = vmovl_s8(vget_low_s8(v));
            const int16x8_t hi16 = vmovl_s8(vget_high_s8(v));
            const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
            const float32x4_t f1 = vcvtq_f32_s32(vmovl_high_s16(lo16));
            const float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
            const float32x4_t f3 = vcvtq_f32_s32(vmovl_high_s16(hi16));
            store_f64x2_pair(dst + i, vcvt_f64_f32(vget_low_f32(f0)), vcvt_high_f64_f32(f0), stream_out);
            store_f64x2_pair(dst + i + 4, vcvt_f64_f32(vget_low_f32(f1)), vcvt_high_f64_f32(f1), stream_out);
            store_f64x2_pair(dst + i + 8, vcvt_f64_f32(vget_low_f32(f2)), vcvt_high_f64_f32(f2), stream_out);
            store_f64x2_pair(dst + i + 12, vcvt_f64_f32(vget_low_f32(f3)), vcvt_high_f64_f32(f3), stream_out);
        }
#endif
        for (; i < count; ++i) dst[i] = static_cast<double>(in[i]);
        break;
    }
    case SM_INT16: {
        const int16_t* in = static_cast<const int16_t*>(src) + begin;
        uint64_t i = 0;
#if defined(__ARM_NEON)
        for (; i + 8 <= count; i += 8) {
            const int16x8_t v = vld1q_s16(in + i);
            const float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v)));
            const float32x4_t f1 = vcvtq_f32_s32(vmovl_high_s16(v));
            store_f64x2_pair(dst + i, vcvt_f64_f32(vget_low_f32(f0)), vcvt_high_f64_f32(f0), stream_out);
            store_f64x2_pair(dst + i + 4, vcvt_f64_f32(vget_low_f32(f1)), vcvt_high_f64_f32(f1), stream_out);
        }
#endif
        for (; i < count; ++i) dst[i] = static_cast<double>(in[i]);
        break;
    }
    case SM_INT32: {
        const int32_t* in = static_cast<const int32_t*>(src) + begin;
        uint64_t i = 0;
#if defined(__ARM_NEON)
        for (; i + 4 <= count; i += 4) {
            const int32x4_t v = vld1q_s32(in + i);
            store_f64x2_pair(dst + i, vcvtq_f64_s64(vmovl_s32(vget_low_s32(v))),
                             vcvtq_f64_s64(vmovl_high_s32(v)), stream_out);
        }
#endif
        for (; i < count; ++i) dst[i] = static_cast<double>(in[i]);
        break;
    }
    case SM_INT64: {
        const int64_t* in = static_cast<const int64_t*>(src) + begin;
        for (uint64_t i = 0; i < count; ++i) dst[i] = static_cast<double>(in[i]);
        break;
    }
    case SM_UINT8: {
        const uint8_t* in = static_cast<const uint8_t*>(src) + begin;
        uint64_t i = 0;
#if defined(__ARM_NEON)
        for (; i + 16 <= count; i += 16) {
            const uint8x16_t v = vld1q_u8(in + i);
            const uint16x8_t lo16 = vmovl_u8(vget_low_u8(v));
            const uint16x8_t hi16 = vmovl_u8(vget_high_u8(v));
            const float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
            const float32x4_t f1 = vcvtq_f32_u32(vmovl_high_u16(lo16));
            const float32x4_t f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
            const float32x4_t f3 = vcvtq_f32_u32(vmovl_high_u16(hi16));
            store_f64x2_pair(dst + i, vcvt_f64_f32(vget_low_f32(f0)), vcvt_high_f64_f32(f0), stream_out);
            store_f64x2_pair(dst + i + 4, vcvt_f64_f32(vget_low_f32(f1)), vcvt_high_f64_f32(f1), stream_out);
            store_f64x2_pair(dst + i + 8, vcvt_f64_f32(vget_low_f32(f2)), vcvt_high_f64_f32(f2), stream_out);
            store_f64x2_pair(dst + i + 12, vcvt_f64_f32(vget_low_f32(f3)), vcvt_high_f64_f32(f3), stream_out);
        }
#endif
        for (; i < count; ++i) dst[i] = static_cast<double>(in[i]);
        break;
    }
    case SM_UINT16: {
        const uint16_t* in = static_cast<const uint16_t*>(src) + begin;
        uint64_t i = 0;
#if defined(__ARM_NEON)
        for (; i + 8 <= count; i += 8) {
            const uint16x8_t v = vld1q_u16(in + i);
            const float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(v)));
            const float32x4_t f1 = vcvtq_f32_u32(vmovl_high_u16(v));
            store_f64x2_pair(dst + i, vcvt_f64_f32(vget_low_f32(f0)), vcvt_high_f64_f32(f0), stream_out);
            store_f64x2_pair(dst + i + 4, vcvt_f64_f32(vget_low_f32(f1)), vcvt_high_f64_f32(f1), stream_out);
        }
#endif
        for (; i < count; ++i) dst[i] = static_cast<double>(in[i]);
        break;
    }
    case SM_UINT32: {
        const uint32_t* in = static_cast<const uint32_t*>(src) + begin;
        uint64_t i = 0;
#if defined(__ARM_NEON)
        for (; i + 4 <= count; i += 4) {
            const uint32x4_t v = vld1q_u32(in + i);
            store_f64x2_pair(dst + i, vcvtq_f64_u64(vmovl_u32(vget_low_u32(v))),
                             vcvtq_f64_u64(vmovl_high_u32(v)), stream_out);
        }
#endif
        for (; i < count; ++i) dst[i] = static_cast<double>(in[i]);
        break;
    }
    case SM_UINT64: {
        const uint64_t* in = static_cast<const uint64_t*>(src) + begin;
        for (uint64_t i = 0; i < count; ++i) dst[i] = static_cast<double>(in[i]);
        break;
    }
    default: break;
    }
}

template<class FloatT>
void float_to_int_or_bool_slice(const FloatT* src, void* dst, uint32_t dst_dtype, uint64_t begin, uint64_t count) {
    const FloatT* in = src + begin;
    switch (dst_dtype) {
    case SM_BOOL: {
        uint8_t* out = static_cast<uint8_t*>(dst) + begin;
        for (uint64_t i = 0; i < count; ++i) out[i] = (in[i] != FloatT{0}) ? uint8_t{1} : uint8_t{0};
        break;
    }
    case SM_INT8: {
        int8_t* out = static_cast<int8_t*>(dst) + begin;
        for (uint64_t i = 0; i < count; ++i) out[i] = cast_double_ndimage<int8_t>(static_cast<double>(in[i]));
        break;
    }
    case SM_INT16: {
        int16_t* out = static_cast<int16_t*>(dst) + begin;
        for (uint64_t i = 0; i < count; ++i) out[i] = cast_double_ndimage<int16_t>(static_cast<double>(in[i]));
        break;
    }
    case SM_INT32: {
        int32_t* out = static_cast<int32_t*>(dst) + begin;
        for (uint64_t i = 0; i < count; ++i) out[i] = cast_double_ndimage<int32_t>(static_cast<double>(in[i]));
        break;
    }
    case SM_INT64: {
        int64_t* out = static_cast<int64_t*>(dst) + begin;
        for (uint64_t i = 0; i < count; ++i) out[i] = cast_double_ndimage<int64_t>(static_cast<double>(in[i]));
        break;
    }
    case SM_UINT8: {
        uint8_t* out = static_cast<uint8_t*>(dst) + begin;
        for (uint64_t i = 0; i < count; ++i) out[i] = cast_double_ndimage<uint8_t>(static_cast<double>(in[i]));
        break;
    }
    case SM_UINT16: {
        uint16_t* out = static_cast<uint16_t*>(dst) + begin;
        for (uint64_t i = 0; i < count; ++i) out[i] = cast_double_ndimage<uint16_t>(static_cast<double>(in[i]));
        break;
    }
    case SM_UINT32: {
        uint32_t* out = static_cast<uint32_t*>(dst) + begin;
        for (uint64_t i = 0; i < count; ++i) out[i] = cast_double_ndimage<uint32_t>(static_cast<double>(in[i]));
        break;
    }
    case SM_UINT64: {
        uint64_t* out = static_cast<uint64_t*>(dst) + begin;
        for (uint64_t i = 0; i < count; ++i) out[i] = cast_double_ndimage<uint64_t>(static_cast<double>(in[i]));
        break;
    }
    default: break;
    }
}

void int_load_u64(const void* src, uint32_t src_dtype, uint64_t offset, uint64_t* dst, size_t n) {
    switch (src_dtype) {
    case SM_BOOL: {
        const uint8_t* p = static_cast<const uint8_t*>(src) + offset;
        for (size_t i = 0; i < n; ++i) dst[i] = p[i] ? uint64_t{1} : uint64_t{0};
        break;
    }
    case SM_INT8: {
        const int8_t* p = static_cast<const int8_t*>(src) + offset;
        for (size_t i = 0; i < n; ++i) dst[i] = static_cast<uint64_t>(static_cast<int64_t>(p[i]));
        break;
    }
    case SM_INT16: {
        const int16_t* p = static_cast<const int16_t*>(src) + offset;
        for (size_t i = 0; i < n; ++i) dst[i] = static_cast<uint64_t>(static_cast<int64_t>(p[i]));
        break;
    }
    case SM_INT32: {
        const int32_t* p = static_cast<const int32_t*>(src) + offset;
        for (size_t i = 0; i < n; ++i) dst[i] = static_cast<uint64_t>(static_cast<int64_t>(p[i]));
        break;
    }
    case SM_INT64: {
        const int64_t* p = static_cast<const int64_t*>(src) + offset;
        for (size_t i = 0; i < n; ++i) dst[i] = static_cast<uint64_t>(p[i]);
        break;
    }
    case SM_UINT8: {
        const uint8_t* p = static_cast<const uint8_t*>(src) + offset;
        for (size_t i = 0; i < n; ++i) dst[i] = static_cast<uint64_t>(p[i]);
        break;
    }
    case SM_UINT16: {
        const uint16_t* p = static_cast<const uint16_t*>(src) + offset;
        for (size_t i = 0; i < n; ++i) dst[i] = static_cast<uint64_t>(p[i]);
        break;
    }
    case SM_UINT32: {
        const uint32_t* p = static_cast<const uint32_t*>(src) + offset;
        for (size_t i = 0; i < n; ++i) dst[i] = static_cast<uint64_t>(p[i]);
        break;
    }
    case SM_UINT64: {
        const uint64_t* p = static_cast<const uint64_t*>(src) + offset;
        std::memcpy(dst, p, n * sizeof(uint64_t));
        break;
    }
    default: break;
    }
}

void u64_store_int(const uint64_t* src, void* dst, uint32_t dst_dtype, uint64_t offset, size_t n) {
    switch (dst_dtype) {
    case SM_BOOL: {
        uint8_t* p = static_cast<uint8_t*>(dst) + offset;
        for (size_t i = 0; i < n; ++i) p[i] = src[i] ? uint8_t{1} : uint8_t{0};
        break;
    }
    case SM_INT8: {
        int8_t* p = static_cast<int8_t*>(dst) + offset;
        for (size_t i = 0; i < n; ++i) p[i] = static_cast<int8_t>(static_cast<uint8_t>(src[i]));
        break;
    }
    case SM_INT16: {
        int16_t* p = static_cast<int16_t*>(dst) + offset;
        for (size_t i = 0; i < n; ++i) p[i] = static_cast<int16_t>(static_cast<uint16_t>(src[i]));
        break;
    }
    case SM_INT32: {
        int32_t* p = static_cast<int32_t*>(dst) + offset;
        for (size_t i = 0; i < n; ++i) p[i] = static_cast<int32_t>(static_cast<uint32_t>(src[i]));
        break;
    }
    case SM_INT64: {
        int64_t* p = static_cast<int64_t*>(dst) + offset;
        for (size_t i = 0; i < n; ++i) p[i] = static_cast<int64_t>(src[i]);
        break;
    }
    case SM_UINT8: {
        uint8_t* p = static_cast<uint8_t*>(dst) + offset;
        for (size_t i = 0; i < n; ++i) p[i] = static_cast<uint8_t>(src[i]);
        break;
    }
    case SM_UINT16: {
        uint16_t* p = static_cast<uint16_t*>(dst) + offset;
        for (size_t i = 0; i < n; ++i) p[i] = static_cast<uint16_t>(src[i]);
        break;
    }
    case SM_UINT32: {
        uint32_t* p = static_cast<uint32_t*>(dst) + offset;
        for (size_t i = 0; i < n; ++i) p[i] = static_cast<uint32_t>(src[i]);
        break;
    }
    case SM_UINT64: {
        uint64_t* p = static_cast<uint64_t*>(dst) + offset;
        std::memcpy(p, src, n * sizeof(uint64_t));
        break;
    }
    default: break;
    }
}
} // namespace

uint64_t dtype_size(uint32_t dtype) {
    switch (dtype) {
    case SM_BOOL:
    case SM_INT8:
    case SM_UINT8: return 1;
    case SM_INT16:
    case SM_UINT16: return 2;
    case SM_FLOAT32:
    case SM_INT32:
    case SM_UINT32: return 4;
    case SM_FLOAT64:
    case SM_COMPLEX64:
    case SM_INT64:
    case SM_UINT64: return 8;
    case SM_COMPLEX128: return 16;
    default: throw Error(SM_EINVAL, "unknown array dtype");
    }
}
uint64_t scalar_alignment(uint32_t dtype) {
    const uint64_t width = dtype_size(dtype);
    return is_complex(dtype) ? width / 2 : width;
}
bool is_double(uint32_t dtype) { return dtype == SM_FLOAT64 || dtype == SM_COMPLEX128; }
bool is_complex(uint32_t dtype) { return dtype == SM_COMPLEX64 || dtype == SM_COMPLEX128; }
bool is_float(uint32_t dtype) { return dtype == SM_FLOAT32 || dtype == SM_FLOAT64; }
bool is_bool(uint32_t dtype) { return dtype == SM_BOOL; }
bool is_integer(uint32_t dtype) { return dtype >= SM_INT8 && dtype <= SM_UINT64; }
bool is_signed_int(uint32_t dtype) { return dtype >= SM_INT8 && dtype <= SM_INT64; }
bool is_unsigned_int(uint32_t dtype) { return dtype >= SM_UINT8 && dtype <= SM_UINT64; }
bool is_int_or_bool(uint32_t dtype) { return dtype >= SM_BOOL && dtype <= SM_UINT64; }
bool is_real(uint32_t dtype) { return dtype == SM_FLOAT32 || dtype == SM_FLOAT64 || is_int_or_bool(dtype); }
uint32_t single_of(uint32_t dtype) {
    if (is_complex(dtype)) return SM_COMPLEX64;
    return SM_FLOAT32;
}

Shape checked_shape(const sm_array* array) {
    if (!array) throw Error(SM_EINVAL, "null array");
    if (array->struct_size != sizeof(sm_array) || array->abi_version != SM_ARRAY_ABI_VERSION)
        throw Error(SM_EINVAL, "array descriptor size or ABI version mismatch");
    if (array->ndim < 1 || array->ndim > SM_MAX_NDIM) throw Error(SM_EINVAL, "array rank must be 1 to 8");
    const uint64_t width = dtype_size(array->dtype);
    Shape shape;
    shape.ndim = array->ndim;
    shape.elements = 1;
    for (uint32_t axis = 0; axis < array->ndim; ++axis) {
        shape.dims[axis] = array->shape[axis];
        if (sm_checked_mul(shape.elements, array->shape[axis], &shape.elements) != SM_OK)
            throw Error(SM_EOVERFLOW, "array element count overflows");
    }
    uint64_t bytes = 0;
    if (sm_checked_mul(shape.elements, width, &bytes) != SM_OK)
        throw Error(SM_EOVERFLOW, "array byte size overflows");
    if (shape.elements) {
        if (!array->data) throw Error(SM_EINVAL, "null data for a non-empty array");
        const uint64_t align = scalar_alignment(array->dtype);
        if (reinterpret_cast<uintptr_t>(array->data) % align != 0)
            throw Error(SM_EINVAL, "array data pointer is not aligned for its dtype");
    }
    return shape;
}

void check_options(const sm_route_options* options) {
    if (!options) throw Error(SM_EINVAL, "null route options");
    if (options->struct_size != sizeof(sm_route_options) || options->abi_version != SM_ARRAY_ABI_VERSION)
        throw Error(SM_EINVAL, "route options size or ABI version mismatch");
    if (options->execution != SM_EXECUTION_CPU && options->execution != SM_EXECUTION_GPU &&
        options->execution != SM_EXECUTION_AUTO)
        throw Error(SM_EINVAL, "unknown execution mode");
    if (options->precision != SM_PRECISION_FAST && options->precision != SM_PRECISION_REFINED &&
        options->precision != SM_PRECISION_STRICT)
        throw Error(SM_EINVAL, "unknown precision policy");
    if (options->reserved[0] || options->reserved[1])
        throw Error(SM_EINVAL, "route options reserved fields must be zero");
}

BufferPtr allocate(sm_context* context, uint64_t bytes) {
    return allocate_owned(context, bytes, Fill::unfilled);
}

namespace {
// Single-lane conversion used directly by load_banded (avoiding nested
// parallel_for) while preserving full streaming-store hints for large arrays.
void convert_slice_single(const void* src, uint32_t src_dtype, void* dst, uint32_t dst_dtype, uint64_t count,
                          ConvertReport* report, bool stream_out, bool stream_in) {
    if (report) *report = ConvertReport{};
    if (!count) return;
    const uint64_t src_width = dtype_size(src_dtype);
    if (src_dtype == dst_dtype) {
        if (report && (src_dtype == SM_FLOAT32 || src_dtype == SM_COMPLEX64)) {
            const uint64_t scalars = count * scalars_per_element(src_dtype);
            LaneStats st{};
#if defined(__ARM_NEON)
            copy_f32_measured(static_cast<const float*>(src), static_cast<float*>(dst), scalars, st, stream_out,
                              stream_in);
#else
            const float* in = static_cast<const float*>(src);
            float* out = static_cast<float*>(dst);
            for (uint64_t i = 0; i < scalars; ++i) {
                const float x = in[i];
                out[i] = x;
                const double ax = std::fabs(static_cast<double>(x));
                if (std::isfinite(ax)) {
                    if (ax > st.max_finite) st.max_finite = ax;
                    if (ax > st.max_magnitude) st.max_magnitude = ax;
                } else {
                    st.has_nonfinite = true;
                    if (std::isinf(ax)) st.max_magnitude = INFINITY;
                }
            }
#endif
            report->max_finite = st.max_finite;
            report->max_magnitude = st.max_magnitude;
            report->has_nonfinite = st.has_nonfinite;
            return;
        }
        const uint64_t bytes = count * src_width;
#if defined(__ARM_NEON)
        if (stream_out) {
            stream_copy_bytes(static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), bytes, stream_in);
            return;
        }
#else
        (void)stream_out;
        (void)stream_in;
#endif
        std::memcpy(dst, src, bytes);
        return;
    }
    if (is_int_or_bool(src_dtype) && dst_dtype == SM_FLOAT32) {
        LaneStats st{};
        convert_int_or_bool_to_float32_slice(src, src_dtype, static_cast<float*>(dst), 0, count, report, st, stream_out);
        if (report) {
            report->max_finite = st.max_finite;
            report->max_magnitude = st.max_magnitude;
            report->inexact_int = st.inexact_int;
        }
        return;
    }
    const bool from_double = is_double(src_dtype), to_double = is_double(dst_dtype);
    if ((src_dtype == SM_FLOAT64 && dst_dtype == SM_FLOAT32) ||
        (is_complex(src_dtype) && from_double && !to_double)) {
        const uint64_t scalars = count * scalars_per_element(src_dtype);
        const double* in = static_cast<const double*>(src);
        float* out = static_cast<float*>(dst);
        if (report) {
            LaneStats st{};
#if defined(__ARM_NEON)
            narrow_f64_measured(in, out, scalars, st, stream_out, stream_in);
#else
            for (uint64_t i = 0; i < scalars; ++i) {
                const double x = in[i];
                out[i] = static_cast<float>(x);
                const double ax = std::fabs(x);
                if (std::isfinite(ax)) {
                    if (ax > st.max_finite) st.max_finite = ax;
                    if (ax > st.max_magnitude) st.max_magnitude = ax;
                } else {
                    st.has_nonfinite = true;
                    if (std::isinf(ax)) st.max_magnitude = INFINITY;
                }
            }
#endif
            report->max_finite = st.max_finite;
            report->max_magnitude = st.max_magnitude;
            report->has_nonfinite = st.has_nonfinite;
            report->overflowed = st.max_finite >= float32_overflow_threshold;
            return;
        }
#if defined(__ARM_NEON)
        narrow_f64_plain(in, out, scalars, stream_out, stream_in);
#else
        for (uint64_t i = 0; i < scalars; ++i) out[i] = static_cast<float>(in[i]);
#endif
        return;
    }
    if ((src_dtype == SM_INT64 && dst_dtype == SM_INT32) || (src_dtype == SM_UINT64 && dst_dtype == SM_UINT32)) {
        const bool fits = src_dtype == SM_INT64
            ? narrow_integers(static_cast<const int64_t*>(src), static_cast<int32_t*>(dst), count)
            : narrow_integers(static_cast<const uint64_t*>(src), static_cast<uint32_t*>(dst), count);
        if (report) report->inexact_int = !fits;
        return;
    }
    convert(src, src_dtype, dst, dst_dtype, count, report);
}
} // namespace

void convert(const void* src, uint32_t src_dtype, void* dst, uint32_t dst_dtype, uint64_t elements,
             ConvertReport* report) {
    if (is_complex(src_dtype) != is_complex(dst_dtype))
        throw Error(SM_EINVAL, "real and complex arrays do not convert into each other");
    const uint64_t src_width = dtype_size(src_dtype);
    const uint64_t dst_width = dtype_size(dst_dtype);
    if (report) *report = ConvertReport{};
    if (!elements) return;

    const uint64_t total_in_bytes = elements * src_width;
    const uint64_t total_out_bytes = elements * dst_width;
    const bool stream_out = total_out_bytes >= stream_store_threshold;
    const bool stream_in = total_in_bytes >= stream_load_threshold;
    (void)stream_out;
    (void)stream_in;
    const uint64_t max_width = std::max(src_width, dst_width);

    if (src_dtype == dst_dtype) {
        if (report && (src_dtype == SM_FLOAT32 || src_dtype == SM_COMPLEX64)) {
            uint64_t scalars = 0;
            if (sm_checked_mul(elements, scalars_per_element(src_dtype), &scalars) != SM_OK)
                throw Error(SM_EOVERFLOW, "array scalar count overflows");
            LaneStats lane_stats[parallel::max_lanes] = {};
            const uint64_t grain = grain_for(sizeof(float));
            parallel::parallel_for(scalars, grain, [&](unsigned lane, uint64_t begin, uint64_t end) {
                const uint64_t count = end - begin;
                const float* __restrict__ in = static_cast<const float*>(src) + begin;
                float* __restrict__ out = static_cast<float*>(dst) + begin;
#if defined(__ARM_NEON)
                copy_f32_measured(in, out, count, lane_stats[lane], stream_out, stream_in);
#else
                double lane_max_fin = 0.0, lane_max_mag = 0.0;
                bool lane_nonfinite = false;
                for (uint64_t i = 0; i < count; ++i) {
                    const float x = in[i];
                    out[i] = x;
                    const double ax = std::fabs(static_cast<double>(x));
                    if (std::isfinite(ax)) {
                        if (ax > lane_max_fin) lane_max_fin = ax;
                        if (ax > lane_max_mag) lane_max_mag = ax;
                    } else {
                        lane_nonfinite = true;
                        if (std::isinf(ax)) lane_max_mag = INFINITY;
                    }
                }
                lane_stats[lane] = {lane_max_fin, lane_max_mag, lane_nonfinite, false};
#endif
            });
            for (unsigned lane = 0; lane < parallel::max_lanes; ++lane) {
                if (lane_stats[lane].max_finite > report->max_finite) report->max_finite = lane_stats[lane].max_finite;
                if (lane_stats[lane].max_magnitude > report->max_magnitude)
                    report->max_magnitude = lane_stats[lane].max_magnitude;
                report->has_nonfinite = report->has_nonfinite || lane_stats[lane].has_nonfinite;
            }
            return;
        }
        const uint64_t grain = grain_for(src_width);
        parallel::parallel_for(elements, grain, [&](unsigned, uint64_t begin, uint64_t end) {
            const uint64_t bytes = (end - begin) * src_width;
            const auto* in = static_cast<const uint8_t*>(src) + begin * src_width;
            auto* out = static_cast<uint8_t*>(dst) + begin * src_width;
#if defined(__ARM_NEON)
            if (stream_out) {
                stream_copy_bytes(in, out, bytes, stream_in);
                return;
            }
#endif
            std::memcpy(out, in, bytes);
        });
        return;
    }

    if (is_int_or_bool(src_dtype) && dst_dtype == SM_FLOAT32) {
        convert_int_or_bool_to_float32(src, src_dtype, static_cast<float*>(dst), elements, report);
        return;
    }

    const bool from_double = is_double(src_dtype), to_double = is_double(dst_dtype);
    if ((src_dtype == SM_FLOAT64 && dst_dtype == SM_FLOAT32) ||
        (is_complex(src_dtype) && from_double && !to_double)) {
        const uint64_t scalars = elements * scalars_per_element(src_dtype);
        const uint64_t grain = grain_for(sizeof(double));
        if (report) {
            LaneStats lane_stats[parallel::max_lanes] = {};
            parallel::parallel_for(scalars, grain, [&](unsigned lane, uint64_t begin, uint64_t end) {
                const uint64_t count = end - begin;
                const double* __restrict__ in = static_cast<const double*>(src) + begin;
                float* __restrict__ out = static_cast<float*>(dst) + begin;
#if defined(__ARM_NEON)
                narrow_f64_measured(in, out, count, lane_stats[lane], stream_out, stream_in);
#else
                double lane_max_fin = 0.0, lane_max_mag = 0.0;
                bool lane_nonfinite = false;
                for (uint64_t i = 0; i < count; ++i) {
                    const double x = in[i];
                    out[i] = static_cast<float>(x);
                    const double ax = std::fabs(x);
                    if (std::isfinite(ax)) {
                        if (ax > lane_max_fin) lane_max_fin = ax;
                        if (ax > lane_max_mag) lane_max_mag = ax;
                    } else {
                        lane_nonfinite = true;
                        if (std::isinf(ax)) lane_max_mag = INFINITY;
                    }
                }
                lane_stats[lane] = {lane_max_fin, lane_max_mag, lane_nonfinite, false};
#endif
            });
            for (unsigned lane = 0; lane < parallel::max_lanes; ++lane) {
                if (lane_stats[lane].max_finite > report->max_finite) report->max_finite = lane_stats[lane].max_finite;
                if (lane_stats[lane].max_magnitude > report->max_magnitude)
                    report->max_magnitude = lane_stats[lane].max_magnitude;
                report->has_nonfinite = report->has_nonfinite || lane_stats[lane].has_nonfinite;
            }
            report->overflowed = report->max_finite >= float32_overflow_threshold;
            return;
        }
        parallel::parallel_for(scalars, grain, [&](unsigned, uint64_t begin, uint64_t end) {
            const uint64_t count = end - begin;
            const double* __restrict__ in = static_cast<const double*>(src) + begin;
            float* __restrict__ out = static_cast<float*>(dst) + begin;
#if defined(__ARM_NEON)
            narrow_f64_plain(in, out, count, stream_out, stream_in);
#else
            for (uint64_t i = 0; i < count; ++i) out[i] = static_cast<float>(in[i]);
#endif
        });
        return;
    }

    if ((src_dtype == SM_FLOAT32 && dst_dtype == SM_FLOAT64) ||
        (is_complex(src_dtype) && !from_double && to_double)) {
        const uint64_t scalars = elements * scalars_per_element(src_dtype);
        const uint64_t grain = grain_for(sizeof(double));
        parallel::parallel_for(scalars, grain, [&](unsigned, uint64_t begin, uint64_t end) {
            const uint64_t count = end - begin;
            const float* __restrict__ in = static_cast<const float*>(src) + begin;
            double* __restrict__ out = static_cast<double*>(dst) + begin;
#if defined(__ARM_NEON)
            widen_f32_plain(in, out, count, stream_out, stream_in);
#else
            for (uint64_t i = 0; i < count; ++i) out[i] = static_cast<double>(in[i]);
#endif
        });
        return;
    }

    const uint64_t grain = grain_for(max_width);
    if (is_int_or_bool(src_dtype) && dst_dtype == SM_FLOAT64) {
        parallel::parallel_for(elements, grain, [&](unsigned, uint64_t begin, uint64_t end) {
            int_or_bool_to_float64_slice(src, src_dtype, static_cast<double*>(dst) + begin, begin, end - begin,
                                         stream_out);
        });
        return;
    }

    if (is_float(src_dtype) && is_int_or_bool(dst_dtype)) {
        parallel::parallel_for(elements, grain, [&](unsigned, uint64_t begin, uint64_t end) {
            if (src_dtype == SM_FLOAT32) {
                float_to_int_or_bool_slice(static_cast<const float*>(src), dst, dst_dtype, begin, end - begin);
            } else {
                float_to_int_or_bool_slice(static_cast<const double*>(src), dst, dst_dtype, begin, end - begin);
            }
        });
        return;
    }

    if ((src_dtype == SM_INT64 && dst_dtype == SM_INT32) || (src_dtype == SM_UINT64 && dst_dtype == SM_UINT32)) {
        std::atomic<bool> lost{false};
        parallel::parallel_for(elements, grain, [&](unsigned, uint64_t begin, uint64_t end) {
            const bool fits = src_dtype == SM_INT64
                ? narrow_integers(static_cast<const int64_t*>(src) + begin, static_cast<int32_t*>(dst) + begin, end - begin)
                : narrow_integers(static_cast<const uint64_t*>(src) + begin, static_cast<uint32_t*>(dst) + begin, end - begin);
            if (!fits) lost.store(true, std::memory_order_relaxed);
        });
        if (report) report->inexact_int = lost.load(std::memory_order_relaxed);
        return;
    }

    // Remaining pair: int/bool -> int/bool via 64-bit integer chunks (exact for int64/uint64).
    parallel::parallel_for(elements, grain, [&](unsigned, uint64_t begin, uint64_t end) {
        constexpr uint64_t chunk_elems = 1024;
        uint64_t tmp[chunk_elems];
        for (uint64_t pos = begin; pos < end; pos += chunk_elems) {
            const size_t n = static_cast<size_t>(std::min(chunk_elems, end - pos));
            int_load_u64(src, src_dtype, pos, tmp, n);
            u64_store_int(tmp, dst, dst_dtype, pos, n);
        }
    });
}

void ndimage_cast_from_float(const float* src, uint32_t dst_dtype, void* dst, uint64_t elements, bool dense_safe) {
    if (!elements) return;
    const uint64_t dst_width = dtype_size(dst_dtype);
    const bool stream_out = elements * dst_width >= stream_store_threshold;
    const bool stream_in = elements * sizeof(float) >= stream_load_threshold;
    (void)stream_out;
    (void)stream_in;
    const uint64_t grain = grain_for(std::max<uint64_t>(sizeof(float), dst_width));
    if (dst_dtype == SM_FLOAT32) {
        parallel::parallel_for(elements, grain, [&](unsigned, uint64_t begin, uint64_t end) {
            const uint64_t bytes = (end - begin) * sizeof(float);
#if defined(__ARM_NEON)
            if (stream_out) {
                stream_copy_bytes(reinterpret_cast<const uint8_t*>(src + begin),
                                  reinterpret_cast<uint8_t*>(static_cast<float*>(dst) + begin), bytes, stream_in);
                return;
            }
#endif
            std::memcpy(static_cast<float*>(dst) + begin, src + begin, bytes);
        });
        return;
    }
    if (dst_dtype == SM_FLOAT64) {
        parallel::parallel_for(elements, grain, [&](unsigned, uint64_t begin, uint64_t end) {
#if defined(__ARM_NEON)
            widen_f32_plain(src + begin, static_cast<double*>(dst) + begin, end - begin, stream_out, stream_in);
#else
            const uint64_t count = end - begin;
            const float* __restrict__ in = src + begin;
            double* __restrict__ out = static_cast<double*>(dst) + begin;
            for (uint64_t i = 0; i < count; ++i) out[i] = static_cast<double>(in[i]);
#endif
        });
        return;
    }
    parallel::parallel_for(elements, grain, [&](unsigned, uint64_t begin, uint64_t end) {
        const uint64_t count = end - begin;
        const float* __restrict__ in = src + begin;
        auto run = [&](auto* out) {
            using DstT = std::remove_pointer_t<decltype(out)>;
            uint64_t i = 0;
#if defined(__ARM_NEON)
            if constexpr (sizeof(DstT) == 1) {
                const int32x4_t floor_v = vdupq_n_s32(-INT32_MAX);
                const bool clamp_neg = dense_safe && std::is_unsigned_v<DstT>;
                for (; i + 16 <= count; i += 16) {
                    int32x4_t a = vcvtq_s32_f32(vld1q_f32(in + i));
                    int32x4_t b = vcvtq_s32_f32(vld1q_f32(in + i + 4));
                    int32x4_t c = vcvtq_s32_f32(vld1q_f32(in + i + 8));
                    int32x4_t d = vcvtq_s32_f32(vld1q_f32(in + i + 12));
                    if (clamp_neg) {
                        a = vmaxq_s32(a, floor_v);
                        b = vmaxq_s32(b, floor_v);
                        c = vmaxq_s32(c, floor_v);
                        d = vmaxq_s32(d, floor_v);
                    }
                    const int16x8_t lo = vuzp1q_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b));
                    const int16x8_t hi = vuzp1q_s16(vreinterpretq_s16_s32(c), vreinterpretq_s16_s32(d));
                    vst1q_u8(reinterpret_cast<uint8_t*>(out + i),
                             vuzp1q_u8(vreinterpretq_u8_s16(lo), vreinterpretq_u8_s16(hi)));
                }
            } else if constexpr (sizeof(DstT) == 2) {
                const int32x4_t floor_v = vdupq_n_s32(-INT32_MAX);
                const bool clamp_neg = dense_safe && std::is_unsigned_v<DstT>;
                for (; i + 8 <= count; i += 8) {
                    int32x4_t a = vcvtq_s32_f32(vld1q_f32(in + i));
                    int32x4_t b = vcvtq_s32_f32(vld1q_f32(in + i + 4));
                    if (clamp_neg) {
                        a = vmaxq_s32(a, floor_v);
                        b = vmaxq_s32(b, floor_v);
                    }
                    const int16x8_t v = vuzp1q_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b));
                    vst1q_u16(reinterpret_cast<uint16_t*>(out + i), vreinterpretq_u16_s16(v));
                }
            } else if constexpr (std::is_same_v<DstT, int32_t>) {
                for (; i + 8 <= count; i += 8) {
                    vst1q_s32(out + i, vcvtq_s32_f32(vld1q_f32(in + i)));
                    vst1q_s32(out + i + 4, vcvtq_s32_f32(vld1q_f32(in + i + 4)));
                }
            } else if constexpr (std::is_same_v<DstT, uint32_t>) {
                if (dense_safe) {
                    const float32x4_t neg_one = vdupq_n_f32(-1.0f);
                    const uint32x4_t zero_u = vdupq_n_u32(0u);
                    for (; i + 4 <= count; i += 4) {
                        const float32x4_t x = vld1q_f32(in + i);
                        const uint32x4_t plain = vcvtq_u32_f32(x);
                        const uint32x4_t neg_val = vsubq_u32(zero_u, vcvtq_u32_f32(vnegq_f32(x)));
                        vst1q_u32(out + i, vbslq_u32(vcleq_f32(x, neg_one), neg_val, plain));
                    }
                } else {
                    for (; i + 8 <= count; i += 8) {
                        vst1q_u32(out + i, vcvtq_u32_f32(vld1q_f32(in + i)));
                        vst1q_u32(out + i + 4, vcvtq_u32_f32(vld1q_f32(in + i + 4)));
                    }
                }
            }
#endif
            for (; i < count; ++i) {
                out[i] = cast_double_ndimage<DstT>(static_cast<double>(in[i]), dense_safe);
            }
        };
        switch (dst_dtype) {
        case SM_BOOL:
        case SM_UINT8: run(static_cast<uint8_t*>(dst) + begin); break;
        case SM_UINT16: run(static_cast<uint16_t*>(dst) + begin); break;
        case SM_UINT32: run(static_cast<uint32_t*>(dst) + begin); break;
        case SM_UINT64: run(static_cast<uint64_t*>(dst) + begin); break;
        case SM_INT8: run(static_cast<int8_t*>(dst) + begin); break;
        case SM_INT16: run(static_cast<int16_t*>(dst) + begin); break;
        case SM_INT32: run(static_cast<int32_t*>(dst) + begin); break;
        case SM_INT64: run(static_cast<int64_t*>(dst) + begin); break;
        default: throw Error(SM_EINVAL, "unknown ndimage output dtype");
        }
    });
}

BufferPtr load_single(sm_context* context, const sm_array& array, const Shape& shape, ConvertReport* report,
                      bool raw_bool) {
    const uint32_t single = single_of(array.dtype);
    uint64_t bytes = 0;
    if (sm_checked_mul(shape.elements, dtype_size(single), &bytes) != SM_OK)
        throw Error(SM_EOVERFLOW, "single-precision buffer byte size overflows");
    BufferPtr buffer = allocate(context, bytes);
    const uint32_t src_dtype = (raw_bool && array.dtype == SM_BOOL) ? SM_UINT8 : array.dtype;
    convert(array.data, src_dtype, mutable_data(buffer.get()), single, shape.elements, report);
    return buffer;
}

namespace {
void load_banded(sm_context* context, const sm_array& array, const Shape& shape, BufferPtr& buffer, uint32_t src_dtype,
                 uint32_t single, ConvertReport* report, uint64_t rows, uint32_t bands,
                 const std::function<void(const sm_buffer*, uint64_t)>& ready,
                 std::atomic<bool>* nonfinite = nullptr) {
    constexpr uint32_t max_bands = 64;
    uint64_t bytes = 0;
    if (sm_checked_mul(shape.elements, dtype_size(single), &bytes) != SM_OK)
        throw Error(SM_EOVERFLOW, "single-precision buffer byte size overflows");
    buffer = allocate(context, bytes);
    uint8_t* target = mutable_data(buffer.get()); // before the first commit: afterwards it would wait for the GPU
    const auto* source = static_cast<const uint8_t*>(array.data);
    const uint64_t row = shape.elements / rows, src_width = dtype_size(src_dtype), dst_width = dtype_size(single);
    const bool stream_out = bytes >= stream_store_threshold;
    const bool stream_in = shape.elements * src_width >= stream_load_threshold;
    bands = static_cast<uint32_t>(std::clamp<uint64_t>(bands, 1, std::min<uint64_t>(rows, max_bands)));
    const auto band_begin = [&](uint64_t band) { return rows * band / bands; };
    const uint64_t chunk = std::max<uint64_t>(4096, (uint64_t{192} << 10) / std::max(src_width, dst_width));
    std::array<uint64_t, max_bands + 1> first_chunk{};
    std::array<std::atomic<uint64_t>, max_bands> left{};
    for (uint32_t band = 0; band < bands; ++band) {
        const uint64_t elements = (band_begin(band + 1) - band_begin(band)) * row;
        const uint64_t chunks = (elements + chunk - 1) / chunk;
        first_chunk[band + 1] = first_chunk[band] + chunks;
        left[band].store(chunks, std::memory_order_relaxed);
    }
    struct alignas(128) AlignedReport {
        ConvertReport r;
    };
    std::array<AlignedReport, parallel::max_lanes> seen{};
    std::atomic<uint64_t> next{0};
    std::mutex ready_mutex;
    uint32_t announced = 0;
    std::atomic<bool> failed{false};
    const uint64_t grain = grain_for(std::max(src_width, dst_width));
    parallel::run_lanes(parallel::choose_lanes(shape.elements, grain), [&](unsigned lane) {
        uint32_t band = 0;
        for (;;) {
            const uint64_t index = next.fetch_add(1, std::memory_order_relaxed);
            if (index >= first_chunk[bands] || failed.load(std::memory_order_relaxed)) return;
            while (index >= first_chunk[band + 1]) ++band;
            const uint64_t begin = band_begin(band) * row + (index - first_chunk[band]) * chunk;
            const uint64_t end = std::min(begin + chunk, band_begin(band + 1) * row);
            ConvertReport part;
            convert_slice_single(source + begin * src_width, src_dtype, target + begin * dst_width, single, end - begin,
                                 report ? &part : nullptr, stream_out, stream_in);
            ConvertReport& mine = seen[lane].r;
            mine.overflowed |= part.overflowed;
            mine.inexact_int |= part.inexact_int;
            mine.has_nonfinite |= part.has_nonfinite;
            mine.max_finite = std::max(mine.max_finite, part.max_finite);
            mine.max_magnitude = std::max(mine.max_magnitude, part.max_magnitude);
            if (nonfinite && part.has_nonfinite) nonfinite->store(true, std::memory_order_relaxed);
            if (left[band].fetch_sub(1, std::memory_order_acq_rel) != 1) continue;
            std::lock_guard lock(ready_mutex);
            uint32_t complete = announced;
            while (complete < bands && left[complete].load(std::memory_order_acquire) == 0) ++complete;
            if (complete == announced) continue;
            announced = complete;
            try {
                ready(buffer.get(), band_begin(complete));
            } catch (...) {
                failed.store(true, std::memory_order_relaxed);
                throw;
            }
        }
    });
    if (report) {
        *report = ConvertReport{};
        for (const AlignedReport& entry : seen) {
            const ConvertReport& part = entry.r;
            report->overflowed |= part.overflowed;
            report->inexact_int |= part.inexact_int;
            report->has_nonfinite |= part.has_nonfinite;
            report->max_finite = std::max(report->max_finite, part.max_finite);
            report->max_magnitude = std::max(report->max_magnitude, part.max_magnitude);
        }
    }
}
} // namespace

void load_single_banded(sm_context* context, const sm_array& array, const Shape& shape, BufferPtr& target, ConvertReport* report,
                        bool raw_bool, uint64_t rows, uint32_t bands,
                        const std::function<void(const sm_buffer*, uint64_t)>& ready,
                        std::atomic<bool>* nonfinite) {
    load_banded(context, array, shape, target, raw_bool && array.dtype == SM_BOOL ? uint32_t{SM_UINT8} : array.dtype,
                single_of(array.dtype), report, rows, bands, ready, nonfinite);
}

void load_integer_banded(sm_context* context, const sm_array& array, const Shape& shape, BufferPtr& target, uint32_t dtype,
                         ConvertReport* report, uint64_t rows, uint32_t bands,
                         const std::function<void(const sm_buffer*, uint64_t)>& ready) {
    load_banded(context, array, shape, target, array.dtype == SM_BOOL ? uint32_t{SM_UINT8} : array.dtype, dtype, report,
                rows, bands, ready);
}

void check_route_info(const sm_route_info* info) {
    if (!info) return;
    if (info->struct_size != sizeof(sm_route_info) || info->abi_version != SM_ARRAY_ABI_VERSION)
        throw Error(SM_EINVAL, "route info size or ABI version mismatch");
}

void publish(sm_array_result* out, BufferPtr buffer, uint32_t dtype, const Shape& shape) noexcept {
    sm_array_result result{};
    result.dtype = dtype;
    result.ndim = shape.ndim;
    for (uint32_t axis = 0; axis < shape.ndim; ++axis) result.shape[axis] = shape.dims[axis];
    result.buffer = buffer.release();
    *out = result;
}

void report(sm_route_info* info, uint32_t engine, uint32_t compute_dtype, const char* reason) noexcept {
    if (!info) return;
    info->engine = engine;
    info->compute_dtype = compute_dtype;
    info->reserved[0] = 0;
    info->reserved[1] = 0;
    if (!reason || reason[0] == '\0') {
        info->reason[0] = '\0';
    } else {
        std::snprintf(info->reason, sizeof(info->reason), "%s", reason);
    }
}
} // namespace sm::detail::array

using sm::detail::Error;

sm_status sm_array_astype(sm_context* context, const sm_array* input, uint32_t dtype, sm_array_result* out) {
    namespace array = sm::detail::array;
    return sm::detail::api(context, [&] {
        if (!out) throw Error(SM_EINVAL, "null output");
        const array::Shape shape = array::checked_shape(input);
        const uint64_t width = array::dtype_size(dtype);
        if (array::is_complex(input->dtype) != array::is_complex(dtype))
            throw Error(SM_EINVAL, "real and complex arrays do not convert into each other");
        uint64_t out_bytes = 0;
        if (sm_checked_mul(shape.elements, width, &out_bytes) != SM_OK)
            throw Error(SM_EOVERFLOW, "output array byte size overflows");
        auto buffer = array::allocate(context, out_bytes);
        array::convert(input->data, input->dtype, sm::detail::mutable_data(buffer.get()), dtype, shape.elements);
        array::publish(out, std::move(buffer), dtype, shape);
    });
}

void sm_warm_up(void) {
#if defined(SM_ENABLE_METAL)
    sm::detail::gpu::warm_up();
#endif
}
void sm_warm_up_finish(void) {
    sm::detail::parallel::stop_cpu_lingering();
#if defined(SM_ENABLE_METAL)
    sm::detail::gpu::warm_up_finish();
#endif
}

uint32_t sm_array_capabilities(void) {
#if defined(SM_ENABLE_METAL)
    return SM_CAPABILITY_METAL;
#else
    return 0;
#endif
}
