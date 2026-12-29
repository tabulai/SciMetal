#include "device_io.hpp"
#include "device_io_kernels.h"
#include "sm/detail/parallel.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace sm::detail::gpu {
namespace {
constexpr uint64_t scan_scalars_per_lane = uint64_t{1} << 16;
constexpr double float32_overflow_threshold = 0x1.ffffffp127;

struct Peaks { double finite = 0.0, magnitude = 0.0; bool nonfinite = false; };

template <class T> Peaks scan_exact(const T* data, uint64_t count) {
    Peaks peaks;
    for (uint64_t i = 0; i < count; ++i) {
        const double x = std::fabs(static_cast<double>(data[i]));
        if (std::isfinite(x)) peaks.finite = std::max(peaks.finite, x);
        else {
            peaks.nonfinite = true;
            if (std::isinf(x)) peaks.magnitude = INFINITY;
        }
    }
    peaks.magnitude = std::max(peaks.magnitude, peaks.finite);
    return peaks;
}
// max propagates NaN and keeps infinity, so a finite maximum proves the block finite.
Peaks scan_block(const float* data, uint64_t count) {
    uint64_t i = 0;
    float peak = 0.0f;
#if defined(__ARM_NEON)
    float32x4_t m[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)};
    for (; i + 16 <= count; i += 16)
        for (int k = 0; k < 4; ++k) m[k] = vmaxq_f32(m[k], vabsq_f32(vld1q_f32(data + i + 4 * k)));
    peak = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m[0], m[1]), vmaxq_f32(m[2], m[3])));
#endif
    if (!std::isfinite(peak)) return scan_exact(data, count);
    Peaks tail = scan_exact(data + i, count - i);
    tail.finite = std::max(tail.finite, static_cast<double>(peak));
    tail.magnitude = std::max(tail.magnitude, static_cast<double>(peak));
    return tail;
}
Peaks scan_block(const double* data, uint64_t count) {
    uint64_t i = 0;
    double peak = 0.0;
#if defined(__ARM_NEON)
    float64x2_t m[4] = {vdupq_n_f64(0), vdupq_n_f64(0), vdupq_n_f64(0), vdupq_n_f64(0)};
    for (; i + 8 <= count; i += 8)
        for (int k = 0; k < 4; ++k) m[k] = vmaxq_f64(m[k], vabsq_f64(vld1q_f64(data + i + 2 * k)));
    peak = vmaxvq_f64(vmaxq_f64(vmaxq_f64(m[0], m[1]), vmaxq_f64(m[2], m[3])));
#endif
    if (!std::isfinite(peak)) return scan_exact(data, count);
    Peaks tail = scan_exact(data + i, count - i);
    tail.finite = std::max(tail.finite, peak);
    tail.magnitude = std::max(tail.magnitude, peak);
    return tail;
}
template <class T> Peaks scan_block(const T* data, uint64_t count) { return scan_exact(data, count); }
template <class T> array::ConvertReport scan(const T* data, uint64_t count) {
    Peaks lanes[parallel::max_lanes];
    parallel::parallel_for(count, scan_scalars_per_lane, [&](unsigned lane, uint64_t begin, uint64_t end) {
        constexpr uint64_t block = 4096; // an odd NaN sends one block to the slow scan, not the lane
        for (uint64_t at = begin; at < end; at += block) {
            const Peaks part = scan_block(data + at, std::min(block, end - at));
            lanes[lane].finite = std::max(lanes[lane].finite, part.finite);
            lanes[lane].magnitude = std::max(lanes[lane].magnitude, part.magnitude);
            lanes[lane].nonfinite |= part.nonfinite;
        }
    });
    array::ConvertReport report;
    for (const Peaks& lane : lanes) {
        report.max_finite = std::max(report.max_finite, lane.finite);
        report.max_magnitude = std::max(report.max_magnitude, lane.magnitude);
        report.has_nonfinite |= lane.nonfinite;
    }
    report.overflowed = sizeof(T) == sizeof(double) && report.max_finite >= float32_overflow_threshold;
    return report;
}

const char* expand_kernel(uint32_t dtype) {
    switch (dtype) {
    case SM_BOOL:
    case SM_UINT8: return "sm_io_expand_u8";
    case SM_INT8: return "sm_io_expand_i8";
    case SM_UINT16: return "sm_io_expand_u16";
    case SM_INT16: return "sm_io_expand_i16";
    default: return nullptr;
    }
}
double largest_magnitude(uint32_t dtype) {
    switch (dtype) {
    case SM_INT8: return 128.0;
    case SM_UINT16: return 65535.0;
    case SM_INT16: return 32768.0;
    default: return 255.0;
    }
}
SMIoParams io_params(uint64_t elements, bool dense_safe) {
    SMIoParams params{};
    params.elements = elements;
    params.dense_safe = dense_safe ? 1u : 0u;
    return params;
}
uint64_t io_groups(uint64_t elements) {
    constexpr uint64_t per_group = uint64_t{SM_GPU_THREADS} * SM_IO_ELEMENTS_PER_THREAD;
    return (elements + per_group - 1) / per_group;
}
} // namespace

Input::Input(sm_context* context, const sm_array& array, const array::Shape& shape, bool raw_bool)
    : context_(context), array_(array), elements_(shape.elements) {
    const uint64_t bytes = elements_ * array::dtype_size(array.dtype);
    const uint32_t single = array::single_of(array.dtype);
    const uint64_t scalars = elements_ * (array::is_complex(array.dtype) ? 2 : 1);
    if (array.dtype == single) {
        single_ = find_owned(context, array.data, bytes);
        direct_ = single_ != nullptr;
    } else if (array::is_double(array.dtype)) {
        raw_ = find_owned(context, array.data, bytes);
        if (raw_) kernel_ = "sm_io_narrow";
    } else if (raw_bool || array.dtype != SM_BOOL) {
        kernel_ = expand_kernel(array.dtype);
        if (kernel_) {
            raw_ = find_owned(context, array.data, bytes);
            if (!raw_) {
                raw_ = array::allocate(context, bytes);
                array::convert(array.data, array.dtype, mutable_data(raw_.get()), array.dtype, elements_);
            }
        }
    }
    if (kernel_) {
        single_ = array::allocate(context, scalars * sizeof(float));
        direct_ = true;
    }
    if (direct_ && !array::is_int_or_bool(array.dtype)) {
        peaks_ = array::allocate(context, sizeof(SMIoPeaks));
        std::memset(mutable_data(peaks_.get()), 0, sizeof(SMIoPeaks));
    }
    if (!single_) single_ = array::load_single(context, array, shape, &report_, raw_bool);
}

void Input::encode(Batch& batch, uint64_t begin, uint64_t end) const {
    const uint64_t per_element = array::is_complex(array_.dtype) ? 2 : 1, scalars = (end - begin) * per_element;
    if (!scalars) return;
    const auto from = [&](const sm_buffer* buffer, uint64_t scalar_bytes) {
        Binding binding = bind(buffer, context_);
        binding.offset += begin * per_element * scalar_bytes;
        return binding;
    };
    const uint64_t raw_bytes = array::dtype_size(array_.dtype) / per_element;
    if (kernel_ && peaks_)
        batch.dispatch(kernel_, io_params(scalars, false),
                       {from(raw_.get(), raw_bytes), from(single_.get(), sizeof(float)), bind(peaks_.get(), context_)},
                       io_groups(scalars));
    else if (kernel_)
        batch.dispatch(kernel_, io_params(scalars, false), {from(raw_.get(), raw_bytes), from(single_.get(), sizeof(float))},
                       io_groups(scalars));
    else if (peaks_)
        batch.dispatch("sm_io_peaks_f32", io_params(scalars, false),
                       {from(single_.get(), sizeof(float)), bind(peaks_.get(), context_)}, io_groups(scalars));
}

std::vector<array::ConvertReport> Input::reports(bool finished) const {
    if (!direct_) return {report_};
    array::ConvertReport low;
    if (!peaks_) {
        low.max_finite = low.max_magnitude = largest_magnitude(array_.dtype);
        return {low};
    }
    if (!finished) return {};
    SMIoPeaks peaks;
    std::memcpy(&peaks, read(peaks_.get(), context_).data, sizeof(peaks));
    low.has_nonfinite = peaks.classes != 0;
    const auto with = [&](double peak) {
        array::ConvertReport report = low;
        report.max_finite = peak;
        report.max_magnitude = peaks.classes & SM_IO_HAS_INF ? INFINITY : peak;
        report.overflowed = array::is_double(array_.dtype) && peak >= float32_overflow_threshold;
        return report;
    };
    if (!array::is_double(array_.dtype)) return {with(std::bit_cast<float>(peaks.finite))};
    // The low words were not looked at: the peak lies between these two.
    return {with(std::bit_cast<double>(uint64_t{peaks.finite} << 32)),
            with(std::bit_cast<double>(uint64_t{peaks.finite} << 32 | 0xFFFFFFFFu))};
}

array::ConvertReport Input::exact_report() const {
    const uint64_t scalars = elements_ * (array::is_complex(array_.dtype) ? 2 : 1);
    switch (array_.dtype) {
    case SM_FLOAT32:
    case SM_COMPLEX64: return scan(static_cast<const float*>(array_.data), scalars);
    case SM_FLOAT64:
    case SM_COMPLEX128: return scan(static_cast<const double*>(array_.data), scalars);
    case SM_INT8: return scan(static_cast<const int8_t*>(array_.data), elements_);
    case SM_UINT16: return scan(static_cast<const uint16_t*>(array_.data), elements_);
    case SM_INT16: return scan(static_cast<const int16_t*>(array_.data), elements_);
    default: return scan(static_cast<const uint8_t*>(array_.data), elements_);
    }
}

BufferPtr encode_store(sm_context* context, Batch& batch, const sm_buffer* single, uint32_t dtype, uint64_t elements,
                       bool dense_safe) {
    const char* kernel = nullptr;
    switch (dtype) {
    case SM_BOOL:
    case SM_UINT8: kernel = "sm_io_store_8"; break;
    case SM_INT8: kernel = "sm_io_store_8", dense_safe = false; break;
    case SM_UINT16: kernel = "sm_io_store_16"; break;
    case SM_INT16: kernel = "sm_io_store_16", dense_safe = false; break;
    case SM_INT32: kernel = "sm_io_store_i32"; break;
    case SM_UINT32: kernel = "sm_io_store_u32"; break;
    case SM_INT64: kernel = "sm_io_store_i64"; break;
    case SM_UINT64: kernel = "sm_io_store_u64"; break;
    default: throw Error(SM_EINVAL, "not an integer or bool output dtype");
    }
    BufferPtr typed = array::allocate(context, elements * array::dtype_size(dtype));
    batch.dispatch(kernel, io_params(elements, dense_safe), {bind(single, context), bind(typed.get(), context)},
                   io_groups(elements));
    return typed;
}
} // namespace sm::detail::gpu
