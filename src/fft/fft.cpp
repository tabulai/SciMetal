// scipy.fft-compatible transforms behind the C ABI (sm_fft.h): request
// checking, routing, and the two GPU engines: the streamed one (stream_plan.hpp),
// which plans a call as a whole, and for what that does not cover the older one
// with its plans per axis (plan.hpp), whose host side is here (loading rows into
// a pooled single-precision buffer, storing the result in the precision SciPy
// returns).
#include "sm_fft.h"
#include "core/array.hpp"
#include "core/router.hpp"
#include "sm/detail/parallel.hpp"
#include "exact_cpu.hpp"
#include "plan.hpp"
#include "stream_plan.hpp"
#if defined(SM_ENABLE_METAL)
#include "engine.hpp"
#include "stream_engine.hpp"
#endif

#include <algorithm>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#endif
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <iterator>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <numbers>
#include <string>
#include <vector>

namespace sm::detail::fft {
namespace {
// Routing. SM_EXECUTION_AUTO takes the engine that is expected to be faster, by
// two estimates in nanoseconds (expected_times): what the caller's own FFT would
// take, pocketfft as SciPy runs it on the threads the caller would use, and what
// the GPU would. Both were fitted to 420 calls of 2^15 to 2^24 points on
// applegpu_g13d (M1 Ultra, 16 performance cores) that took turns. Choosing by
// them costs 1.3 % over the faster engine of each on average.
//
//   host    points x host_ns_per_point(length) per transformed axis. On one
//           thread pocketfft takes about 1.2 ns per point for short rows,
//           0.16 ns x log2(n) up to a few thousand points and 0.25 ns x log2(n)
//           once a transform falls out of the CPU caches; double precision takes
//           1.8 times as much and real transforms less. Threads split a batch
//           between them. Eight or more hold each other up at the memory, most
//           of all along the inner axes, and starting them costs 80 us. Within
//           one transform they help only a complex one, by about log2(n) - 15.
//           Lengths with large prime factors take up to four times as long.
//   device  0.4 ms per call, and a tenth of a nanosecond per point. The older
//           engine, for the lengths that the streamed one does not cover, takes
//           two to four times that per point.
//
// Strict precision has its rule from before the streamed engine: the time that
// the GPU saves over the older engine's cost must come to its fixed cost, against
// the threads that the user asked for. Double precision loses digits on the GPU,
// so it has to pass that rule as well, and so do lengths that only the older
// engine covers, which has fewer digits than SciPy. Where the rule has always
// sent single precision to the GPU, SciPy must be clearly quicker to get it.
constexpr double device_fixed_ns = 175e3;
constexpr double device_ns_per_point = 0.35;
constexpr double device_ns_per_point_double = 1.0;
constexpr double streamed_fixed_ns = 275e3;
constexpr double host_start_ns = 80e3;
constexpr double host_start_points = 32768; // no threads are started for fewer
constexpr double host_double_factor = 1.8;
constexpr double host_r2c_factor = 0.55;  // rfft against fft of the same length
constexpr double host_c2r_factor = 0.75;  // irfft, and fft of a real input
// The GPU must be predicted this much faster before a call leaves SciPy: at
// break-even nothing is gained for the single-precision arithmetic.
constexpr double required_advantage = 1.25;
// And SciPy this much before it takes over a call that has been the GPU's.
constexpr double takeover_advantage = 1.35;
const router::Family family{"fft", static_cast<uint64_t>(required_advantage * device_fixed_ns)};

double host_ns_per_point(uint64_t length) {
    const double log2n = std::log2(static_cast<double>(std::max<uint64_t>(length, 2)));
    return length < (uint64_t{1} << 15) ? std::max(1.2, 0.16 * log2n) : 0.25 * log2n;
}

struct Call {
    Transform transform = Transform::c2c;
    bool inverse = false;            // the transform's direction: SM_FFT_INVERSE and SM_FFT_C2R
    array::Shape in_shape;
    uint32_t in_dtype = 0;
    array::Shape out_shape;
    uint32_t out_dtype = 0;
    bool last_axis = false;          // the last axis is transformed
    std::vector<uint32_t> inner;     // the other transformed axes, ascending
    uint64_t rows = 0;               // product of every extent but the last
    uint64_t have = 0;               // points per row in the input
    uint64_t need = 0;               // points per row the transform reads (zero padded beyond `have`)
    uint64_t n = 0;                  // transform length along the last axis; `have` when it is not transformed
    double scale = 1.0;              // SciPy's normalisation for the whole call
    double points = 0.0, host_ns = 0.0; // for the router: rows times n, and what they take SciPy on one thread
    double host_threads = 1.0;
    double asked_threads = 1.0;
};

Call parse(uint32_t dtype, const array::Shape& shape, const sm_fft_options* options) {
    if (!options) throw Error(SM_EINVAL, "null FFT options");
    if (options->struct_size != sizeof(sm_fft_options) || options->abi_version != SM_FFT_ABI_VERSION)
        throw Error(SM_EINVAL, "FFT options size or ABI version mismatch");
    if (options->reserved32 || options->reserved) throw Error(SM_EINVAL, "FFT options reserved fields must be zero");
    if (options->norm > SM_FFT_NORM_FORWARD) throw Error(SM_EINVAL, "unknown FFT normalisation");
    if (options->axis_count < 1 || options->axis_count > shape.ndim)
        throw Error(SM_EINVAL, "an FFT transforms between one and all of the input's axes");

    Call call;
    switch (options->kind) {
    case SM_FFT_FORWARD: call.transform = Transform::c2c; break;
    case SM_FFT_INVERSE: call.transform = Transform::c2c; call.inverse = true; break;
    case SM_FFT_R2C: call.transform = Transform::r2c; break;
    case SM_FFT_C2R: call.transform = Transform::c2r; call.inverse = true; break;
    default: throw Error(SM_EINVAL, "unknown FFT kind");
    }
    const uint32_t last = shape.ndim - 1;
    uint32_t seen = 0;
    for (uint32_t i = 0; i < options->axis_count; ++i) {
        const uint32_t axis = options->axes[i];
        if (axis >= shape.ndim) throw Error(SM_EINVAL, "FFT axis exceeds the input's rank");
        if (seen & (1u << axis)) throw Error(SM_EINVAL, "FFT axes must be distinct");
        seen |= 1u << axis;
    }
    call.last_axis = (seen & (1u << last)) != 0;
    for (uint32_t axis = 0; axis < last; ++axis) {
        if (seen & (1u << axis)) call.inner.push_back(axis);
    }
    const bool real = call.transform != Transform::c2c;
    if (real && !call.last_axis) throw Error(SM_EINVAL, "a real FFT transforms the input's last axis");
    if (call.transform == Transform::r2c && array::is_complex(dtype))
        throw Error(SM_EINVAL, "a real-to-complex FFT needs a real input");
    if (options->n && !call.last_axis)
        throw Error(SM_EINVAL, "an FFT length applies to the last axis, which is not transformed");
    if (array::is_int_or_bool(dtype))
        throw Error(SM_ENOTSUP, "FFT takes floating-point or complex arrays");

    // Empty inputs and lengths are SciPy's to reject.
    if (shape.elements == 0) throw Error(SM_ENOTSUP, "empty FFT input");
    call.in_shape = shape;
    call.in_dtype = dtype;
    call.have = shape.dims[last];
    call.rows = shape.elements / call.have;
    if (options->n) {
        call.n = options->n;
    } else if (call.transform == Transform::c2r) {
        if (call.have - 1 > static_cast<uint64_t>(INT32_MAX) / 2)
            throw Error(SM_ENOTSUP, "the FFT length exceeds the kernels' 32-bit indexing");
        call.n = 2 * (call.have - 1);
    } else {
        call.n = call.have;
    }
    if (call.n == 0) throw Error(SM_ENOTSUP, "empty FFT length");
    if (call.n > INT32_MAX) throw Error(SM_ENOTSUP, "the FFT length exceeds the kernels' 32-bit indexing");
    call.need = call.transform == Transform::c2r ? call.n / 2 + 1 : call.n;

    call.out_shape = shape;
    const uint64_t out_row = call.transform == Transform::r2c ? call.n / 2 + 1 : call.n;
    call.out_shape.dims[last] = out_row;
    if (sm_checked_mul(call.rows, out_row, &call.out_shape.elements) != SM_OK)
        throw Error(SM_ENOTSUP, "the FFT result exceeds the kernels' 32-bit indexing");
    const bool is_double = array::is_double(dtype);
    call.out_dtype = call.transform == Transform::c2r ? (is_double ? SM_FLOAT64 : SM_FLOAT32)
                                                      : (is_double ? SM_COMPLEX128 : SM_COMPLEX64);
    uint64_t out_bytes = 0;
    if (sm_checked_mul(call.out_shape.elements, array::dtype_size(call.out_dtype), &out_bytes) != SM_OK)
        throw Error(SM_EOVERFLOW, "FFT output byte size overflows");

    // Normalisation and SciPy's time over the transformed axes.
    const double points = static_cast<double>(call.rows) * static_cast<double>(call.n);
    double total = 1.0, host_ns = 0.0;
    const auto add_axis = [&](uint64_t length, double factor) {
        total *= static_cast<double>(length);
        host_ns += points * host_ns_per_point(length) * factor;
    };
    const double precision_factor = is_double ? host_double_factor : 1.0;
    if (call.last_axis) {
        const double kind_factor = call.transform == Transform::r2c ? host_r2c_factor
                                   : call.transform == Transform::c2r || !array::is_complex(dtype) ? host_c2r_factor : 1.0;
        add_axis(call.n, precision_factor * kind_factor);
    }
    for (const uint32_t axis : call.inner) add_axis(shape.dims[axis], precision_factor);
    switch (options->norm) {
    case SM_FFT_NORM_ORTHO: call.scale = 1.0 / std::sqrt(total); break;
    case SM_FFT_NORM_FORWARD: call.scale = call.inverse ? 1.0 : 1.0 / total; break;
    default: call.scale = call.inverse ? 1.0 / total : 1.0; break;
    }
    call.points = points;
    call.host_ns = host_ns;
    call.host_threads = static_cast<double>(std::max<uint32_t>(options->host_threads, 1));
    call.asked_threads = options->asked_threads ? static_cast<double>(options->asked_threads) : call.host_threads;
    return call;
}

// The call for the streamed engine (stream_plan.hpp), which takes everything
// but odd real lengths and lengths with large prime factors. Under strict
// precision it repeats the older engine's arithmetic.
stream::Request streamed_request(const Call& call, bool strict = false) {
    stream::Request request;
    request.transform = call.transform;
    request.inverse = call.inverse;
    request.wide = array::is_double(call.in_dtype);
    request.packed = call.transform == Transform::r2c || array::is_complex(call.in_dtype);
    request.outer.assign(call.in_shape.dims, call.in_shape.dims + call.in_shape.ndim - 1);
    for (const uint32_t axis : call.inner) request.axes |= 1u << axis;
    request.last = call.last_axis;
    request.n = call.n;
    request.exact = strict;
    return request;
}

// Pocketfft's work for a length against a smooth one's, by its own count: a factor
// takes as many operations per point, or the whole length goes by a convolution.
double roughness(uint64_t length) {
    const double log2n = std::log2(static_cast<double>(std::max<uint64_t>(length, 2)));
    double work = 0.0;
    const auto count = [&](uint64_t factor) { work += (factor > 5 ? 1.1 : 1.0) * static_cast<double>(factor); };
    for (uint64_t factor = 2; factor * factor <= length; ++factor) {
        for (; length % factor == 0; length /= factor) count(factor);
    }
    if (length > 1) count(length);
    return std::max(1.0, std::min(work, 12.0 * (log2n + 1.0)) / (2.0 * log2n));
}

// What a call takes SciPy and the GPU (see above).
router::Times expected_times(const Call& call, double threads) {
    const bool wide = array::is_double(call.in_dtype), complex = call.transform == Transform::c2c;
    const double points = call.points;
    const double start = points < host_start_points ? 0.0 : host_start_ns;
    const auto scipy = [&](uint64_t length, bool last) {
        const bool real = last && !(complex && array::is_complex(call.in_dtype));
        double alone = points * host_ns_per_point(length) * (wide ? host_double_factor : 1.0);
        alone *= 1.0 + (real ? 0.55 : 0.35) * (roughness(length) - 1.0);
        if (real) alone *= call.transform == Transform::r2c ? host_r2c_factor : host_c2r_factor;
        if (!last && !complex) alone *= 0.5; // half a spectrum
        if (call.in_shape.ndim == 1) {
            const double lanes = complex ? std::log2(static_cast<double>(length)) - 15.0 : 1.0;
            const double slope = complex ? 0.85 : call.transform == Transform::r2c ? 0.5 : 0.6;
            return start + alone * slope / std::max(1.0, std::min(threads, lanes));
        }
        const double lanes = std::max(1.0, std::min(threads, points / static_cast<double>(length)));
        const double crowded = last ? 1.6 : 3.0;
        return std::min(alone, start + alone / lanes * (1.0 + (crowded - 1.0) * std::min(1.0, (lanes - 1.0) / 7.0)));
    };
    router::Times times;
    if (call.last_axis) times.cpu += scipy(call.n, true);
    for (const uint32_t axis : call.inner) times.cpu += scipy(call.in_shape.dims[axis], false);

    const double more = static_cast<double>(call.inner.size()) - (call.last_axis ? 0.0 : 1.0);
    double each = (complex ? (wide ? 0.17 : 0.09) : (wide ? 0.085 : 0.053)) + 0.022 * more;
    if (!call.last_axis) each += 0.02;
    if (call.in_shape.ndim == 1) each += 0.08;
    times.gpu = streamed_fixed_ns + (wide ? 30e3 : 0.0) + points * each;
    // Whether the engine covers a call takes a while to tell.
    if (times.gpu * router::gpu_advantage < times.cpu && !stream::covers(streamed_request(call)))
        times.gpu = streamed_fixed_ns + points * ((complex ? (wide ? 0.42 : 0.2) : (wide ? 0.28 : 0.16)) + 0.04 * more);
    return times;
}

array::Shape checked_shape(uint32_t dtype, uint32_t ndim, const uint64_t* shape) {
    const uint64_t width = array::dtype_size(dtype);
    if (ndim < 1 || ndim > SM_MAX_NDIM || !shape) throw Error(SM_EINVAL, "array rank must be 1 to 8");
    array::Shape result;
    result.ndim = ndim;
    result.elements = 1;
    for (uint32_t axis = 0; axis < ndim; ++axis) {
        result.dims[axis] = shape[axis];
        if (sm_checked_mul(result.elements, shape[axis], &result.elements) != SM_OK)
            throw Error(SM_EOVERFLOW, "array element count overflows");
    }
    uint64_t bytes = 0;
    if (sm_checked_mul(result.elements, width, &bytes) != SM_OK)
        throw Error(SM_EOVERFLOW, "array byte size overflows");
    return result;
}

#if defined(SM_ENABLE_METAL)
// The plans of one call, in execution order, and what the host does around them.
struct Staged {
    std::vector<Stage> stages;
    std::vector<uint32_t> stage_axes;
    bool device_real = false;          // slot 0 of the first stage holds float rows
    uint64_t device_row = 0;           // points per row the host loads
    Load load = Load::direct;
    bool clear_dc_imag = false;
    bool clear_hermitian_imag = false;
    uint64_t result_row = 0;           // points per row in the last stage's result
    Store store = Store::direct;
    double applied = 1.0;              // factor the kernels apply by themselves
    std::string description;
};

void refresh_staged_metadata(const Call& call, Staged& staged, bool with_description) {
    const std::shared_ptr<const Plan> last =
        call.last_axis ? (call.inverse ? staged.stages.back().plan : staged.stages.front().plan)
                       : std::shared_ptr<const Plan>{};
    staged.device_real = last && last->input_real;
    staged.device_row = last ? last->input_row : call.have;
    staged.result_row = last ? last->result_row : call.have;
    staged.load = last ? last->load : Load::direct;
    staged.store = last ? last->store : Store::direct;
    staged.clear_dc_imag = last && last->clear_dc_imag;
    staged.clear_hermitian_imag = last && last->clear_hermitian_imag;
    staged.applied = 1.0;
    for (const Stage& each : staged.stages) {
        if (each.plan->divides_by_n) staged.applied /= static_cast<double>(each.plan->request.n);
    }
    staged.description.clear();
    if (with_description) {
        for (size_t i = 0; i < staged.stages.size(); ++i) {
            if (i) staged.description += "; ";
            staged.description += "axis " + std::to_string(staged.stage_axes[i]) + ": " + staged.stages[i].plan->name;
        }
    }
}

Staged stage_with_last(const Call& call, std::shared_ptr<const Plan> last, const Limits& limits,
                       bool with_description = true) {
    Staged staged;
    if (last && last->clear_dc_imag && !call.inner.empty())
        throw Error(SM_ENOTSUP, "the Bluestein inverse real FFT is not available together with other axes");
    // Row length of the device array while the inner axes are transformed:
    // after the last axis for a forward transform, before it for an inverse.
    const uint64_t before = last ? last->input_row : call.have;
    const uint64_t after = last ? last->result_row : call.have;
    const uint64_t inner_row = call.inverse ? before : after;

    std::vector<Stage> inner;
    std::vector<uint32_t> inner_axes;
    for (auto axis = call.inner.rbegin(); axis != call.inner.rend(); ++axis) {
        Request request;
        request.transform = Transform::c2c;
        request.inverse = call.inverse;
        request.n = call.in_shape.dims[*axis];
        request.count = 1;
        request.tail = inner_row;
        for (uint32_t other = 0; other < *axis; ++other) request.count *= call.in_shape.dims[other];
        for (uint32_t other = *axis + 1; other + 1 < call.in_shape.ndim; ++other) {
            if (sm_checked_mul(request.tail, call.in_shape.dims[other], &request.tail) != SM_OK)
                throw Error(SM_ENOTSUP, "the FFT exceeds the kernels' 32-bit indexing");
        }
        if (request.n == 1) continue;  // a one-point transform is the identity
        Planned planned = plan(request, limits);
        if (!planned.plan)
            throw Error(SM_ENOTSUP, "no GPU plan for an FFT of length " + std::to_string(request.n) + " along axis " +
                                        std::to_string(*axis) + ": " + planned.reason);
        inner.push_back({std::move(planned.plan), request.count});
        inner_axes.push_back(*axis);
    }

    // Forward transforms take the last axis first (a real input becomes complex
    // there); inverses take it last.
    const uint32_t last_axis_idx = call.in_shape.ndim - 1;
    if (last && !call.inverse) {
        staged.stages.push_back({last, call.rows});
        staged.stage_axes.push_back(last_axis_idx);
    }
    staged.stages.insert(staged.stages.end(), inner.begin(), inner.end());
    staged.stage_axes.insert(staged.stage_axes.end(), inner_axes.begin(), inner_axes.end());
    if (last && call.inverse) {
        staged.stages.push_back({last, call.rows});
        staged.stage_axes.push_back(last_axis_idx);
    }
    if (staged.stages.empty()) throw Error(SM_ENOTSUP, "a one-point FFT is a copy");
    refresh_staged_metadata(call, staged, with_description);
    return staged;
}

Staged stage(const Call& call, const Limits& limits, bool with_description = true) {
    std::shared_ptr<const Plan> last;
    if (call.last_axis) {
        Request request;
        request.transform = call.transform;
        request.inverse = call.inverse;
        request.n = call.n;
        request.count = call.rows;
        Planned planned = plan(request, limits);
        if (!planned.plan) throw Error(SM_ENOTSUP, "no GPU plan for an FFT of length " + std::to_string(call.n) + ": " + planned.reason);
        last = std::move(planned.plan);
    }
    return stage_with_last(call, std::move(last), limits, with_description);
}

// Runs f(lane, row, begin, end) over the points [begin, end) of every row,
// on the performance cores: whole rows per lane for a batch, and the points
// of each row split between lanes when the rows are few and long.
constexpr uint64_t lane_points = uint64_t{1} << 17;
template<class Function> void for_row_spans(uint64_t rows, uint64_t row_points, Function&& f) {
    if (rows == 0 || row_points == 0) return;
    if (rows >= parallel::hardware_lanes() || row_points <= lane_points) {
        const uint64_t rows_per_lane = std::max<uint64_t>(1, lane_points / row_points);
        parallel::parallel_for(rows, rows_per_lane, [&](unsigned lane, uint64_t begin, uint64_t end) {
            for (uint64_t row = begin; row < end; ++row) f(lane, row, uint64_t{0}, row_points);
        });
    } else {
        for (uint64_t row = 0; row < rows; ++row)
            parallel::parallel_for(row_points, lane_points, [&](unsigned lane, uint64_t begin, uint64_t end) { f(lane, row, begin, end); });
    }
}

// The largest magnitude among `count` scalars, as its bit pattern: for
// non-negative IEEE doubles the integer order is the numeric order, with
// infinity and NaN above every finite value, and integer maxima vectorise.
uint64_t magnitude_bits(const double* values, uint64_t count) {
    uint64_t peak = 0;
    for (uint64_t i = 0; i < count; ++i) {
        uint64_t bits;
        std::memcpy(&bits, values + i, sizeof(bits));
        peak = std::max(peak, bits & 0x7FFFFFFFFFFFFFFFull);
    }
    return peak;
}
constexpr uint64_t load_block = 2048;  // points

// Fills the device rows from the caller's: the first `used` points of each
// row converted to single precision (a real point becomes a complex one when
// the device rows are complex), zeros beyond. Load::half_spectrum doubles the
// interior points of a one-sided spectrum of the n-point transform. Returns
// the largest magnitude loaded (bit pattern, double-precision sources only).
template<class Source>
uint64_t load_rows(const Source* __restrict__ source, bool source_complex, float* __restrict__ device,
                   bool device_complex, uint64_t rows, uint64_t have, uint64_t used, uint64_t device_row,
                   Load load, uint64_t n, bool clear_dc_imag, bool clear_hermitian_imag) {
    const uint64_t in_step = source_complex ? 2 : 1, out_step = device_complex ? 2 : 1;
    struct alignas(64) LanePeak {
        uint64_t bits = 0;
    };
    LanePeak peaks[parallel::max_lanes] = {};
    for_row_spans(rows, device_row, [&](unsigned lane, uint64_t row, uint64_t begin, uint64_t end) {
        const Source* __restrict__ in = source + row * have * in_step;
        float* __restrict__ out = device + row * device_row * out_step;
        const uint64_t stop = std::min(end, used);  // points [begin, stop) come from the caller
        if constexpr (std::is_same_v<Source, float>) {
            (void)lane;
            if (begin < stop) {
                if (source_complex == device_complex) {
                    std::memcpy(out + begin * out_step, in + begin * in_step,
                                (stop - begin) * out_step * sizeof(float));
                } else {
                    for (uint64_t i = begin; i < stop; ++i) {
                        out[2 * i] = in[i];
                        out[2 * i + 1] = 0.0f;
                    }
                }
            }
        } else {
            // In blocks that stay in the first-level cache between the magnitude
            // scan and the conversion.
            for (uint64_t from = begin; from < stop; from += load_block) {
                const uint64_t to = std::min(stop, from + load_block);
                peaks[lane].bits = std::max(peaks[lane].bits, magnitude_bits(in + from * in_step, (to - from) * in_step));
                if (source_complex == device_complex) {
                    for (uint64_t i = from * out_step; i < to * out_step; ++i) out[i] = static_cast<float>(in[i]);
                } else {
                    for (uint64_t i = from; i < to; ++i) {
                        out[2 * i] = static_cast<float>(in[i]);
                        out[2 * i + 1] = 0.0f;
                    }
                }
            }
        }
        if (begin < stop) {
            if (load == Load::half_spectrum) {
                // x = Re(ifft(y)) with y = X[0], 2 X[k] for 0 < k < n/2, X[n/2], 0, ...
                for (uint64_t k = std::max<uint64_t>(begin, 1); k < stop && 2 * k < n; ++k) {
                    out[2 * k] *= 2.0f;
                    out[2 * k + 1] *= 2.0f;
                }
            }
            if ((clear_dc_imag || clear_hermitian_imag) && begin == 0) out[1] = 0.0f;
            if (clear_hermitian_imag && (n % 2 == 0)) {
                const uint64_t nyq = n / 2;
                if (nyq >= begin && nyq < stop) out[2 * nyq + 1] = 0.0f;
            }
        }
        const uint64_t pad = std::max(begin, used);
        if (pad < end) std::memset(out + pad * out_step, 0, (end - pad) * out_step * sizeof(float));
    });
    uint64_t peak = 0;
    for (const LanePeak& lp : peaks) peak = std::max(peak, lp.bits);
    return peak;
}

// Writes the caller's rows from the device result: the leading points of each
// device row (their real parts for Store::real_part), scaled, in the caller's
// precision.
template<class Target>
void store_rows(const float* __restrict__ device, uint64_t device_row, Target* __restrict__ target,
                uint64_t target_row, uint64_t rows, bool complex, Store store, double scale) {
    const uint64_t in_step = store == Store::real_part || complex ? 2 : 1;
    const uint64_t out_step = complex ? 2 : 1;
    for_row_spans(rows, target_row, [&](unsigned, uint64_t row, uint64_t begin, uint64_t end) {
        const float* __restrict__ in = device + row * device_row * in_step;
        Target* __restrict__ out = target + row * target_row * out_step;
        if (store == Store::real_part) {
            if (scale == 1.0) {
                for (uint64_t i = begin; i < end; ++i) out[i] = static_cast<Target>(in[2 * i]);
            } else {
                for (uint64_t i = begin; i < end; ++i)
                    out[i] = static_cast<Target>(static_cast<double>(in[2 * i]) * scale);
            }
        } else if (scale == 1.0) {
            if constexpr (std::is_same_v<Target, float>) {
                if (begin < end) {
                    std::memcpy(out + begin * out_step, in + begin * out_step,
                                (end - begin) * out_step * sizeof(float));
                }
            } else {
                for (uint64_t i = begin * out_step; i < end * out_step; ++i) out[i] = static_cast<double>(in[i]);
            }
        } else {
            for (uint64_t i = begin * out_step; i < end * out_step; ++i)
                out[i] = static_cast<Target>(static_cast<double>(in[i]) * scale);
        }
    });
}

// Magnitudes a double-precision input may have for single precision to carry
// its transform: sums over up to 2^31 points must stay finite (float32 ends at
// 2^128), and what underflows (below 2^-149) must stay negligible against the
// largest value. Anything else, infinities and NaNs included, is SciPy's.
constexpr double narrow_ceiling = 0x1p96;
constexpr double narrow_floor = 0x1p-100;
// The ceiling for a transform whose values can grow by up to max_gain.
double narrow_limit(double max_gain) { return std::min(narrow_ceiling, 0x1p124 / std::max(max_gain, 1.0)); }

uint64_t checked_slot_bytes(uint64_t slot_scalars, uint64_t count, uint64_t tail_scalars = 0) {
    uint64_t scalars = 0;
    if (sm_checked_mul(slot_scalars, count, &scalars) != SM_OK ||
        sm_checked_add(scalars, tail_scalars, &scalars) != SM_OK)
        throw Error(SM_EOVERFLOW, "FFT device buffer byte size overflows");
    uint64_t bytes = 0;
    if (sm_checked_mul(scalars, sizeof(float), &bytes) != SM_OK)
        throw Error(SM_EOVERFLOW, "FFT device buffer byte size overflows");
    return bytes;
}

BufferPtr load(sm_context* context, const sm_array& input, const Call& call, const Staged& staged,
               Profile* profile = nullptr) {
    using Clock = std::chrono::steady_clock;
    const auto elapsed_ns = [](Clock::time_point start, Clock::time_point end) -> uint64_t {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
    };
    const Stage& first = staged.stages.front();
    const uint64_t slot0_bytes = checked_slot_bytes(first.plan->slots[0], first.count);
    const uint64_t bytes = checked_slot_bytes(first.plan->slots[0], first.count, first.plan->input_tail_scalars);
    Clock::time_point t0;
    if (profile) t0 = Clock::now();
    BufferPtr buffer = array::allocate(context, bytes);
    Clock::time_point t1;
    if (profile) {
        t1 = Clock::now();
        profile->alloc_in_ns = elapsed_ns(t0, t1);
        profile->narrowed = array::is_double(call.in_dtype);
    }
    auto* device = reinterpret_cast<float*>(mutable_data(buffer.get()));
    const bool source_complex = array::is_complex(call.in_dtype);
    const bool device_complex = !staged.device_real;
    const uint64_t used = std::min(call.have, call.need);
    uint64_t row_bytes = 0;
    if (sm_checked_mul(call.rows, staged.device_row, &row_bytes) != SM_OK ||
        sm_checked_mul(row_bytes, (device_complex ? 2 : 1) * sizeof(float), &row_bytes) != SM_OK ||
        row_bytes > slot0_bytes)
        throw Error(SM_EBACKEND, "FFT input slot is smaller than the rows it holds");
    const bool host_clear_hermitian = staged.clear_hermitian_imag && staged.stages.size() == 1;
    // Slack beyond the rows (a real input slot sized for the spectrum that
    // replaces it) is written by the last pass before anything reads it.
    if (!array::is_double(call.in_dtype) && source_complex == device_complex && call.have == staged.device_row &&
        used == staged.device_row && staged.load == Load::direct && !staged.clear_dc_imag && !host_clear_hermitian) {
        array::convert(input.data, call.in_dtype, device, call.in_dtype, call.rows * call.have);
    } else if (array::is_double(call.in_dtype)) {
        const uint64_t peak_bits = load_rows(static_cast<const double*>(input.data), source_complex, device, device_complex,
                                             call.rows, call.have, used, staged.device_row, staged.load, call.n,
                                             staged.clear_dc_imag, host_clear_hermitian);
        double peak;
        std::memcpy(&peak, &peak_bits, sizeof(peak));
        double max_gain = 1.0;
        for (const Stage& each : staged.stages) {
            const double n_val = static_cast<double>(each.plan->request.n);
            const Kernel k = each.plan->steps.empty() ? Kernel::stockham : each.plan->steps[0].kind;
            if (k == Kernel::bluestein) max_gain *= 4.0 * n_val * n_val;
            else if (k == Kernel::rader) max_gain *= 2.0 * n_val * n_val;
            else max_gain *= n_val;
        }
        const double ceiling = narrow_limit(max_gain);
        if (!(peak <= ceiling) || (peak != 0.0 && peak < narrow_floor)) {
            if (profile) profile->copy_in_ns = elapsed_ns(t1, Clock::now());
            throw Error(SM_ENOTSUP, "the input's magnitudes do not fit single precision; SciPy's FFT is used");
        }
    } else {
        load_rows(static_cast<const float*>(input.data), source_complex, device, device_complex, call.rows, call.have,
                  used, staged.device_row, staged.load, call.n, staged.clear_dc_imag, host_clear_hermitian);
    }
    if (bytes > slot0_bytes) {
        std::memset(reinterpret_cast<uint8_t*>(device) + slot0_bytes, 0, static_cast<size_t>(bytes - slot0_bytes));
    }
    if (profile) profile->copy_in_ns = elapsed_ns(t1, Clock::now());
    return buffer;
}

// The plans of a call that this device's pipelines can run: stages the call
// and replaces any plan whose threadgroups its pipeline does not hold, until
// all fit. SM_ENOTSUP when a length is left without a plan. Builds the
// pipelines, so it is also what preparing a transform ahead of time means.
Staged fit(const Call& call, const Limits& limits, Profile* profile = nullptr, bool with_description = true) {
    using Clock = std::chrono::steady_clock;
    const auto elapsed_ns = [](Clock::time_point start, Clock::time_point end) -> uint64_t {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
    };
    Clock::time_point t0;
    if (profile) t0 = Clock::now();
    Staged staged = stage(call, limits, with_description);
    if (profile) profile->stage_ns += elapsed_ns(t0, Clock::now());
    std::vector<int32_t> ceilings(staged.stages.size(), limits.group_threads);
    constexpr uint32_t max_replan_iters = 64;
    for (uint32_t iter = 0; iter < max_replan_iters; ++iter) {
        Refusal refusal;
        Clock::time_point tr;
        if (profile) tr = Clock::now();
        const bool is_refused = refused(staged.stages, refusal);
        if (profile) profile->refused_ns += elapsed_ns(tr, Clock::now());
        if (!is_refused) return staged;
        const size_t idx = refusal.stage;
        const int32_t next_ceiling = refusal.granted < ceilings[idx] ? refusal.granted : ceilings[idx] / 2;
        ceilings[idx] = next_ceiling;
        Clock::time_point tp;
        if (profile) tp = Clock::now();
        const Stage& stage_refused = staged.stages[idx];
        Request request = stage_refused.plan->request;
        request.count = stage_refused.count;
        Planned replacement = replan(request, limits, next_ceiling);
        if (profile) {
            profile->replan_ns += elapsed_ns(tp, Clock::now());
            ++profile->replan_iters;
        }
        if (!replacement.plan) {
            throw Error(SM_ENOTSUP, "no GPU plan for an FFT of length " + std::to_string(request.n) + ": " +
                                        replacement.reason);
        }
        Clock::time_point ts;
        if (profile) ts = Clock::now();
        const bool is_last =
            call.last_axis && ((!call.inverse && idx == 0) || (call.inverse && idx + 1 == staged.stages.size()));
        if (is_last) {
            if (replacement.plan->clear_dc_imag && !call.inner.empty())
                throw Error(SM_ENOTSUP, "the Bluestein inverse real FFT is not available together with other axes");
            const uint64_t old_inner_row =
                call.inverse ? stage_refused.plan->input_row : stage_refused.plan->result_row;
            const uint64_t new_inner_row =
                call.inverse ? replacement.plan->input_row : replacement.plan->result_row;
            if (old_inner_row != new_inner_row && !call.inner.empty()) {
                staged = stage_with_last(call, std::move(replacement.plan), limits, with_description);
                ceilings.assign(staged.stages.size(), limits.group_threads);
                const size_t new_last_idx = call.inverse ? staged.stages.size() - 1 : 0;
                ceilings[new_last_idx] = next_ceiling;
            } else {
                staged.stages[idx].plan = std::move(replacement.plan);
                staged.stages[idx].resolved.reset();
                refresh_staged_metadata(call, staged, with_description);
            }
        } else {
            staged.stages[idx].plan = std::move(replacement.plan);
            staged.stages[idx].resolved.reset();
            refresh_staged_metadata(call, staged, with_description);
        }
        if (profile) profile->stage_ns += elapsed_ns(ts, Clock::now());
    }
    throw Error(SM_ENOTSUP, "could not fit FFT plan to device threadgroup limits");
}

// What the older engine computes for the call, for the streamed one to repeat:
// its plans on this device. None unless every length is a power of two.
stream::Exact older_passes(const Call& call, const Limits& limits) {
    static constexpr uint32_t radix_of[9] = {13, 11, 8, 7, 6, 5, 4, 3, 2}; // Constants::stockham
    const auto power_of_two = [](uint64_t n) { return (n & (n - 1)) == 0; };
    if (call.last_axis && !power_of_two(call.n)) return {};
    for (const uint32_t axis : call.inner) {
        if (!power_of_two(call.in_shape.dims[axis])) return {};
    }
    const Staged staged = fit(call, limits, nullptr, false);
    stream::Exact result;
    for (size_t i = 0; i < staged.stages.size(); ++i) {
        const Plan& plan = *staged.stages[i].plan;
        stream::ExactAxis axis;
        axis.axis = staged.stage_axes[i];
        axis.length = plan.request.n;
        axis.divides = plan.divides_by_n;
        axis.takes_scale = plan.takes_scale;
        for (const Step& step : plan.steps) {
            stream::ExactPass pass;
            pass.cut = step.kind == Kernel::four_step ? SM_FFT_CUT_FOUR_STEP : SM_FFT_CUT_STRIDED;
            for (size_t radix = 9; radix-- > 0;)
                pass.radices.insert(pass.radices.end(), static_cast<size_t>(step.constants.stockham[radix]), radix_of[radix]);
            axis.passes.push_back(std::move(pass));
        }
        result.push_back(std::move(axis));
    }
    return result;
}

// For one complex64 row at these lengths, direct publication by the staged
// kernels beats streaming on the M1 Ultra. Larger rows benefit from streaming.
bool prefer_staged(const Call& call) {
    return call.in_shape.ndim == 1 && call.transform == Transform::c2c && call.in_dtype == SM_COMPLEX64 &&
           call.have == call.n && (call.n == (1u << 17) || call.n == (1u << 18));
}

std::shared_ptr<const stream::Program> streamed_program(const Call& call, const Limits& limits, bool strict) {
    if (prefer_staged(call)) return nullptr;
    return stream::program(streamed_request(call, strict), limits, nullptr, [&] { return older_passes(call, limits); });
}

BufferPtr transform_streamed(sm_context* context, const sm_array& input, const Call& call, const stream::Program& program,
                             Profile* profile) {
    stream::Source source;
    source.data = input.data;
    source.wide = array::is_double(call.in_dtype);
    source.complex_points = call.transform == Transform::r2c || array::is_complex(call.in_dtype);
    const uint64_t scalars = array::is_complex(call.in_dtype) ? 2 : 1;
    source.have = call.have * scalars;
    source.used = std::min(call.have, call.need) * scalars;
    double max_gain = call.last_axis ? static_cast<double>(call.n) : 1.0;
    for (const uint32_t axis : call.inner) max_gain *= static_cast<double>(call.in_shape.dims[axis]);
    return stream::run(context, program, source, call.scale, narrow_floor, narrow_limit(max_gain), profile);
}

BufferPtr transform(sm_context* context, const sm_array& input, const Call& call, const Limits& limits, bool strict,
                    Profile* profile = nullptr) {
    if (const auto program = streamed_program(call, limits, strict)) return transform_streamed(context, input, call, *program, profile);
    using Clock = std::chrono::steady_clock;
    const auto elapsed_ns = [](Clock::time_point start, Clock::time_point end) -> uint64_t {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
    };
    const Staged staged = fit(call, limits, profile, false);
    // Validate 32-bit dispatch limits on every stage before allocating input buffers.
    {
        std::vector<Dispatch> dispatches;
        std::string reason;
        for (const Stage& each : staged.stages) {
            if (!instantiate(*each.plan, each.count, dispatches, reason))
                throw Error(SM_ENOTSUP, reason);
        }
    }
    const uint64_t out_row = call.out_shape.dims[call.out_shape.ndim - 1];
    const bool out_complex = array::is_complex(call.out_dtype);
    uint64_t out_bytes = 0;
    if (sm_checked_mul(call.out_shape.elements, array::dtype_size(call.out_dtype), &out_bytes) != SM_OK)
        throw Error(SM_EOVERFLOW, "FFT output byte size overflows");
    const double remaining = call.scale / staged.applied;

    // A single-precision result that needs no cropping is the device buffer
    // itself, scaled on the device. Everything else is written by the host in
    // one pass over the performance cores that crops, scales and widens.
    // (Widening on the device in a last pass was measured and is not faster:
    // 2.1 ms against 1.9 ms for 2^24 complex points on an M1 Ultra.)
    const bool publish_device = !array::is_double(call.out_dtype) && staged.store == Store::direct;
    BufferPtr result = run(context, staged.stages, load(context, input, call, staged, profile),
                           publish_device ? static_cast<float>(remaining) : 1.0f, profile);
    if (publish_device) {
        if (buffer_size(result.get(), context) != out_bytes)
            throw Error(SM_EBACKEND, "FFT result buffer does not match the result's size");
        return result;
    }
    Clock::time_point tw0;
    if (profile) tw0 = Clock::now();
    const auto* source = reinterpret_cast<const float*>(read(result.get(), context).data);
    BufferPtr output = array::allocate(context, out_bytes);
    uint8_t* target = mutable_data(output.get());
    Clock::time_point tw1;
    if (profile) {
        tw1 = Clock::now();
        profile->widen_alloc_ns = elapsed_ns(tw0, tw1);
    }
    if (array::is_double(call.out_dtype)) {
        store_rows(source, staged.result_row, reinterpret_cast<double*>(target), out_row, call.rows, out_complex,
                   staged.store, remaining);
    } else {
        store_rows(source, staged.result_row, reinterpret_cast<float*>(target), out_row, call.rows, out_complex,
                   staged.store, remaining);
    }
    if (profile) profile->widen_store_ns = elapsed_ns(tw1, Clock::now());
    return output;
}

// Bytes the run holds at once: every device buffer plus a separate host result.
uint64_t footprint(const Call& call, const Staged& staged) {
    std::vector<uint64_t> idle;
    uint64_t carried = checked_slot_bytes(staged.stages.front().plan->slots[0], staged.stages.front().count,
                                          staged.stages.front().plan->input_tail_scalars);
    uint64_t total = carried;
    for (const Stage& each : staged.stages) {
        std::vector<uint64_t> slots(each.plan->slots.size(), 0);
        slots[0] = carried;
        for (size_t slot = 1; slot < each.plan->slots.size(); ++slot) {
            const uint64_t bytes = checked_slot_bytes(each.plan->slots[slot], each.count);
            const auto reuse = std::find(idle.begin(), idle.end(), bytes);
            if (reuse != idle.end()) idle.erase(reuse);
            else total += bytes;
            slots[slot] = bytes;
        }
        for (const auto& table : each.plan->tables) {
            total += table->size();
        }
        const uint8_t next_carried = each.plan->result_slot;
        carried = slots[next_carried];
        for (size_t slot = 0; slot < slots.size(); ++slot) {
            if (slot != next_carried) idle.push_back(slots[slot]);
        }
    }
    if (array::is_double(call.out_dtype) || staged.store != Store::direct) {
        uint64_t out_bytes = 0;
        if (sm_checked_mul(call.out_shape.elements, array::dtype_size(call.out_dtype), &out_bytes) != SM_OK)
            throw Error(SM_EOVERFLOW, "FFT output byte size overflows");
        total += out_bytes;
    }
    return total;
}

// sm_fft_plan for the plans of the older engine.
void describe_staged(const Call& call, const Limits& limits, bool prepare, sm_fft_plan_info& result, std::string& description) {
    // Preparing builds the pipelines and so finds the plans that fit them;
    // otherwise the plans are the planner's for this device's limits.
    const Staged staged = prepare ? fit(call, limits) : stage(call, limits);
    std::vector<Dispatch> dispatches;
    for (size_t idx = 0; idx < staged.stages.size(); ++idx) {
        const Stage& each = staged.stages[idx];
        std::string reason;
        if (!instantiate(*each.plan, each.count, dispatches, reason)) throw Error(SM_ENOTSUP, reason);
        if (idx > 0 && each.plan->clear_hermitian_imag) ++result.passes;
        result.passes += static_cast<uint32_t>(each.plan->steps.size());
    }
    const bool publish_device = !array::is_double(call.out_dtype) && staged.store == Store::direct;
    const float device_scale = publish_device ? static_cast<float>(call.scale / staged.applied) : 1.0f;
    if (device_scale != 1.0f) {
        const bool amplifies = std::fabs(device_scale) > 1.0f;
        bool later_divides = false;
        bool fused = false;
        for (size_t i = staged.stages.size(); i-- > 0;) {
            if (staged.stages[i].plan->takes_scale && !(amplifies && later_divides)) {
                fused = true;
                break;
            }
            if (staged.stages[i].plan->divides_by_n) later_divides = true;
        }
        if (!fused) ++result.passes;
    }
    if (prepare) detail::fft::prepare(staged.stages);
    result.device_bytes = footprint(call, staged);
    description = staged.description;
}
#endif

// Routes a checked call: the decision, or SM_ENOTSUP when it stays on the CPU.
router::Decision route(sm_context* context, const Call& call, const sm_route_options& options) {
    const auto by_saving = [&] {
        const double device = call.points * (array::is_double(call.in_dtype) ? device_ns_per_point_double : device_ns_per_point);
        const double saved = std::clamp(call.host_ns / call.asked_threads - required_advantage * device, 0.0, 1.8e19);
        return router::decide(context, family, options, call.in_dtype, static_cast<uint64_t>(saved));
    };
    router::Decision decision = by_saving();
    if (options.precision != SM_PRECISION_STRICT && options.execution == SM_EXECUTION_AUTO) {
        router::Times times = expected_times(call, call.host_threads);
        if (decision.engine == SM_EXECUTION_GPU) {
            if (!array::is_double(call.in_dtype)) times.gpu /= takeover_advantage * router::gpu_advantage;
            decision = router::decide(context, times, options, call.in_dtype);
        } else if (!array::is_double(call.in_dtype) && stream::covers(streamed_request(call))) {
            decision = router::decide(context, times, options, call.in_dtype);
        }
    }
    if (decision.engine != SM_EXECUTION_GPU) {
        if (options.execution == SM_EXECUTION_CPU)
            throw Error(SM_ENOTSUP, "there is no native CPU FFT; SciPy's is used");
        if (array::is_double(call.in_dtype) && options.precision == SM_PRECISION_STRICT)
            throw Error(SM_ENOTSUP, "strict precision keeps double-precision FFTs on the CPU, where SciPy's is used");
#if !defined(SM_ENABLE_METAL)
        throw Error(SM_ENOTSUP, "this build has no GPU engine and there is no native CPU FFT");
#else
        if (storage_kind(context) != SM_BUFFER_METAL)
            throw Error(SM_ENOTSUP, "GPU execution needs a Metal-storage context; SciPy's FFT is used");
        throw Error(SM_ENOTSUP, "the FFT is below the GPU crossover; SciPy's is used");
#endif
    }
    return decision;
}
} // namespace
} // namespace sm::detail::fft

using sm::detail::Error;
namespace array = sm::detail::array;
namespace fft = sm::detail::fft;

#if defined(SM_ENABLE_METAL)
struct ProfileGuard {
    using Clock = std::chrono::steady_clock;
    bool active = false;
    fft::Profile data;
    Clock::time_point entry;
    const sm_array* input = nullptr;
    const sm_fft_options* options = nullptr;
    sm_status status = SM_OK;

    ProfileGuard(const sm_array* in, const sm_fft_options* opts) noexcept
        : active(fft::profile_enabled()), input(in), options(opts) {
        if (active) entry = Clock::now();
    }
    ~ProfileGuard() noexcept {
        if (!active) return;
        data.total_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - entry).count());

        char shape_buf[128] = "null";
        const char* dtype_str = "?";
        if (input && input->struct_size == sizeof(sm_array)) {
            switch (input->dtype) {
            case SM_FLOAT32: dtype_str = "f32"; break;
            case SM_FLOAT64: dtype_str = "f64"; break;
            case SM_COMPLEX64: dtype_str = "c64"; break;
            case SM_COMPLEX128: dtype_str = "c128"; break;
            default: dtype_str = "?"; break;
            }
            if (input->ndim >= 1 && input->ndim <= SM_MAX_NDIM) {
                size_t pos = 0;
                for (uint32_t i = 0; i < input->ndim && pos + 1 < sizeof(shape_buf); ++i) {
                    const int w = std::snprintf(shape_buf + pos, sizeof(shape_buf) - pos, "%s%llu",
                                                i == 0 ? "" : "x", static_cast<unsigned long long>(input->shape[i]));
                    if (w <= 0) break;
                    pos += static_cast<size_t>(w) < sizeof(shape_buf) - pos ? static_cast<size_t>(w)
                                                                            : sizeof(shape_buf) - pos - 1;
                }
            } else {
                std::snprintf(shape_buf, sizeof(shape_buf), "ndim=%u", input->ndim);
            }
        }
        const char* kind_str = "?";
        if (options && options->struct_size == sizeof(sm_fft_options)) {
            switch (options->kind) {
            case SM_FFT_FORWARD: kind_str = "fwd"; break;
            case SM_FFT_INVERSE: kind_str = "inv"; break;
            case SM_FFT_R2C: kind_str = "r2c"; break;
            case SM_FFT_C2R: kind_str = "c2r"; break;
            default: kind_str = "?"; break;
            }
        }
        const char* status_str = "?";
        switch (status) {
        case SM_OK: status_str = "OK"; break;
        case SM_EINVAL: status_str = "EINVAL"; break;
        case SM_ENOTSUP: status_str = "ENOTSUP"; break;
        case SM_EOVERFLOW: status_str = "EOVERFLOW"; break;
        case SM_EOOM: status_str = "EOOM"; break;
        case SM_ETIMEOUT: status_str = "ETIMEOUT"; break;
        case SM_EBACKEND: status_str = "EBACKEND"; break;
        case SM_ESTATE: status_str = "ESTATE"; break;
        }

        char buf[768];
        const int len = std::snprintf(
            buf, sizeof(buf),
            "sm_fft_profile shape=%s dtype=%s kind=%s status=%s narrowed=%d replan_iters=%u "
            "total_ns=%llu parse_route_ns=%llu stage_ns=%llu refused_ns=%llu replan_ns=%llu "
            "alloc_in_ns=%llu copy_in_ns=%llu alloc_scratch_ns=%llu encode_ns=%llu gpu_ns=%llu "
            "wait_overhead_ns=%llu widen_alloc_ns=%llu widen_store_ns=%llu publish_ns=%llu\n",
            shape_buf, dtype_str, kind_str, status_str, data.narrowed ? 1 : 0, data.replan_iters,
            static_cast<unsigned long long>(data.total_ns),
            static_cast<unsigned long long>(data.parse_route_ns),
            static_cast<unsigned long long>(data.stage_ns),
            static_cast<unsigned long long>(data.refused_ns),
            static_cast<unsigned long long>(data.replan_ns),
            static_cast<unsigned long long>(data.alloc_in_ns),
            static_cast<unsigned long long>(data.copy_in_ns),
            static_cast<unsigned long long>(data.alloc_scratch_ns),
            static_cast<unsigned long long>(data.encode_ns),
            static_cast<unsigned long long>(data.gpu_ns),
            static_cast<unsigned long long>(data.wait_overhead_ns),
            static_cast<unsigned long long>(data.widen_alloc_ns),
            static_cast<unsigned long long>(data.widen_store_ns),
            static_cast<unsigned long long>(data.publish_ns));
        if (len > 0) {
            const size_t n = static_cast<size_t>(len) < sizeof(buf) ? static_cast<size_t>(len) : sizeof(buf) - 1;
            buf[n - 1] = '\n';
            std::fwrite(buf, 1, n, stderr);
        }
    }
};
#endif

sm_status sm_fft_transform(sm_context* context, const sm_array* input, const sm_fft_options* options,
                           const sm_route_options* route_options, sm_array_result* out, sm_route_info* info) {
#if defined(SM_ENABLE_METAL)
    ProfileGuard profile(input, options);
    fft::Profile* const prof = profile.active ? &profile.data : nullptr;
    profile.status = sm::detail::api(context, [&] {
        using Clock = std::chrono::steady_clock;
        Clock::time_point t0;
        if (prof) t0 = Clock::now();
        if (!out) throw Error(SM_EINVAL, "null output");
        array::check_route_info(info);
        array::check_options(route_options);
        const array::Shape shape = array::checked_shape(input);
        const fft::Call call = fft::parse(input->dtype, shape, options);
        const sm::detail::router::Decision decision = fft::route(context, call, *route_options);
        if (prof) {
            prof->parse_route_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
        }
        const fft::Limits limits = fft::device_limits();
        sm::detail::GpuOperationScope operation(context, true);
        sm::detail::BufferPtr result;
        try {
            result = fft::transform(context, *input, call, limits, route_options->precision == SM_PRECISION_STRICT, prof);
        } catch (const Error& error) {
            // A drop-in must not fail where SciPy would not: without room for
            // the buffers the call is declined instead.
            if (error.status == SM_EOOM)
                throw Error(SM_ENOTSUP, std::string("the context's memory budget cannot hold the FFT's buffers: ") + error.what());
            throw;
        }
        Clock::time_point tp;
        if (prof) tp = Clock::now();
        operation.complete();
        array::publish(out, std::move(result), call.out_dtype, call.out_shape);
        array::report(info, decision.engine, decision.compute_dtype, "");
        if (prof) {
            prof->publish_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - tp).count());
        }
    });
    return profile.status;
#else
    return sm::detail::api(context, [&] {
        if (!out) throw Error(SM_EINVAL, "null output");
        array::check_route_info(info);
        array::check_options(route_options);
        const array::Shape shape = array::checked_shape(input);
        const fft::Call call = fft::parse(input->dtype, shape, options);
        const sm::detail::router::Decision decision = fft::route(context, call, *route_options);
        (void)decision;
        (void)info;
        throw Error(SM_ENOTSUP, "this build has no GPU engine and there is no native CPU FFT");
    });
#endif
}

sm_status sm_fft_plan(sm_context* context, uint32_t dtype, uint32_t ndim, const uint64_t* shape,
                      const sm_fft_options* options, const sm_route_options* route_options, uint32_t prepare,
                      sm_fft_plan_info* out) {
    return sm::detail::api(context, [&] {
        if (!out || out->struct_size != sizeof(sm_fft_plan_info) || out->abi_version != SM_FFT_ABI_VERSION)
            throw Error(SM_EINVAL, "FFT plan info size or ABI version mismatch");
        array::check_options(route_options);
        const array::Shape checked = fft::checked_shape(dtype, ndim, shape);
        sm_fft_plan_info result{};
        result.struct_size = sizeof(result);
        result.abi_version = SM_FFT_ABI_VERSION;
        std::string description;
        try {
            const fft::Call call = fft::parse(dtype, checked, options);
            const sm::detail::router::Decision decision = fft::route(context, call, *route_options);
#if defined(SM_ENABLE_METAL)
            const fft::Limits limits = fft::device_limits();
            std::shared_ptr<const fft::stream::Plan> streamed;
            const bool strict = route_options->precision == SM_PRECISION_STRICT;
            if (prepare || strict) {
                if (const auto program = fft::streamed_program(call, limits, strict)) streamed = fft::stream::plan_of(*program);
            } else if (!fft::prefer_staged(call)) {
                streamed = fft::stream::build(fft::streamed_request(call), limits);
            }
            if (streamed) {
                result.passes = streamed->passes;
                result.device_bytes = (streamed->staging_points + streamed->scratch_points) * 8 +
                                      streamed->result_points * (array::is_double(call.out_dtype) ? 16 : 8);
                description = streamed->description;
            } else {
                fft::describe_staged(call, limits, prepare != 0, result, description);
            }
            result.status = SM_OK;
            result.engine = decision.engine;
#else
            (void)decision;
            (void)prepare;
            throw Error(SM_ENOTSUP, "this build has no GPU engine and there is no native CPU FFT");
#endif
        } catch (const Error& error) {
            if (error.status != SM_ENOTSUP) throw;
            result.status = SM_ENOTSUP;
            result.passes = 0;
            description = error.what();
        }
        std::snprintf(result.description, sizeof(result.description), "%s", description.c_str());
        *out = result;
    });
}

uint64_t sm_fft_auto_min_points(void) {
    // SciPy takes any call with p points at most this long: every one of up to
    // SM_MAX_NDIM axes as costly per point as the longest possible, in double
    // precision, on one thread.
    static const uint64_t points = [] {
        for (uint64_t p = 2;; ++p) {
            const double axes = std::min<double>(SM_MAX_NDIM, std::floor(std::log2(static_cast<double>(p))));
            const double most = static_cast<double>(p) * axes * fft::host_ns_per_point(p) * fft::host_double_factor;
            if (most >= static_cast<double>(fft::family.gpu_min_work)) return p;
        }
    }();
    return points;
}

extern "C" {
sm_status sm_fft_exact_alloc(sm_context* context, uint32_t dtype, uint32_t ndim, const uint64_t* shape,
                             sm_array_result* out);
sm_status sm_fft_exact_transpose_c128(sm_context* context, const void* src, void* dst, uint64_t batch,
                                      uint64_t rows, uint64_t cols);
sm_status sm_fft_exact_transpose_scale_c128(sm_context* context, const void* src, void* dst, uint64_t batch,
                                            uint64_t rows, uint64_t cols, int32_t exp_shift);
sm_status sm_fft_exact_twiddle_transpose_c128(const void* src, void* dst, uint64_t m1, uint64_t m2, int32_t forward);
sm_status sm_fft_exact_twiddle_rows_c128(void* data, uint64_t row_begin, uint64_t row_end, uint64_t m1, uint64_t m2,
                                         int32_t forward);
sm_status sm_fft_exact_twiddle_c128_inplace(void* data, uint64_t m1, uint64_t m2, int32_t forward);
sm_status sm_fft_exact_c2c_pow2_c128(const void* src, void* dst, uint64_t rows, uint64_t n, int32_t forward,
                                     uint64_t twiddle_m2, double scale);
sm_status sm_fft_exact_c2c_1d_fused(sm_context* context, const void* src, void* dst, uint64_t n, int32_t forward, double scale);
sm_status sm_fft_exact_r2c_4096_c128(const void* src, void* dst, uint64_t rows, double scale);
sm_status sm_fft_exact_r2c_1d_pow2(sm_context* context, const void* src, void* dst, uint64_t n, double scale);
sm_status sm_fft_exact_scale_f64(void* data, uint64_t count, double factor);
}

namespace {
unsigned exact_physical_cores() noexcept {
    static const unsigned cores = []() noexcept {
#if defined(__APPLE__)
        int val = 0;
        size_t sz = sizeof(val);
        if (sysctlbyname("hw.physicalcpu", &val, &sz, nullptr, 0) == 0 && val > 0) {
            return static_cast<unsigned>(std::min(val, 64));
        }
#endif
        return sm::detail::parallel::hardware_lanes();
    }();
    return cores;
}

template<class Fn>
void exact_parallel_tasks(uint64_t total_tasks, bool use_all_cores, Fn&& fn) noexcept {
    if (!total_tasks) return;
#if defined(__APPLE__)
    const unsigned p_cores = sm::detail::parallel::hardware_lanes();
    const unsigned phys_cores = exact_physical_cores();
    if (use_all_cores && phys_cores > p_cores && total_tasks >= phys_cores) {
        std::atomic<uint64_t> next{0};
        struct Ctx {
            std::atomic<uint64_t>* next;
            uint64_t total;
            std::remove_reference_t<Fn>* fn;
        } ctx{&next, total_tasks, &fn};
        dispatch_apply_f(
            static_cast<size_t>(phys_cores), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx,
            [](void* raw, size_t) {
                auto* c = static_cast<Ctx*>(raw);
                for (uint64_t idx; (idx = c->next->fetch_add(1, std::memory_order_relaxed)) < c->total;) {
                    (*c->fn)(idx);
                }
            });
        return;
    }
#else
    (void)use_all_cores;
#endif
    sm::detail::parallel::parallel_for(total_tasks, uint64_t{1}, [&](unsigned, uint64_t begin, uint64_t end) {
        for (uint64_t idx = begin; idx < end; ++idx) fn(idx);
    });
}

#if defined(__aarch64__)
static inline void stnp_64_f64(double* dst, float64x2_t v0, float64x2_t v1, float64x2_t v2, float64x2_t v3) noexcept {
    __asm__ volatile(
        "stnp %q0, %q1, [%4, #0]\n"
        "stnp %q2, %q3, [%4, #32]\n"
        :
        : "w"(v0), "w"(v1), "w"(v2), "w"(v3), "r"(dst)
        : "memory");
}
#endif

// Cache-conflict-free 8x8 diagonal-staggered tiled transpose for complex128:
// 8 rows fit M1's 8-way 128 KiB L1D with zero power-of-two set aliasing;
// 128-byte aligned cache-line stnp stores eliminate RFO traffic on >= 32 MiB arrays;
// 1 task per 8-row strip eliminates cross-die atomic contention.
void cpu_transpose_c128(const double* __restrict__ src, double* __restrict__ dst, uint64_t batch, uint64_t rows,
                        uint64_t cols, double scale) noexcept {
    constexpr uint64_t B = 8;
    const uint64_t tx_cnt = (cols + B - 1) / B;
    const uint64_t ty_cnt = (rows + B - 1) / B;
    const uint64_t total_strips = batch * ty_cnt;
    const uint64_t total_bytes = batch * rows * cols * 16u;
    const bool use_all = total_bytes >= (uint64_t{32} << 20);
    const bool use_stnp = total_bytes >= (uint64_t{32} << 20);
    const bool do_scale = (scale != 1.0);
    exact_parallel_tasks(total_strips, use_all, [&](uint64_t sid) {
        const uint64_t b = sid / ty_cnt;
        const uint64_t ty = sid - b * ty_cnt;
        const uint64_t r0 = ty * B;
        const uint64_t r_len = std::min<uint64_t>(B, rows - r0);
        const double* __restrict__ sb = src + b * rows * cols * 2;
        double* __restrict__ db = dst + b * rows * cols * 2;
        alignas(64) double tile[B][B * 2];
#if defined(__aarch64__)
        const float64x2_t vf = vdupq_n_f64(scale);
#endif
        for (uint64_t i = 0; i < tx_cnt; ++i) {
            const uint64_t tx = (i + ty * 7u) % tx_cnt;
            const uint64_t c0 = tx * B;
            const uint64_t c_len = std::min<uint64_t>(B, cols - c0);
            if (do_scale) {
                for (uint64_t dr = 0; dr < r_len; ++dr) {
                    const double* srow = sb + ((r0 + dr) * cols + c0) * 2;
                    for (uint64_t dc = 0; dc < c_len; ++dc) {
#if defined(__aarch64__)
                        vst1q_f64(&tile[dc][dr * 2], vmulq_f64(vld1q_f64(srow + dc * 2), vf));
#else
                        tile[dc][dr * 2] = srow[dc * 2] * scale;
                        tile[dc][dr * 2 + 1] = srow[dc * 2 + 1] * scale;
#endif
                    }
                }
            } else {
                for (uint64_t dr = 0; dr < r_len; ++dr) {
                    const double* srow = sb + ((r0 + dr) * cols + c0) * 2;
                    for (uint64_t dc = 0; dc < c_len; ++dc) {
#if defined(__aarch64__)
                        vst1q_f64(&tile[dc][dr * 2], vld1q_f64(srow + dc * 2));
#else
                        tile[dc][dr * 2] = srow[dc * 2];
                        tile[dc][dr * 2 + 1] = srow[dc * 2 + 1];
#endif
                    }
                }
            }
#if defined(__aarch64__)
            if (use_stnp && r_len == 8) {
                for (uint64_t dc = 0; dc < c_len; ++dc) {
                    double* drow = db + ((c0 + dc) * rows + r0) * 2;
                    if ((reinterpret_cast<uintptr_t>(drow) & 15u) == 0u) {
                        stnp_64_f64(drow + 0, vld1q_f64(&tile[dc][0]), vld1q_f64(&tile[dc][2]),
                                    vld1q_f64(&tile[dc][4]), vld1q_f64(&tile[dc][6]));
                        stnp_64_f64(drow + 8, vld1q_f64(&tile[dc][8]), vld1q_f64(&tile[dc][10]),
                                    vld1q_f64(&tile[dc][12]), vld1q_f64(&tile[dc][14]));
                    } else {
                        std::memcpy(drow, tile[dc], 128);
                    }
                }
            } else
#endif
            {
                for (uint64_t dc = 0; dc < c_len; ++dc) {
                    double* drow = db + ((c0 + dc) * rows + r0) * 2;
                    std::memcpy(drow, tile[dc], r_len * 16);
                }
            }
        }
    });
}

using ExactTwiddleTable = sm::detail::fft::exact_cpu::ExactTwiddle2Level;

std::shared_ptr<const ExactTwiddleTable> exact_twiddle_table(uint64_t m1, uint64_t m2) {
    static std::mutex mu;
    static std::map<std::pair<uint64_t, uint64_t>, std::shared_ptr<const ExactTwiddleTable>> cache;
    const auto key = std::make_pair(m1, m2);
    {
        std::lock_guard lock(mu);
        if (auto it = cache.find(key); it != cache.end()) return it->second;
    }
    auto tbl = std::make_shared<ExactTwiddleTable>(sm::detail::fft::exact_cpu::make_twiddle_2level(m1, m2));
    std::lock_guard lock(mu);
    auto [it, inserted] = cache.emplace(key, std::move(tbl));
    return it->second;
}

__attribute__((always_inline)) static inline void exact_cmul_nofma(
    double ar, double ai, double wr, double wi, double& out_r, double& out_i) noexcept {
#pragma clang fp contract(off)
    out_r = ar * wr - ai * wi;
    out_i = ar * wi + ai * wr;
    if (__builtin_expect(std::isnan(out_r) && std::isnan(out_i), 0)) {
        const std::complex<double> p = std::complex<double>(ar, ai) * std::complex<double>(wr, wi);
        out_r = p.real();
        out_i = p.imag();
    }
}

#if defined(__aarch64__)
__attribute__((always_inline)) static inline void exact_cmul_nofma_vec(
    float64x2_t ar, float64x2_t ai, float64x2_t wr, float64x2_t wi, float64x2_t& out_r, float64x2_t& out_i) noexcept {
    sm::detail::fft::exact_cpu::cmul_nofma_vec(ar, ai, wr, wi, out_r, out_i);
}
#endif

static inline bool valid_exact_twiddle_shape(uint64_t m1, uint64_t m2, uint64_t& N) noexcept {
    if (m1 < 16 || m2 < 16 || m1 > m2) return false;
    if (sm_checked_mul(m1, m2, &N) != SM_OK || N < (uint64_t{1} << 17)) return false;
    const bool pow2 = (m1 & (m1 - 1)) == 0 && (m2 & (m2 - 1)) == 0;
    return pow2 || ((m1 & 1u) == 0u && (m2 & 1u) == 0u && (N & 7u) == 0u);
}

static inline void exact_twiddle_rows_impl(double* __restrict__ data, uint64_t row_begin, uint64_t row_end,
                                           uint64_t m1, uint64_t m2, bool inv,
                                           const ExactTwiddleTable& tbl) noexcept {
    const double* __restrict__ lo_r = tbl.lo_r.data();
    const double* __restrict__ lo_i = tbl.lo_i.data();
    const double* __restrict__ hi_r = tbl.hi_r.data();
    const double* __restrict__ hi_i = tbl.hi_i.data();
    const uint64_t N = m1 * m2;
    const uint64_t half_N = N >> 1;
    const unsigned shift = tbl.shift;
    const uint64_t mask = tbl.mask;

    for (uint64_t c = row_begin; c < row_end; ++c) {
        double* __restrict__ row = data + c * m1 * 2;
        uint64_t k_cur = 0;
#if defined(__aarch64__)
        for (uint64_t dr = 0; dr < m1; dr += 2) {
            uint64_t k0 = k_cur;
            uint64_t k1 = k_cur + c;
            k_cur += c + c;
            const bool neg0 = k0 > half_N;
            const bool neg1 = k1 > half_N;
            if (neg0) k0 = N - k0;
            if (neg1) k1 = N - k1;
            const uint64_t q0 = k0 >> shift, rem0 = k0 & mask;
            const uint64_t q1 = k1 >> shift, rem1 = k1 & mask;

            const float64x2_t lr = {lo_r[rem0], lo_r[rem1]};
            const float64x2_t li = {lo_i[rem0], lo_i[rem1]};
            float64x2_t wr, wi;
            if (q0 == 0 && q1 == 0) {
                wr = lr;
                wi = li;
            } else {
                const float64x2_t hr = {hi_r[q0], hi_r[q1]};
                const float64x2_t hi_ = {hi_i[q0], hi_i[q1]};
                wr = vfmaq_f64(vnegq_f64(vmulq_f64(li, hi_)), lr, hr);
                wi = vfmaq_f64(vmulq_f64(li, hr), lr, hi_);
                if (q0 == 0) {
                    wr = vsetq_lane_f64(lo_r[rem0], wr, 0);
                    wi = vsetq_lane_f64(lo_i[rem0], wi, 0);
                } else if (q1 == 0) {
                    wr = vsetq_lane_f64(lo_r[rem1], wr, 1);
                    wi = vsetq_lane_f64(lo_i[rem1], wi, 1);
                }
            }
            const float64x2_t sgn = {static_cast<double>((neg0 ^ inv) ? -1.0 : 1.0),
                                     static_cast<double>((neg1 ^ inv) ? -1.0 : 1.0)};
            wi = vmulq_f64(wi, sgn);
            const float64x2x2_t a = vld2q_f64(row + dr * 2);
            float64x2x2_t res;
            exact_cmul_nofma_vec(a.val[0], a.val[1], wr, wi, res.val[0], res.val[1]);
            vst2q_f64(row + dr * 2, res);
        }
#else
        for (uint64_t dr = 0; dr < m1; ++dr, k_cur += c) {
            uint64_t k = k_cur;
            const bool neg = k > half_N;
            if (neg) k = N - k;
            const uint64_t q = k >> shift;
            const uint64_t rem = k & mask;
            double wr, wi;
            if (q == 0) {
                wr = lo_r[rem];
                wi = lo_i[rem];
            } else {
                const double lr = lo_r[rem], li = lo_i[rem];
                const double hr = hi_r[q], hi_ = hi_i[q];
                wr = std::fma(lr, hr, -(li * hi_));
                wi = std::fma(lr, hi_, li * hr);
            }
            if (neg ^ inv) wi = -wi;
            double or_, oi_;
            exact_cmul_nofma(row[dr * 2], row[dr * 2 + 1], wr, wi, or_, oi_);
            row[dr * 2] = or_;
            row[dr * 2 + 1] = oi_;
        }
#endif
    }
}
} // namespace

sm_status sm_fft_exact_alloc(sm_context* context, uint32_t dtype, uint32_t ndim, const uint64_t* shape,
                             sm_array_result* out) {
    return sm::detail::api(context, [&] {
        if (!out) throw Error(SM_EINVAL, "null output");
        const array::Shape checked = fft::checked_shape(dtype, ndim, shape);
        const uint64_t bytes = checked.elements * array::dtype_size(dtype);
        sm::detail::BufferPtr buf = array::allocate(context, bytes);
        array::publish(out, std::move(buf), dtype, checked);
    });
}

sm_status sm_fft_exact_transpose_scale_c128(sm_context* context, const void* src, void* dst, uint64_t batch,
                                            uint64_t rows, uint64_t cols, int32_t exp_shift) {
    return sm::detail::api(context, [&] {
        if (!src || !dst || src == dst) throw Error(SM_EINVAL, "invalid transpose pointers");
        if (exp_shift > 0 || exp_shift < -1074) throw Error(SM_EINVAL, "invalid transpose exp_shift");
        if (!batch || !rows || !cols) return;
        uint64_t elems = 0, bytes = 0;
        if (sm_checked_mul(batch, rows, &elems) != SM_OK || sm_checked_mul(elems, cols, &elems) != SM_OK ||
            sm_checked_mul(elems, 16u, &bytes) != SM_OK)
            throw Error(SM_EOVERFLOW, "transpose byte size overflows");
#if defined(SM_ENABLE_METAL)
        if (bytes >= (uint64_t{24} << 20) && sm::detail::storage_kind(context) == SM_BUFFER_METAL) {
            sm::detail::BufferPtr src_buf = sm::detail::find_owned(context, src, bytes);
            sm::detail::BufferPtr dst_buf = sm::detail::find_owned(context, dst, bytes);
            if (src_buf && dst_buf) {
                fft::stream::transpose_c128(context, src_buf.get(), dst_buf.get(), batch, rows, cols, exp_shift);
                return;
            }
        }
#endif
        const double scale = exp_shift ? std::ldexp(1.0, exp_shift) : 1.0;
        cpu_transpose_c128(static_cast<const double*>(src), static_cast<double*>(dst), batch, rows, cols, scale);
    });
}

sm_status sm_fft_exact_transpose_c128(sm_context* context, const void* src, void* dst, uint64_t batch,
                                      uint64_t rows, uint64_t cols) {
    return sm_fft_exact_transpose_scale_c128(context, src, dst, batch, rows, cols, 0);
}

sm_status sm_fft_exact_twiddle_rows_c128(void* data, uint64_t row_begin, uint64_t row_end, uint64_t m1, uint64_t m2,
                                         int32_t forward) {
    if (!data) return SM_EINVAL;
    uint64_t N = 0;
    if (!valid_exact_twiddle_shape(m1, m2, N)) return SM_ENOTSUP;
    if (row_begin > row_end || row_end > m2) return SM_EINVAL;
    if (row_begin == row_end) return SM_OK;
    const auto tbl = exact_twiddle_table(m1, m2);
    exact_twiddle_rows_impl(static_cast<double*>(data), row_begin, row_end, m1, m2, forward == 0, *tbl);
    return SM_OK;
}

sm_status sm_fft_exact_twiddle_c128_inplace(void* data, uint64_t m1, uint64_t m2, int32_t forward) {
    if (!data) return SM_EINVAL;
    uint64_t N = 0;
    if (!valid_exact_twiddle_shape(m1, m2, N)) return SM_ENOTSUP;
    const auto tbl = exact_twiddle_table(m1, m2);
    auto* p = static_cast<double*>(data);
    constexpr uint64_t strip = 8;
    const uint64_t strips = (m2 + strip - 1) / strip;
    const bool use_all = (N * 16u) >= (uint64_t{32} << 20);
    const bool inv = (forward == 0);
    exact_parallel_tasks(strips, use_all, [&](uint64_t s) {
        const uint64_t r0 = s * strip;
        const uint64_t r1 = std::min(r0 + strip, m2);
        exact_twiddle_rows_impl(p, r0, r1, m1, m2, inv, *tbl);
    });
    return SM_OK;
}

sm_status sm_fft_exact_twiddle_transpose_c128(const void* src, void* dst, uint64_t m1, uint64_t m2, int32_t forward) {
    if (!src || !dst || src == dst) return SM_EINVAL;
    uint64_t N = 0;
    if (!valid_exact_twiddle_shape(m1, m2, N)) return SM_ENOTSUP;

    const auto tbl = exact_twiddle_table(m1, m2);
    const double* __restrict__ lo_r = tbl->lo_r.data();
    const double* __restrict__ lo_i = tbl->lo_i.data();
    const double* __restrict__ hi_r = tbl->hi_r.data();
    const double* __restrict__ hi_i = tbl->hi_i.data();
    const double* __restrict__ in = static_cast<const double*>(src);
    double* __restrict__ out = static_cast<double*>(dst);

    const uint64_t half_N = N >> 1;
    const unsigned shift = tbl->shift;
    const uint64_t mask = tbl->mask;
    const bool inv = (forward == 0);

    constexpr uint64_t B = 8;
    const uint64_t tx_cnt = (m1 + B - 1) / B; // r tiles along m1 (inner dim of src (m2, m1))
    const uint64_t ty_cnt = (m2 + B - 1) / B; // c tiles along m2 (outer dim of src (m2, m1))
    const bool use_all = (N * 16u) >= (uint64_t{32} << 20);
    const bool use_stnp = (N * 16u) >= (uint64_t{32} << 20);

    exact_parallel_tasks(ty_cnt, use_all, [&](uint64_t ty) {
        const uint64_t c0 = ty * B;
        const uint64_t c_len = std::min(B, m2 - c0);
        alignas(64) double tile[B][B * 2];
        for (uint64_t i = 0; i < tx_cnt; ++i) {
            const uint64_t tx = (i + ty * 7u) % tx_cnt;
            const uint64_t r0 = tx * B;
            const uint64_t r_len = std::min(B, m1 - r0);
            for (uint64_t dc = 0; dc < c_len; ++dc) {
                const uint64_t c = c0 + dc;
                const double* __restrict__ srow = in + (c * m1 + r0) * 2;
                uint64_t k_cur = r0 * c;
                for (uint64_t dr = 0; dr < r_len; ++dr, k_cur += c) {
                    uint64_t k = k_cur;
                    const bool neg = k > half_N;
                    if (neg) k = N - k;
                    const uint64_t q = k >> shift;
                    const uint64_t rem = k & mask;
                    double wr, wi;
                    if (q == 0) {
                        wr = lo_r[rem];
                        wi = lo_i[rem];
                    } else {
                        const double lr = lo_r[rem], li = lo_i[rem];
                        const double hr = hi_r[q], hi_ = hi_i[q];
                        wr = std::fma(lr, hr, -(li * hi_));
                        wi = std::fma(lr, hi_, li * hr);
                    }
                    if (neg ^ inv) wi = -wi;
                    double or_, oi_;
                    exact_cmul_nofma(srow[dr * 2], srow[dr * 2 + 1], wr, wi, or_, oi_);
                    tile[dr][dc * 2] = or_;
                    tile[dr][dc * 2 + 1] = oi_;
                }
            }
            for (uint64_t dr = 0; dr < r_len; ++dr) {
                double* __restrict__ drow = out + ((r0 + dr) * m2 + c0) * 2;
#if defined(__aarch64__)
                if (use_stnp && c_len == B && (reinterpret_cast<uintptr_t>(drow) & 15u) == 0u) {
                    stnp_64_f64(drow + 0, vld1q_f64(&tile[dr][0]), vld1q_f64(&tile[dr][2]),
                                vld1q_f64(&tile[dr][4]), vld1q_f64(&tile[dr][6]));
                    stnp_64_f64(drow + 8, vld1q_f64(&tile[dr][8]), vld1q_f64(&tile[dr][10]),
                                vld1q_f64(&tile[dr][12]), vld1q_f64(&tile[dr][14]));
                } else
#endif
                {
                    std::memcpy(drow, tile[dr], c_len * 16);
                }
            }
        }
    });
    return SM_OK;
}

sm_status sm_fft_exact_c2c_pow2_c128(const void* src, void* dst, uint64_t rows, uint64_t n, int32_t forward,
                                     uint64_t twiddle_m2, double scale) {
#if !defined(__aarch64__)
    (void)src; (void)dst; (void)rows; (void)n; (void)forward; (void)twiddle_m2; (void)scale;
    return SM_ENOTSUP;
#else
    if (!src || !dst) return SM_EINVAL;
    if (n != 1024u && n != 2048u && n != 4096u && n != 65536u) return SM_ENOTSUP;
    if (!rows) return SM_OK;
    const auto* in = static_cast<const double*>(src);
    auto* out = static_cast<double*>(dst);
    const bool fwd = (forward != 0);
    const bool fuse_scale = (scale != 1.0);
    if (n == 65536u) {
        if (twiddle_m2 != 0u) return SM_ENOTSUP;
        if (rows == 1u) {
            constexpr size_t buf_doubles = 256u * sm::detail::fft::exact_cpu::Tw65536::stride;
            thread_local std::vector<double> scratch_1d;
            if (scratch_1d.size() < 2u * buf_doubles) scratch_1d.resize(2u * buf_doubles);
            double* res_r = scratch_1d.data();
            double* res_i = res_r + buf_doubles;
            sm::detail::parallel::parallel_for(uint64_t{8}, uint64_t{1}, [&](unsigned, uint64_t b, uint64_t e) {
                for (uint64_t tid = b; tid < e; ++tid) {
                    const uint32_t j0 = static_cast<uint32_t>(tid * 32u), j1 = j0 + 32u;
                    if (fwd) sm::detail::fft::exact_cpu::fft65536_step1_cols<true>(in, res_r, res_i, j0, j1);
                    else     sm::detail::fft::exact_cpu::fft65536_step1_cols<false>(in, res_r, res_i, j0, j1);
                }
            });
            sm::detail::parallel::parallel_for(uint64_t{8}, uint64_t{1}, [&](unsigned, uint64_t b, uint64_t e) {
                for (uint64_t tid = b; tid < e; ++tid) {
                    const uint32_t r0 = static_cast<uint32_t>(tid * 32u), r1 = r0 + 32u;
                    if (fwd) {
                        if (fuse_scale) sm::detail::fft::exact_cpu::fft65536_step3_rows<true, false, true>(res_r, res_i, out, r0, r1, scale);
                        else            sm::detail::fft::exact_cpu::fft65536_step3_rows<true, false, false>(res_r, res_i, out, r0, r1, scale);
                    } else {
                        if (fuse_scale) sm::detail::fft::exact_cpu::fft65536_step3_rows<false, false, true>(res_r, res_i, out, r0, r1, scale);
                        else            sm::detail::fft::exact_cpu::fft65536_step3_rows<false, false, false>(res_r, res_i, out, r0, r1, scale);
                    }
                }
            });
            return SM_OK;
        }
        const uint64_t total_bytes = rows * n * 16u;
        const bool use_all = total_bytes >= (uint64_t{32} << 20);
        const bool use_stnp = total_bytes >= (uint64_t{32} << 20) && (reinterpret_cast<uintptr_t>(out) & 15u) == 0u;
        auto run_65536 = [&]<bool Fwd, bool UseStnp, bool FuseSc>() {
            exact_parallel_tasks(rows, use_all, [&](uint64_t r) {
                sm::detail::fft::exact_cpu::fft65536_row<Fwd, UseStnp, FuseSc>(in + r * n * 2u, out + r * n * 2u, scale);
            });
        };
        const unsigned k64 = (fwd ? 4u : 0u) | (use_stnp ? 2u : 0u) | (fuse_scale ? 1u : 0u);
        switch (k64) {
            case 0u: run_65536.template operator()<false, false, false>(); break;
            case 1u: run_65536.template operator()<false, false, true>();  break;
            case 2u: run_65536.template operator()<false, true,  false>(); break;
            case 3u: run_65536.template operator()<false, true,  true>();  break;
            case 4u: run_65536.template operator()<true,  false, false>(); break;
            case 5u: run_65536.template operator()<true,  false, true>();  break;
            case 6u: run_65536.template operator()<true,  true,  false>(); break;
            case 7u: run_65536.template operator()<true,  true,  true>();  break;
        }
        return SM_OK;
    }
    const bool fuse_tw = (twiddle_m2 != 0u);
    std::shared_ptr<const ExactTwiddleTable> tw_tbl;
    if (fuse_tw) {
        if (twiddle_m2 < n || (twiddle_m2 & (twiddle_m2 - 1u)) != 0u || rows > twiddle_m2) return SM_ENOTSUP;
        uint64_t total_N = 0;
        if (sm_checked_mul(n, twiddle_m2, &total_N) != SM_OK || total_N < (uint64_t{1} << 17)) return SM_ENOTSUP;
        tw_tbl = exact_twiddle_table(n, twiddle_m2);
    }
    const uint64_t total_bytes = rows * n * 16u;
    const bool use_all = total_bytes >= (uint64_t{32} << 20);
    const bool use_stnp = total_bytes >= (uint64_t{32} << 20) && (reinterpret_cast<uintptr_t>(out) & 15u) == 0u;
    constexpr uint64_t chunk = 4;
    const uint64_t tasks = (rows + chunk - 1u) / chunk;
    const ExactTwiddleTable* tbl_ptr = tw_tbl.get();

    auto run_dispatch = [&]<bool Fwd, bool UseStnp, bool FuseTw, bool FuseSc>() {
        exact_parallel_tasks(tasks, use_all, [&](uint64_t tid) {
            const uint64_t r0 = tid * chunk;
            const uint64_t r1 = std::min(r0 + chunk, rows);
            for (uint64_t r = r0; r < r1; ++r) {
                const double* srow = in + r * n * 2u;
                double* drow = out + r * n * 2u;
                if (n == 4096u) {
                    sm::detail::fft::exact_cpu::fft4096_row<Fwd, UseStnp, FuseTw, FuseSc>(
                        srow, drow, r, twiddle_m2, tbl_ptr, scale);
                } else if (n == 2048u) {
                    sm::detail::fft::exact_cpu::fft2048_row<Fwd, UseStnp, FuseTw, FuseSc>(
                        srow, drow, r, twiddle_m2, tbl_ptr, scale);
                } else {
                    sm::detail::fft::exact_cpu::fft1024_row<Fwd, FuseTw, FuseSc>(
                        srow, drow, r, twiddle_m2, tbl_ptr, scale);
                }
            }
        });
    };

    const unsigned key = (fwd ? 8u : 0u) | (use_stnp ? 4u : 0u) | (fuse_tw ? 2u : 0u) | (fuse_scale ? 1u : 0u);
    switch (key) {
        case 0u:  run_dispatch.template operator()<false, false, false, false>(); break;
        case 1u:  run_dispatch.template operator()<false, false, false, true>();  break;
        case 2u:  run_dispatch.template operator()<false, false, true,  false>(); break;
        case 3u:  run_dispatch.template operator()<false, false, true,  true>();  break;
        case 4u:  run_dispatch.template operator()<false, true,  false, false>(); break;
        case 5u:  run_dispatch.template operator()<false, true,  false, true>();  break;
        case 6u:  run_dispatch.template operator()<false, true,  true,  false>(); break;
        case 7u:  run_dispatch.template operator()<false, true,  true,  true>();  break;
        case 8u:  run_dispatch.template operator()<true,  false, false, false>(); break;
        case 9u:  run_dispatch.template operator()<true,  false, false, true>();  break;
        case 10u: run_dispatch.template operator()<true,  false, true,  false>(); break;
        case 11u: run_dispatch.template operator()<true,  false, true,  true>();  break;
        case 12u: run_dispatch.template operator()<true,  true,  false, false>(); break;
        case 13u: run_dispatch.template operator()<true,  true,  false, true>();  break;
        case 14u: run_dispatch.template operator()<true,  true,  true,  false>(); break;
        case 15u: run_dispatch.template operator()<true,  true,  true,  true>();  break;
    }
    return SM_OK;
#endif
}

sm_status sm_fft_exact_c2c_1d_fused(sm_context* context, const void* src, void* dst, uint64_t n, int32_t forward, double scale) {
#if !defined(__aarch64__)
    (void)context; (void)src; (void)dst; (void)n; (void)forward; (void)scale;
    return SM_ENOTSUP;
#else
    return sm::detail::api(context, [&] {
        if (!src || !dst) throw Error(SM_EINVAL, "invalid fused 1d pointers");
        if (n != (uint64_t{1} << 20) && n != 1000000u) throw Error(SM_ENOTSUP, "unsupported fused 1d length");
        const bool fwd = (forward != 0);
        const bool fuse_scale = (scale != 1.0);
        const auto* in = static_cast<const double*>(src);
        auto* out = static_cast<double*>(dst);
        sm::detail::BufferPtr tmp_buf = sm::detail::array::allocate(context, n * 16u);
        auto* tmp = reinterpret_cast<double*>(sm::detail::mutable_data(tmp_buf.get()));
        if (n == (uint64_t{1} << 20)) {
            const auto tw4 = exact_twiddle_table(1024u, 1024u);
            exact_parallel_tasks(128u, true, [&](uint64_t tid) {
                if (fwd) sm::detail::fft::exact_cpu::fft2p20_pass1_colblk<true>(in, tmp, tid * 8u, *tw4);
                else     sm::detail::fft::exact_cpu::fft2p20_pass1_colblk<false>(in, tmp, tid * 8u, *tw4);
            });
            exact_parallel_tasks(128u, true, [&](uint64_t tid) {
                if (fwd) {
                    if (fuse_scale) sm::detail::fft::exact_cpu::fft2p20_pass2_rowblk<true, true>(tmp, out, tid * 8u, scale);
                    else            sm::detail::fft::exact_cpu::fft2p20_pass2_rowblk<true, false>(tmp, out, tid * 8u, scale);
                } else {
                    if (fuse_scale) sm::detail::fft::exact_cpu::fft2p20_pass2_rowblk<false, true>(tmp, out, tid * 8u, scale);
                    else            sm::detail::fft::exact_cpu::fft2p20_pass2_rowblk<false, false>(tmp, out, tid * 8u, scale);
                }
            });
        } else {
            const auto tw4 = exact_twiddle_table(1000u, 1000u);
            exact_parallel_tasks(125u, true, [&](uint64_t tid) {
                if (fwd) sm::detail::fft::exact_cpu::fft1e6_pass1_colblk<true>(in, tmp, tid * 8u, *tw4);
                else     sm::detail::fft::exact_cpu::fft1e6_pass1_colblk<false>(in, tmp, tid * 8u, *tw4);
            });
            exact_parallel_tasks(125u, true, [&](uint64_t tid) {
                if (fwd) {
                    if (fuse_scale) sm::detail::fft::exact_cpu::fft1e6_pass2_rowblk<true, true>(tmp, out, tid * 8u, scale);
                    else            sm::detail::fft::exact_cpu::fft1e6_pass2_rowblk<true, false>(tmp, out, tid * 8u, scale);
                } else {
                    if (fuse_scale) sm::detail::fft::exact_cpu::fft1e6_pass2_rowblk<false, true>(tmp, out, tid * 8u, scale);
                    else            sm::detail::fft::exact_cpu::fft1e6_pass2_rowblk<false, false>(tmp, out, tid * 8u, scale);
                }
            });
        }
    });
#endif
}

sm_status sm_fft_exact_r2c_4096_c128(const void* src, void* dst, uint64_t rows, double scale) {
#if !defined(__aarch64__)
    (void)src; (void)dst; (void)rows; (void)scale;
    return SM_ENOTSUP;
#else
    if (!src || !dst || src == dst) return SM_EINVAL;
    if (!rows) return SM_OK;
    const auto* in = static_cast<const double*>(src);
    auto* out = static_cast<double*>(dst);
    const uint64_t total_bytes = rows * 2049u * 16u;
    const bool use_all = total_bytes >= (uint64_t{32} << 20);
    const bool use_stnp = total_bytes >= (uint64_t{32} << 20) && (reinterpret_cast<uintptr_t>(out) & 15u) == 0u;
    const bool fuse_scale = (scale != 1.0);
    constexpr uint64_t chunk = 8;
    const uint64_t tasks = (rows + chunk - 1u) / chunk;
    auto run_r2c = [&]<bool UseStnp, bool FuseSc>() {
        exact_parallel_tasks(tasks, use_all, [&](uint64_t tid) {
            const uint64_t r0 = tid * chunk, r1 = std::min(r0 + chunk, rows);
            for (uint64_t r = r0; r < r1; ++r) {
                sm::detail::fft::exact_cpu::r2c_4096_1row<UseStnp, FuseSc>(in + r * 4096u, out + r * 4098u, scale);
            }
        });
    };
    const unsigned key = (use_stnp ? 2u : 0u) | (fuse_scale ? 1u : 0u);
    switch (key) {
        case 0u: run_r2c.template operator()<false, false>(); break;
        case 1u: run_r2c.template operator()<false, true>();  break;
        case 2u: run_r2c.template operator()<true,  false>(); break;
        case 3u: run_r2c.template operator()<true,  true>();  break;
    }
    return SM_OK;
#endif
}

sm_status sm_fft_exact_r2c_1d_pow2(sm_context* context, const void* src, void* dst, uint64_t n, double scale) {
#if !defined(__aarch64__)
    (void)context; (void)src; (void)dst; (void)n; (void)scale;
    return SM_ENOTSUP;
#else
    return sm::detail::api(context, [&] {
        if (!src || !dst || src == dst) throw Error(SM_EINVAL, "invalid r2c 1d pointers");
        if (n != (uint64_t{1} << 22)) throw Error(SM_ENOTSUP, "unsupported exact r2c 1d length");
        constexpr uint64_t M = uint64_t{1} << 21;
        sm::detail::BufferPtr tmp_buf = sm::detail::array::allocate(context, M * 16u);
        sm::detail::BufferPtr res_buf = sm::detail::array::allocate(context, M * 16u);
        auto* tmp = reinterpret_cast<double*>(sm::detail::mutable_data(tmp_buf.get()));
        auto* res = reinterpret_cast<double*>(sm::detail::mutable_data(res_buf.get()));
        const auto* in = static_cast<const double*>(src);
        auto* out = static_cast<double*>(dst);

        // 1. Transpose input (2048, 1024) -> tmp (1024, 2048)
        cpu_transpose_c128(in, tmp, 1u, 2048u, 1024u, 1.0);
        // 2. 1024 rows of 2048-pt FFT + fused cm=1 FMA 4-step twiddle (UnityRoots(2^21, 2048))
        exact_parallel_tasks(256u, true, [&](uint64_t tid) {
            for (uint64_t j = tid * 4u; j < (tid + 1u) * 4u; ++j) {
                sm::detail::fft::exact_cpu::fft2048_row_r2c2p22(tmp + j * 4096u, tmp + j * 4096u, j);
            }
        });
        // 3. Transpose tmp (1024, 2048) -> res (2048, 1024)
        cpu_transpose_c128(tmp, res, 1u, 1024u, 2048u, 1.0);
        // 4. 2048 rows of 1024-pt FFT (UnityRoots(2^21, 2048) at step=2048)
        exact_parallel_tasks(256u, true, [&](uint64_t tid) {
            for (uint64_t r = tid * 8u; r < (tid + 1u) * 8u; ++r) {
                sm::detail::fft::exact_cpu::fft1024_row_r2c2p22(res + r * 2048u, res + r * 2048u);
            }
        });
        // 5. Fused tiled transpose + exact r2c unpack (+ optional scale)
        const bool fuse_scale = (scale != 1.0);
        const double half_scale = 0.5 * scale;
        const bool use_stnp = (reinterpret_cast<uintptr_t>(out) & 15u) == 0u;
        const auto& tw = sm::detail::fft::exact_cpu::tw_r2c2p22();
        // Handle r == 0 boundary (k = 0, M/2, M, and k = k2 * 2048 for k2 = 1..511)
        const double z0r = res[0], z0i = res[1];
        const double zmr = res[512u * 2u], zmi = res[512u * 2u + 1u];
        if (fuse_scale) {
            out[0] = (z0r + z0i) * scale; out[1] = 0.0;
            out[M * 2u] = (z0r - z0i) * scale; out[M * 2u + 1u] = 0.0;
        } else {
            out[0] = z0r + z0i; out[1] = 0.0;
            out[M * 2u] = z0r - z0i; out[M * 2u + 1u] = 0.0;
        }
        {
            // Match ducc0's half-length unpack at k = M/2 (a = b = res[512], c = 0, s = 1)
            // including overflow, Inf/NaN propagation, and -0.0 imaginary sign bit.
            const double er = zmr + zmr, ei = zmi - zmi;
            const double ur = zmi + zmi, ui = zmr - zmr;
            const double or_ = std::fma(0.0, ur, ui);
            const double oi_ = std::fma(-0.0, ui, -ur);
            out[(M / 2u) * 2u] = (er - or_) * half_scale;
            out[(M / 2u) * 2u + 1u] = (oi_ - ei) * half_scale;
        }
        for (uint64_t k2 = 1u; k2 < 512u; ++k2) {
            const double ar = res[k2 * 2u], ai = res[k2 * 2u + 1u];
            const double br = res[(1024u - k2) * 2u], bi = res[(1024u - k2) * 2u + 1u];
            const double er = ar + br, ei = ai - bi;
            const double ur = ai + bi, ui = br - ar;
            const double c = std::fma(tw.u_lo_c[0], tw.u_hi_c[k2], -(tw.u_lo_s[0] * tw.u_hi_s[k2]));
            const double s = std::fma(tw.u_lo_c[0], tw.u_hi_s[k2], tw.u_lo_s[0] * tw.u_hi_c[k2]);
            const double or_ = std::fma(c, ur, s * ui);
            const double oi_ = std::fma(-s, ur, c * ui);
            out[(k2 * 2048u) * 2u] = (er + or_) * half_scale;
            out[(k2 * 2048u) * 2u + 1u] = (ei + oi_) * half_scale;
            out[((1024u - k2) * 2048u) * 2u] = (er - or_) * half_scale;
            out[((1024u - k2) * 2048u) * 2u + 1u] = (oi_ - ei) * half_scale;
        }
        if (use_stnp) {
            exact_parallel_tasks(64u, true, [&](uint64_t tid) {
                sm::detail::fft::exact_cpu::unpack_r2c2p22_strip<true>(res, out, tid * 8u, half_scale);
            });
        } else {
            exact_parallel_tasks(64u, true, [&](uint64_t tid) {
                sm::detail::fft::exact_cpu::unpack_r2c2p22_strip<false>(res, out, tid * 8u, half_scale);
            });
        }
    });
#endif
}

sm_status sm_fft_exact_scale_f64(void* data, uint64_t count, double factor) {
    if (!count) return SM_OK;
    if (!data) return SM_EINVAL;
    auto* p = static_cast<double*>(data);
    constexpr uint64_t chunk = 32768; // 256 KiB per task
    const uint64_t tasks = (count + chunk - 1) / chunk;
    const bool use_all = count >= (uint64_t{8} << 20);
    exact_parallel_tasks(tasks, use_all, [&](uint64_t tid) {
        const uint64_t begin = tid * chunk;
        const uint64_t end = std::min(begin + chunk, count);
        uint64_t i = begin;
#if defined(__aarch64__)
        const float64x2_t vf = vdupq_n_f64(factor);
        for (; i + 8 <= end; i += 8) {
            vst1q_f64(p + i + 0, vmulq_f64(vld1q_f64(p + i + 0), vf));
            vst1q_f64(p + i + 2, vmulq_f64(vld1q_f64(p + i + 2), vf));
            vst1q_f64(p + i + 4, vmulq_f64(vld1q_f64(p + i + 4), vf));
            vst1q_f64(p + i + 6, vmulq_f64(vld1q_f64(p + i + 6), vf));
        }
#endif
        for (; i < end; ++i) p[i] *= factor;
    });
    return SM_OK;
}
