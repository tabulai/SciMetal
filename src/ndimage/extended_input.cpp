// Copies of arrays extended by the boundary mode: see extended_input.hpp.
#include "extended_input.hpp"
#include "filters.hpp"
#include "sm/detail/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace sm::detail::ndimage {
namespace {

constexpr uint32_t infinity_bits = 0x7F800000u, least_normal_bits = 0x00800000u;
constexpr uint32_t max_bands = 16;
constexpr int64_t long_run = 2048; // values
constexpr int64_t short_row = 32;  // values: not worth a call each
// Output bytes per lane. Waking more lanes for a small array takes longer than
// they save, and they get in the way of the driver, which starts the GPU then.
constexpr uint64_t lane_bytes = 512 << 10;

#if defined(__ARM_NEON) && defined(__aarch64__)
// Pairs of vectors past the caches, as memcpy moves long blocks: neither side
// is read again soon, and the loads alone make the copy of a large array on
// all cores 1.3 times faster.
void load_pair(const void* from, uint32x4_t& a, uint32x4_t& b) noexcept {
    __asm__("ldnp %q0, %q1, [%2]" : "=w"(a), "=w"(b) : "r"(from), "m"(*static_cast<const uint8_t(*)[32]>(from)));
}
// Short runs end in partly written cache lines, which such a store hands to
// memory one by one.
template<bool past_caches>
void store_pair(void* to, uint32x4_t a, uint32x4_t b) noexcept {
    if constexpr (past_caches) __asm__("stnp %q1, %q2, [%3]" : "=m"(*static_cast<uint8_t(*)[32]>(to)) : "w"(a), "w"(b), "r"(to));
    else vst1q_u32_x2(static_cast<uint32_t*>(to), (uint32x4x2_t{{a, b}}));
}
uint32x4_t narrow(uint32x4_t a, uint32x4_t b) noexcept {
    return vreinterpretq_u32_f32(
        vcvt_high_f32_f64(vcvt_f32_f64(vreinterpretq_f64_u32(a)), vreinterpretq_f64_u32(b)));
}
#define SM_EXTENDED_NEON 1
#endif

// What a run of copied values contained, as float32 bits: these order like the
// numbers within a sign, with infinity and then NaN on top.
struct Extent {
    uint32_t largest = 0;       // magnitude
    int32_t least = INT32_MAX;  // as a signed integer; INT32_MIN is -0
    void add(uint32_t bits) noexcept {
        largest = std::max(largest, bits & 0x7FFFFFFFu);
        least = std::min(least, static_cast<int32_t>(bits));
    }
    void add(const Extent& other) noexcept {
        largest = std::max(largest, other.largest);
        least = std::min(least, other.least);
    }
};
#ifdef SM_EXTENDED_NEON
struct VectorExtent {
    uint32x4_t twice = vdupq_n_u32(0); // doubling drops the sign and keeps the order
    int32x4_t least = vdupq_n_s32(INT32_MAX);
    void add(uint32x4_t bits) noexcept {
        twice = vmaxq_u32(twice, vshlq_n_u32(bits, 1));
        least = vminq_s32(least, vreinterpretq_s32_u32(bits));
    }
    Extent get() const noexcept { return {vmaxvq_u32(twice) >> 1, vminvq_s32(least)}; }
};
#endif

template<bool past_caches>
Extent copy_values(const float* in, float* out, int64_t n) noexcept {
    Extent seen;
    int64_t i = 0;
#ifdef SM_EXTENDED_NEON
    VectorExtent low, high;
    for (; i + 16 <= n; i += 16) {
        uint32x4_t a, b, c, d;
        load_pair(in + i, a, b);
        load_pair(in + i + 8, c, d);
        store_pair<past_caches>(out + i, a, b);
        store_pair<past_caches>(out + i + 8, c, d);
        low.add(a);
        high.add(b);
        low.add(c);
        high.add(d);
    }
    seen = low.get();
    seen.add(high.get());
#endif
    for (; i < n; ++i) {
        out[i] = in[i];
        seen.add(std::bit_cast<uint32_t>(in[i]));
    }
    return seen;
}
template<bool past_caches>
Extent copy_values(const double* in, float* out, int64_t n) noexcept {
    Extent seen;
    int64_t i = 0;
#ifdef SM_EXTENDED_NEON
    VectorExtent low, high;
    for (; i + 8 <= n; i += 8) {
        uint32x4_t a, b, c, d;
        load_pair(in + i, a, b);
        load_pair(in + i + 4, c, d);
        const uint32x4_t first = narrow(a, b), second = narrow(c, d);
        store_pair<past_caches>(out + i, first, second);
        low.add(first);
        high.add(second);
    }
    seen = low.get();
    seen.add(high.get());
#endif
    for (; i < n; ++i) {
        out[i] = static_cast<float>(in[i]);
        seen.add(std::bit_cast<uint32_t>(out[i]));
    }
    return seen;
}
template<class T>
Extent copy_run(const uint8_t* from, uint8_t* to, int64_t n) noexcept {
    const T* const in = reinterpret_cast<const T*>(from);
    float* const out = reinterpret_cast<float*>(to);
    return n >= long_run ? copy_values<true>(in, out, n) : copy_values<false>(in, out, n);
}

// The largest magnitude among the finite values, as float32 bits: those of
// infinity if float32 cannot hold it.
template<class T>
uint32_t largest_finite(const uint8_t* from, int64_t n) noexcept {
    using Bits = std::conditional_t<sizeof(T) == 8, uint64_t, uint32_t>;
    constexpr Bits infinity = std::bit_cast<Bits>(std::numeric_limits<T>::infinity());
    const T* const in = reinterpret_cast<const T*>(from);
    Bits largest = 0;
    for (int64_t i = 0; i < n; ++i) {
        const Bits magnitude = std::bit_cast<Bits>(in[i]) << 1 >> 1, finite = magnitude < infinity ? magnitude : Bits{0};
        largest = finite > largest ? finite : largest;
    }
    return std::bit_cast<uint32_t>(static_cast<float>(std::bit_cast<T>(largest)));
}

// The sample a position takes its value from, or -1 for the constant.
int64_t reach(int64_t position, int64_t length, uint32_t mode) noexcept {
    return position >= 0 && position < length ? position : extend(position, length, mode);
}

struct Seen {
    Extent values;
    bool refused = false;
};

struct Loader {
    const sm_array& input;
    const ExtendedLayout& layout;
    bool specials;
    uint32_t src_dtype, dst_dtype;
    uint64_t src_width, dst_width;
    const void* cval;
    uint8_t* target;

    Loader(const sm_array& array, const ExtendedLayout& extended, bool native, bool any_value, const void* constant_value, uint8_t* to)
        : input(array), layout(extended), specials(any_value),
          src_dtype(array.dtype == SM_BOOL ? uint32_t{SM_UINT8} : array.dtype), // as in SciPy, bool bytes are numbers
          dst_dtype(native ? src_dtype : uint32_t{SM_FLOAT32}), src_width(array::dtype_size(src_dtype)),
          dst_width(array::dtype_size(dst_dtype)), cval(constant_value), target(to) {}

    void convert(const uint8_t* from, uint8_t* to, int64_t n, Seen& seen) const {
        if (n <= 0) return;
        if (src_dtype == dst_dtype && dst_dtype != SM_FLOAT32) {
            std::memcpy(to, from, static_cast<size_t>(n) * dst_width);
        } else if (src_dtype == SM_FLOAT32) {
            look<float>(copy_run<float>(from, to, n), from, n, seen);
        } else if (src_dtype == SM_FLOAT64) {
            look<double>(copy_run<double>(from, to, n), from, n, seen);
        } else {
            array::ConvertReport report;
            array::convert(from, src_dtype, to, dst_dtype, static_cast<uint64_t>(n), &report);
            seen.refused |= report.filter_input_range_error() != nullptr;
        }
    }

    template<class T> void look(Extent values, const uint8_t* from, int64_t n, Seen& seen) const noexcept {
        if (specials && values.largest >= infinity_bits) {
            values.largest = largest_finite<T>(from, n);
            seen.refused |= values.largest == infinity_bits;
        }
        seen.values.add(values);
    }

    // Entries [begin, end) of the extended copy.
    void run(int64_t begin, int64_t end, Seen& seen) const {
        const int64_t row_length = layout.length(2), rows = layout.length(1), width = layout.dims[2];
        if (row_length == width && layout.position(2) == 0) return whole_rows(begin, end, seen);
        if (row_length <= short_row && begin % row_length == 0 && end % row_length == 0) {
            switch (src_width) {
            case 1: return short_rows<uint8_t>(begin / row_length, end / row_length, seen);
            case 2: return short_rows<uint16_t>(begin / row_length, end / row_length, seen);
            case 4: return short_rows<uint32_t>(begin / row_length, end / row_length, seen);
            default: return short_rows<uint64_t>(begin / row_length, end / row_length, seen);
            }
        }
        while (begin < end) {
            const int64_t row = begin / row_length, column = begin - row * row_length;
            const int64_t stop = std::min(row_length, column + end - begin);
            uint8_t* const out = target + static_cast<uint64_t>(row * row_length) * dst_width;
            const int64_t z = reach(row / rows + layout.position(0), layout.dims[0], layout.mode);
            const int64_t y = reach(row % rows + layout.position(1), layout.dims[1], layout.mode);
            if (z < 0 || y < 0) {
                constant(out, column, stop);
            } else {
                const uint8_t* const line = static_cast<const uint8_t*>(input.data) +
                                            static_cast<uint64_t>((z * layout.dims[1] + y) * width) * src_width;
                const int64_t from = std::clamp(-layout.position(2), column, stop);
                const int64_t to = std::clamp(width - layout.position(2), from, stop);
                edge(line, out, column, from, seen);
                convert(line + static_cast<uint64_t>(from + layout.position(2)) * src_width,
                        out + static_cast<uint64_t>(from) * dst_width, to - from, seen);
                edge(line, out, to, stop, seen);
            }
            begin += stop - column;
        }
    }
    // Rows that are copied as they are: those inside a plane lie next to each other.
    void whole_rows(int64_t begin, int64_t end, Seen& seen) const {
        const int64_t row_length = layout.length(2), rows = layout.length(1);
        while (begin < end) {
            const int64_t row = begin / row_length, column = begin - row * row_length;
            const int64_t z = reach(row / rows + layout.position(0), layout.dims[0], layout.mode);
            const int64_t at = row % rows + layout.position(1), y = reach(at, layout.dims[1], layout.mode);
            const int64_t together = at == y ? std::min(layout.dims[1] - y, rows - row % rows) : 1;
            const int64_t n = std::min(end - begin, together * row_length - column);
            uint8_t* const out = target + static_cast<uint64_t>(begin) * dst_width;
            if (z < 0 || y < 0) constant(out, 0, n);
            else convert(static_cast<const uint8_t*>(input.data) + static_cast<uint64_t>((z * layout.dims[1] + y) * row_length + column) * src_width, out, n, seen);
            begin += n;
        }
    }
    // Rows of a few entries, [row, last): the samples of many are gathered for one conversion.
    template<class T> void short_rows(int64_t row, int64_t last, Seen& seen) const {
        constexpr int64_t room = 4096;
        alignas(64) T gathered[room];
        const int64_t row_length = layout.length(2), rows = layout.length(1);
        const T* const samples = static_cast<const T*>(input.data);
        std::array<int64_t, short_row> from{}; // -1 for the constant
        for (int64_t i = 0; i < row_length; ++i) from[static_cast<size_t>(i)] = reach(i + layout.position(2), layout.dims[2], layout.mode);
        std::array<int64_t, short_row> columns{};
        std::transform(from.begin(), from.end(), columns.begin(), [](int64_t x) { return std::max<int64_t>(x, 0); });
        const bool fills = layout.mode == SM_NDIMAGE_CONSTANT;
        while (row < last) {
            const int64_t n = std::min({last - row, rows - row % rows, room / row_length});
            const int64_t z = reach(row / rows + layout.position(0), layout.dims[0], layout.mode);
            const auto line = [&](int64_t k) { return reach((row + k) % rows + layout.position(1), layout.dims[1], layout.mode); };
            for (int64_t k = 0; k < n; ++k) { // where the constant goes, any sample will do for now
                const T* const in = samples + (std::max<int64_t>(z, 0) * layout.dims[1] + std::max<int64_t>(line(k), 0)) * layout.dims[2];
                T* const out = gathered + k * row_length;
                for (int64_t i = 0; i < row_length; ++i) out[i] = in[columns[static_cast<size_t>(i)]];
            }
            uint8_t* const out = target + static_cast<uint64_t>(row * row_length) * dst_width;
            convert(reinterpret_cast<const uint8_t*>(gathered), out, n * row_length, seen);
            for (int64_t k = 0; fills && k < n; ++k) {
                uint8_t* const at = out + static_cast<uint64_t>(k * row_length) * dst_width;
                if (z < 0 || line(k) < 0) constant(at, 0, row_length);
                else
                    for (int64_t i = 0; i < row_length; ++i)
                        if (from[static_cast<size_t>(i)] < 0) constant(at, i, i + 1);
            }
            row += n;
        }
    }
    void constant(uint8_t* out, int64_t from, int64_t to) const {
        for (int64_t i = from; i < to; ++i) std::memcpy(out + static_cast<uint64_t>(i) * dst_width, cval, dst_width);
    }
    void edge(const uint8_t* line, uint8_t* out, int64_t from, int64_t to, Seen& seen) const {
        for (int64_t i = from; i < to; ++i) {
            const int64_t x = reach(i + layout.position(2), layout.dims[2], layout.mode);
            if (x < 0) constant(out, i, i + 1);
            else convert(line + static_cast<uint64_t>(x) * src_width, out + static_cast<uint64_t>(i) * dst_width, 1, seen);
        }
    }
};

} // namespace

BufferPtr load_boxes(sm_context* context, const sm_array& input, const std::vector<ExtendedLayout>& boxes, bool native,
                     const void* cval) {
    std::vector<uint64_t> elements{0}, rows{0}; // before each box
    for (const ExtendedLayout& box : boxes) {
        elements.push_back(elements.back() + static_cast<uint64_t>(box.elements()));
        rows.push_back(rows.back() + static_cast<uint64_t>(box.length(0) * box.length(1)));
    }
    const uint64_t width = array::dtype_size(native ? input.dtype : uint32_t{SM_FLOAT32});
    BufferPtr out = array::allocate(context, elements.back() * width);
    uint8_t* const target = mutable_data(out.get());
    parallel::parallel_for(rows.back(), 512, [&](unsigned, uint64_t begin, uint64_t end) {
        Seen unused;
        for (size_t i = 0; i < boxes.size(); ++i) {
            const uint64_t from = std::max(begin, rows[i]), to = std::min(end, rows[i + 1]);
            if (from >= to) continue;
            const Loader loader(input, boxes[i], native, /*any_value=*/false, cval, target + elements[i] * width);
            const int64_t row = boxes[i].length(2);
            loader.run(static_cast<int64_t>(from - rows[i]) * row, static_cast<int64_t>(to - rows[i]) * row, unused);
        }
    });
    return out;
}

bool load_extended(const sm_array& input, const ExtendedLayout& layout, bool native, bool specials, const void* cval,
                   sm_buffer* target, uint32_t bands, const std::function<void(int64_t, bool)>& ready) {
    // The address is taken before the first commit: afterwards that would wait for the GPU.
    const Loader loader(input, layout, native, specials, cval, mutable_data(target));
    const uint32_t src_dtype = loader.src_dtype, dst_dtype = loader.dst_dtype;
    const int64_t elements = layout.elements();

    const int slow = layout.dims[0] > 1 ? 0 : 1;
    const int64_t slices = layout.length(slow), slice = elements / slices;
    bands = static_cast<uint32_t>(std::clamp<int64_t>(bands, 1, std::min<int64_t>(slices, max_bands)));
    const auto band_begin = [&](uint64_t band) { return slices * static_cast<int64_t>(band) / bands; };
    // Work is handed out in runs of whole rows, about 128 KiB of input each.
    const int64_t row = layout.length(2), share = std::max<int64_t>(16384, (128 << 10) / static_cast<int64_t>(loader.src_width));
    const int64_t chunk = row >= 2 * share ? share : std::max<int64_t>(1, share / row) * row;
    std::array<int64_t, max_bands + 1> first_chunk{};
    std::array<std::atomic<int64_t>, max_bands> left{};
    for (uint32_t band = 0; band < bands; ++band) {
        const int64_t chunks = ((band_begin(band + 1) - band_begin(band)) * slice + chunk - 1) / chunk;
        first_chunk[band + 1] = first_chunk[band] + chunks;
        left[band].store(chunks, std::memory_order_relaxed);
    }
    // Of float64 values an infinity may be a number out of range.
    const uint32_t most = src_dtype == SM_FLOAT64 ? infinity_bits - 1 : infinity_bits;
    std::array<Seen, parallel::max_lanes> seen{};
    std::atomic<int64_t> next{0};
    std::atomic<bool> negative_zero{false}, stop{false};
    if (dst_dtype == SM_FLOAT32 && layout.mode == SM_NDIMAGE_CONSTANT) {
        uint32_t bits;
        std::memcpy(&bits, cval, sizeof bits);
        negative_zero = bits == 0x80000000u;
    }
    std::mutex ready_mutex;
    uint32_t announced = 0;
    const unsigned lanes = parallel::choose_lanes(static_cast<uint64_t>(elements), lane_bytes / loader.dst_width);
    parallel::run_lanes(lanes, [&](unsigned lane) {
        Seen mine;
        for (uint32_t band = 0; !stop.load(std::memory_order_relaxed);) {
            const int64_t index = next.fetch_add(1, std::memory_order_relaxed);
            if (index >= first_chunk[bands]) break;
            while (index >= first_chunk[band + 1]) ++band;
            const int64_t begin = band_begin(band) * slice + (index - first_chunk[band]) * chunk;
            loader.run(begin, std::min(begin + chunk, band_begin(band + 1) * slice), mine);
            if (mine.values.least == INT32_MIN) negative_zero.store(true, std::memory_order_relaxed);
            if (mine.refused || mine.values.largest > most) stop.store(true, std::memory_order_relaxed);
            if (left[band].fetch_sub(1, std::memory_order_acq_rel) != 1) continue;
            std::lock_guard lock(ready_mutex);
            uint32_t complete = announced;
            while (complete < bands && left[complete].load(std::memory_order_acquire) == 0) ++complete;
            if (complete == announced || stop.load(std::memory_order_relaxed)) continue;
            announced = complete;
            try {
                ready(band_begin(complete), negative_zero.load(std::memory_order_relaxed));
            } catch (...) {
                stop.store(true, std::memory_order_relaxed);
                throw;
            }
        }
        seen[lane] = mine;
    });
    Extent all;
    bool refused = false;
    for (const Seen& mine : seen) {
        all.add(mine.values);
        refused |= mine.refused;
    }
    if (refused || (src_dtype != SM_FLOAT32 && src_dtype != SM_FLOAT64)) return !refused;
    if (all.largest > least_normal_bits) return all.largest <= most;
    if (all.largest != 0 || src_dtype == SM_FLOAT32) return all.largest == 0;
    // A zero may be a float64 number too small.
    const double* const values = static_cast<const double*>(input.data);
    std::atomic<bool> zeros{true};
    parallel::parallel_for(static_cast<uint64_t>(layout.dims[0] * layout.dims[1] * layout.dims[2]), 1 << 16,
                           [&](unsigned, uint64_t begin, uint64_t end) {
                               bool none = true;
                               for (uint64_t i = begin; i < end; ++i) none &= values[i] == 0.0 || !(std::fabs(values[i]) <= DBL_MAX);
                               if (!none) zeros.store(false, std::memory_order_relaxed);
                           });
    return zeros.load(std::memory_order_relaxed);
}

} // namespace sm::detail::ndimage
