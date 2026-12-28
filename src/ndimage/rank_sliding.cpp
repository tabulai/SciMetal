// CPU rank filters along one axis for wide windows, at a cost per sample that
// does not grow with the width.
//
// The samples of a line are cut into blocks as long as the window, so every
// window is the end of one block and the beginning of the next. A block is a
// linked list of its samples in sorted order; taking a sample out, or putting
// it back where it was, takes constant time (J. Suomela, "Median filtering is
// equivalent to sorting", 2014). The blocks of many windows are sorted at once,
// by radix: the sorted samples are dealt out to their blocks in order.
// Windows with NaNs, and zeros where the window has a -0.0, whose results
// depend on SciPy's order of comparisons, are recomputed one at a time, unless
// the call is `loose`: then NaNs come last and a zero may have either sign.
#include "core/lane_memory.hpp"
#include "filters.hpp"
#include "morphology.hpp"
#include "rank_select.hpp"
#include "sm/detail/parallel.hpp"
#include "shares.hpp"

#include <algorithm>
#include <bit>
#include <memory>
#include <type_traits>
#include <vector>

namespace sm::detail::ndimage {
namespace {

// Unsigned integers in the order of the samples, NaNs behind them all.
inline uint64_t sort_key(double x) noexcept {
    if (x != x) return UINT64_MAX;
    const uint64_t bits = std::bit_cast<uint64_t>(x);
    return bits ^ (static_cast<uint64_t>(static_cast<int64_t>(bits) >> 63) | uint64_t{1} << 63);
}
inline uint32_t sort_key(float x) noexcept {
    if (x != x) return UINT32_MAX;
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    return bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | uint32_t{1} << 31);
}
template<class T> requires std::is_unsigned_v<T> inline uint32_t sort_key(T x) noexcept { return x; }

// A key and the place of its sample.
struct Wide {
    uint64_t key, place;
    Wide() = default;
    Wide(uint64_t k, size_t p) noexcept : key(k), place(p) {}
    uint64_t sort() const noexcept { return key; }
    uint32_t at() const noexcept { return static_cast<uint32_t>(place); }
};
struct Packed {
    uint64_t both;
    Packed() = default;
    Packed(uint64_t k, size_t p) noexcept : both(k << 32 | p) {}
    uint64_t sort() const noexcept { return both >> 32; }
    uint32_t at() const noexcept { return static_cast<uint32_t>(both); }
};

// Radix sort of entries by their keys, 11 bits per pass.
template<class Entry> class Sorter {
public:
    explicit Sorter(size_t most) : from_(most), to_(most), counts_(buckets * 6) {}
    Entry* entries() noexcept { return from_.get(); }

    // `varying`: the bits in which any two keys differ.
    const Entry* sort(size_t n, uint64_t varying) {
        const int high = 64 - std::countl_zero(varying), low = std::max(high - 3 * digit, 0);
        passes(n, low, high);
        // Three passes order nearly all 64-bit samples; long runs that agree so far need the rest.
        if (low > 0 && !settle(n)) {
            passes(n, 0, low);
            passes(n, low, high);
        }
        return from_.get();
    }

private:
    static constexpr int digit = 11;
    static constexpr size_t buckets = size_t{1} << digit;

    void passes(size_t n, int low, int high) {
        const int count = (high - low + digit - 1) / digit;
        const uint64_t mask = high < 64 ? (uint64_t{1} << high) - 1 : ~uint64_t{0};  // of the bits above, some are already sorted
        std::fill_n(counts_.begin(), static_cast<size_t>(count) * buckets, 0u);
        const Entry* const all = from_.get();
        for (size_t i = 0; i < n; ++i) {
            uint64_t key = (all[i].sort() & mask) >> low;
            for (int p = 0; p < count; ++p, key >>= digit) ++counts_[static_cast<size_t>(p) * buckets + (key & (buckets - 1))];
        }
        for (int p = 0; p < count; ++p) {
            uint32_t* const start = counts_.data() + static_cast<size_t>(p) * buckets;
            uint32_t total = 0;
            for (size_t b = 0; b < buckets; ++b) total += std::exchange(start[b], total);
            const Entry* const from = from_.get();
            Entry* const to = to_.get();
            const int shift = low + p * digit;
            for (size_t i = 0; i < n; ++i) to[start[(from[i].sort() & mask) >> shift & (buckets - 1)]++] = from[i];
            std::swap(from_, to_);
        }
    }
    // Insertion sort of an almost sorted sequence; false if it takes too many moves.
    bool settle(size_t n) {
        Entry* const all = from_.get();
        size_t moves = 0;
        for (size_t i = 1; i < n; ++i) {
            if (all[i].sort() >= all[i - 1].sort()) continue;
            const Entry entry = all[i];
            size_t j = i;
            do all[j] = all[j - 1];
            while (--j > 0 && all[j - 1].sort() > entry.sort());
            all[j] = entry;
            if ((moves += i - j) > n) return false;
        }
        return true;
    }

    cpu::LaneArray<Entry> from_, to_;
    std::vector<uint32_t> counts_;
};

// Filters several lines of samples together.
template<class T> class Slider {
public:
    // At most `most` samples in all lines of a run.
    Slider(size_t width, size_t rank, size_t most, bool loose)
        : width_(width), rank_(rank), loose_(loose), sorter_(most), samples_(most), nodes_(most + 2 * (most / width) + 2),
          window_(width) {}

    // The samples of a line, which has outputs + width - 1 of them.
    T* line(size_t i, size_t outputs) noexcept { return samples_.get() + i * (outputs + width_ - 1); }

    // out[line * outputs + i] is of the window of samples i .. i + width - 1 of the line.
    void run(size_t lines, size_t outputs, T* out) {
        const size_t size = outputs + width_ - 1, total = lines * size, blocks = (size + width_ - 1) / width_;
        const T* const samples = samples_.get();
        if (lines != lines_ || outputs != outputs_) {
            for (size_t p = 0; p < total; ++p)
                nodes_[p].tail = static_cast<uint32_t>(total + p / size * blocks + p % size / width_);
            lines_ = lines;
            outputs_ = outputs;
        }

        const uint64_t first = sort_key(samples[0]);
        uint64_t varying = 0;
        auto* const entries = sorter_.entries();
        for (size_t p = 0; p < total; ++p) {
            const uint64_t key = sort_key(samples[p]);
            varying |= key ^ first;
            entries[p] = {key, p};
        }
        const auto* const sorted = sorter_.sort(total, varying);
        Node* const nodes = nodes_.data();
        for (size_t t = total; t < total + lines * blocks; ++t) nodes[t].previous = static_cast<uint32_t>(t), nodes[t].order = UINT32_MAX;
        for (size_t i = 0; i < total; ++i) {
            const uint32_t p = sorted[i].at(), tail = nodes[p].tail, last = nodes[tail].previous;
            nodes[p].order = static_cast<uint32_t>(i);
            nodes[p].previous = last;
            nodes[last].next = p;
            nodes[tail].previous = p;
        }
        for (size_t t = total; t < total + lines * blocks; ++t) nodes[nodes[t].previous].next = static_cast<uint32_t>(t);

        bool special = false;
        if constexpr (std::is_floating_point_v<T>) special = !loose_ && has_special(samples, total);
        for (size_t i = 0; i < lines; ++i) {
            slide(static_cast<uint32_t>(i * size), static_cast<uint32_t>(total + i * blocks), outputs, out + i * outputs);
            if constexpr (std::is_floating_point_v<T>)
                if (special) repair(samples + i * size, outputs, out + i * outputs);
        }
    }

private:
    struct Node {
        uint32_t next, previous;  // in the block's sorted order, which ends and begins with the tail
        uint32_t order;           // among all samples, larger for tails
        uint32_t tail;
    };

    // Each block has `rank_` samples below the wanted one between them: `below`
    // of the first block, whose next one is a, and the others of the second, whose next one is b.
    void slide(uint32_t begin, uint32_t tail, size_t outputs, T* out) noexcept {
        Node* const nodes = nodes_.data();
        const T* const samples = samples_.get();
        const uint32_t width = static_cast<uint32_t>(width_), end = begin + static_cast<uint32_t>(outputs) + width - 1;
        uint32_t a = nodes[tail].next;
        for (size_t i = 0; i < rank_; ++i) a = nodes[a].next;
        out[0] = samples[a];
        for (size_t i = 1; i < outputs; begin += width) {
            const uint32_t after = begin + width;
            for (uint32_t p = std::min(after + width, end); p-- > after;) {
                const Node& node = nodes[p];
                nodes[node.previous].next = node.next;
                nodes[node.next].previous = node.previous;
            }
            uint32_t b = ++tail, below = static_cast<uint32_t>(rank_);
            const uint32_t steps = static_cast<uint32_t>(std::min<size_t>(width, outputs - i));
            for (uint32_t step = 0; step < steps; ++step) {
                const uint32_t p = begin + step, q = after + step;
                const Node leaving = nodes[p];
                nodes[leaving.previous].next = leaving.next;
                nodes[leaving.next].previous = leaving.previous;
                const bool low = leaving.order < nodes[a].order;
                a = p == a ? leaving.next : a;
                const bool some = below > 0;
                a = !low && some ? nodes[a].previous : a;
                below -= some;

                const Node coming = nodes[q];
                nodes[coming.previous].next = q;
                nodes[coming.next].previous = q;
                b = coming.order < nodes[b].order ? nodes[b].previous : b;

                const Node at_a = nodes[a], at_b = nodes[b];
                const bool first = at_a.order < at_b.order;
                a = some && first ? at_a.next : a;
                b = some && !first ? at_b.next : b;
                below += some && first;
                out[i + step] = samples[nodes[a].order < nodes[b].order ? a : b];
            }
            i += steps;
            a = b;
        }
    }

    static bool has_special(const T* samples, size_t n) noexcept {
        if (simd::has_negative_zero(samples, n)) return true;
        bool nan = false;
        for (size_t i = 0; i < n; ++i) nan |= samples[i] != samples[i];
        return nan;
    }
    void repair(const T* samples, size_t outputs, T* out) {
        size_t nans = 0, zeros = 0;  // in the window; the latter -0.0
        const auto count = [&](size_t i, size_t by) {
            nans += samples[i] != samples[i] ? by : 0;
            zeros += samples[i] == 0 && std::signbit(samples[i]) ? by : 0;
        };
        for (size_t i = 0; i + 1 < width_; ++i) count(i, 1);
        for (size_t i = 0; i < outputs; ++i) {
            count(i + width_ - 1, 1);
            if (nans || (zeros && out[i] == 0)) {
                std::copy_n(samples + i, width_, window_.begin());
                out[i] = static_cast<T>(select_rank(window_.data(), width_, rank_, Order::scipy));
            }
            count(i, SIZE_MAX);
        }
    }

    size_t width_, rank_, lines_ = 0, outputs_ = 0;
    bool loose_;
    Sorter<std::conditional_t<sizeof(T) == 8, Wide, Packed>> sorter_;
    cpu::LaneArray<T> samples_;
    std::vector<Node> nodes_;
    std::vector<double> window_;
};

template<class In> void filter(const RankPlan& plan, uint32_t axis, const void* input_raw, void* output_raw, bool loose) {
    using T = typename Samples<In>::T;
    const In* const input = static_cast<const In*>(input_raw);
    const T cval = Samples<In>::load(array::cast_double_ndimage<In>(plan.cval));
    const uint64_t length = plan.shape.dims[axis], width = plan.fshape[axis];
    uint64_t stride = 1;
    for (uint32_t d = axis + 1; d < plan.shape.ndim; ++d) stride *= plan.shape.dims[d];
    const uint64_t lines = plan.shape.elements / length;

    // A task is a part of a long line or some short lines. Parts share all but
    // a window of their samples with nobody, so they are not cut too short.
    const unsigned most_lanes = parallel::hardware_lanes();
    const uint64_t room = std::clamp<uint64_t>(plan.shape.elements / (3 * most_lanes), std::max<uint64_t>(2048, 2 * width),
                                               std::max<uint64_t>(16384, 4 * width));
    const uint64_t outputs = length <= room ? length : std::max(room / width, uint64_t{1}) * width;
    const uint64_t together = std::max<uint64_t>(room / (length + width), 1);
    const uint64_t parts = (length + outputs - 1) / outputs, tasks = (lines + together - 1) / together * parts;
    const unsigned lanes = static_cast<unsigned>(std::min<uint64_t>(most_lanes, tasks));

    parallel::Shares shares(tasks, lanes, 2);
    parallel::run_lanes(lanes, [&](unsigned lane) {
        uint64_t task, end;
        bool fresh;
        if (!shares.next(lane, 1, task, end, fresh)) return;
        Slider<T> slider(width, plan.rank, together * (outputs + width - 1), loose);
        const cpu::LaneArray<T> results(together * outputs);
        do for (; task < end; ++task) {
            const uint64_t first_line = task / parts * together, count = std::min(together, lines - first_line);
            const int64_t from = static_cast<int64_t>(task % parts * outputs);
            const uint64_t n = std::min(outputs, length - static_cast<uint64_t>(from));
            const auto base = [&](uint64_t i) {  // element 0 of a line
                const uint64_t line = first_line + i;
                return line / stride * length * stride + line % stride;
            };
            for (uint64_t i = 0; i < count; ++i) {
                const In* const at = input + base(i);
                T* const to = slider.line(i, n);
                const int64_t start = from + plan.start[axis], size = static_cast<int64_t>(n + width - 1);
                const int64_t inside = std::clamp<int64_t>(-start, 0, size);
                const int64_t outside = std::clamp<int64_t>(static_cast<int64_t>(length) - start, inside, size);
                const auto edge = [&](int64_t j) {
                    const int64_t place = extend(start + j, static_cast<int64_t>(length), plan.mode);
                    to[j] = place < 0 ? cval : Samples<In>::load(at[static_cast<uint64_t>(place) * stride]);
                };
                for (int64_t j = 0; j < inside; ++j) edge(j);
                if (stride == 1) for (int64_t j = inside; j < outside; ++j) to[j] = Samples<In>::load(at[start + j]);
                else for (int64_t j = inside; j < outside; ++j) to[j] = Samples<In>::load(at[static_cast<uint64_t>(start + j) * stride]);
                for (int64_t j = outside; j < size; ++j) edge(j);
            }
            slider.run(count, n, results.get());
            for (uint64_t i = 0; i < count; ++i) {
                const T* const values = results.get() + i * n;
                const uint64_t at = base(i) + static_cast<uint64_t>(from) * stride;
                if (plan.in_dtype == plan.out_dtype) {
                    In* const to = static_cast<In*>(output_raw) + at;
                    if (stride == 1) for (uint64_t j = 0; j < n; ++j) to[j] = Samples<In>::value(values[j]);
                    else for (uint64_t j = 0; j < n; ++j) to[j * stride] = Samples<In>::value(values[j]);
                } else {
                    for (uint64_t j = 0; j < n; ++j) {
                        const double value = static_cast<double>(Samples<In>::value(values[j]));
                        store_dense_row(plan.out_dtype, output_raw, at + j * stride, &value, 1);
                    }
                }
            }
        } while (shares.next(lane, 1, task, end, fresh));
    });
}

} // namespace

bool run_cpu_rank_sliding(const RankPlan& plan, const void* input, void* output, bool loose) {
    if (!plan.all_true_footprint) return false;
    uint32_t axis = plan.shape.ndim;
    for (uint32_t d = 0; d < plan.shape.ndim; ++d) {
        if (plan.fshape[d] == 1) continue;
        if (axis != plan.shape.ndim) return false;
        axis = d;
    }
    if (axis == plan.shape.ndim) return false;
    // Selection networks are faster for shorter windows; within rows they share more work than across them.
    const uint32_t width = plan.fshape[axis];
    const uint64_t bytes = array::dtype_size(plan.in_dtype);
    const uint32_t shortest = axis + 1 == plan.shape.ndim ? (bytes == 8 ? 118 : bytes == 4 ? 200 : bytes == 2 ? 230 : 320)
                                                          : (bytes == 8 ? 64 : bytes == 4 ? 80 : bytes == 2 ? 120 : 160);
    if (width < shortest || width > 65536) return false;
    switch (plan.in_dtype) {
    case SM_FLOAT64: filter<double>(plan, axis, input, output, loose); break;
    case SM_FLOAT32: filter<float>(plan, axis, input, output, loose); break;
    case SM_BOOL:
    case SM_UINT8: filter<uint8_t>(plan, axis, input, output, loose); break;
    case SM_UINT16: filter<uint16_t>(plan, axis, input, output, loose); break;
    case SM_UINT32: filter<uint32_t>(plan, axis, input, output, loose); break;
    case SM_UINT64: filter<uint64_t>(plan, axis, input, output, loose); break;
    case SM_INT8: filter<int8_t>(plan, axis, input, output, loose); break;
    case SM_INT16: filter<int16_t>(plan, axis, input, output, loose); break;
    case SM_INT32: filter<int32_t>(plan, axis, input, output, loose); break;
    case SM_INT64: filter<int64_t>(plan, axis, input, output, loose); break;
    default: return false;
    }
    return true;
}

} // namespace sm::detail::ndimage
