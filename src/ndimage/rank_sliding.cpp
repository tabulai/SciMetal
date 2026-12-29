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
#include <array>
#include <bit>
#include <cmath>
#include <limits>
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

// Fast 11-bit / 8-bit radix sort for 1D sliding rank filters.
template<class Entry> class Sorter {
public:
    explicit Sorter(size_t most) : from_(most), to_(most), counts_(buckets11 * 6) {}
    Entry* entries() noexcept { return from_.get(); }

    // `varying`: the bits in which any two keys differ.
    const Entry* sort(size_t n, uint64_t varying) {
        if (!varying || n <= 1) return from_.get();
        const int high = 64 - std::countl_zero(varying);
        if (high <= 16) {
            passes<8>(n, 0, high, varying);
            return from_.get();
        }
        const int low = std::max(high - 3 * digit11, 0);
        passes<11>(n, low, high, varying);
        if (low > 0 && !settle(n)) {
            passes<11>(n, 0, low, varying);
            passes<11>(n, low, high, varying);
        }
        return from_.get();
    }

private:
    static constexpr int digit11 = 11;
    static constexpr size_t buckets11 = size_t{1} << digit11;

    template<int Digit>
    void passes(size_t n, int low, int high, uint64_t) {
        constexpr size_t Buckets = size_t{1} << Digit;
        constexpr uint64_t BMask = Buckets - 1;
        const int count = (high - low + Digit - 1) / Digit;
        const uint64_t mask = high < 64 ? (uint64_t{1} << high) - 1 : ~uint64_t{0};  // of the bits above, some are already sorted
        std::fill_n(counts_.begin(), static_cast<size_t>(count) * Buckets, 0u);
        const Entry* const all = from_.get();
        for (size_t i = 0; i < n; ++i) {
            uint64_t key = (all[i].sort() & mask) >> low;
            for (int p = 0; p < count; ++p, key >>= Digit) ++counts_[static_cast<size_t>(p) * Buckets + (key & BMask)];
        }
        for (int p = 0; p < count; ++p) {
            uint32_t* const start = counts_.data() + static_cast<size_t>(p) * Buckets;
            uint32_t total = 0;
            for (size_t b = 0; b < Buckets; ++b) total += std::exchange(start[b], total);
            const Entry* const from = from_.get();
            Entry* const to = to_.get();
            const int shift = low + p * Digit;
            for (size_t i = 0; i < n; ++i) to[start[((from[i].sort() & mask) >> shift) & BMask]++] = from[i];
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
        return simd::has_nan(samples, n);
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

// Van Herk Top-K 1D sliding rank filter when k_edge = min(rank, width - 1 - rank) <= 7.
// O(1) amortized work per element with ~99% fast-skip rate on wide windows (e.g., rank=2, width=1023)!
template<class In>
bool run_top_k(const RankPlan& plan, uint32_t axis, const void* input_raw, void* output_raw, bool loose) {
    using T = typename Samples<In>::T;
    const uint64_t width = plan.fshape[axis];
    const uint64_t rank = plan.rank;
    const bool from_high = rank > (width - 1) - rank;
    const uint64_t k_edge = from_high ? (width - 1 - rank) : rank;
    if (k_edge > 7 || width < 16 || width > 65536) return false;
    const size_t K = static_cast<size_t>(k_edge) + 1; // 2..8

    const In* const input = static_cast<const In*>(input_raw);
    const T cval = Samples<In>::load(array::cast_double_ndimage<In>(plan.cval));
    const uint64_t length = plan.shape.dims[axis];
    uint64_t stride = 1;
    for (uint32_t d = axis + 1; d < plan.shape.ndim; ++d) stride *= plan.shape.dims[d];
    const uint64_t lines = plan.shape.elements / length;

    const unsigned most_lanes = parallel::hardware_lanes();
    const uint64_t chunk_out = std::clamp<uint64_t>(length / (2 * most_lanes), std::max<uint64_t>(2048, width), std::max<uint64_t>(16384, 4 * width));
    const uint64_t outputs = length <= chunk_out ? length : std::max<uint64_t>(chunk_out / width, 1) * width;
    const uint64_t parts = (length + outputs - 1) / outputs;
    const uint64_t tasks = lines * parts;
    const unsigned lanes = static_cast<unsigned>(std::min<uint64_t>(most_lanes, tasks));

    auto run_k = [&]<size_t KC, bool High>() {
        auto better = [](T a, T b) __attribute__((always_inline)) noexcept -> bool {
            if constexpr (High) return a > b;
            else return a < b;
        };
        auto worse_val = [](T a, T b) __attribute__((always_inline)) noexcept -> T {
            if constexpr (High) return a < b ? a : b;
            else return a > b ? a : b;
        };
        auto better_val = [](T a, T b) __attribute__((always_inline)) noexcept -> T {
            if constexpr (High) return a > b ? a : b;
            else return a < b ? a : b;
        };
        const T worst_init = High ? (std::numeric_limits<T>::has_infinity ? -std::numeric_limits<T>::infinity() : std::numeric_limits<T>::lowest())
                                  : (std::numeric_limits<T>::has_infinity ? std::numeric_limits<T>::infinity() : std::numeric_limits<T>::max());

        parallel::Shares shares(tasks, lanes, 2);
        parallel::run_lanes(lanes, [&](unsigned lane) {
            uint64_t task, end;
            bool fresh;
            if (!shares.next(lane, 1, task, end, fresh)) return;
            cpu::LaneArray<T> buf(outputs + width);
            cpu::LaneArray<T> results(outputs);
            std::vector<std::array<T, KC>> suf(width);
            std::vector<double> win;
            do for (; task < end; ++task) {
                const uint64_t line = task / parts;
                const int64_t from = static_cast<int64_t>(task % parts * outputs);
                const uint64_t n = std::min(outputs, length - static_cast<uint64_t>(from));
                const uint64_t base = line / stride * length * stride + line % stride;
                const In* const at = input + base;
                T* const s = buf.get();
                const int64_t start = from + plan.start[axis], sz = static_cast<int64_t>(n + width - 1);
                const int64_t inside = std::clamp<int64_t>(-start, 0, sz);
                const int64_t outside = std::clamp<int64_t>(static_cast<int64_t>(length) - start, inside, sz);
                const auto edge = [&](int64_t j) {
                    const int64_t place = extend(start + j, static_cast<int64_t>(length), plan.mode);
                    s[j] = place < 0 ? cval : Samples<In>::load(at[static_cast<uint64_t>(place) * stride]);
                };
                for (int64_t j = 0; j < inside; ++j) edge(j);
                if (stride == 1) for (int64_t j = inside; j < outside; ++j) s[j] = Samples<In>::load(at[start + j]);
                else for (int64_t j = inside; j < outside; ++j) s[j] = Samples<In>::load(at[static_cast<uint64_t>(start + j) * stride]);
                for (int64_t j = outside; j < sz; ++j) edge(j);

                bool has_nan = false, has_neg0 = false;
                if constexpr (std::is_floating_point_v<T>) {
                    has_nan = simd::has_nan(s, static_cast<size_t>(sz));
                    if (!loose && !has_nan) has_neg0 = simd::has_negative_zero(s, static_cast<size_t>(sz));
                }
                T* const out = results.get();
                if (has_nan) {
                    // Rare fallback when NaNs are present: exact per-window selection.
                    win.resize(width);
                    const Order ord = loose ? Order::nans_last : Order::scipy;
                    for (uint64_t i = 0; i < n; ++i) {
                        std::copy_n(s + i, width, win.begin());
                        out[i] = static_cast<T>(select_rank(win.data(), width, rank, ord));
                    }
                } else {
                    for (uint64_t pos = 0; pos < n; pos += width) {
                        const uint64_t rem = std::min(width, n - pos);
                        const T* const p = s + pos;
                        std::array<T, KC> top;
                        top.fill(worst_init);
                        for (uint64_t j = width; j-- > 0;) {
                            const T x = p[j];
                            if (better(x, top[KC - 1])) {
                                size_t m = KC - 1;
                                while (m > 0 && better(x, top[m - 1])) { top[m] = top[m - 1]; --m; }
                                top[m] = x;
                            }
                            suf[j] = top;
                        }
                        out[pos] = suf[0][KC - 1];
                        std::array<T, KC> pre;
                        pre.fill(worst_init);
                        for (uint64_t j = 1; j < rem; ++j) {
                            const T x = p[width + j - 1];
                            if (better(x, pre[KC - 1])) {
                                size_t m = KC - 1;
                                while (m > 0 && better(x, pre[m - 1])) { pre[m] = pre[m - 1]; --m; }
                                pre[m] = x;
                            }
                            // K-th best of suf[j][0..KC-1] U pre[0..KC-1]:
                            // best of { suf[j][KC-1], pre[KC-1], worst(suf[j][a], pre[KC-2-a]) for a=0..KC-2 }!
                            T ans = better_val(suf[j][KC - 1], pre[KC - 1]);
                            for (size_t a = 0; a + 1 < KC; ++a) {
                                ans = better_val(ans, worse_val(suf[j][a], pre[KC - 2 - a]));
                            }
                            out[pos + j] = ans;
                        }
                    }
                    if constexpr (std::is_floating_point_v<T>) {
                        if (!loose && has_neg0) {
                            win.resize(width);
                            size_t zeros = 0;
                            for (size_t j = 0; j + 1 < width; ++j) zeros += (s[j] == 0 && std::signbit(s[j]));
                            for (uint64_t i = 0; i < n; ++i) {
                                zeros += (s[i + width - 1] == 0 && std::signbit(s[i + width - 1]));
                                if (zeros && out[i] == 0) {
                                    std::copy_n(s + i, width, win.begin());
                                    out[i] = static_cast<T>(select_rank(win.data(), width, rank, Order::scipy));
                                }
                                zeros -= (s[i] == 0 && std::signbit(s[i]));
                            }
                        }
                    }
                }
                const uint64_t dst_at = base + static_cast<uint64_t>(from) * stride;
                if (plan.in_dtype == plan.out_dtype) {
                    In* const to = static_cast<In*>(output_raw) + dst_at;
                    if (stride == 1) for (uint64_t j = 0; j < n; ++j) to[j] = Samples<In>::value(out[j]);
                    else for (uint64_t j = 0; j < n; ++j) to[j * stride] = Samples<In>::value(out[j]);
                } else {
                    for (uint64_t j = 0; j < n; ++j) {
                        const double v = static_cast<double>(Samples<In>::value(out[j]));
                        store_dense_row(plan.out_dtype, output_raw, dst_at + j * stride, &v, 1);
                    }
                }
            } while (shares.next(lane, 1, task, end, fresh));
        });
    };
    auto dispatch_high = [&]<size_t KC>() {
        if (from_high) run_k.template operator()<KC, true>();
        else run_k.template operator()<KC, false>();
    };
    switch (K) {
    case 2: dispatch_high.template operator()<2>(); return true;
    case 3: dispatch_high.template operator()<3>(); return true;
    case 4: dispatch_high.template operator()<4>(); return true;
    case 5: dispatch_high.template operator()<5>(); return true;
    case 6: dispatch_high.template operator()<6>(); return true;
    case 7: dispatch_high.template operator()<7>(); return true;
    case 8: dispatch_high.template operator()<8>(); return true;
    default: return false;
    }
}

// Constant-time O(1) 2-level 256-bin histogram sliding rank filter for 8-bit integers (544 B fits in 9 L1D cache lines).
template<class In>
bool run_hist_int(const RankPlan& plan, uint32_t axis, const void* input_raw, void* output_raw) {
    if constexpr (sizeof(In) != 1 || !std::is_integral_v<In>) {
        (void)plan; (void)axis; (void)input_raw; (void)output_raw;
        return false;
    } else {
        using T = typename Samples<In>::T;
        const uint64_t width = plan.fshape[axis];
        if (width < 16 || width > 65535) return false;
        const uint32_t rank = plan.rank;
        const In* const input = static_cast<const In*>(input_raw);
        const T cval = Samples<In>::load(array::cast_double_ndimage<In>(plan.cval));
        const uint64_t length = plan.shape.dims[axis];
        uint64_t stride = 1;
        for (uint32_t d = axis + 1; d < plan.shape.ndim; ++d) stride *= plan.shape.dims[d];
        const uint64_t lines = plan.shape.elements / length;

        const unsigned most_lanes = parallel::hardware_lanes();
        const uint64_t target_out = std::clamp<uint64_t>(plan.shape.elements / (2 * most_lanes), std::max<uint64_t>(1024, width), 16384);
        const uint64_t outputs = length <= target_out ? length : target_out;
        const uint64_t parts = (length + outputs - 1) / outputs;
        const uint64_t tasks = lines * parts;
        const unsigned lanes = static_cast<unsigned>(std::min<uint64_t>(most_lanes, tasks));

        parallel::Shares shares(tasks, lanes, 2);
        parallel::run_lanes(lanes, [&](unsigned lane) {
            uint64_t task, end;
            bool fresh;
            if (!shares.next(lane, 1, task, end, fresh)) return;
            cpu::LaneArray<T> buf(outputs + width);
            cpu::LaneArray<T> results(outputs);
            uint16_t fine[256] = {};
            uint16_t coarse[16] = {};

            do for (; task < end; ++task) {
                const uint64_t line = task / parts;
                const int64_t from = static_cast<int64_t>(task % parts * outputs);
                const uint64_t n = std::min(outputs, length - static_cast<uint64_t>(from));
                const uint64_t base = line / stride * length * stride + line % stride;
                const In* const at = input + base;
                T* const s = buf.get();
                const int64_t start = from + plan.start[axis], sz = static_cast<int64_t>(n + width - 1);
                const int64_t inside = std::clamp<int64_t>(-start, 0, sz);
                const int64_t outside = std::clamp<int64_t>(static_cast<int64_t>(length) - start, inside, sz);
                const auto edge = [&](int64_t j) {
                    const int64_t place = extend(start + j, static_cast<int64_t>(length), plan.mode);
                    s[j] = place < 0 ? cval : Samples<In>::load(at[static_cast<uint64_t>(place) * stride]);
                };
                for (int64_t j = 0; j < inside; ++j) edge(j);
                if (stride == 1) for (int64_t j = inside; j < outside; ++j) s[j] = Samples<In>::load(at[start + j]);
                else for (int64_t j = inside; j < outside; ++j) s[j] = Samples<In>::load(at[static_cast<uint64_t>(start + j) * stride]);
                for (int64_t j = outside; j < sz; ++j) edge(j);

                T* const out = results.get();
                for (uint64_t j = 0; j < width; ++j) {
                    const uint32_t v = s[j];
                    ++fine[v]; ++coarse[v >> 4];
                }
                uint32_t c_idx = 0, below = 0;
                while (below + coarse[c_idx] <= rank) below += coarse[c_idx++];
                auto find_val = [&]() __attribute__((always_inline)) noexcept -> T {
                    while (below > rank) below -= coarse[--c_idx];
                    while (below + coarse[c_idx] <= rank) below += coarse[c_idx++];
                    uint32_t acc = below;
                    uint32_t v = c_idx << 4;
                    while (acc + fine[v] <= rank) acc += fine[v++];
                    return static_cast<T>(v);
                };
                out[0] = find_val();
                for (uint64_t i = 1; i < n; ++i) {
                    const uint32_t old_v = s[i - 1], new_v = s[i + width - 1];
                    --fine[old_v]; --coarse[old_v >> 4];
                    ++fine[new_v]; ++coarse[new_v >> 4];
                    below -= (old_v >> 4) < c_idx;
                    below += (new_v >> 4) < c_idx;
                    out[i] = find_val();
                }
                for (uint64_t j = n - 1; j < n - 1 + width; ++j) {
                    const uint32_t v = s[j];
                    fine[v] = 0; coarse[v >> 4] = 0;
                }
                const uint64_t dst_at = base + static_cast<uint64_t>(from) * stride;
                if (plan.in_dtype == plan.out_dtype) {
                    In* const to = static_cast<In*>(output_raw) + dst_at;
                    if (stride == 1) for (uint64_t j = 0; j < n; ++j) to[j] = Samples<In>::value(out[j]);
                    else for (uint64_t j = 0; j < n; ++j) to[j * stride] = Samples<In>::value(out[j]);
                } else {
                    for (uint64_t j = 0; j < n; ++j) {
                        const double v = static_cast<double>(Samples<In>::value(out[j]));
                        store_dense_row(plan.out_dtype, output_raw, dst_at + j * stride, &v, 1);
                    }
                }
            } while (shares.next(lane, 1, task, end, fresh));
        });
        return true;
    }
}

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
    uint64_t outputs = length <= room ? length : std::max(room / width, uint64_t{1}) * width;
    if (lines == 1 && length >= 16384 && most_lanes >= 4) {
        // Choose a lane-balanced partition count so no trailing straggler task triggers an extra wave.
        const uint64_t target_parts = length / (2 * most_lanes) >= std::max<uint64_t>(1024, width)
                                          ? uint64_t{2} * most_lanes
                                          : static_cast<uint64_t>(most_lanes);
        if (length >= target_parts * std::max<uint64_t>(512, width)) {
            outputs = (length + target_parts - 1) / target_parts;
        }
    }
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
    const uint32_t width = plan.fshape[axis];
    if (width > 65536) return false;
    // Try Van Herk Top-K first for extreme-adjacent ranks (k <= 7, width >= 16)!
    const uint32_t k_edge = std::min(plan.rank, width - 1 - plan.rank);
    if (k_edge <= 7 && width >= 16) {
        switch (plan.in_dtype) {
        case SM_FLOAT64: if (run_top_k<double>(plan, axis, input, output, loose)) return true; break;
        case SM_FLOAT32: if (run_top_k<float>(plan, axis, input, output, loose)) return true; break;
        case SM_BOOL:
            if (plan.mode != SM_NDIMAGE_CONSTANT || plan.cval == 0.0 || plan.cval == 1.0)
                if (run_top_k<uint8_t>(plan, axis, input, output, loose)) return true;
            break;
        case SM_UINT8:   if (run_top_k<uint8_t>(plan, axis, input, output, loose)) return true; break;
        case SM_UINT16:  if (run_top_k<uint16_t>(plan, axis, input, output, loose)) return true; break;
        case SM_UINT32:  if (run_top_k<uint32_t>(plan, axis, input, output, loose)) return true; break;
        case SM_UINT64:  if (run_top_k<uint64_t>(plan, axis, input, output, loose)) return true; break;
        case SM_INT8:    if (run_top_k<int8_t>(plan, axis, input, output, loose)) return true; break;
        case SM_INT16:   if (run_top_k<int16_t>(plan, axis, input, output, loose)) return true; break;
        case SM_INT32:   if (run_top_k<int32_t>(plan, axis, input, output, loose)) return true; break;
        case SM_INT64:   if (run_top_k<int64_t>(plan, axis, input, output, loose)) return true; break;
        default: break;
        }
    }
    // Constant-time O(1) histogram for 8-bit & 16-bit integers (width >= 32)!
    if (width >= 32 && width <= 65535) {
        switch (plan.in_dtype) {
        case SM_BOOL:
            if (plan.mode != SM_NDIMAGE_CONSTANT || plan.cval == 0.0 || plan.cval == 1.0)
                if (run_hist_int<uint8_t>(plan, axis, input, output)) return true;
            break;
        case SM_UINT8:  if (run_hist_int<uint8_t>(plan, axis, input, output)) return true; break;
        case SM_INT8:   if (run_hist_int<int8_t>(plan, axis, input, output)) return true; break;
        case SM_UINT16: if (run_hist_int<uint16_t>(plan, axis, input, output)) return true; break;
        case SM_INT16:  if (run_hist_int<int16_t>(plan, axis, input, output)) return true; break;
        default: break;
        }
    }
    // Selection networks are faster for shorter windows; within rows they share more work than across them.
    const uint64_t bytes = array::dtype_size(plan.in_dtype);
    const uint32_t shortest = axis + 1 == plan.shape.ndim ? (bytes == 8 ? 118 : bytes == 4 ? 200 : bytes == 2 ? 230 : 320)
                                                          : (bytes == 8 ? 64 : bytes == 4 ? 80 : bytes == 2 ? 120 : 160);
    if (width < shortest) return false;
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
