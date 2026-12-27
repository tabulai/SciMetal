// CPU rank filters by selection networks (rank_network.hpp): many windows at
// once in the input's own type. Rows are extended by the boundary mode and
// split into the program's phases once, then shared by all windows they meet.
// NaNs and mixed signed zeros, whose results depend on SciPy's order of
// comparisons, are recomputed one window at a time.
#include "morphology.hpp"
#include "filters.hpp"
#include "rank_machine.hpp"
#include "rank_select.hpp"
#include "sm/detail/parallel.hpp"

#include <array>
#include <bit>
#include <list>
#include <mutex>
#include <type_traits>

namespace sm::detail::ndimage {
namespace {

using network::Machine;
using network::Program;

// The type in which samples are compared: unsigned integers after flipping the
// sign bit, and double for 64-bit integers, as SciPy compares them.
template<class In> struct Samples {
    using T = std::conditional_t<sizeof(In) == 8, double,
              std::conditional_t<std::is_floating_point_v<In>, In, std::make_unsigned_t<std::conditional_t<std::is_integral_v<In>, In, int>>>>;
    static SM_SIMD_INLINE T load(In x) noexcept {
        if constexpr (std::is_signed_v<In> && std::is_integral_v<In> && sizeof(In) < 8)
            return static_cast<T>(static_cast<T>(x) ^ (T{1} << (8 * sizeof(In) - 1)));
        else return static_cast<T>(x);
    }
    static SM_SIMD_INLINE In value(T x) noexcept {
        if constexpr (std::is_same_v<In, T>) return x;
        else if constexpr (sizeof(In) == 8) return array::cast_double_ndimage<In>(x);
        else return static_cast<In>(static_cast<T>(x ^ (T{1} << (8 * sizeof(In) - 1))));
    }
};

// Everything the lanes share about one call.
struct Layout {
    using Offsets = std::array<int64_t, SM_MAX_NDIM>;
    uint32_t outer_axes = 0;
    int64_t width = 1, height = 1, planes = 1;  // last axis, the one before it, all others
    std::array<int64_t, SM_MAX_NDIM> strides{}; // of the outer axes, in rows
    std::vector<Offsets> sources;               // outer offsets of each source row
    std::vector<std::vector<network::Tap>> taps;  // per output row computed together, in footprint order
    int64_t left = 0;                           // position of the leftmost tap relative to its pixel
};

Layout make_layout(const RankPlan& plan) {
    Layout layout;
    const uint32_t ndim = plan.shape.ndim, last = ndim - 1;
    layout.outer_axes = last;
    layout.width = static_cast<int64_t>(plan.shape.dims[last]);
    int64_t stride = 1;
    for (uint32_t d = last; d-- > 0;) {
        layout.strides[d] = stride;
        stride *= static_cast<int64_t>(plan.shape.dims[d]);
    }
    if (last) layout.height = static_cast<int64_t>(plan.shape.dims[last - 1]);
    layout.planes = stride / layout.height;

    const std::vector<MorphTap>& taps = plan.taps.taps;
    int64_t low = INT64_MAX, high = INT64_MIN;
    layout.left = INT64_MAX;
    for (const MorphTap& tap : taps) {
        layout.left = std::min(layout.left, tap.coord[last]);
        if (last) low = std::min(low, tap.coord[last - 1]), high = std::max(high, tap.coord[last - 1]);
    }
    // Two output rows share most samples of every column of a tall window.
    const int rows = last && layout.height > 1 && high > low ? 2 : 1;
    layout.taps.resize(static_cast<size_t>(rows));
    for (int k = 0; k < rows; ++k) {
        for (const MorphTap& tap : taps) {
            Layout::Offsets offsets{};
            for (uint32_t d = 0; d < last; ++d) offsets[d] = tap.coord[d];
            if (k) ++offsets[last - 1];
            auto found = std::find(layout.sources.rbegin(), layout.sources.rend(), offsets);
            if (found == layout.sources.rend()) {
                layout.sources.push_back(offsets);
                found = layout.sources.rbegin();
            }
            layout.taps[static_cast<size_t>(k)].push_back(
                {static_cast<int>(layout.sources.rend() - found) - 1, static_cast<int>(tap.coord[last] - layout.left)});
        }
    }
    return layout;
}

// Planning takes longer than filtering a small image: keep the last programs.
std::shared_ptr<const Program> find_program(const Layout& layout, int rank) {
    std::vector<int32_t> key{rank, static_cast<int32_t>(layout.taps.size())};
    for (const auto& taps : layout.taps)
        for (const network::Tap& tap : taps) key.push_back(tap.row), key.push_back(tap.column);
    using Entry = std::pair<std::vector<int32_t>, std::shared_ptr<const Program>>;
    static std::mutex mutex;
    static std::list<Entry> recent;
    {
        std::lock_guard lock(mutex);
        for (auto entry = recent.begin(); entry != recent.end(); ++entry) {
            if (entry->first != key) continue;
            recent.splice(recent.begin(), recent, entry);
            return entry->second;
        }
    }
    auto program = std::make_shared<const Program>(network::plan(layout.taps, static_cast<int>(layout.sources.size()), rank));
    std::lock_guard lock(mutex);
    recent.emplace_front(std::move(key), program);
    if (recent.size() > 32) recent.pop_back();
    return program;
}

// One lane: its machine and the source rows it has prepared.
template<class In> class Lane {
    using T = typename Samples<In>::T;
    static constexpr size_t vector = simd::Lanes<T>::count;

public:
    Lane(const RankPlan& plan, const Layout& layout, const Program& program, const In* input, In cval, size_t segment)
        : plan_(plan), layout_(layout), program_(program), machine_(program), input_(input), cval_(cval),
          phases_(static_cast<size_t>(program.phases)), slots_(2 * layout.sources.size()), at_(layout.sources.size()),
          pointers_(layout.sources.size() * phases_), window_(plan.taps.taps.size()) {
        const size_t tiles = segment / phases_ + 1 + static_cast<size_t>(program.reach) + 2 * vector;
        stride_ = (tiles * sizeof(T) + 127) / 128 * 128 / sizeof(T);
        samples_.reset(new T[stride_ * phases_ * slots_.size() + 128 / sizeof(T)]);
        buffer_.reset(new T[machine_.tiles() * phases_]);
    }

    // Output rows y .. y + program.rows - 1 of a plane, positions x .. x + n - 1.
    void run(int64_t plane, int64_t y, int64_t x, size_t n, void* output) {
        prepare(plane, y, x, n);
        const size_t tiles = (n + phases_ - 1) / phases_, step = machine_.tiles();
        for (size_t t = 0; t < tiles; t += step) {
            const size_t count = std::min(step, tiles - t), pixels = std::min(count * phases_, n - t * phases_);
            for (size_t s = 0; s < at_.size(); ++s)
                for (size_t phase = 0; phase < phases_; ++phase)
                    pointers_[s * phases_ + phase] = row(at_[s]) + phase * stride_ + t;
            machine_.run(pointers_.data(), count);
            for (int k = 0; k < program_.rows && y + k < layout_.height; ++k) {
                const int64_t at = ((plane * layout_.height + y + k) * layout_.width + x) + static_cast<int64_t>(t * phases_);
                T* values = buffer_.get();
                if constexpr (std::is_same_v<In, T>)
                    if (plan_.in_dtype == plan_.out_dtype) values = static_cast<T*>(output) + at;
                join(static_cast<size_t>(k), values, pixels);
                if constexpr (std::is_floating_point_v<In>)
                    if (!simd::all_nonzero_numbers(values, pixels)) repair(static_cast<size_t>(k), t * phases_, values, pixels);
                if (static_cast<const void*>(values) != static_cast<const T*>(output) + at || !std::is_same_v<In, T>)
                    write(values, pixels, output, static_cast<uint64_t>(at));
            }
        }
    }

private:
    struct Slot {
        int64_t row = INT64_MIN, x = -1;
        size_t n = 0;
        uint64_t used = 0;
        int8_t negative_zero = -1;  // not known yet
    };
    T* row(size_t slot) const noexcept { return samples_.get() + slot * phases_ * stride_; }

    // Finds or loads every source row for this group of output rows.
    void prepare(int64_t plane, int64_t y, int64_t x, size_t n) {
        std::array<int64_t, SM_MAX_NDIM> at{};
        const uint32_t axes = layout_.outer_axes;
        if (axes) at[axes - 1] = y;
        for (uint32_t d = axes; d-- > 1;) {
            const int64_t extent = static_cast<int64_t>(plan_.shape.dims[d - 1]);
            at[d - 1] = plane % extent;
            plane /= extent;
        }
        ++clock_;
        wanted_.resize(at_.size());
        for (size_t s = 0; s < at_.size(); ++s) {
            int64_t id = 0;
            for (uint32_t d = 0; d < axes && id >= 0; ++d) {
                const int64_t extent = static_cast<int64_t>(plan_.shape.dims[d]);
                int64_t position = at[d] + layout_.sources[s][d];
                if (position < 0 || position >= extent) position = extend(position, extent, plan_.mode);
                id = position < 0 ? -1 : id + position * layout_.strides[d];
            }
            wanted_[s] = id;
            at_[s] = SIZE_MAX;
            for (size_t k = 0; k < slots_.size(); ++k) {
                Slot& slot = slots_[k];
                if (slot.row != id || slot.x != x || slot.n != n) continue;
                slot.used = clock_;
                at_[s] = k;
                break;
            }
        }
        size_t next = 0;
        for (size_t s = 0; s < at_.size(); ++s) {
            if (at_[s] != SIZE_MAX) continue;
            for (size_t before = 0; before < s; ++before)
                if (wanted_[before] == wanted_[s]) at_[s] = at_[before];
            if (at_[s] != SIZE_MAX) continue;
            while (slots_[next].used == clock_) ++next;
            slots_[next] = {wanted_[s], x, n, clock_, -1};
            at_[s] = next;
            load(wanted_[s], x, n, row(next));
        }
    }

    // Sample c of a segment is the extended row at position x + left - lead + c.
    void load(int64_t id, int64_t x, size_t n, T* to) const {
        const size_t count = ((n + phases_ - 1) / phases_ + static_cast<size_t>(program_.reach) + vector) * phases_;
        const int64_t start = x + layout_.left - program_.lead, width = layout_.width;
        const auto put = [&](size_t c, T value) { to[c % phases_ * stride_ + c / phases_] = value; };
        if (id < 0) {
            for (size_t c = 0; c < count; ++c) put(c, Samples<In>::load(cval_));
            return;
        }
        const In* from = input_ + id * width;
        const auto edge = [&](size_t c) {
            const int64_t position = extend(start + static_cast<int64_t>(c), width, plan_.mode);
            put(c, Samples<In>::load(position < 0 ? cval_ : from[position]));
        };
        size_t inside = static_cast<size_t>(std::clamp<int64_t>(-start, 0, static_cast<int64_t>(count)));
        const size_t outside = static_cast<size_t>(std::clamp<int64_t>(width - start, static_cast<int64_t>(inside), static_cast<int64_t>(count)));
        for (size_t c = 0; c < inside; ++c) edge(c);
        for (size_t c = outside; c < count; ++c) edge(c);
        for (; inside < outside && inside % phases_; ++inside) put(inside, Samples<In>::load(from[start + static_cast<int64_t>(inside)]));
        const size_t tiles = (outside - inside) / phases_;
        const In* const first = from + start + static_cast<int64_t>(inside);
        T* const split = to + inside / phases_;
        if (phases_ == 1) split_phases<1>(first, tiles, split);
        else if (phases_ == 2) split_phases<2>(first, tiles, split);
        else split_phases<4>(first, tiles, split);
        for (inside += tiles * phases_; inside < outside; ++inside)
            put(inside, Samples<In>::load(from[start + static_cast<int64_t>(inside)]));
    }
    template<size_t P> void split_phases(const In* __restrict from, size_t tiles, T* __restrict to) const {
        const size_t stride = stride_;
        for (size_t t = 0; t < tiles; ++t)
            for (size_t phase = 0; phase < P; ++phase) to[phase * stride + t] = Samples<In>::load(from[t * P + phase]);
    }

    // Interleaves the phases of output row k.
    void join(size_t k, T* __restrict to, size_t pixels) const {
        const T* phase[4];
        for (size_t p = 0; p < phases_; ++p) phase[p] = machine_.result(k * phases_ + p);
        if (phases_ == 1) {
            std::copy_n(phase[0], pixels, to);
            return;
        }
        const size_t whole = pixels / phases_;
        if (phases_ == 2) {
            const T *__restrict a = phase[0], *__restrict b = phase[1];
            for (size_t t = 0; t < whole; ++t) to[2 * t] = a[t], to[2 * t + 1] = b[t];
        } else {
            const T *__restrict a = phase[0], *__restrict b = phase[1], *__restrict c = phase[2], *__restrict d = phase[3];
            for (size_t t = 0; t < whole; ++t) to[4 * t] = a[t], to[4 * t + 1] = b[t], to[4 * t + 2] = c[t], to[4 * t + 3] = d[t];
        }
        for (size_t x = whole * phases_; x < pixels; ++x) to[x] = phase[x % phases_][whole];
    }

    // A network gives NaN for a window that holds any NaN, and a zero of
    // unspecified sign for one with both. The latter needs a -0.0 in some source row.
    void repair(size_t k, size_t x, T* values, size_t pixels) {
        const std::vector<network::Tap>& taps = layout_.taps[k];
        int8_t signed_zeros = -1;
        for (size_t i = 0; i < pixels; ++i) {
            const bool nan = std::isnan(values[i]);
            if (!nan) {
                if (values[i] != 0) continue;
                if (signed_zeros < 0) signed_zeros = any_negative_zero();
                if (!signed_zeros) continue;
            }
            for (size_t t = 0; t < taps.size(); ++t) {
                const size_t c = x + i + static_cast<size_t>(program_.lead + taps[t].column);
                window_[t] = static_cast<double>(row(at_[static_cast<size_t>(taps[t].row)])[c % phases_ * stride_ + c / phases_]);
            }
            values[i] = static_cast<T>(select_rank(window_.data(), window_.size(), plan_.rank, nan));
        }
    }
    bool any_negative_zero() {
        for (size_t s : at_) {
            Slot& slot = slots_[s];
            if (slot.negative_zero < 0)
                slot.negative_zero = simd::has_negative_zero(row(s), (phases_ - 1) * stride_ + slot.n / phases_ + 1 + static_cast<size_t>(program_.reach));
            if (slot.negative_zero) return true;
        }
        return false;
    }

    void write(const T* values, size_t n, void* output, uint64_t at) const {
        if (plan_.in_dtype == plan_.out_dtype) {
            In* const to = static_cast<In*>(output) + at;
            for (size_t i = 0; i < n; ++i) to[i] = Samples<In>::value(values[i]);
            return;
        }
        double wide[256];
        for (size_t i = 0; i < n; i += 256) {
            const size_t m = std::min<size_t>(256, n - i);
            for (size_t j = 0; j < m; ++j) wide[j] = static_cast<double>(Samples<In>::value(values[i + j]));
            store_dense_row(plan_.out_dtype, output, at + i, wide, m);
        }
    }

    struct Release {
        void operator()(T* p) const noexcept { delete[] p; }
    };
    const RankPlan& plan_;
    const Layout& layout_;
    const Program& program_;
    Machine<T> machine_;
    const In* input_;
    In cval_;
    size_t phases_, stride_ = 0;
    std::vector<Slot> slots_;
    std::vector<size_t> at_;       // slot of each source row
    std::vector<int64_t> wanted_;  // its row number, or -1 for the constant
    std::vector<const T*> pointers_;
    std::vector<double> window_;
    std::unique_ptr<T[], Release> samples_, buffer_;
    uint64_t clock_ = 0;
};

template<class In> void filter(const RankPlan& plan, const Layout& layout, const Program& program, const void* input, void* output) {
    using T = typename Samples<In>::T;
    const In cval = array::cast_double_ndimage<In>(plan.cval);
    const int64_t rows = program.rows, groups = (layout.height + rows - 1) / rows;
    const double cycles = program.cycles / (program.phases * static_cast<double>(simd::Lanes<T>::count)) + 2.0 * static_cast<double>(rows);

    // Rows are cut where the prepared samples would outgrow the L2 cache, and
    // finer where there are too few of them for all lanes.
    const uint64_t wanted = 4 * parallel::hardware_lanes(), stacks = static_cast<uint64_t>(layout.planes * groups);
    uint64_t segment = (uint64_t{64} << 10) / sizeof(T);
    if (stacks < wanted)
        segment = std::min<uint64_t>(segment, std::max<uint64_t>(1024, static_cast<uint64_t>(layout.width) / ((wanted + stacks - 1) / stacks)));
    segment = (segment + 63) / 64 * 64;
    const uint64_t width = static_cast<uint64_t>(layout.width), segments = (width + segment - 1) / segment;
    const double unit = cycles * static_cast<double>(std::min(segment, width));
    const uint64_t grain = 1 + static_cast<uint64_t>(40000.0 / unit);

    parallel::parallel_for(static_cast<uint64_t>(layout.planes) * segments * static_cast<uint64_t>(groups), grain,
                           [&](unsigned, uint64_t begin, uint64_t end) {
        Lane<In> lane(plan, layout, program, static_cast<const In*>(input), cval, std::min(segment, width));
        for (uint64_t i = begin; i < end; ++i) {
            const uint64_t group = i % static_cast<uint64_t>(groups), strip = i / static_cast<uint64_t>(groups);
            const uint64_t x = strip % segments * segment;
            lane.run(static_cast<int64_t>(strip / segments), static_cast<int64_t>(group) * rows, static_cast<int64_t>(x),
                     std::min(segment, width - x), output);
        }
    });
}

} // namespace

bool run_cpu_rank_network(const RankPlan& plan, const void* input, void* output) {
    const size_t count = plan.taps.taps.size();
    if (count < 3 || count > 1024) return false;
    const Layout layout = make_layout(plan);
    const std::shared_ptr<const Program> program = find_program(layout, static_cast<int>(plan.rank));
    if (program->reach > 64) return false;
    switch (plan.in_dtype) {
    case SM_FLOAT64: filter<double>(plan, layout, *program, input, output); break;
    case SM_FLOAT32: filter<float>(plan, layout, *program, input, output); break;
    case SM_BOOL:
    case SM_UINT8: filter<uint8_t>(plan, layout, *program, input, output); break;
    case SM_UINT16: filter<uint16_t>(plan, layout, *program, input, output); break;
    case SM_UINT32: filter<uint32_t>(plan, layout, *program, input, output); break;
    case SM_UINT64: filter<uint64_t>(plan, layout, *program, input, output); break;
    case SM_INT8: filter<int8_t>(plan, layout, *program, input, output); break;
    case SM_INT16: filter<int16_t>(plan, layout, *program, input, output); break;
    case SM_INT32: filter<int32_t>(plan, layout, *program, input, output); break;
    case SM_INT64: filter<int64_t>(plan, layout, *program, input, output); break;
    default: return false;
    }
    return true;
}

} // namespace sm::detail::ndimage
