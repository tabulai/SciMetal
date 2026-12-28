// CPU rank filters by selection networks (rank_network.hpp): many windows at
// once in the input's own type. Rows are extended by the boundary mode and
// split into the program's phases once, then shared by all windows they meet.
// The channels of a pixel are filtered one after the other.
// NaNs and mixed signed zeros, whose results depend on SciPy's order of
// comparisons, are recomputed one window at a time.
#include "morphology.hpp"
#include "rank_machine.hpp"
#include "rank_select.hpp"
#include "row_layout.hpp"
#include "core/worker_team.hpp"
#include "shares.hpp"

#include <algorithm>
#include <array>
#include <list>
#include <mutex>
#include <type_traits>

namespace sm::detail::ndimage {
namespace {

using network::Machine;
using network::Program;

// Everything the lanes share about one call.
struct Layout {
    RowLayout rows;
    std::vector<std::vector<network::Tap>> taps;  // per output row computed together, in footprint order

    explicit Layout(const RankPlan& plan) : rows(plan.shape, plan.taps.taps, 32) {
        // Two output rows share most samples of every column of a tall window.
        const size_t sources = rows.sources.size();
        bool tall = false;
        for (size_t s = 1; s < sources && rows.axes; ++s) tall |= rows.sources[s][rows.axes - 1] != rows.sources[0][rows.axes - 1];
        taps.resize(tall && rows.height > 1 ? 2 : 1);
        std::vector<int> below(sources);  // the source one row further down
        for (size_t s = 0; s < sources && taps.size() == 2; ++s) {
            RowLayout::Offsets offsets = rows.sources[s];
            ++offsets[rows.axes - 1];
            below[s] = rows.source(offsets);
        }
        for (const RowLayout::Tap& tap : rows.taps) {
            const int column = static_cast<int>(tap.column - rows.left);
            taps[0].push_back({tap.source, column});
            if (taps.size() == 2) taps[1].push_back({below[static_cast<size_t>(tap.source)], column});
        }
    }
};

// Planning takes longer than filtering a small array: the last programs are
// kept, and one that is not worth its planning for a single call (`once`) is
// only planned when it is asked for again. Null if there is none yet.
std::shared_ptr<const Program> find_program(const Layout& layout, int rank, bool once) {
    std::vector<int32_t> key{rank, static_cast<int32_t>(layout.taps.size())};
    for (const auto& taps : layout.taps)
        for (const network::Tap& tap : taps) key.push_back(tap.row), key.push_back(tap.column);
    using Entry = std::pair<std::vector<int32_t>, std::shared_ptr<const Program>>;
    static std::mutex mutex;
    static std::list<Entry> recent;
    {
        std::lock_guard lock(mutex);
        const auto entry = std::find_if(recent.begin(), recent.end(), [&](const Entry& e) { return e.first == key; });
        if (entry != recent.end()) {
            recent.splice(recent.begin(), recent, entry);
            if (entry->second) return entry->second;
        } else {
            recent.emplace_front(key, nullptr);
            if (recent.size() > 32) recent.pop_back();
            if (once) return nullptr;
        }
    }
    auto program = std::make_shared<const Program>(network::plan(layout.taps, static_cast<int>(layout.rows.sources.size()), rank));
    std::lock_guard lock(mutex);
    const auto entry = std::find_if(recent.begin(), recent.end(), [&](const Entry& e) { return e.first == key; });
    if (entry != recent.end()) entry->second = program;
    return program;
}

// One lane: its machine and the source rows it has prepared.
template<class In> class Lane {
    using T = typename Samples<In>::T;
    static constexpr size_t vector = simd::Lanes<T>::count;

public:
    // `segment` is the most pixels a run gets.
    Lane(const RankPlan& plan, const Layout& layout, const Program& program, const In* input, In cval, size_t segment)
        : plan_(plan), rows_(layout.rows), taps_(layout.taps), program_(program), machine_(program), input_(input), cval_(cval),
          phases_(static_cast<size_t>(program.phases)), channels_(static_cast<size_t>(layout.rows.channels)),
          sources_(layout.rows.sources.size()), slots_(2 * sources_ * channels_), at_(sources_ * channels_), wanted_(sources_),
          pointers_(sources_ * phases_), window_(plan.taps.taps.size()) {
        const size_t tiles = segment / phases_ + 1 + static_cast<size_t>(program.reach) + 2 * vector;
        stride_ = (tiles * sizeof(T) + 127) / 128 * 128 / sizeof(T);
        samples_.reset(new T[stride_ * phases_ * slots_.size() + 128 / sizeof(T)]);
        const size_t chunk = machine_.tiles() * phases_;
        buffer_.reset(new T[chunk * channels_ * taps_.size()]);
        if (channels_ > 1) {
            gathered_.reset(new In[stride_ * phases_]);
            pixels_.reset(new In[chunk * channels_]);
        }
    }

    // Output rows r .. r + program.rows - 1, which lie in one plane if they exist, pixels x .. x + n - 1.
    void run(int64_t r, int64_t x, size_t n, void* output) {
        const RowLayout::Offsets at = rows_.position(r);
        for (size_t s = 0; s < sources_; ++s) wanted_[s] = rows_.row_of(at, rows_.sources[s], plan_.mode);
        for (size_t c = 0; c < channels_; ++c) prepare(c, x, n);
        const int rows = rows_.axes ? static_cast<int>(std::min<int64_t>(program_.rows, rows_.height - at[rows_.axes - 1])) : 1;
        const size_t tiles = (n + phases_ - 1) / phases_, step = machine_.tiles();
        for (size_t t = 0; t < tiles; t += step) {
            const size_t count = std::min(step, tiles - t), pixels = std::min(count * phases_, n - t * phases_);
            for (size_t c = 0; c < channels_; ++c) {
                for (size_t s = 0; s < sources_; ++s)
                    for (size_t phase = 0; phase < phases_; ++phase)
                        pointers_[s * phases_ + phase] = row(at_[c * sources_ + s]) + phase * stride_ + t;
                machine_.run(pointers_.data(), count);
                for (int k = 0; k < rows; ++k) {
                    T* values = buffer_.get() + (static_cast<size_t>(k) * channels_ + c) * step * phases_;
                    const size_t to = place(r + k, x, t);
                    const bool direct = std::is_same_v<In, T> && plan_.in_dtype == plan_.out_dtype && channels_ == 1;
                    if (direct) values = static_cast<T*>(output) + to;
                    join(static_cast<size_t>(k), values, pixels);
                    if constexpr (std::is_floating_point_v<In>)
                        if (!simd::all_nonzero_numbers(values, pixels)) repair(c, static_cast<size_t>(k), t * phases_, values, pixels);
                    if (channels_ == 1 && !direct) write(values, pixels, output, to);
                }
            }
            if (channels_ == 1) continue;
            for (int k = 0; k < rows; ++k) {
                interleave(buffer_.get() + static_cast<size_t>(k) * channels_ * step * phases_, step * phases_, pixels);
                write(pixels_.get(), pixels * channels_, output, place(r + k, x, t));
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
    // The output element of tile t of a run.
    size_t place(int64_t r, int64_t x, size_t t) const noexcept {
        return (static_cast<size_t>(r * rows_.pixels + x) + t * phases_) * channels_;
    }

    // Finds or loads one channel of every source row.
    void prepare(size_t c, int64_t x, size_t n) {
        const auto slots = slots_.begin() + static_cast<ptrdiff_t>(c * 2 * sources_);
        const auto at = at_.begin() + static_cast<ptrdiff_t>(c * sources_);
        ++clock_;
        const auto find = [&](size_t s) {
            for (size_t k = 0; k < 2 * sources_; ++k) {
                Slot& slot = slots[static_cast<ptrdiff_t>(k)];
                if (slot.row != wanted_[s] || slot.x != x || slot.n != n) continue;
                slot.used = clock_;
                return static_cast<size_t>(&slot - slots_.data());
            }
            return SIZE_MAX;
        };
        for (size_t s = 0; s < sources_; ++s) at[static_cast<ptrdiff_t>(s)] = find(s);
        size_t next = 0;
        for (size_t s = 0; s < sources_; ++s) {
            size_t& found = at[static_cast<ptrdiff_t>(s)];
            if (found != SIZE_MAX) continue;
            found = find(s);  // boundary modes repeat rows
            if (found != SIZE_MAX) continue;
            while (slots[static_cast<ptrdiff_t>(next)].used == clock_) ++next;
            Slot& slot = slots[static_cast<ptrdiff_t>(next)];
            slot = {wanted_[s], x, n, clock_, -1};
            found = static_cast<size_t>(&slot - slots_.data());
            load(wanted_[s], c, x, n, row(found));
        }
    }

    // Sample i of a segment is channel c of the extended row's pixel x + left - lead + i.
    void load(int64_t id, size_t c, int64_t x, size_t n, T* to) const {
        const size_t count = ((n + phases_ - 1) / phases_ + static_cast<size_t>(program_.reach) + vector) * phases_;
        const int64_t start = x + rows_.left - program_.lead, width = rows_.pixels;
        const auto put = [&](size_t i, In value) { to[i % phases_ * stride_ + i / phases_] = Samples<In>::load(value); };
        if (id < 0) {
            for (size_t i = 0; i < count; ++i) put(i, cval_);
            return;
        }
        const In* const from = input_ + id * rows_.width() + c;
        const int64_t step = rows_.channels;
        const auto edge = [&](size_t i) {
            const int64_t pixel = extend(start + static_cast<int64_t>(i), width, plan_.mode);
            put(i, pixel < 0 ? cval_ : from[pixel * step]);
        };
        size_t inside = static_cast<size_t>(std::clamp<int64_t>(-start, 0, static_cast<int64_t>(count)));
        const size_t outside = static_cast<size_t>(std::clamp<int64_t>(width - start, static_cast<int64_t>(inside), static_cast<int64_t>(count)));
        for (size_t i = 0; i < inside; ++i) edge(i);
        for (size_t i = outside; i < count; ++i) edge(i);
        for (; inside < outside && inside % phases_; ++inside) put(inside, from[(start + static_cast<int64_t>(inside)) * step]);
        const size_t tiles = (outside - inside) / phases_;
        const In* first = from + (start + static_cast<int64_t>(inside)) * step;
        if (step > 1) {
            gather(first, tiles * phases_, gathered_.get());
            first = gathered_.get();
        }
        T* const split = to + inside / phases_;
        if (phases_ == 1) split_phases<1>(first, tiles, split);
        else if (phases_ == 2) split_phases<2>(first, tiles, split);
        else split_phases<4>(first, tiles, split);
        for (inside += tiles * phases_; inside < outside; ++inside) put(inside, from[(start + static_cast<int64_t>(inside)) * step]);
    }
    template<size_t P> void split_phases(const In* __restrict from, size_t tiles, T* __restrict to) const {
        const size_t stride = stride_;
        for (size_t t = 0; t < tiles; ++t)
            for (size_t phase = 0; phase < P; ++phase) to[phase * stride + t] = Samples<In>::load(from[t * P + phase]);
    }
    // Loops over channels, with the number known to the compiler where it is common.
    template<class F> void with_channels(F&& f) const {
        if (channels_ == 2) f(std::integral_constant<size_t, 2>{});
        else if (channels_ == 3) f(std::integral_constant<size_t, 3>{});
        else if (channels_ == 4) f(std::integral_constant<size_t, 4>{});
        else f(channels_);
    }
    void gather(const In* __restrict from, size_t n, In* __restrict to) const {
        with_channels([&](auto step) { for (size_t i = 0; i < n; ++i) to[i] = from[i * step]; });
    }
    void interleave(const T* __restrict from, size_t distance, size_t pixels) const {
        In* const __restrict to = pixels_.get();
        with_channels([&](auto step) {
            for (size_t i = 0; i < pixels; ++i)
                for (size_t c = 0; c < step; ++c) to[i * step + c] = Samples<In>::value(from[c * distance + i]);
        });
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
    void repair(size_t c, size_t k, size_t x, T* values, size_t pixels) {
        const std::vector<network::Tap>& taps = taps_[k];
        int8_t signed_zeros = -1;
        for (size_t i = 0; i < pixels; ++i) {
            const bool nan = std::isnan(values[i]);
            if (!nan) {
                if (values[i] != 0) continue;
                if (signed_zeros < 0) signed_zeros = any_negative_zero(c);
                if (!signed_zeros) continue;
            }
            for (size_t t = 0; t < taps.size(); ++t) {
                const size_t at = x + i + static_cast<size_t>(program_.lead + taps[t].column);
                window_[t] = static_cast<double>(row(at_[c * sources_ + static_cast<size_t>(taps[t].row)])[at % phases_ * stride_ + at / phases_]);
            }
            values[i] = static_cast<T>(select_rank(window_.data(), window_.size(), plan_.rank, nan));
        }
    }
    bool any_negative_zero(size_t c) {
        for (size_t s = 0; s < sources_; ++s) {
            Slot& slot = slots_[at_[c * sources_ + s]];
            if (slot.negative_zero < 0)
                slot.negative_zero = simd::has_negative_zero(row(at_[c * sources_ + s]),
                                                             (phases_ - 1) * stride_ + slot.n / phases_ + 1 + static_cast<size_t>(program_.reach));
            if (slot.negative_zero) return true;
        }
        return false;
    }

    template<class V> void write(const V* values, size_t n, void* output, size_t at) const {
        const auto value = [](V v) {
            if constexpr (std::is_same_v<V, In>) return v;
            else return Samples<In>::value(v);
        };
        if (plan_.in_dtype == plan_.out_dtype) {
            In* const to = static_cast<In*>(output) + at;
            for (size_t i = 0; i < n; ++i) to[i] = value(values[i]);
            return;
        }
        double wide[256];
        for (size_t i = 0; i < n; i += 256) {
            const size_t m = std::min<size_t>(256, n - i);
            for (size_t j = 0; j < m; ++j) wide[j] = static_cast<double>(value(values[i + j]));
            store_dense_row(plan_.out_dtype, output, at + i, wide, m);
        }
    }

    struct Release {
        template<class V> void operator()(V* p) const noexcept { delete[] p; }
    };
    const RankPlan& plan_;
    const RowLayout& rows_;
    const std::vector<std::vector<network::Tap>>& taps_;
    const Program& program_;
    Machine<T> machine_;
    const In* input_;
    In cval_;
    size_t phases_, channels_, sources_, stride_ = 0;
    std::vector<Slot> slots_;           // per channel, twice as many as sources
    std::vector<size_t> at_;            // slot of each source row, per channel
    std::vector<int64_t> wanted_;       // row number of each source, or -1 for the constant
    std::vector<const T*> pointers_;
    std::vector<double> window_;
    std::unique_ptr<T[], Release> samples_, buffer_;
    std::unique_ptr<In[], Release> gathered_, pixels_;
    uint64_t clock_ = 0;
};

template<class In> void filter(const RankPlan& plan, const Layout& layout, const Program& program, const void* input, void* output) {
    using T = typename Samples<In>::T;
    const RowLayout& all = layout.rows;
    const In cval = array::cast_double_ndimage<In>(plan.cval);
    const int64_t rows = program.rows, groups = (all.height + rows - 1) / rows, planes = all.rows / all.height;
    const double cycles = program.cycles / (program.phases * static_cast<double>(simd::Lanes<T>::count)) + 2.0 * static_cast<double>(rows);

    // Rows are cut where the prepared samples would outgrow the L2 cache, and
    // finer where there are too few of them for all lanes.
    const uint64_t wanted = 4 * parallel::hardware_lanes(), stacks = static_cast<uint64_t>(planes * groups);
    const uint64_t width = static_cast<uint64_t>(all.pixels), channels = static_cast<uint64_t>(all.channels);
    uint64_t segment = std::max<uint64_t>((uint64_t{64} << 10) / sizeof(T) / channels, 256);
    if (stacks < wanted) segment = std::min<uint64_t>(segment, std::max<uint64_t>(1024 / channels, width / ((wanted + stacks - 1) / stacks)));
    segment = (segment + 63) / 64 * 64;
    const uint64_t segments = (width + segment - 1) / segment;
    const double unit = cycles * static_cast<double>(std::min(segment, width) * channels) + 300.0;
    const uint64_t items = static_cast<uint64_t>(planes) * segments * static_cast<uint64_t>(groups);
    const unsigned lanes = parallel::choose_lanes(items, 1 + static_cast<uint64_t>(40000.0 / unit));
    const uint64_t most = 1 + static_cast<uint64_t>(15000.0 / unit);

    parallel::Shares shares(items, lanes, 2 * most);
    parallel::run_team(lanes, [&](unsigned index) {
        uint64_t begin, end;
        bool fresh;
        if (!shares.next(index, most, begin, end, fresh)) return;
        Lane<In> lane(plan, layout, program, static_cast<const In*>(input), cval, std::min(segment, width));
        do {
            for (uint64_t i = begin; i < end; ++i) {
                const uint64_t group = i % static_cast<uint64_t>(groups), strip = i / static_cast<uint64_t>(groups);
                const uint64_t x = strip % segments * segment;
                const int64_t plane = static_cast<int64_t>(strip / segments);
                lane.run(plane * all.height + static_cast<int64_t>(group) * rows, static_cast<int64_t>(x), std::min(segment, width - x), output);
            }
        } while (shares.next(index, most, begin, end, fresh));
    });
}

} // namespace

bool run_cpu_rank_network(const RankPlan& plan, const void* input, void* output) {
    const size_t count = plan.taps.taps.size();
    if (count < 3 || count > 4096) return false;
    const Layout layout(plan);
    // Half of a register at least must be left for the chunk itself, beside
    // the entries that windows reach to the right (network::Program::reach).
    const int64_t most = static_cast<int64_t>(network::register_bytes / array::dtype_size(plan.in_dtype)) / 2 - 4;
    if ((layout.rows.right - layout.rows.left) / 4 + 2 > most) return false;
    const std::shared_ptr<const Program> program = find_program(layout, static_cast<int>(plan.rank), plan.shape.elements < 8192);
    if (!program || program->reach > most) return false;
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
