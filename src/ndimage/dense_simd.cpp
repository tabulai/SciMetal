// CPU minimum and maximum filters over any footprint, flat or with a
// structuring element, computed many pixels at a time in the array's own type.
//
// A footprint is a set of runs along the rows. The extremes of runs of a few
// lengths are made once for every source row, and an output row then joins one
// or two such rows per run of its footprint, instead of one per tap.
//
// NaNs, and zeros of both signs, make a result depend on SciPy's order of
// comparisons. Blocks that meet one are done again, tap by tap in that order.
#include "extreme_kernels.hpp"
#include "minmax_rows.hpp"
#include "row_layout.hpp"
#include "shares.hpp"

#include <cmath>
#include <map>
#include <type_traits>

namespace sm::detail::ndimage {
namespace {

using extreme::Kernels;
using extreme::Scratch;

// How to compute the filter from rows of run extremes. Distances in samples.
template<class T> struct Recipe {
    // Level 0 is the source row. Sample c of another level is the extreme of
    // `length` pixels from c on, joined from shorter runs.
    struct Level {
        int64_t length = 1, span = 0;  // span: from the first to the last sample
        size_t from = 0;
        int count = 0;
        std::array<int64_t, extreme::max_inputs> shifts{};
    };
    struct Term {
        size_t source, level;
        int64_t column;  // from the leftmost tap
    };
    // Terms to which the structuring element adds the same value.
    struct Group {
        T add{};
        std::vector<Term> terms;
    };
    std::vector<Level> levels;
    std::vector<Group> groups;  // of one term first
    size_t single = 0;          // how many of those there are
    bool structured = false;
    // SciPy adds the structuring element to the first tap in double. Where
    // that can differ from adding it in the array's type, the tap stays apart.
    bool first_apart = false;
};

struct Run {
    size_t group, source;
    int64_t column, length;
};

// The run lengths worth making, in ascending order from 1. Making a length
// costs its inputs and a store for every row, using one costs a load.
std::vector<int64_t> choose_lengths(const std::vector<Run>& runs) {
    std::map<int64_t, int> uses;
    for (const Run& run : runs) ++uses[run.length];
    std::vector<int64_t> made{1};
    if (uses.rbegin()->first == 1) return made;
    const auto pieces = [](int64_t length, int64_t of) { return (length + of - 1) / of; };
    const auto price = [&](const std::vector<int64_t>& lengths) {
        double total = 0;
        for (size_t i = 1; i < lengths.size(); ++i) {
            const int64_t inputs = pieces(lengths[i], lengths[i - 1]);
            if (inputs > extreme::max_inputs) return 1e30;
            total += static_cast<double>(inputs) + 1.5;
        }
        for (const auto& [length, count] : uses) {
            const int64_t of = *std::prev(std::upper_bound(lengths.begin(), lengths.end(), length));
            total += static_cast<double>(pieces(length, of) * count);
        }
        return total;
    };
    std::vector<int64_t> candidates{2, 3, 4, 5, 6, 7, 8};
    for (const auto& use : uses)
        for (int64_t n = 1; n <= 4; ++n) candidates.push_back(pieces(use.first, n));
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    for (double current = price(made);;) {
        std::vector<int64_t> best;
        double least = current - 0.5;
        for (int64_t length : candidates) {
            if (length < 2 || length > uses.rbegin()->first || std::binary_search(made.begin(), made.end(), length)) continue;
            std::vector<int64_t> with = made;
            with.insert(std::upper_bound(with.begin(), with.end(), length), length);
            const double total = price(with);
            if (total < least) least = total, best = std::move(with);
        }
        if (best.empty()) return made;
        made = std::move(best);
        current = least;
    }
}

template<class T> Recipe<T> make_recipe(const DenseMinMaxPlan& plan, const RowLayout& layout) {
    Recipe<T> recipe;
    const std::vector<MorphTap>& taps = plan.taps.taps;
    recipe.structured = plan.taps.has_structure;
    if (recipe.structured) {
        const double first = taps[0].struct_offset_f64;
        if constexpr (std::is_same_v<T, double>) recipe.first_apart = false;
        else if constexpr (std::is_same_v<T, float>)
            recipe.first_apart = plan.out_dtype != plan.in_dtype || static_cast<double>(static_cast<float>(first)) != first;
        else recipe.first_apart = true;
    }

    // Taps that get the same value added can be compared before adding it,
    // unless an integer may wrap around or an infinity cancel another.
    struct Place {
        size_t group, source;
        int64_t column;
        auto operator<=>(const Place&) const = default;
    };
    std::vector<Place> places;
    std::map<std::pair<double, bool>, size_t> known;
    for (size_t t = recipe.first_apart ? 1 : 0; t < taps.size(); ++t) {
        size_t group = 0;
        if (recipe.structured) {
            const T add = array::cast_double_ndimage<T>(taps[t].struct_offset_f64, false);
            group = recipe.groups.size();
            if constexpr (std::is_floating_point_v<T>)
                if (std::isfinite(add)) group = known.try_emplace({static_cast<double>(add), std::signbit(add)}, group).first->second;
            if (group == recipe.groups.size()) recipe.groups.emplace_back().add = add;
        } else if (recipe.groups.empty()) {
            recipe.groups.emplace_back();
        }
        places.push_back({group, static_cast<size_t>(layout.taps[t].source), layout.taps[t].column - layout.left});
    }
    std::sort(places.begin(), places.end());
    places.erase(std::unique(places.begin(), places.end()), places.end());
    if (places.empty()) {  // a single tap, left apart
        recipe.levels.emplace_back();
        return recipe;
    }
    std::vector<Run> runs;
    for (const Place& place : places) {
        if (!runs.empty() && runs.back().group == place.group && runs.back().source == place.source &&
            runs.back().column + runs.back().length == place.column) ++runs.back().length;
        else runs.push_back({place.group, place.source, place.column, 1});
    }

    const std::vector<int64_t> lengths = choose_lengths(runs);
    const auto cover = [&](int64_t length, int64_t of, auto&& each) {
        for (int64_t at = 0;; at += of) {
            each(std::min(at, length - of));
            if (at + of >= length) return;
        }
    };
    for (size_t i = 0; i < lengths.size(); ++i) {
        auto& level = recipe.levels.emplace_back();
        level.length = lengths[i];
        level.span = (lengths[i] - 1) * layout.channels;
        if (!i) continue;
        level.from = i - 1;
        cover(lengths[i], lengths[i - 1], [&](int64_t shift) { level.shifts[static_cast<size_t>(level.count++)] = shift * layout.channels; });
    }
    for (const Run& run : runs) {
        const size_t level = static_cast<size_t>(std::upper_bound(lengths.begin(), lengths.end(), run.length) - lengths.begin()) - 1;
        cover(run.length, lengths[level], [&](int64_t shift) {
            recipe.groups[run.group].terms.push_back({run.source, level, (run.column + shift) * layout.channels});
        });
    }
    if (recipe.structured) {
        const auto middle = std::stable_partition(recipe.groups.begin(), recipe.groups.end(), [](const auto& g) { return g.terms.size() == 1; });
        recipe.single = static_cast<size_t>(middle - recipe.groups.begin());
    }
    return recipe;
}

// One lane: the source rows it holds, each with the levels made so far.
template<class T, bool Max> class Lane {
    using K = Kernels<T, Max>;

public:
    Lane(const DenseMinMaxPlan& plan, const RowLayout& layout, const Recipe<T>& recipe, const T* input, void* output, int64_t strip)
        : plan_(plan), layout_(layout), recipe_(recipe), input_(input), output_(output),
          fill_(array::cast_double_ndimage<T>(plan.cval, false)), slots_(layout.sources.size()), at_(layout.sources.size()),
          wanted_(layout.sources.size()) {
        reach_ = (layout.right - layout.left) * layout.channels;
        pitch_ = (static_cast<size_t>(strip + reach_) * sizeof(T) + 127) / 128 * 128 / sizeof(T) + 64 / sizeof(T);
        store_.reserve(pitch_ * recipe.levels.size() * slots_.size());
        for (const auto& group : recipe.groups) terms_ += group.terms.size();
        inputs_.resize(terms_);
        // Rows are joined in blocks of which all inputs fit the L1 cache.
        block_ = std::clamp<size_t>((size_t{80} << 10) / sizeof(T) / (std::min<size_t>(terms_, 16) + 2) / 64 * 64, 512, 4096);
        joined_.reserve(block_);
        part_.reserve(block_);
        wide_.reserve(block_);
        hint_.assign(std::bit_ceil(2 * slots_.size()), 0);
        added_.resize(plan.taps.has_structure ? layout.taps.size() : 0);
        for (size_t t = 0; t < added_.size(); ++t) added_[t] = array::cast_double_ndimage<T>(plan.taps.taps[t].struct_offset_f64, false);
    }

    // Output samples [x, x + n) of a row.
    void row(int64_t r, int64_t x, size_t n) {
        prepare(r, x, n);
        size_t next = 0;
        for (const auto& group : recipe_.groups)
            for (const auto& term : group.terms) inputs_[next++] = level(at_[term.source], term.level) + term.column;
        const bool direct = plan_.in_dtype == plan_.out_dtype && !recipe_.first_apart && sizeof(T) * std::is_integral_v<T> != 8;
        for (size_t i = 0; i < n; i += block_) {
            const size_t m = std::min(block_, n - i);
            const uint64_t to = static_cast<uint64_t>(r * layout_.width() + x) + i;
            T* const joined = direct ? static_cast<T*>(output_) + to : joined_.get();
            if (!inputs_.empty()) join(i, m, joined);
            if constexpr (std::is_floating_point_v<T>) {
                if (!inputs_.empty() && !simd::all_nonzero_numbers(joined, m) && order_matters(joined, m)) {
                    in_order(i, m);
                    store_dense_row(plan_.out_dtype, output_, to, wide_.get(), m);
                    continue;
                }
            }
            if (direct) continue;
            finish(i, m, joined);
            if constexpr (std::is_floating_point_v<T>)
                if (recipe_.first_apart && needs_order(m)) in_order(i, m);
            store_dense_row(plan_.out_dtype, output_, to, wide_.get(), m);
        }
    }

private:
    static constexpr size_t part_size = 128;
    struct Slot {
        int64_t row = INT64_MIN, x = -1;
        uint64_t used = 0;
        size_t made = 0;            // levels, in order
        int8_t negative_zero = -1;  // not known yet
    };
    T* stored(size_t slot, size_t level) const noexcept { return store_.get() + (slot * recipe_.levels.size() + level) * pitch_; }

    // Finds the source rows of an output row among the slots, or loads them.
    void prepare(int64_t r, int64_t x, size_t n) {
        const RowLayout::Offsets at = layout_.position(r);
        ++clock_;
        length_ = n + static_cast<size_t>(reach_);
        const size_t mask = hint_.size() - 1;
        size_t missing = 0;
        for (size_t s = 0; s < at_.size(); ++s) {
            const int64_t row = wanted_[s] = layout_.row_of(at, layout_.sources[s], plan_.mode);
            const size_t k = hint_[static_cast<size_t>(row) & mask];
            at_[s] = k;
            if (slots_[k].row == row && slots_[k].x == x) slots_[k].used = clock_;
            else at_[s] = SIZE_MAX, ++missing;
        }
        size_t next = 0;
        for (size_t s = 0; missing && s < at_.size(); ++s) {
            if (at_[s] != SIZE_MAX) continue;
            --missing;
            // The hint may have been overwritten, or the row loaded just now.
            for (size_t k = 0; k < slots_.size() && at_[s] == SIZE_MAX; ++k)
                if (slots_[k].row == wanted_[s] && slots_[k].x == x) at_[s] = k;
            if (at_[s] == SIZE_MAX) {
                while (slots_[next].used == clock_ || is_wanted(slots_[next], x)) ++next;
                at_[s] = next;
                slots_[next] = {wanted_[s], x, clock_, 1, -1};
                load(wanted_[s], x + layout_.left * layout_.channels, stored(next, 0));
            }
            slots_[at_[s]].used = clock_;
            hint_[static_cast<size_t>(wanted_[s]) & mask] = at_[s];
        }
    }
    bool is_wanted(const Slot& slot, int64_t x) const noexcept {
        return slot.x == x && std::find(wanted_.begin(), wanted_.end(), slot.row) != wanted_.end();
    }
    // Copies a row from sample `start` on, extended by the boundary mode.
    void load(int64_t row, int64_t start, T* to) const {
        const int64_t count = static_cast<int64_t>(length_), width = layout_.width();
        if (row < 0) {
            std::fill_n(to, count, fill_);
            return;
        }
        const T* const from = input_ + row * width;
        const int64_t inside = std::clamp<int64_t>(-start, 0, count), outside = std::clamp<int64_t>(width - start, inside, count);
        const auto edge = [&](int64_t i) {
            const int64_t source = layout_.sample_of(start + i, plan_.mode);
            to[i] = source < 0 ? fill_ : from[source];
        };
        for (int64_t i = 0; i < inside; ++i) edge(i);
        if (outside > inside) std::memcpy(to + inside, from + start + inside, static_cast<size_t>(outside - inside) * sizeof(T));
        for (int64_t i = outside; i < count; ++i) edge(i);
    }
    const T* level(size_t slot, size_t wanted) {
        for (size_t& made = slots_[slot].made; made <= wanted; ++made) {
            const auto& step = recipe_.levels[made];
            const T* runs[extreme::max_inputs];
            for (int i = 0; i < step.count; ++i) runs[i] = stored(slot, step.from) + step.shifts[static_cast<size_t>(i)];
            K::reduces[static_cast<size_t>(step.count)](runs, stored(slot, made), length_ - static_cast<size_t>(step.span));
        }
        return stored(slot, wanted);
    }

    // The extreme of all terms at samples [i, i + n).
    void join(size_t i, size_t n, T* out) {
        if (!recipe_.structured) return join_flat(0, terms_, i, n, out);
        const T* some[part_size];
        T add[part_size];
        for (size_t from = 0; from < recipe_.single; from += part_size) {
            const size_t count = std::min(part_size, recipe_.single - from);
            for (size_t k = 0; k < count; ++k) some[k] = inputs_[from + k] + i, add[k] = recipe_.groups[from + k].add;
            K::reduce_all_sums(some, add, count, out, n, from == 0);
        }
        size_t next = recipe_.single;
        for (size_t g = recipe_.single; g < recipe_.groups.size(); ++g) {
            const auto& group = recipe_.groups[g];
            join_flat(next, next + group.terms.size(), i, n, part_.get());
            next += group.terms.size();
            some[0] = part_.get();
            K::reduce_all_sums(some, &group.add, 1, out, n, g == 0);
        }
    }
    void join_flat(size_t begin, size_t end, size_t i, size_t n, T* out) const {
        const T* some[part_size + 1];
        for (size_t from = begin; from < end; from += part_size) {
            const size_t count = std::min(part_size, end - from), before = from > begin;
            some[0] = out;  // what the parts before gave
            for (size_t k = 0; k < count; ++k) some[before + k] = inputs_[from + k] + i;
            K::reduce_all(some, before + count, out, n);
        }
    }

    // Results in double, with the first tap if it was left apart.
    void finish(size_t i, size_t n, const T* joined) {
        double* const wide = wide_.get();
        if (!recipe_.first_apart) {
            for (size_t k = 0; k < n; ++k) wide[k] = static_cast<double>(joined[k]);
            return;
        }
        const T* const first = tap(0) + i;
        const double add = plan_.taps.taps[0].struct_offset_f64;
        if (inputs_.empty()) {
            for (size_t k = 0; k < n; ++k) wide[k] = static_cast<double>(first[k]) + add;
            return;
        }
        for (size_t k = 0; k < n; ++k) {
            const double value = static_cast<double>(first[k]) + add, other = static_cast<double>(joined[k]);
            wide[k] = (Max ? other > value : other < value) ? other : value;
        }
    }
    const T* tap(size_t t) const noexcept {
        const RowLayout::Tap& tap = layout_.taps[t];
        return stored(at_[static_cast<size_t>(tap.source)], 0) + (tap.column - layout_.left) * layout_.channels;
    }

    // Whether values, some of them zero or NaN, may differ from SciPy's.
    bool order_matters(const T* values, size_t n) {
        for (size_t k = 0; k < n; ++k)
            if (std::isnan(values[k])) return true;
        return any_negative_zero();
    }
    bool needs_order(size_t n) {
        const double* const wide = wide_.get();
        return !simd::all_nonzero_numbers(wide, n) && any_negative_zero();
    }
    bool any_negative_zero() {
        for (size_t s : at_) {
            Slot& slot = slots_[s];
            if (slot.negative_zero < 0) slot.negative_zero = simd::has_negative_zero(stored(s, 0), length_);
            if (slot.negative_zero) return true;
        }
        return false;
    }
    // SciPy's loop: the first tap, then every later one that compares better.
    void in_order(size_t i, size_t n) {
        double* const __restrict wide = wide_.get();
        const T* __restrict from = tap(0) + i;
        if (added_.empty()) {
            for (size_t k = 0; k < n; ++k) wide[k] = static_cast<double>(from[k]);
        } else {
            const double add = plan_.taps.taps[0].struct_offset_f64;
            for (size_t k = 0; k < n; ++k) wide[k] = static_cast<double>(from[k]) + add;
        }
        for (size_t t = 1; t < layout_.taps.size(); ++t) {
            from = tap(t) + i;
            if (added_.empty()) {
                for (size_t k = 0; k < n; ++k) replace(wide[k], static_cast<double>(from[k]));
            } else {
                const T add = added_[t];
                for (size_t k = 0; k < n; ++k) replace(wide[k], static_cast<double>(static_cast<T>(from[k] + add)));
            }
        }
    }
    static SM_SIMD_INLINE void replace(double& value, double other) noexcept { value = (Max ? other > value : other < value) ? other : value; }

    const DenseMinMaxPlan& plan_;
    const RowLayout& layout_;
    const Recipe<T>& recipe_;
    const T* input_;
    void* output_;
    T fill_;
    std::vector<Slot> slots_;
    std::vector<size_t> at_, hint_;      // slot of each source; slot by row number, unless overwritten
    std::vector<int64_t> wanted_;        // row of each source
    std::vector<const T*> inputs_;       // of all terms, group by group
    std::vector<T> added_;               // per tap
    int64_t reach_ = 0;
    size_t pitch_ = 0, terms_ = 0, block_ = 0, length_ = 0;
    Scratch<T> store_, joined_, part_;
    Scratch<double> wide_;
    uint64_t clock_ = 0;
};

template<class T, bool Max> bool filter(const DenseMinMaxPlan& plan, const void* input, void* output) {
    const RowLayout layout(plan.shape, plan.taps.taps, 512 / sizeof(T));
    const int64_t width = layout.width(), reach = (layout.right - layout.left) * layout.channels;
    if (reach > std::max<int64_t>(4096, 4 * width) || layout.sources.size() > 4096) return false;
    const Recipe<T> recipe = make_recipe<T>(plan, layout);

    size_t terms = 0, inputs = 0;
    for (const auto& group : recipe.groups) terms += group.terms.size();
    for (const auto& level : recipe.levels) inputs += static_cast<size_t>(level.count) + 1;
    const double cycles = 2.0 + 0.45 * static_cast<double>(terms + inputs) + (recipe.structured ? 0.2 * static_cast<double>(terms) : 0.0);
    const uint64_t vectors = plan.shape.elements / simd::Lanes<T>::count + static_cast<uint64_t>(layout.rows) * (8 + layout.sources.size() / 4);
    const unsigned lanes = parallel::choose_lanes(static_cast<uint64_t>(static_cast<double>(vectors) * cycles), 60000);

    // Whole rows stream best from memory. Cut them only where the source rows
    // would outgrow a lane's share of the L2 cache, or are too few for the lanes.
    const int64_t held = static_cast<int64_t>(layout.sources.size() * std::max<size_t>(recipe.levels.size(), 1) * sizeof(T));
    const int64_t smallest = std::max<int64_t>(4 * reach, 4096 / static_cast<int64_t>(sizeof(T)));
    int64_t strip = std::max((int64_t{3} << 19) / held, smallest);
    if (layout.rows < 2 * static_cast<int64_t>(lanes))
        strip = std::min(strip, std::max(width * layout.rows / (4 * static_cast<int64_t>(lanes)) + 1, smallest));
    strip = (strip + 63) / 64 * 64;
    if (strip * 5 / 4 >= width) strip = width;
    const int64_t strips = (width + strip - 1) / strip, items = strips * layout.rows;
    const unsigned used = static_cast<unsigned>(std::min<int64_t>(lanes, items));
    parallel::Shares shares(static_cast<uint64_t>(items), used, 4 + layout.sources.size());
    parallel::run_lanes(used, [&](unsigned index) {
        Lane<T, Max> lane(plan, layout, recipe, static_cast<const T*>(input), output, std::min(strip, width));
        uint64_t begin = 0, end = 0;
        bool fresh = false;
        while (shares.next(index, 8, begin, end, fresh))
            for (int64_t item = static_cast<int64_t>(begin); item < static_cast<int64_t>(end); ++item) {
                const int64_t x = item / layout.rows * strip;
                lane.row(item % layout.rows, x, static_cast<size_t>(std::min(strip, width - x)));
            }
    });
    return true;
}
template<class T> bool filter(const DenseMinMaxPlan& plan, const void* input, void* output) {
    return plan.is_max ? filter<T, true>(plan, input, output) : filter<T, false>(plan, input, output);
}

} // namespace

bool run_cpu_dense_rows(const DenseMinMaxPlan& plan, const void* input, void* output) {
    switch (plan.in_dtype) {
    case SM_FLOAT64: return filter<double>(plan, input, output);
    case SM_FLOAT32: return filter<float>(plan, input, output);
    case SM_BOOL:
    case SM_UINT8: return filter<uint8_t>(plan, input, output);
    case SM_UINT16: return filter<uint16_t>(plan, input, output);
    case SM_UINT32: return filter<uint32_t>(plan, input, output);
    case SM_UINT64: return filter<uint64_t>(plan, input, output);
    case SM_INT8: return filter<int8_t>(plan, input, output);
    case SM_INT16: return filter<int16_t>(plan, input, output);
    case SM_INT32: return filter<int32_t>(plan, input, output);
    case SM_INT64: return filter<int64_t>(plan, input, output);
    default: return false;
    }
}

} // namespace sm::detail::ndimage
