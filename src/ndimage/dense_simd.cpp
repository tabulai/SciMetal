// CPU minimum and maximum filters over any footprint, flat or with a
// structuring element, computed many pixels at a time in the array's own type.
//
// A footprint is a set of runs along the rows. The extremes of runs of a few
// lengths are made once for every source row, and an output row then joins one
// or two such rows per run of its footprint, instead of one per tap.
//
// SciPy starts with the first tap and takes every later one that compares better:
// a window that begins with a NaN gives that NaN, and others are ignored. Rows with
// NaNs therefore get the neutral value in their places, and those of the first tap
// are put back at the end. Of zeros with different signs the first in SciPy's order
// is the result: blocks that may hold one are done again tap by tap, unless `loose`.
#include "combine_rows.hpp"
#include "extreme_kernels.hpp"
#include "minmax_rows.hpp"
#include "row_layout.hpp"
#include "sm/detail/parallel.hpp"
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

// Everything about one filter that all lanes share.
template<class T> struct Filter {
    const DenseMinMaxPlan& plan;
    const RowLayout layout;
    const Recipe<T> recipe;
    size_t terms = 0;
    int64_t reach;        // samples between the outermost taps
    double cycles = 2.0;  // per output vector, roughly

    explicit Filter(const DenseMinMaxPlan& p)
        : plan(p), layout(p.shape, p.taps.taps, 512 / sizeof(T)), recipe(make_recipe<T>(p, layout)),
          reach((layout.right - layout.left) * layout.channels) {
        size_t inputs = 0;
        for (const auto& group : recipe.groups) terms += group.terms.size();
        for (const auto& level : recipe.levels) inputs += static_cast<size_t>(level.count) + 1;
        cycles += 0.45 * static_cast<double>(terms + inputs) + (recipe.structured ? 0.2 * static_cast<double>(terms) : 0.0);
    }
    // Bytes a lane holds per sample of a row.
    size_t held() const noexcept { return layout.sources.size() * recipe.levels.size() * sizeof(T); }
    static bool supports(const DenseMinMaxPlan& plan) noexcept {
        // The taps span at most a few rows' length, and memory stays in proportion to the array.
        const auto& taps = plan.taps.taps;
        for (uint32_t d = 0; d < plan.shape.ndim; ++d) {
            const auto [low, high] = std::minmax_element(taps.begin(), taps.end(), [&](const auto& a, const auto& b) { return a.coord[d] < b.coord[d]; });
            if (high->coord[d] - low->coord[d] > std::max<int64_t>(256, 2 * static_cast<int64_t>(plan.shape.dims[d]))) return false;
        }
        return taps.size() <= (size_t{1} << 20);
    }
};

// A filtered array, made row by row.
class Rows {
public:
    virtual ~Rows() = default;
    // Writes samples [x, x + n) of row r in the filter's output type.
    virtual void row(int64_t r, int64_t x, size_t n, void* out) = 0;
};

// One lane: the source rows it holds, each with the levels made so far. They
// come from an array, or from another filter if `below` is given.
template<class T, bool Max> class Lane final : public Rows {
    using K = Kernels<T, Max>;

public:
    Lane(const Filter<T>& filter, const T* input, Rows* below, int64_t strip, bool loose)
        : plan_(filter.plan), layout_(filter.layout), recipe_(filter.recipe), input_(input), below_(below), loose_(loose),
          fill_(array::cast_double_ndimage<T>(plan_.cval, false)), slots_(layout_.sources.size()),
          at_(slots_.size()), wanted_(slots_.size()), inputs_(filter.terms), reach_(filter.reach), terms_(filter.terms) {
        pitch_ = (static_cast<size_t>(strip + reach_) * sizeof(T) + 127) / 128 * 128 / sizeof(T) + 64 / sizeof(T);
        store_.reserve(pitch_ * recipe_.levels.size() * slots_.size());
        if (below) made_.reserve(static_cast<size_t>(layout_.width()));
        // Rows are joined in blocks of which all inputs fit the L1 cache.
        block_ = std::clamp<size_t>((size_t{80} << 10) / sizeof(T) / (std::min<size_t>(terms_, 16) + 2) / 64 * 64, 512, 4096);
        joined_.reserve(block_);
        part_.reserve(block_);
        wide_.reserve(block_);
        hint_.assign(std::bit_ceil(2 * slots_.size()), 0);
        added_.resize(recipe_.structured ? layout_.taps.size() : 0);
        for (size_t t = 0; t < added_.size(); ++t) added_[t] = array::cast_double_ndimage<T>(plan_.taps.taps[t].struct_offset_f64, false);
    }

    void row(int64_t r, int64_t x, size_t n, void* out) override {
        prepare(r, x, n);
        connect();
        const bool direct = plan_.in_dtype == plan_.out_dtype && !recipe_.first_apart && sizeof(T) * std::is_integral_v<T> != 8;
        for (size_t i = 0; i < n; i += block_) {
            const size_t m = std::min(block_, n - i);
            T* const joined = direct ? static_cast<T*>(out) + i : joined_.get();
            if (!inputs_.empty()) join(i, m, joined);
            if constexpr (std::is_floating_point_v<T>) {
                bool ordinary = inputs_.empty() || simd::all_nonzero_numbers(joined, m);
                if (!ordinary && simd::has_nan(joined, m) && ignore_nans()) {
                    connect();
                    join(i, m, joined);
                    ordinary = simd::all_nonzero_numbers(joined, m);
                }
                // NaNs that are left come from adding the structuring element.
                if (!ordinary && (any_negative_zero() || simd::has_nan(joined, m))) {
                    in_order(i, m);
                    store_dense_row(plan_.out_dtype, out, i, wide_.get(), m);
                    continue;
                }
                if (!inputs_.empty() && !recipe_.first_apart && slots_[first_slot()].nans > 0) simd::put_nans(tap(0) + i, joined, m);
            }
            if (direct) continue;
            finish(i, m, joined);
            if constexpr (std::is_floating_point_v<T>)
                if (recipe_.first_apart && needs_order(m)) in_order(i, m);
            store_dense_row(plan_.out_dtype, out, i, wide_.get(), m);
        }
    }

private:
    static constexpr size_t part_size = 128;
    struct Slot {
        int64_t row = INT64_MIN, x = -1;
        uint64_t used = 0;
        size_t made = 0;            // levels, in order
        int8_t negative_zero = -1;  // not known yet
        int8_t nans = -1;           // nor this; > 0: the row is in raw_, and its levels leave them out
    };
    size_t first_slot() const noexcept { return at_[static_cast<size_t>(layout_.taps[0].source)]; }
    T* raw(size_t slot) const noexcept { return raw_.get() + slot * pitch_; }
    void connect() {
        size_t next = 0;
        for (const auto& group : recipe_.groups)
            for (const auto& term : group.terms) inputs_[next++] = level(at_[term.source], term.level) + term.column;
    }
    // Takes the NaNs out of a row, if it has any.
    bool ignore_nans(size_t s) {
        Slot& slot = slots_[s];
        if (slot.nans >= 0) return false;
        T* const values = stored(s, 0);
        slot.nans = simd::has_nan(values, length_);
        if (!slot.nans) return false;
        raw_.reserve(pitch_ * slots_.size());
        std::memcpy(raw(s), values, length_ * sizeof(T));
        simd::replace_nans(values, length_, K::neutral());
        slot.made = 1;
        return true;
    }
    // The same for all rows of the window, and for every row loaded from now on.
    bool ignore_nans() {
        expect_nans_ = true;
        bool any = false;
        for (size_t s : at_) any |= ignore_nans(s);
        return any;
    }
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
                slots_[next] = {wanted_[s], x, clock_, 1, -1, -1};
                load(wanted_[s], x + layout_.left * layout_.channels, stored(next, 0));
                if constexpr (std::is_floating_point_v<T>)
                    if (expect_nans_) ignore_nans(next);
            }
            slots_[at_[s]].used = clock_;
            hint_[static_cast<size_t>(wanted_[s]) & mask] = at_[s];
        }
    }
    bool is_wanted(const Slot& slot, int64_t x) const noexcept {
        return slot.x == x && std::find(wanted_.begin(), wanted_.end(), slot.row) != wanted_.end();
    }
    // Copies a row from sample `start` on, extended by the boundary mode.
    void load(int64_t row, int64_t start, T* to) {
        const int64_t count = static_cast<int64_t>(length_), width = layout_.width();
        if (row < 0) {
            std::fill_n(to, count, fill_);
            return;
        }
        const int64_t inside = std::clamp<int64_t>(-start, 0, count), outside = std::clamp<int64_t>(width - start, inside, count);
        const T* from = input_ + row * width;
        if (below_) {
            // Made in place if the whole row is wanted.
            T* const made = outside - inside == width ? to + inside : made_.get();
            below_->row(row, 0, static_cast<size_t>(width), made);
            from = made;
        }
        const auto edge = [&](int64_t i) {
            const int64_t source = layout_.sample_of(start + i, plan_.mode);
            to[i] = source < 0 ? fill_ : from[source];
        };
        for (int64_t i = 0; i < inside; ++i) edge(i);
        if (outside > inside && from != to + inside)
            std::memcpy(to + inside, from + start + inside, static_cast<size_t>(outside - inside) * sizeof(T));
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
        const size_t slot = at_[static_cast<size_t>(tap.source)];
        return (slots_[slot].nans > 0 ? raw(slot) : stored(slot, 0)) + (tap.column - layout_.left) * layout_.channels;
    }

    // Whether zeros among the results may differ from SciPy's.
    bool needs_order(size_t n) {
        const double* const wide = wide_.get();
        return !simd::all_nonzero_numbers(wide, n) && any_negative_zero();
    }
    bool any_negative_zero() {
        if (loose_) return false;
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
    Rows* below_;
    const bool loose_;
    bool expect_nans_ = false;
    T fill_;
    std::vector<Slot> slots_;
    std::vector<size_t> at_, hint_;      // slot of each source; slot by row number, unless overwritten
    std::vector<int64_t> wanted_;        // row of each source
    std::vector<const T*> inputs_;       // of all terms, group by group
    std::vector<T> added_;               // per tap
    int64_t reach_ = 0;
    size_t pitch_ = 0, terms_ = 0, block_ = 0, length_ = 0;
    Scratch<T> store_, raw_, joined_, part_, made_;
    Scratch<double> wide_;
    uint64_t clock_ = 0;
};

template<class T> std::unique_ptr<Rows> make_lane(const Filter<T>& filter, const T* input, Rows* below, int64_t strip, bool loose) {
    if (filter.plan.is_max) return std::make_unique<Lane<T, true>>(filter, input, below, strip, loose);
    return std::make_unique<Lane<T, false>>(filter, input, below, strip, loose);
}

// How the lanes divide an array: rows, cut into strips where the rows a lane
// holds would outgrow its share of the L2 cache or are too few for the lanes.
struct Division {
    unsigned lanes;
    int64_t strip;
    // Footprints of thousands of rows would need more memory than they are worth.
    bool affordable(size_t held, int64_t reach) const noexcept { return held * static_cast<size_t>(strip + reach) <= size_t{64} << 20; }
};
template<class T> Division divide(const RowLayout& layout, double cycles, size_t held, size_t sources, int64_t reach) {
    const int64_t width = layout.width();
    const double vectors = static_cast<double>(layout.rows) * (static_cast<double>(width) / simd::Lanes<T>::count + 8.0 + static_cast<double>(sources) / 4);
    const unsigned lanes = parallel::choose_lanes(static_cast<uint64_t>(vectors * cycles), 60000);
    const int64_t smallest = std::max<int64_t>(4 * reach, 4096 / static_cast<int64_t>(sizeof(T)));
    int64_t strip = std::max((int64_t{3} << 19) / static_cast<int64_t>(held), smallest);
    if (layout.rows < 2 * static_cast<int64_t>(lanes))
        strip = std::min(strip, std::max(width * layout.rows / (4 * static_cast<int64_t>(lanes)) + 1, smallest));
    strip = (strip + 63) / 64 * 64;
    return {lanes, strip * 5 / 4 >= width ? width : strip};
}

// Calls make(strip) once per lane for a function that then gets every (row, x, n) of its share.
template<class Make> void for_rows(const RowLayout& layout, const Division& division, size_t sources, Make&& make) {
    const int64_t width = layout.width(), strips = (width + division.strip - 1) / division.strip, items = strips * layout.rows;
    const unsigned used = static_cast<unsigned>(std::min<int64_t>(division.lanes, items));
    parallel::Shares shares(static_cast<uint64_t>(items), used, 4 + sources);
    parallel::run_lanes(used, [&](unsigned lane) {
        auto each = make();
        uint64_t begin = 0, end = 0;
        bool fresh = false;
        while (shares.next(lane, 8, begin, end, fresh))
            for (int64_t item = static_cast<int64_t>(begin); item < static_cast<int64_t>(end); ++item) {
                const int64_t x = item / layout.rows * division.strip;
                each(item % layout.rows, x, static_cast<size_t>(std::min(division.strip, width - x)));
            }
    });
}

template<class T> bool run(const DenseMinMaxPlan& plan, const void* input, void* output, bool loose) {
    if (!Filter<T>::supports(plan)) return false;
    const Filter<T> filter(plan);
    const size_t sources = filter.layout.sources.size(), item = array::dtype_size(plan.out_dtype);
    const int64_t width = filter.layout.width();
    const Division division = divide<T>(filter.layout, filter.cycles, filter.held(), sources, filter.reach);
    if (!division.affordable(filter.held(), filter.reach)) return false;
    for_rows(filter.layout, division, sources, [&] {
        return [&, lane = make_lane<T>(filter, static_cast<const T*>(input), nullptr, division.strip, loose)](int64_t r, int64_t x, size_t n) {
            lane->row(r, x, n, static_cast<uint8_t*>(output) + static_cast<size_t>(r * width + x) * item);
        };
    });
    return true;
}

// One row at a time through both filters and the combination.
template<class T>
bool run_composite(const DenseMinMaxPlan& first, const DenseMinMaxPlan& second, DenseComposite op, const void* input_, void* output_, bool loose) {
    if (!Filter<T>::supports(first) || !Filter<T>::supports(second)) return false;
    const Filter<T> a(first), b(second);
    const RowLayout& layout = a.layout;
    if (layout.width() != b.layout.width()) return false;  // their channels differ
    const T* const input = static_cast<const T*>(input_);
    T* const output = static_cast<T*>(output_);
    const int64_t width = layout.width();
    const bool chained = op != DenseComposite::gradient && op != DenseComposite::laplace;
    const size_t sources = layout.sources.size() + b.layout.sources.size();
    Division division = divide<T>(layout, a.cycles + b.cycles, a.held() + b.held(), sources, std::max(a.reach, b.reach));
    if (chained) {  // the second filter needs whole rows
        if (layout.rows < 2 * static_cast<int64_t>(division.lanes)) return false;
        division.strip = width;
    }
    if (!division.affordable(a.held() + b.held(), std::max(a.reach, b.reach))) return false;
    const Combine combine = first.in_dtype == SM_BOOL ? Combine::exclusive_or : op == DenseComposite::laplace ? Combine::laplace : Combine::subtract;
    for_rows(layout, division, sources, [&] {
        auto one = make_lane<T>(a, input, nullptr, division.strip, loose);
        auto two = make_lane<T>(b, input, chained ? one.get() : nullptr, division.strip, loose);
        auto rows = std::make_unique<Scratch<T>>();
        T* const p = rows->reserve(2 * static_cast<size_t>(division.strip) + 64);
        T* const q = p + division.strip + 32;
        return [&, one = std::move(one), two = std::move(two), rows = std::move(rows), p, q](int64_t r, int64_t x, size_t n) {
            const T* const original = input + r * width + x;
            T* const out = output + r * width + x;
            if (op == DenseComposite::chain) return two->row(r, x, n, out);
            two->row(r, x, n, q);
            if (!chained) one->row(r, x, n, p);
            const T* const left = op == DenseComposite::white_tophat ? original : chained ? q : p;
            const T* const right = op == DenseComposite::black_tophat ? original : q;
            combine_row(combine, left, right, original, out, n);
        };
    });
    return true;
}

template<class F> bool with_type(uint32_t dtype, F&& f) {
    switch (dtype) {
    case SM_FLOAT64: return f(double{});
    case SM_FLOAT32: return f(float{});
    case SM_BOOL:
    case SM_UINT8: return f(uint8_t{});
    case SM_UINT16: return f(uint16_t{});
    case SM_UINT32: return f(uint32_t{});
    case SM_UINT64: return f(uint64_t{});
    case SM_INT8: return f(int8_t{});
    case SM_INT16: return f(int16_t{});
    case SM_INT32: return f(int32_t{});
    case SM_INT64: return f(int64_t{});
    default: return false;
    }
}

} // namespace

bool cpu_filters_dense_rows(const DenseMinMaxPlan& plan) {
    return with_type(plan.in_dtype, [&](auto t) { return Filter<decltype(t)>::supports(plan); });
}

bool run_cpu_dense_rows(const DenseMinMaxPlan& plan, const void* input, void* output, bool loose) {
    return with_type(plan.in_dtype, [&](auto t) { return run<decltype(t)>(plan, input, output, loose); });
}

bool run_cpu_dense_composite(const DenseMinMaxPlan& first, const DenseMinMaxPlan& second, DenseComposite op, const void* input, void* output, bool loose) {
    return with_type(first.in_dtype, [&](auto t) { return run_composite<decltype(t)>(first, second, op, input, output, loose); });
}

void combine_dense(uint32_t dtype, DenseComposite op, const void* a, const void* b, const void* input, void* output, uint64_t elements) {
    const Combine combine = dtype == SM_BOOL ? Combine::exclusive_or : op == DenseComposite::laplace ? Combine::laplace : Combine::subtract;
    with_type(dtype, [&](auto t) {
        using T = decltype(t);
        const T *const x = static_cast<const T*>(input), *const p = static_cast<const T*>(a), *const q = static_cast<const T*>(b);
        parallel::parallel_for(elements, 65536 / sizeof(T), [&](unsigned, uint64_t begin, uint64_t end) {
            const T* const left = op == DenseComposite::white_tophat ? x : op == DenseComposite::black_tophat ? q : p;
            const T* const right = op == DenseComposite::black_tophat ? x : q;
            combine_row(combine, left + begin, right + begin, x + begin, static_cast<T*>(output) + begin, end - begin);
        });
        return true;
    });
}

} // namespace sm::detail::ndimage
