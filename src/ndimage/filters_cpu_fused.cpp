// Fused CPU engine of the correlation filters (arm64). See filters_cpu_fused.hpp.
//
// The array is a set of sections, each an image of rows; one pass runs along a
// row ("across"), the other from row to row ("down"). Lanes claim runs of rows.
// Within a run, tiles of columns are narrow enough for the window of rows the
// down pass reads (the ring) to stay in L1: every source row enters a tile
// once, converted to double, and every output row leaves it once. The kernels
// (filters_cpu_kernels.hpp) keep the sums of a block of outputs in registers
// over all taps, two output rows at a time, so the ring is read once per pair
// of rows and never written back.
//
// A down pass followed by an across pass: the down pass computes the columns
// of a tile plus the across window's reach to its right, and the last columns
// of every row are carried into the next tile, so no column is computed twice.
#include "filters_cpu_fused.hpp"
#include "filters_cpu_kernels.hpp"
#include "filters_cpu_rows.hpp"
#include "core/cpu_tiles.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#pragma STDC FP_CONTRACT OFF

namespace sm::detail::ndimage {
#if defined(__aarch64__) && defined(__ARM_NEON)
namespace {
using namespace kernels;
using cpu::prefetch;
using cpu::RowOps;

// ---- kernels by weights and destination -------------------------------------
using OneRow = void (*)(const Taps&, const double* const*, size_t, void*, size_t) noexcept;
using TwoRows = void (*)(const Taps&, const double* const*, size_t, void*, void*, size_t, const Fresh*) noexcept;
using Line = void (*)(const Taps&, const double*, void*, size_t, Along) noexcept;
struct Kernels {
    OneRow one = nullptr;
    TwoRows two = nullptr;        // over a full window
    TwoRows two_fresh = nullptr;  // copying the two newest rows into the window on the way
    Line line = nullptr;
    // For results that are rounded to float32: fewer operations and a check
    // that the rounding does not depend on them. Null where there is no gain.
    TwoRows two_bounded = nullptr;
    Line line_bounded = nullptr;
};
template<Symmetry S, class Sink>
Kernels kernels_of() noexcept {
    return {&one_row<S, Sink>, &two_rows<S, Sink, false>, &two_rows<S, Sink, true>, &line<S, Sink>};
}
template<class Sink>
Kernels kernels_of(Symmetry symmetry) noexcept {
    switch (symmetry) {
    case Symmetry::even: return kernels_of<Symmetry::even, Sink>();
    case Symmetry::odd: return kernels_of<Symmetry::odd, Sink>();
    default: return kernels_of<Symmetry::none, Sink>();
    }
}
template<class Sink>
Kernels with_bounded(Kernels kernels, const Taps& taps) noexcept {
    if (!taps.unfused) return kernels;  // every pair is fused already
    const bool odd = taps.symmetry == Symmetry::odd;
    kernels.two_bounded = odd ? &two_rows<Symmetry::odd, Sink, false> : &two_rows<Symmetry::even, Sink, false>;
    kernels.line_bounded = odd ? &line<Symmetry::odd, Sink> : &line<Symmetry::even, Sink>;
    return kernels;
}

// ---- the work ---------------------------------------------------------------
// `sections` images of rows x columns elements whose rows lie `stride` apart.
struct Layout {
    uint64_t sections = 0;
    int64_t rows = 0, columns = 0;
    uint64_t stride = 0;
    uint64_t offset(uint64_t section) const noexcept {
        const uint64_t side_by_side = stride / static_cast<uint64_t>(columns);
        return section / side_by_side * static_cast<uint64_t>(rows) * stride +
               section % side_by_side * static_cast<uint64_t>(columns);
    }
};

struct Axis {
    const Pass* pass = nullptr;
    Taps taps;
    int64_t before = 0, after = 0, length = 0;  // in rows, or elements of a row
    // Of inputs up to `peak` in magnitude the outputs are at most norm * peak,
    // and sums of the bounded kernels at most slack * peak off the exact ones.
    double norm = 0, slack = 0;
    int64_t source(int64_t p) const noexcept { return repeated(p, *pass, static_cast<int64_t>(taps.spacing)); }
    bool constant() const noexcept { return pass->mode == SM_NDIMAGE_CONSTANT; }
};
Axis axis_of(const Pass& pass) {
    Axis axis;
    axis.pass = &pass;
    axis.taps.weights = pass.weights;
    axis.taps.size = static_cast<size_t>(pass.size);
    axis.taps.half = static_cast<size_t>(pass.size / 2);
    axis.taps.unfused = pass.symmetry != Symmetry::none && axis.taps.half >= 10 ? axis.taps.half & ~size_t{7} : 0;
    axis.taps.symmetry = pass.symmetry;
    if (across_pass(pass)) axis.taps.spacing = static_cast<size_t>(pass.inner);
    axis.before = static_cast<int64_t>(pass.before * axis.taps.spacing);
    axis.after = static_cast<int64_t>(pass.after * axis.taps.spacing);
    axis.length = static_cast<int64_t>(pass.length * axis.taps.spacing);
    // Both kinds of kernel round a term at most half + 2 times on its way into
    // a sum: with u = 2^-53 each sum is within (half + 3) u norm peak of the
    // true one. A few more u cover the ends of the range themselves.
    for (size_t j = 0; j < axis.taps.size; ++j) axis.norm += std::fabs(pass.weights[j]);
    axis.norm *= 1.0 + 0x1p-20;
    axis.slack = 2.05 * static_cast<double>(axis.taps.half + 8) * 0x1p-53 * axis.norm;
    return axis;
}
// The taps for the bounded kernels, given the largest magnitude they will read;
// slack stays 0 where those must not be used: when all is zero (the sign of a
// zero result is in no bound), not finite, or may exceed float32's range.
Taps bounded_taps(const Axis& axis, double peak) noexcept {
    Taps taps = axis.taps;
    constexpr double most = 0x1p+127;
    if (taps.unfused && peak > 0 && peak * axis.norm < most && axis.norm < most) taps.slack = axis.slack * peak + 0x1p-1000;
    return taps;
}

constexpr size_t most_chains = 8;  // in one trip
struct Chain {
    Axis down, across;
    bool has_down = false, has_across = false, across_first = false;
    Kernels middle;        // the first of two passes, into doubles
    Kernels last;          // the last pass: into the target when the stage is direct, else into doubles
    int64_t keep = 0;      // values per row carried from tile to tile
};

struct Stage {
    Layout layout;
    std::vector<Chain> chains;
    std::vector<Combine> combine;
    rows::CombineRows combine_rows = nullptr;  // null: store_combined does it
    uint32_t out_dtype = 0;
    RowOps in, out;
    const uint8_t* source = nullptr;
    uint8_t* target = nullptr;
    bool direct = false;   // one float chain, stored as it is
    bool stream = false;   // the target is too large to stay in the caches
    bool doubles_in = false;
    // Reach of the across passes over the tile's columns: all, and those applied to source rows.
    int64_t before = 0, after = 0, before_lines = 0;
    std::vector<int64_t> left_of_rows, right_of_rows;  // the columns that repeat there, from the row outwards; -1: the constant
    bool lines = false;     // rows too short for the row kernels
    bool lockstep = false;  // every chain goes down then across with the same reach
    bool bounded = false;   // a kernel may be bounded: rows are read with their largest magnitude
    const Axis* down = nullptr;    // any chain's: they agree
    const Axis* across = nullptr;  // any chain's: they agree on mode, cval and length
    std::vector<int64_t> cuts;     // output columns of the tiles
    int64_t widest = 0;
    size_t ring_rows = 0, pitch = 0;
    int64_t max_run = 0;
    int64_t prefetch_rows = 0;
};

constexpr int64_t up8(int64_t n) noexcept { return (n + 7) & ~int64_t{7}; }
double magnitude(double x) noexcept { return std::isfinite(x) ? std::fabs(x) : std::numeric_limits<double>::infinity(); }

class Lane {
public:
    explicit Lane(const Stage& stage);
    // Rows [y0, y1) of a section, tiles [k0, k1).
    void run(uint64_t section, int64_t y0, int64_t y1, size_t k0, size_t k1) {
        const uint64_t offset = st_.layout.offset(section);
        source_ = st_.source + offset * st_.in.size;
        target_ = st_.target + offset * st_.out.size;
        if (st_.lines) short_lines(y0, y1);
        else if (!st_.down) across_only(y0, y1, k0, k1);
        else if (st_.chains.size() == 1 && (!st_.across || st_.chains[0].across_first)) ring_then_down(y0, y1, k0, k1);
        else down_then_across(y0, y1, k0, k1);
    }

private:
    void down_then_across(int64_t y0, int64_t y1, size_t k0, size_t k1);
    void ring_then_down(int64_t y0, int64_t y1, size_t k0, size_t k1);
    void across_only(int64_t y0, int64_t y1, size_t k0, size_t k1);
    void short_lines(int64_t y0, int64_t y1);

    const uint8_t* source_row(int64_t y) const noexcept {
        return source_ + static_cast<uint64_t>(y) * st_.layout.stride * st_.in.size;
    }
    uint8_t* target_at(int64_t y, int64_t x) const noexcept {
        return target_ + (static_cast<uint64_t>(y) * st_.layout.stride + static_cast<uint64_t>(x)) * st_.out.size;
    }
    // Reads and returns the largest magnitude among the values (0 unless the stage is `bounded`).
    double load_inside(const uint8_t* source, double* values, size_t count) const {
        if (st_.bounded) return cpu::load_floats_bounded(source, values, count);
        st_.in.load(source, values, count);
        return 0;
    }
    double load_columns(const uint8_t* row, int64_t from, int64_t to, double* values) const;
    double across_row(const Chain&, const uint8_t* row, int64_t from, int64_t to, double* values);
    // `peak` bounds the magnitude of what the kernels read.
    void last_line(const Chain&, const double* x, uint8_t* out, int64_t count, size_t chain, size_t row, double peak,
                   Along);
    void last_down(const Chain&, size_t first, uint8_t* const* out, size_t n, int64_t count, size_t chain,
                   const Fresh*, double peak);
    void finish(uint8_t* out, int64_t count, size_t row);

    // The ring of rows: window()[j] is extension row y - before + j of the down
    // passes, for the output row y of the last ring_step.
    double* slot(size_t i) const noexcept { return ring_ + i * st_.pitch; }
    template<class Fill>
    void ring_begin(int64_t y, Fill&& fill) {
        const size_t kept = st_.ring_rows - 2;
        for (size_t i = 0; i < kept; ++i) peaks_[i] = fill(y - st_.down->before + static_cast<int64_t>(i), slot(i), false);
        head_ = kept;
    }
    // Moves on to output rows y and y + 1. Rows of doubles whose columns
    // [fresh_begin, fresh_end) lie inside the source are left to the kernel:
    // then fill() is told to skip those columns, and the result says so.
    template<class Fill>
    bool ring_step(int64_t y, size_t n, int64_t lo, size_t fresh_begin, size_t fresh_end, Fill&& fill) {
        const Axis& down = *st_.down;
        const int64_t entering[2] = {y + down.after, y + down.after + 1};
        const int64_t from[2] = {down.source(entering[0]), down.source(entering[1])};
        const bool fresh = n == 2 && fresh_begin < fresh_end && from[0] >= 0 && from[1] >= 0;
        for (size_t i = 0; i < 2; ++i) {
            double* row = slot(head_);
            peaks_[head_] = fill(entering[i], row, fresh);
            if (fresh) {
                fresh_.source[i] = reinterpret_cast<const double*>(source_row(from[i])) + lo;
                fresh_.slot[i] = row;
            }
            head_ = head_ + 1 == st_.ring_rows ? 0 : head_ + 1;
        }
        return fresh;
    }
    const double* const* window() const noexcept { return table_ + head_; }
    // Of all rows in the ring.
    double ring_peak() const noexcept { return st_.bounded ? *std::max_element(peaks_.begin(), peaks_.end()) : 0; }

    double* values(size_t chain, size_t row) const noexcept { return values_ + (2 * chain + row) * values_pitch_; }

    const Stage& st_;
    std::unique_ptr<cpu::Workspace> workspace_;
    const uint8_t* source_ = nullptr;
    uint8_t* target_ = nullptr;
    double* ring_ = nullptr;
    const double** table_ = nullptr;  // the ring twice over; for short lines the values of each extended line
    size_t head_ = 0;
    Fresh fresh_;
    double* values_ = nullptr;  // final doubles per chain and row, for stages that are not direct
    size_t values_pitch_ = 0;
    double* between_ = nullptr;  // rows between a down and an across pass
    size_t between_pitch_ = 0;
    double* line_ = nullptr;     // one extended source row
    std::vector<double*> carry_;
    std::vector<double> peaks_;        // by slot of the ring
    std::vector<double> carry_peaks_;  // of the carried columns, by pair of rows and chain
};

Lane::Lane(const Stage& stage)
    : st_(stage), peaks_(st_.ring_rows),
      carry_peaks_(st_.bounded ? static_cast<size_t>(st_.max_run / 2 + 1) * st_.chains.size() : 0) {
    const size_t reach = static_cast<size_t>(st_.before + st_.after);
    const size_t widest = static_cast<size_t>(up8(st_.widest)) + 8;
    values_pitch_ = widest;
    between_pitch_ = static_cast<size_t>(up8(static_cast<int64_t>(widest + reach))) + 8;
    const size_t chains = st_.chains.size();
    const size_t ring = st_.ring_rows * st_.pitch;
    const size_t values = 2 * chains * values_pitch_;
    const size_t between = 2 * chains * between_pitch_;
    const Axis* const lines = st_.lines ? st_.across : nullptr;
    const size_t line_entries = lines ? static_cast<size_t>(lines->pass->length) + lines->taps.size : 0;
    const size_t entries = lines ? lines->taps.spacing * line_entries : 2 * st_.ring_rows;
    using cpu::Workspace;
    size_t total = Workspace::room(ring) + Workspace::room(values) + Workspace::room(between) +
                   Workspace::room(between_pitch_) + Workspace::room(entries);
    for (const Chain& chain : st_.chains) total += Workspace::room(static_cast<size_t>(chain.keep * st_.max_run));
    workspace_ = std::make_unique<Workspace>(total);
    ring_ = workspace_->carve(ring);
    values_ = workspace_->carve(values);
    between_ = workspace_->carve(between);
    line_ = workspace_->carve(between_pitch_);
    for (const Chain& chain : st_.chains)
        carry_.push_back(workspace_->carve(static_cast<size_t>(chain.keep * st_.max_run)));
    table_ = reinterpret_cast<const double**>(workspace_->carve(entries));
    if (lines) {
        // The ring holds the columns of a block of lines, and a last one of constants.
        std::fill_n(slot(st_.ring_rows - 1), st_.pitch, lines->pass->cval);
        for (size_t i = 0; i < entries; ++i) {
            const size_t line = i / line_entries, position = i % line_entries;
            const int64_t from = lines->source(static_cast<int64_t>(position * lines->taps.spacing + line) - lines->before);
            table_[i] = slot(from < 0 ? st_.ring_rows - 1 : static_cast<size_t>(from));
        }
        return;
    }
    for (size_t i = 0; i < entries; ++i) table_[i] = ring_ + i % st_.ring_rows * st_.pitch;
}

// Columns [from, to) of a source row, extended along the row as the across passes read it.
double Lane::load_columns(const uint8_t* row, int64_t from, int64_t to, double* values) const {
    const int64_t columns = st_.layout.columns;
    const size_t width = st_.in.size;
    const int64_t begin = std::max<int64_t>(from, 0), end = std::max(begin, std::min(to, columns));
    double peak = 0;
    if (begin < end)
        peak = load_inside(row + static_cast<size_t>(begin) * width, values + (begin - from), static_cast<size_t>(end - begin));
    const auto outside = [&](int64_t position, int64_t source) {
        double& value = values[position - from];
        if (source >= begin && source < end) {
            value = values[source - from];
            return;
        }
        if (source < 0) value = st_.across->pass->cval;
        else st_.in.load(row + static_cast<size_t>(source) * width, &value, 1);
        peak = std::max(peak, magnitude(value));
    };
    for (int64_t p = from; p < std::min<int64_t>(to, 0); ++p) outside(p, st_.left_of_rows[static_cast<size_t>(-1 - p)]);
    for (int64_t p = std::max(from, columns); p < to; ++p) outside(p, st_.right_of_rows[static_cast<size_t>(p - columns)]);
    return st_.bounded ? peak : 0;
}

// The across pass as the first of two: outputs [from, to) of a source row, as
// they read back from the array the pass would have written.
double Lane::across_row(const Chain& chain, const uint8_t* row, int64_t from, int64_t to, double* values) {
    const Axis& across = chain.across;
    const size_t count = static_cast<size_t>(up8(to - from));
    const double* x = line_;
    double peak = 0;
    if (st_.doubles_in && from >= across.before && to + across.after <= st_.layout.columns && (to - from) % 8 == 0)
        x = reinterpret_cast<const double*>(row) + (from - across.before);
    else peak = load_columns(row, from - across.before, to + across.after, line_);
    const Taps taps = bounded_taps(across, peak);
    (taps.slack > 0 ? chain.middle.line_bounded : chain.middle.line)(taps, x, values, count, Along::nothing(x));
    if (st_.out.settle) st_.out.settle(values, count);
    return across.norm * peak;
}

// Outputs [0, count) of a chain's last pass along a row: x[0] is tap 0 of output 0.
// Up to 7 doubles past the last tap are read when count is not a multiple of 8.
void Lane::last_line(const Chain& chain, const double* x, uint8_t* out, int64_t count, size_t index, size_t row,
                     double peak, Along along) {
    const Taps taps = bounded_taps(chain.across, peak);
    const Line line = taps.slack > 0 ? chain.last.line_bounded : chain.last.line;
    if (!st_.direct) {
        line(taps, x, values(index, row), static_cast<size_t>(up8(count)), along);
        return;
    }
    const int64_t whole = count & ~int64_t{7};
    if (whole) line(taps, x, out, static_cast<size_t>(whole), along);
    if (whole < count) {
        alignas(16) double tail[8];
        line(taps, x + whole, tail, 8, Along::nothing(x));
        std::memcpy(out + static_cast<size_t>(whole) * st_.out.size, tail,
                    static_cast<size_t>(count - whole) * st_.out.size);
    }
}

// One or two (n) output rows of a chain's last pass down the columns, from ring column `first` on.
void Lane::last_down(const Chain& chain, size_t first, uint8_t* const* out, size_t n, int64_t count, size_t index,
                     const Fresh* fresh, double peak) {
    const Taps taps = bounded_taps(chain.down, peak);
    const TwoRows two = taps.slack > 0 ? chain.last.two_bounded : chain.last.two;
    const auto kernel = [&](size_t column, void* upper, void* lower, size_t length, const Fresh* refill) {
        if (n != 2) chain.last.one(taps, window(), column, upper, length);
        else (refill ? chain.last.two_fresh : two)(taps, window(), column, upper, lower, length, refill);
    };
    const size_t whole = static_cast<size_t>(count & ~int64_t{7}), rest = static_cast<size_t>(count) - whole;
    uint8_t *upper = out[0], *lower = out[1];
    size_t width = st_.out.size;
    if (!st_.direct) {
        upper = reinterpret_cast<uint8_t*>(values(index, 0));
        lower = reinterpret_cast<uint8_t*>(values(index, 1));
        width = sizeof(double);
    }
    if (whole) kernel(first, upper, lower, whole, fresh);
    if (rest) {
        alignas(16) double tail[2][8];
        kernel(first + whole, tail[0], tail[1], 8, nullptr);
        std::memcpy(upper + whole * width, tail[0], rest * width);
        if (n == 2) std::memcpy(lower + whole * width, tail[1], rest * width);
    }
}

// Casts and combines the chains' values of one row into the target.
void Lane::finish(uint8_t* out, int64_t count, size_t row) {
    if (st_.direct) return;
    const size_t chains = st_.chains.size();
    const size_t n = static_cast<size_t>(count);
    if (chains == 1 && st_.combine[0] == Combine::write && !st_.stream) {
        st_.out.store(values(0, row), out, n);
        return;
    }
    const double* sources[most_chains];
    for (size_t c = 0; c < chains; ++c) sources[c] = values(c, row);
    if (st_.combine_rows) st_.combine_rows(st_.combine.data(), sources, chains, out, n, st_.stream);
    else
        for (size_t c = 0; c < chains; ++c) store_combined(st_.out_dtype, st_.combine[c], sources[c], out, n);
}

void Lane::down_then_across(int64_t y0, int64_t y1, size_t k0, size_t k1) {
    const Axis& down = *st_.down;
    const int64_t columns = st_.layout.columns;
    for (size_t k = k0; k < k1; ++k) {
        // Output columns [o0, o1); the down passes add columns [p0, p1), and
        // in the first tile of the run also those its windows start with.
        const bool first = k == k0;
        const int64_t o0 = st_.cuts[k], o1 = st_.cuts[k + 1];
        const int64_t p0 = o0 + st_.after, p1 = o1 + st_.after;
        const int64_t lo = first ? o0 - st_.before : st_.lockstep ? p0 : o0 - st_.before_lines;  // ring column 0
        const size_t width = static_cast<size_t>(p1 - lo);
        // Ring columns the kernels fill themselves.
        size_t fresh_begin = 0, fresh_end = 0;
        if (st_.lockstep && st_.doubles_in) {
            fresh_begin = lo < 0 ? static_cast<size_t>(up8(-lo)) : 0;
            const int64_t inside = std::min(p1, columns) - lo - static_cast<int64_t>(fresh_begin);
            fresh_end = fresh_begin + (inside > 0 ? static_cast<size_t>(inside & ~int64_t{7}) : 0);
        }
        const int64_t ahead = std::max<int64_t>(lo, 0), ahead_end = std::min(p1, columns);
        const auto fill = [&](int64_t position, double* slot, bool partly) -> double {
            const int64_t y = down.source(position);
            if (y < 0) {
                std::fill_n(slot, width, down.pass->cval);
                return magnitude(down.pass->cval);
            }
            const uint8_t* row = source_row(y);
            if (y + st_.prefetch_rows < down.length && ahead < ahead_end)
                prefetch(source_row(y + st_.prefetch_rows) + static_cast<size_t>(ahead) * st_.in.size,
                         static_cast<size_t>(ahead_end - ahead) * st_.in.size);
            if (!partly) return load_columns(row, lo, p1, slot);
            if (fresh_begin) load_columns(row, lo, lo + static_cast<int64_t>(fresh_begin), slot);
            if (fresh_end < width) load_columns(row, lo + static_cast<int64_t>(fresh_end), p1, slot + fresh_end);
            return 0;
        };
        ring_begin(y0, fill);
        for (int64_t y = y0; y < y1; y += 2) {
            const size_t n = y + 1 < y1 ? 2 : 1;
            bool fresh = ring_step(y, n, lo, fresh_begin, fresh_end, fill);
            uint8_t* out[2] = {target_at(y, o0), n == 2 ? target_at(y + 1, o0) : nullptr};
            const double ring_peak = this->ring_peak();
            for (size_t c = 0; c < st_.chains.size(); ++c) {
                const Chain& chain = st_.chains[c];
                if (!chain.has_across) {
                    last_down(chain, static_cast<size_t>(o0 - lo), out, n, o1 - o0, c, nullptr, ring_peak);
                    continue;
                }
                const Axis& across = chain.across;
                if (!chain.has_down) {
                    for (size_t row = 0; row < n; ++row) {
                        const double* x = window()[static_cast<size_t>(down.before) + row] + (o0 - across.before - lo);
                        last_line(chain, x, out[row], o1 - o0, c, row, ring_peak, Along::nothing(x));
                    }
                    continue;
                }
                double* between[2] = {between_ + 2 * c * between_pitch_, between_ + (2 * c + 1) * between_pitch_};
                double* carry[2] = {carry_[c] + (y - y0) * chain.keep, carry_[c] + (y - y0 + 1) * chain.keep};
                const size_t kept = static_cast<size_t>(chain.keep) * sizeof(double);
                if (!first)
                    for (size_t row = 0; row < n; ++row) std::memcpy(between[row], carry[row], kept);
                const int64_t base = o0 - across.before;  // the column of between[.][0]
                const int64_t from = first ? base : p0;   // columns before it come from the carry
                const size_t at = static_cast<size_t>(from - base), skip = static_cast<size_t>(from - lo);
                const size_t added = static_cast<size_t>(p1 - from);
                const Taps taps = bounded_taps(chain.down, ring_peak);
                const TwoRows two = taps.slack > 0 ? chain.middle.two_bounded : chain.middle.two;
                const auto columns_down = [&](size_t begin, size_t end, const Fresh* refill) {
                    if (begin >= end) return;
                    const size_t count = static_cast<size_t>(up8(static_cast<int64_t>(end - begin)));
                    double *upper = between[0] + at + begin, *lower = between[1] + at + begin;
                    if (n != 2) chain.middle.one(taps, window(), skip + begin, upper, count);
                    else (refill ? chain.middle.two_fresh : two)(taps, window(), skip + begin, upper, lower, count, refill);
                };
                // What the across pass reads: these columns, the carried ones, and the constant.
                double peak = chain.down.norm * ring_peak;
                if (st_.bounded) {
                    double& carried = carry_peaks_[static_cast<size_t>((y - y0) / 2) * st_.chains.size() + c];
                    if (!first) peak = std::max(peak, carried);
                    carried = peak;
                    if (across.constant()) peak = std::max(peak, magnitude(across.pass->cval));
                }
                if (fresh) {
                    columns_down(0, fresh_begin, nullptr);
                    columns_down(fresh_begin, fresh_end, &fresh_);
                    columns_down(fresh_end, added, nullptr);
                    fresh = false;  // the window is complete for the next chain
                } else {
                    columns_down(0, added, nullptr);
                }
                for (size_t row = 0; row < n; ++row) {
                    double* values = between[row];
                    if (st_.out.settle) st_.out.settle(values + at, added);
                    if (across.constant()) {
                        if (from < 0) std::fill(values, values - from, across.pass->cval);
                        if (p1 > columns)
                            std::fill(values + (std::max(from, columns) - base), values + (p1 - base),
                                      across.pass->cval);
                    }
                    if (k + 1 < k1) std::memcpy(carry[row], values + (p1 - chain.keep - base), kept);
                    last_line(chain, values, out[row], o1 - o0, c, row, peak, Along::nothing(values));
                }
            }
            for (size_t row = 0; row < n; ++row) finish(out[row], o1 - o0, row);
        }
    }
}

void Lane::ring_then_down(int64_t y0, int64_t y1, size_t k0, size_t k1) {
    const Chain& chain = st_.chains[0];
    const Axis& down = chain.down;
    for (size_t k = k0; k < k1; ++k) {
        const int64_t o0 = st_.cuts[k], o1 = st_.cuts[k + 1];
        const size_t width = static_cast<size_t>(o1 - o0), start = static_cast<size_t>(o0) * st_.in.size;
        const size_t fresh_end = st_.doubles_in && !chain.has_across ? width & ~size_t{7} : 0;
        const auto fill = [&](int64_t position, double* slot, bool partly) -> double {
            const int64_t y = down.source(position);
            if (y < 0) {
                std::fill_n(slot, width, down.pass->cval);
                return magnitude(down.pass->cval);
            }
            const uint8_t* row = source_row(y);
            if (y + st_.prefetch_rows < down.length)
                prefetch(source_row(y + st_.prefetch_rows) + start, width * st_.in.size);
            if (chain.has_across) return across_row(chain, row, o0, o1, slot);
            if (!partly) return load_inside(row + start, slot, width);
            if (fresh_end < width)
                st_.in.load(row + start + fresh_end * st_.in.size, slot + fresh_end, width - fresh_end);
            return 0;
        };
        ring_begin(y0, fill);
        for (int64_t y = y0; y < y1; y += 2) {
            const size_t n = y + 1 < y1 ? 2 : 1;
            const bool fresh = ring_step(y, n, o0, 0, fresh_end, fill);
            uint8_t* out[2] = {target_at(y, o0), n == 2 ? target_at(y + 1, o0) : nullptr};
            last_down(chain, 0, out, n, o1 - o0, 0, fresh ? &fresh_ : nullptr, ring_peak());
            for (size_t row = 0; row < n; ++row) finish(out[row], o1 - o0, row);
        }
    }
}

// A row goes through a buffer, a segment at a time: the copy uses streaming
// loads (cpu_neon.hpp), which the kernel's many reads of a value cannot.
void Lane::across_only(int64_t y0, int64_t y1, size_t k0, size_t k1) {
    const Chain& chain = st_.chains[0];
    const int64_t before = chain.across.before, after = chain.across.after, columns = st_.layout.columns;
    double* const slot = line_ + before + after;
    for (int64_t y = y0; y < y1; ++y) {
        const uint8_t* row = source_row(y);
        for (size_t k = k0; k < k1; ++k) {
            int64_t from = st_.cuts[k];
            const int64_t to = st_.cuts[k + 1];
            Along along = Along::nothing(line_);
            // Some way ahead of the next segment, which is the next row's when this one is whole.
            if (y + 2 < st_.layout.rows) {
                along.ahead = row + static_cast<size_t>(to + 64) * st_.in.size;
                along.step = st_.in.size;
            }
            const double* x = line_;
            // Outputs for which the kernel copies doubles itself.
            int64_t copied = 0;
            if (st_.doubles_in && st_.direct && to - from >= 256) copied = (std::min(to, columns - after) - from) & ~int64_t{31};
            if (copied > 0) {
                load_columns(row, from - before, from + after, line_);
                along.source = reinterpret_cast<const double*>(row) + from + after;
                along.slot = slot;
                last_line(chain, line_, target_at(y, from), copied, 0, 0, 0, along);
                along.source = nullptr;
                along.ahead += static_cast<size_t>(copied) * along.step;
                load_columns(row, from + after + copied, to + after, slot + copied);
                x += copied;
                from += copied;
            }
            uint8_t* out = target_at(y, from);
            const double peak = copied > 0 ? 0 : load_columns(row, from - before, to + after, line_);
            last_line(chain, x, out, to - from, 0, 0, peak, along);
            finish(out, to - from, 0);
        }
    }
}

void Lane::short_lines(int64_t y0, int64_t y1) {
    const Chain& chain = st_.chains[0];
    const Axis& across = chain.across;
    const size_t columns = static_cast<size_t>(st_.layout.columns), length = static_cast<size_t>(across.pass->length);
    const size_t spacing = across.taps.spacing, pitch = st_.pitch;
    for (int64_t y = y0; y < y1; y += static_cast<int64_t>(pitch)) {
        const size_t lines = static_cast<size_t>(std::min(y1 - y, static_cast<int64_t>(pitch)));
        const size_t whole = static_cast<size_t>(up8(static_cast<int64_t>(lines)));
        double peak = load_inside(source_row(y), line_, lines * columns);
        if (st_.bounded && across.constant()) peak = std::max(peak, magnitude(across.pass->cval));
        cpu::transpose(line_, columns, ring_, pitch, lines, columns);
        const Taps taps = bounded_taps(across, peak);
        const TwoRows two = taps.slack > 0 ? chain.last.two_bounded : chain.last.two;
        for (size_t line = 0; line < spacing; ++line) {
            const double* const* window = table_ + line * (length + taps.size);
            for (size_t x = 0; x < length; x += 2) {
                double* out = between_ + (x * spacing + line) * pitch;
                if (x + 1 < length) two(taps, window + x, 0, out, out + spacing * pitch, whole, nullptr);
                else chain.last.one(taps, window + x, 0, out, whole);
            }
        }
        cpu::transpose(between_, pitch, values(0, 0), columns, columns, lines);
        finish(target_at(y, 0), static_cast<int64_t>(lines * columns), 0);
    }
}

// ---- planning ---------------------------------------------------------------
constexpr uint64_t max_taps = 1024;
// One lane per this many tap-element operations (see filters_cpu.cpp).
constexpr uint64_t min_work_per_lane = uint64_t{1} << 17;

bool covers(const Pass& pass) noexcept {
    return pass.kind == SM_NDIMAGE_CORRELATE && pass.size && pass.size <= max_taps && pass.length && pass.outer && pass.inner;
}
// Two passes one trip can do: one along the rows and one down the columns. With
// the rows first every block repeats that pass for the rows around its own.
bool pairs(const Pass& first, const Pass& second) noexcept {
    if (across_pass(first) == across_pass(second)) return false;
    const Pass& across = across_pass(first) ? first : second;
    if (across.length * across.inner < short_row) return false;
    return across_pass(first) ? second.size <= 9 : second.size - 1 <= second.length;
}

uint64_t operations(const Chain& chain) {
    const auto of = [](const Taps& taps) { return taps.symmetry == Symmetry::none ? taps.size : taps.half + 1; };
    return (chain.has_down ? of(chain.down.taps) : 0) + (chain.has_across ? of(chain.across.taps) : 0);
}

Chain chain_of(const Pass* passes, size_t count) {
    Chain chain;
    for (size_t i = 0; i < count; ++i) {
        if (across_pass(passes[i])) {
            chain.across = axis_of(passes[i]);
            chain.has_across = true;
            chain.across_first = i + 1 < count;
        } else {
            chain.down = axis_of(passes[i]);
            chain.has_down = true;
        }
    }
    return chain;
}

void run_stage(const array::Shape& shape, std::vector<Chain> chains, std::vector<Combine> combine, uint32_t in_dtype,
               uint32_t out_dtype, const void* input, void* output) {
    Stage st;
    st.chains = std::move(chains);
    st.combine = std::move(combine);
    st.out_dtype = out_dtype;
    st.combine_rows = rows::combine_rows_for(out_dtype);
    st.in = cpu::ops_of(in_dtype);
    st.out = cpu::ops_of(out_dtype);
    st.source = static_cast<const uint8_t*>(input);
    st.target = static_cast<uint8_t*>(output);
    st.doubles_in = in_dtype == SM_FLOAT64;
    const bool floats = out_dtype == SM_FLOAT64 || out_dtype == SM_FLOAT32;
    st.lines = st.chains.size() == 1 && !st.chains[0].has_down && st.chains[0].across.length < static_cast<int64_t>(short_row);
    st.direct = st.chains.size() == 1 && st.combine[0] == Combine::write && floats && !st.lines;
    st.stream = floats && shape.elements * st.out.size >= cpu::least_streamed;
    uint64_t work_per_element = 0;
    for (Chain& chain : st.chains) {
        if (chain.has_down) st.down = &chain.down;
        if (chain.has_across) {
            st.across = &chain.across;
            st.before = std::max(st.before, chain.across.before);
            st.after = std::max(st.after, chain.across.after);
            if (!chain.has_down) st.before_lines = std::max(st.before_lines, chain.across.before);
        }
        const Symmetry first = (chain.across_first ? chain.across : chain.down).taps.symmetry;
        const Symmetry last = (chain.has_across && !chain.across_first ? chain.across : chain.down).taps.symmetry;
        chain.middle = out_dtype == SM_FLOAT32 ? kernels_of<DoublesViaFloat>(first) : kernels_of<Doubles>(first);
        if (!st.direct) chain.last = kernels_of<Doubles>(last);
        else if (out_dtype == SM_FLOAT64)
            chain.last = st.stream ? kernels_of<DoublesStreamed>(last) : kernels_of<Doubles>(last);
        else chain.last = st.stream ? kernels_of<FloatsStreamed>(last) : kernels_of<Floats>(last);
        if (in_dtype == SM_FLOAT32 && out_dtype == SM_FLOAT32) {
            const auto bound = [&](Axis& axis, bool is_last) {
                Kernels& kernels = is_last ? chain.last : chain.middle;
                if (!is_last) kernels = with_bounded<BoundedDoubles<DoublesViaFloat>>(kernels, axis.taps);
                else if (!st.direct) kernels = with_bounded<BoundedDoubles<Doubles>>(kernels, axis.taps);
                else if (st.stream) kernels = with_bounded<BoundedFloats<FloatsStreamed>>(kernels, axis.taps);
                else kernels = with_bounded<BoundedFloats<Floats>>(kernels, axis.taps);
                st.bounded = st.bounded || axis.taps.unfused;
            };
            if (chain.has_across) bound(chain.across, !chain.across_first);
            if (chain.has_down) bound(chain.down, !chain.has_across || chain.across_first);
        }
        work_per_element += operations(chain);
    }
    Layout& layout = st.layout;
    if (st.down) {
        layout.rows = st.down->length;
        layout.stride = st.down->pass->inner;
        layout.columns = st.across ? st.across->length : static_cast<int64_t>(st.down->pass->inner);
        layout.sections = shape.elements / static_cast<uint64_t>(layout.rows) / static_cast<uint64_t>(layout.columns);
    } else {
        layout.columns = st.across->length;
        layout.rows = static_cast<int64_t>(st.across->pass->outer);
        layout.stride = static_cast<uint64_t>(layout.columns);
        layout.sections = 1;
    }
    for (int64_t p = 0; p < st.before; ++p) st.left_of_rows.push_back(st.across->source(-1 - p));
    for (int64_t p = 0; p < st.after; ++p) st.right_of_rows.push_back(st.across->source(layout.columns + p));
    st.lockstep = true;
    int64_t keep = 1;
    for (Chain& chain : st.chains) {
        if (chain.has_down && chain.has_across && !chain.across_first) {
            chain.keep = st.after + chain.across.before;
            keep = std::max(keep, chain.keep);
        } else {
            st.lockstep = false;
        }
        st.lockstep = st.lockstep && chain.across.before == st.before;
    }

    // Tiles.
    const bool overlap = st.down && st.across && !st.chains[0].across_first;
    st.ring_rows = st.down ? st.down->taps.size + 1 : 0;
    st.cuts = {0};
    if (st.down) {
        // The ring should leave some room in the 128 KB of L1.
        constexpr int64_t ring_bytes = 96 << 10;
        const int64_t fit = ring_bytes / static_cast<int64_t>(8 * st.ring_rows) & ~int64_t{15};
        const int64_t tile = std::clamp<int64_t>(fit, 64, 2048);
        int64_t next = tile;
        // The first tile also computes the columns before the row.
        if (overlap) next = std::max<int64_t>(16, (tile - st.before - st.after) & ~int64_t{15});
        for (; next + 8 < layout.columns; next += tile) st.cuts.push_back(next);
    } else {
        constexpr int64_t segment = 4096;
        for (int64_t next = segment; next + segment / 4 < layout.columns; next += segment) st.cuts.push_back(next);
    }
    st.cuts.push_back(layout.columns);
    for (size_t k = 0; k + 1 < st.cuts.size(); ++k) st.widest = std::max(st.widest, st.cuts[k + 1] - st.cuts[k]);
    st.pitch = static_cast<size_t>(up8(st.widest + (overlap ? st.before + st.after : 0)) + 8);
    if (st.lines) {
        st.pitch = 128;
        st.ring_rows = static_cast<size_t>(layout.columns) + 1;
        st.widest = layout.columns * static_cast<int64_t>(st.pitch);
    }
    st.prefetch_rows = cpu::rows_ahead(st.widest * static_cast<int64_t>(st.in.size));

    // Rows handled in one go: the carries of so many rows should stay in the L2 cache.
    st.max_run = overlap ? std::clamp<int64_t>((int64_t{1} << 16) / keep, 64, 1024) : layout.rows;

    uint64_t work = 0;
    if (sm_checked_mul(shape.elements, work_per_element, &work) != SM_OK) work = UINT64_MAX;
    const unsigned lanes =
        static_cast<unsigned>(std::clamp<uint64_t>(work / min_work_per_lane, 1, parallel::hardware_lanes()));
    cpu::Grid grid;
    grid.sections = layout.sections;
    grid.rows = static_cast<uint64_t>(layout.rows);
    grid.tiles = st.cuts.size() - 1;
    grid.columns = layout.columns;
    grid.overlap = overlap ? keep : 0;
    grid.operations = 2 * work_per_element;
    grid.neighbours = st.down != nullptr;
    cpu::Schedule schedule(grid, lanes);
    parallel::run_lanes(lanes, [&](unsigned) {
        Lane lane(st);
        for (cpu::Schedule::Block block; schedule.next(block);) {
            for (uint64_t begin = block.begin; begin < block.end;) {
                const uint64_t row = begin % grid.rows;
                const uint64_t end =
                    std::min({row + (block.end - begin), grid.rows, row + static_cast<uint64_t>(st.max_run)});
                lane.run(begin / grid.rows, static_cast<int64_t>(row), static_cast<int64_t>(end), block.k0, block.k1);
                begin += end - row;
            }
        }
    });
}
} // namespace

size_t fused_stages(const array::Shape& shape, const std::vector<Pass>& passes) {
    if (!shape.elements || passes.empty()) return 0;
    size_t stages = 0;
    for (size_t i = 0; i < passes.size(); ++stages) {
        if (!covers(passes[i])) return 0;
        const bool pair = i + 1 < passes.size() && covers(passes[i + 1]) && pairs(passes[i], passes[i + 1]);
        i += pair ? 2 : 1;
    }
    return stages;
}

void run_fused(const array::Shape& shape, const std::vector<Pass>& passes, uint32_t in_dtype, uint32_t out_dtype,
               const void* input, void* output, void* scratch) {
    const size_t stages = fused_stages(shape, passes);
    size_t i = 0;
    for (size_t stage = 0; stage < stages; ++stage) {
        const size_t count = i + 1 < passes.size() && pairs(passes[i], passes[i + 1]) ? 2 : 1;
        void* target = (stages - 1 - stage) % 2 == 0 ? output : scratch;
        run_stage(shape, {chain_of(&passes[i], count)}, {Combine::write}, in_dtype, out_dtype, input, target);
        input = target;
        in_dtype = out_dtype;
        i += count;
    }
}

namespace {
// The first pass of a chain's last trip.
size_t last_trip(const std::vector<Pass>& passes) {
    size_t last = 0;
    for (size_t i = 0; i < passes.size();) {
        last = i;
        i += i + 1 < passes.size() && pairs(passes[i], passes[i + 1]) ? 2 : 1;
    }
    return last;
}
bool same_line(const Pass& a, const Pass& b) {
    return a.mode == b.mode && a.length == b.length && a.inner == b.inner && a.outer == b.outer &&
           std::memcmp(&a.cval, &b.cval, sizeof(double)) == 0;
}
bool same_pass(const Pass& a, const Pass& b) {
    return same_line(a, b) && a.size == b.size && a.before == b.before && a.symmetry == b.symmetry &&
           std::memcmp(a.weights, b.weights, static_cast<size_t>(a.size) * sizeof(double)) == 0;
}
// Whether one trip can do the last passes of all these chains: they read the
// same rows, in windows that differ at most along the row.
bool one_trip(const std::vector<std::vector<Pass>>& tails) {
    const Pass *down = nullptr, *across = nullptr;
    for (const auto& tail : tails) {
        if (tail.size() == 2 && across_pass(tail[0])) return false;
        for (const Pass& pass : tail) {
            const Pass*& seen = across_pass(pass) ? across : down;
            if (!seen) seen = &pass;
            if (!same_line(pass, *seen)) return false;
            if (!across_pass(pass) && (pass.size != seen->size || pass.before != seen->before)) return false;
        }
    }
    return down && (!across || down->inner % (across->length * across->inner) == 0);
}
} // namespace

bool run_fused_composite(const array::Shape& shape, const std::vector<std::vector<Pass>>& chains,
                         const std::vector<Combine>& combine, uint32_t in_dtype, uint32_t out_dtype, const void* input,
                         void* output, const std::function<void*(size_t)>& scratch) {
    if (!shape.elements || chains.empty()) return false;
    for (const auto& chain : chains)
        if (chain.empty() || !std::all_of(chain.begin(), chain.end(), covers)) return false;
    for (size_t k = 0; k < chains.size();) {
        // Chains with the same passes up to their last trip, which they make together.
        const size_t shared = last_trip(chains[k]);
        std::vector<std::vector<Pass>> tails;
        for (size_t c = k; c < chains.size() && tails.size() < most_chains; ++c) {
            const auto& chain = chains[c];
            if (last_trip(chain) != shared || !std::equal(chain.begin(), chain.begin() + static_cast<ptrdiff_t>(shared), chains[k].begin(), same_pass))
                break;
            tails.emplace_back(chain.begin() + static_cast<ptrdiff_t>(shared), chain.end());
            if (tails.size() > 1 && !one_trip(tails)) {
                tails.pop_back();
                break;
            }
        }
        const void* source = input;
        uint32_t dtype = in_dtype;
        if (shared) {
            const std::vector<Pass> passes(chains[k].begin(), chains[k].begin() + static_cast<ptrdiff_t>(shared));
            void* between = scratch(0);
            run_fused(shape, passes, in_dtype, out_dtype, input, between,
                      fused_stages(shape, passes) > 1 ? scratch(1) : nullptr);
            source = between;
            dtype = out_dtype;
        }
        std::vector<Chain> converted;
        for (const auto& tail : tails) converted.push_back(chain_of(tail.data(), tail.size()));
        const auto first = combine.begin() + static_cast<ptrdiff_t>(k);
        run_stage(shape, std::move(converted), {first, first + static_cast<ptrdiff_t>(tails.size())}, dtype, out_dtype,
                  source, output);
        k += tails.size();
    }
    return true;
}
#else
size_t fused_stages(const array::Shape&, const std::vector<Pass>&) { return 0; }
void run_fused(const array::Shape&, const std::vector<Pass>&, uint32_t, uint32_t, const void*, void*, void*) {}
bool run_fused_composite(const array::Shape&, const std::vector<std::vector<Pass>>&, const std::vector<Combine>&,
                         uint32_t, uint32_t, const void*, void*, const std::function<void*(size_t)>&) {
    return false;
}
#endif
} // namespace sm::detail::ndimage
