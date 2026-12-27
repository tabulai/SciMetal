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
#include "filters_cpu_rows.hpp"
#include "sm/detail/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <time.h>
#include <memory>
#include <mutex>
#include <vector>

#pragma STDC FP_CONTRACT OFF

namespace sm::detail::ndimage {
#if defined(__aarch64__) && defined(__ARM_NEON)
namespace {
using namespace kernels;
using rows::RowOps;

int tune(const char* name, int fallback) {
    const char* v = std::getenv(name);
    return v ? std::atoi(v) : fallback;
}

// ---- kernels by weights and destination -------------------------------------
using OneRow = void (*)(const Taps&, const double* const*, size_t, void*, size_t) noexcept;
using TwoRows = void (*)(const Taps&, const double* const*, size_t, void*, void*, size_t, const Fresh*) noexcept;
using Line = void (*)(const Taps&, const double*, void*, size_t) noexcept;
struct Kernels {
    OneRow one = nullptr;
    TwoRows two = nullptr;        // over a full window
    TwoRows two_fresh = nullptr;  // copying the two newest rows into the window on the way
    Line line = nullptr;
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
    int64_t before = 0, after = 0, length = 0;
    // The line element extension position p repeats, or -1 for the constant.
    int64_t source(int64_t p) const noexcept {
        return p >= 0 && p < length ? p : extend(p, length, pass->mode);
    }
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
    axis.before = static_cast<int64_t>(pass.before);
    axis.after = static_cast<int64_t>(pass.after);
    axis.length = static_cast<int64_t>(pass.length);
    return axis;
}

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
    uint32_t out_dtype = 0;
    RowOps in, out;
    const uint8_t* source = nullptr;
    uint8_t* target = nullptr;
    bool direct = false;   // one float chain, stored as it is
    bool stream = false;   // the target is too large to stay in the caches
    bool doubles_in = false;
    // Reach of the across passes over the tile's columns: all, and those applied to source rows.
    int64_t before = 0, after = 0, before_lines = 0;
    bool lockstep = false;  // every chain goes down then across with the same reach
    const Axis* down = nullptr;    // any chain's: they agree
    const Axis* across = nullptr;  // any chain's: they agree on mode, cval and length
    std::vector<int64_t> cuts;     // output columns of the tiles
    int64_t widest = 0;
    size_t ring_rows = 0, pitch = 0;
    int64_t max_run = 0;
    int64_t prefetch_rows = 0;
};

constexpr int64_t up8(int64_t n) noexcept { return (n + 7) & ~int64_t{7}; }

SM_INLINE void prefetch(const uint8_t* p, size_t bytes) noexcept {
    static const int level = tune("LF_PL", 2);
    if (level == 1) for (size_t offset = 0; offset < bytes; offset += 128) __builtin_prefetch(p + offset, 0, 3);
    else for (size_t offset = 0; offset < bytes; offset += 128) __builtin_prefetch(p + offset, 0, 2);
}

// ---- lane workspace ---------------------------------------------------------
struct FreeDeleter {
    void operator()(void* p) const noexcept { std::free(p); }
};
struct Arena {
    std::unique_ptr<double, FreeDeleter> memory;
    size_t capacity = 0;
};
// Kept between calls: fresh memory costs a page fault per 16 KiB.
class ArenaPool {
public:
    Arena take(size_t doubles) {
        Arena arena;
        {
            std::lock_guard lock(mutex_);
            if (!idle_.empty()) {
                arena = std::move(idle_.back());
                idle_.pop_back();
            }
        }
        if (arena.capacity < doubles) {
            arena = {};
            void* p = nullptr;
            const size_t bytes = (doubles * sizeof(double) + 16383) & ~size_t{16383};
            if (posix_memalign(&p, 16384, bytes) != 0) throw std::bad_alloc();
            std::memset(p, 0, bytes);
            arena.memory.reset(static_cast<double*>(p));
            arena.capacity = bytes / sizeof(double);
        }
        return arena;
    }
    void give(Arena arena) noexcept {
        if (arena.capacity > largest_kept) return;
        std::lock_guard lock(mutex_);
        if (idle_.size() < parallel::max_lanes) idle_.push_back(std::move(arena));
    }
    ArenaPool() { idle_.reserve(parallel::max_lanes); }

private:
    static constexpr size_t largest_kept = size_t{1} << 17;  // 1 MiB
    std::mutex mutex_;
    std::vector<Arena> idle_;
};
ArenaPool& arenas() {
    static ArenaPool* pool = new ArenaPool;  // lanes may outlive static destruction
    return *pool;
}

class Lane {
public:
    explicit Lane(const Stage& stage);
    ~Lane() { arenas().give(std::move(arena_)); }
    Lane(const Lane&) = delete;
    Lane& operator=(const Lane&) = delete;
    // Rows [y0, y1) of a section, tiles [k0, k1).
    void run(uint64_t section, int64_t y0, int64_t y1, size_t k0, size_t k1) {
        const uint64_t offset = st_.layout.offset(section);
        source_ = st_.source + offset * st_.in.size;
        target_ = st_.target + offset * st_.out.size;
        if (!st_.down) across_only(y0, y1);
        else if (st_.chains.size() == 1 && (!st_.across || st_.chains[0].across_first)) ring_then_down(y0, y1, k0, k1);
        else down_then_across(y0, y1, k0, k1);
    }

private:
    void down_then_across(int64_t y0, int64_t y1, size_t k0, size_t k1);
    void ring_then_down(int64_t y0, int64_t y1, size_t k0, size_t k1);
    void across_only(int64_t y0, int64_t y1);

    const uint8_t* source_row(int64_t y) const noexcept {
        return source_ + static_cast<uint64_t>(y) * st_.layout.stride * st_.in.size;
    }
    uint8_t* target_at(int64_t y, int64_t x) const noexcept {
        return target_ + (static_cast<uint64_t>(y) * st_.layout.stride + static_cast<uint64_t>(x)) * st_.out.size;
    }
    void load_columns(const uint8_t* row, int64_t from, int64_t to, double* values) const;
    void across_row(const Chain&, const uint8_t* row, int64_t from, int64_t to, double* values);
    void last_line(const Chain&, const double* x, uint8_t* out, int64_t count, size_t chain, size_t row);
    void last_down(const Chain&, size_t first, uint8_t* const* out, size_t n, int64_t count, size_t chain,
                   const Fresh*);
    void finish(uint8_t* out, int64_t count, size_t row);

    // The ring of rows: window()[j] is extension row y - before + j of the down
    // passes, for the output row y of the last ring_step.
    double* slot(size_t i) const noexcept { return ring_ + i * st_.pitch; }
    template<class Fill>
    void ring_begin(int64_t y, Fill&& fill) {
        const size_t kept = st_.ring_rows - 2;
        for (size_t i = 0; i < kept; ++i) fill(y - st_.down->before + static_cast<int64_t>(i), slot(i), false);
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
            fill(entering[i], row, fresh);
            if (fresh) {
                fresh_.source[i] = reinterpret_cast<const double*>(source_row(from[i])) + lo;
                fresh_.slot[i] = row;
            }
            head_ = head_ + 1 == st_.ring_rows ? 0 : head_ + 1;
        }
        return fresh;
    }
    const double* const* window() const noexcept { return table_ + head_; }

    double* values(size_t chain, size_t row) const noexcept { return values_ + (2 * chain + row) * values_pitch_; }

    const Stage& st_;
    Arena arena_;
    const uint8_t* source_ = nullptr;
    uint8_t* target_ = nullptr;
    double* ring_ = nullptr;
    const double** table_ = nullptr;
    size_t head_ = 0;
    Fresh fresh_;
    double* values_ = nullptr;  // final doubles per chain and row, for stages that are not direct
    size_t values_pitch_ = 0;
    double* between_ = nullptr;  // rows between a down and an across pass
    size_t between_pitch_ = 0;
    double* line_ = nullptr;     // one extended source row
    std::vector<double*> carry_;
};

Lane::Lane(const Stage& stage) : st_(stage) {
    const size_t reach = static_cast<size_t>(st_.before + st_.after);
    const size_t widest = static_cast<size_t>(up8(st_.widest)) + 8;
    values_pitch_ = widest;
    between_pitch_ = static_cast<size_t>(up8(static_cast<int64_t>(widest + reach))) + 8;
    const size_t chains = st_.chains.size();
    const size_t ring = st_.ring_rows * st_.pitch;
    const size_t values = 2 * chains * values_pitch_;
    const size_t between = 2 * chains * between_pitch_;
    size_t total = ring + 2 * st_.ring_rows + values + between + between_pitch_ + 64;
    for (const Chain& chain : st_.chains) total += static_cast<size_t>(chain.keep * st_.max_run);
    arena_ = arenas().take(total);
    double* p = arena_.memory.get();
    const auto carve = [&](size_t doubles) {
        double* block = p;
        p += doubles;
        return block;
    };
    ring_ = carve(ring);
    values_ = carve(values);
    between_ = carve(between);
    line_ = carve(between_pitch_);
    for (const Chain& chain : st_.chains) carry_.push_back(carve(static_cast<size_t>(chain.keep * st_.max_run)));
    table_ = reinterpret_cast<const double**>(carve(2 * st_.ring_rows));
    for (size_t i = 0; i < 2 * st_.ring_rows; ++i) table_[i] = ring_ + i % st_.ring_rows * st_.pitch;
}

// Columns [from, to) of a source row, extended along the row as the across passes read it.
void Lane::load_columns(const uint8_t* row, int64_t from, int64_t to, double* values) const {
    const int64_t columns = st_.layout.columns;
    const size_t width = st_.in.size;
    const auto outside = [&](int64_t position) {
        const int64_t source = extend(position, columns, st_.across->pass->mode);
        if (source < 0) *values++ = st_.across->pass->cval;
        else st_.in.load(row + static_cast<size_t>(source) * width, values++, 1);
    };
    for (; from < std::min<int64_t>(to, 0); ++from) outside(from);
    const int64_t inside = std::min(to, columns);
    if (from < inside) {
        st_.in.load(row + static_cast<size_t>(from) * width, values, static_cast<size_t>(inside - from));
        values += inside - from;
        from = inside;
    }
    for (; from < to; ++from) outside(from);
}

// The across pass as the first of two: outputs [from, to) of a source row, as
// they read back from the array the pass would have written.
void Lane::across_row(const Chain& chain, const uint8_t* row, int64_t from, int64_t to, double* values) {
    const Axis& across = chain.across;
    const size_t count = static_cast<size_t>(up8(to - from));
    const double* x = line_;
    if (st_.doubles_in && from >= across.before && to + across.after <= st_.layout.columns && (to - from) % 8 == 0)
        x = reinterpret_cast<const double*>(row) + (from - across.before);
    else load_columns(row, from - across.before, to + across.after, line_);
    chain.middle.line(across.taps, x, values, count);
    if (st_.out.settle) st_.out.settle(values, count);
}

// Outputs [0, count) of a chain's last pass along a row: x[0] is tap 0 of output 0.
// Up to 7 doubles past the last tap are read when count is not a multiple of 8.
void Lane::last_line(const Chain& chain, const double* x, uint8_t* out, int64_t count, size_t index, size_t row) {
    const Taps& taps = chain.across.taps;
    if (!st_.direct) {
        chain.last.line(taps, x, values(index, row), static_cast<size_t>(up8(count)));
        return;
    }
    const int64_t whole = count & ~int64_t{7};
    if (whole) chain.last.line(taps, x, out, static_cast<size_t>(whole));
    if (whole < count) {
        alignas(16) double tail[8];
        chain.last.line(taps, x + whole, tail, 8);
        std::memcpy(out + static_cast<size_t>(whole) * st_.out.size, tail,
                    static_cast<size_t>(count - whole) * st_.out.size);
    }
}

// One or two (n) output rows of a chain's last pass down the columns, from ring column `first` on.
void Lane::last_down(const Chain& chain, size_t first, uint8_t* const* out, size_t n, int64_t count, size_t index,
                     const Fresh* fresh) {
    const Taps& taps = chain.down.taps;
    const auto kernel = [&](size_t column, void* upper, void* lower, size_t length, const Fresh* refill) {
        if (n != 2) chain.last.one(taps, window(), column, upper, length);
        else (refill ? chain.last.two_fresh : chain.last.two)(taps, window(), column, upper, lower, length, refill);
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
    if (chains == 1 && st_.combine[0] == Combine::write) {
        st_.out.store(values(0, row), out, n);
        return;
    }
    const double* sources[8];
    for (size_t c = 0; c < chains; ++c) sources[c] = values(c, row);
    if (st_.out_dtype == SM_FLOAT64)
        rows::combine_rows<double>(st_.combine.data(), sources, chains, reinterpret_cast<double*>(out), n, st_.stream);
    else if (st_.out_dtype == SM_FLOAT32)
        rows::combine_rows<float>(st_.combine.data(), sources, chains, reinterpret_cast<float*>(out), n, st_.stream);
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
        const auto fill = [&](int64_t position, double* slot, bool partly) {
            const int64_t y = down.source(position);
            if (y < 0) {
                std::fill_n(slot, width, down.pass->cval);
                return;
            }
            const uint8_t* row = source_row(y);
            if (y + st_.prefetch_rows < down.length && ahead < ahead_end)
                prefetch(source_row(y + st_.prefetch_rows) + static_cast<size_t>(ahead) * st_.in.size,
                         static_cast<size_t>(ahead_end - ahead) * st_.in.size);
            if (partly) {
                if (fresh_begin) load_columns(row, lo, lo + static_cast<int64_t>(fresh_begin), slot);
                if (fresh_end < width) load_columns(row, lo + static_cast<int64_t>(fresh_end), p1, slot + fresh_end);
            } else {
                load_columns(row, lo, p1, slot);
            }
        };
        ring_begin(y0, fill);
        for (int64_t y = y0; y < y1; y += 2) {
            const size_t n = y + 1 < y1 ? 2 : 1;
            bool fresh = ring_step(y, n, lo, fresh_begin, fresh_end, fill);
            uint8_t* out[2] = {target_at(y, o0), n == 2 ? target_at(y + 1, o0) : nullptr};
            for (size_t c = 0; c < st_.chains.size(); ++c) {
                const Chain& chain = st_.chains[c];
                if (!chain.has_across) {
                    last_down(chain, static_cast<size_t>(o0 - lo), out, n, o1 - o0, c, nullptr);
                    continue;
                }
                const Axis& across = chain.across;
                if (!chain.has_down) {
                    for (size_t row = 0; row < n; ++row)
                        last_line(chain, window()[static_cast<size_t>(down.before) + row] + (o0 - across.before - lo),
                                  out[row], o1 - o0, c, row);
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
                const auto columns_down = [&](size_t begin, size_t end, const Fresh* refill) {
                    if (begin >= end) return;
                    const size_t count = static_cast<size_t>(up8(static_cast<int64_t>(end - begin)));
                    double *upper = between[0] + at + begin, *lower = between[1] + at + begin;
                    if (n != 2) chain.middle.one(chain.down.taps, window(), skip + begin, upper, count);
                    else (refill ? chain.middle.two_fresh : chain.middle.two)(chain.down.taps, window(), skip + begin,
                                                                             upper, lower, count, refill);
                };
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
                    last_line(chain, values, out[row], o1 - o0, c, row);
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
        const auto fill = [&](int64_t position, double* slot, bool partly) {
            const int64_t y = down.source(position);
            if (y < 0) {
                std::fill_n(slot, width, down.pass->cval);
                return;
            }
            const uint8_t* row = source_row(y);
            if (y + st_.prefetch_rows < down.length)
                prefetch(source_row(y + st_.prefetch_rows) + start, width * st_.in.size);
            if (chain.has_across) across_row(chain, row, o0, o1, slot);
            else if (!partly) st_.in.load(row + start, slot, width);
            else if (fresh_end < width)
                st_.in.load(row + start + fresh_end * st_.in.size, slot + fresh_end, width - fresh_end);
        };
        ring_begin(y0, fill);
        for (int64_t y = y0; y < y1; y += 2) {
            const size_t n = y + 1 < y1 ? 2 : 1;
            const bool fresh = ring_step(y, n, o0, 0, fresh_end, fill);
            uint8_t* out[2] = {target_at(y, o0), n == 2 ? target_at(y + 1, o0) : nullptr};
            last_down(chain, 0, out, n, o1 - o0, 0, fresh ? &fresh_ : nullptr);
            for (size_t row = 0; row < n; ++row) finish(out[row], o1 - o0, row);
        }
    }
}

void Lane::across_only(int64_t y0, int64_t y1) {
    const Chain& chain = st_.chains[0];
    const int64_t before = chain.across.before, after = chain.across.after, columns = st_.layout.columns;
    // Outputs whose window lies inside the row are read from the source itself.
    const int64_t inner_begin = std::min(columns, up8(before));
    const int64_t inner_end =
        columns - after > inner_begin ? inner_begin + ((columns - after - inner_begin) & ~int64_t{7}) : inner_begin;
    const int64_t segment = tune("LF_SEGMENT", 512), ahead = static_cast<int64_t>(tune("LF_LINE_PF", 16)) << 10;
    const uint8_t* const source_end = source_row(st_.layout.rows);
    for (int64_t y = y0; y < y1; ++y) {
        const uint8_t* row = source_row(y);
        const auto extended = [&](int64_t from, int64_t to) {
            if (from >= to) return;
            load_columns(row, from - before, to + after, line_);
            last_line(chain, line_, target_at(y, from), to - from, 0, 0);
            finish(target_at(y, from), to - from, 0);
        };
        if (!st_.doubles_in || inner_begin == inner_end) {
            extended(0, columns);
            continue;
        }
        extended(0, inner_begin);
        for (int64_t from = inner_begin; from < inner_end; from += segment) {
            const int64_t to = std::min(inner_end, from + segment);
            const uint8_t* next = row + static_cast<size_t>(from) * sizeof(double) + ahead;
            if (ahead && next + (to - from) * 8 < source_end) prefetch(next, static_cast<size_t>(to - from) * sizeof(double));
            last_line(chain, reinterpret_cast<const double*>(row) + (from - before), target_at(y, from), to - from, 0, 0);
            finish(target_at(y, from), to - from, 0);
        }
        extended(inner_end, columns);
    }
}

// ---- planning ---------------------------------------------------------------
constexpr uint64_t max_taps = 1024;
constexpr uint64_t min_columns = 8;
// One lane per this many tap-element operations (see filters_cpu.cpp).
constexpr uint64_t min_work_per_lane = uint64_t{1} << 17;

bool across_pass(const Pass& pass) noexcept { return pass.inner == 1; }

bool covers(const Pass& pass) noexcept {
    return pass.kind == SM_NDIMAGE_CORRELATE && pass.size && pass.size <= max_taps && pass.length && pass.outer &&
           pass.inner && (across_pass(pass) ? pass.length : pass.inner) >= min_columns;
}
// Two passes one trip can do: one along the rows and one down the columns.
bool pairs(const Pass& first, const Pass& second) noexcept {
    if (across_pass(first) == across_pass(second)) return false;
    return across_pass(first) || second.size - 1 <= second.length;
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

// Hands out the rows of a stage. A run reads the rows around it once more, so
// runs start large and shrink with what is left, and the last rows are cut into
// pieces: few rows by some of the tiles. With helpers (lanes that may land on
// efficiency cores) every lane starts with a piece; one that turns out slow
// stays with pieces, and stops when the others would finish the rest sooner.
class Schedule {
public:
    struct Run {
        uint64_t begin = 0, end = 0;  // rows, counted through the sections
        size_t k0 = 0, k1 = 0;        // tiles
    };
    struct Pace {
        uint64_t since = 0, load = 0;  // the run in hand: when it began, rows x tiles
        double cost = 0.0;             // nanoseconds per row and tile
    };
    const uint64_t section_rows;
    const size_t tiles;

    Schedule(uint64_t rows, uint64_t sections, size_t tile_count, int64_t columns, int64_t keep, unsigned lanes,
             unsigned helpers)
        : section_rows(rows), tiles(tile_count), total_(rows * sections), lanes_(lanes), helpers_(helpers) {
        const uint64_t least_elements = 16384;
        least_ = std::max<uint64_t>(static_cast<uint64_t>(tune("LF_MIN_RUN", 32)),
                                    least_elements / static_cast<uint64_t>(columns));
        piece_rows_ = std::max<uint64_t>(static_cast<uint64_t>(tune("LF_PIECE_ROWS", 32)),
                                         least_elements / static_cast<uint64_t>(columns));
        split_ = std::min<uint64_t>({static_cast<uint64_t>(tune("LF_PIECES", 8)), tiles,
                                     static_cast<uint64_t>(columns / (4 * keep) + 1)});
        uint64_t pieces = lanes > 1 ? total_ * static_cast<uint64_t>(tune("LF_PIECE_SHARE", helpers ? 15 : 6)) / 100 : 0;
        pieces -= pieces % piece_rows_;
        runs_end_ = total_ - pieces;
        piece_count_ = pieces / piece_rows_ * split_;
    }

    bool next(Pace& pace, Run& run) noexcept {
        bool slow = false;
        const uint64_t now = helpers_ ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
        if (helpers_ && pace.load) {
            pace.cost = static_cast<double>(now - pace.since) / static_cast<double>(pace.load);
            double best = best_.load(std::memory_order_relaxed);
            while (pace.cost < best && !best_.compare_exchange_weak(best, pace.cost, std::memory_order_relaxed)) {}
            slow = pace.cost > 1.6 * best_.load(std::memory_order_relaxed);
        }
        const bool found = (helpers_ && !pace.load ? piece(run) || rows(run) : !slow ? rows(run) || piece(run)
                                                                       : worthwhile(pace.cost) && piece(run));
        pace.since = now;
        pace.load = (run.end - run.begin) * (run.k1 - run.k0);
        return found;
    }

private:
    bool rows(Run& run) noexcept {
        uint64_t begin = next_row_.load(std::memory_order_relaxed), end = 0;
        do {
            if (begin >= runs_end_) return false;
            const uint64_t left = runs_end_ - begin;
            uint64_t size = lanes_ == 1 ? total_ : left * 100 / (static_cast<uint64_t>(guide_) * lanes_);
            size = std::max(least_, size + (size & 1));
            end = left < size + least_ / 2 ? runs_end_ : begin + size;
            const uint64_t section_end = begin - begin % section_rows + section_rows;
            if (end > section_end) end = std::max(section_end, end - end % section_rows);
        } while (!next_row_.compare_exchange_weak(begin, end, std::memory_order_relaxed));
        run = {begin, end, 0, tiles};
        return true;
    }
    bool piece(Run& run) noexcept {
        if (next_piece_.load(std::memory_order_relaxed) >= piece_count_) return false;
        const uint64_t i = next_piece_.fetch_add(1, std::memory_order_relaxed);
        if (i >= piece_count_) return false;
        const uint64_t begin = runs_end_ + i / split_ * piece_rows_, part = i % split_;
        run = {begin, begin + piece_rows_, static_cast<size_t>(tiles * part / split_),
               static_cast<size_t>(tiles * (part + 1) / split_)};
        return true;
    }
    // A slow lane's next piece should end before the others run out of work.
    bool worthwhile(double cost) const noexcept {
        const uint64_t row = std::min(next_row_.load(std::memory_order_relaxed), runs_end_);
        const uint64_t taken = std::min(next_piece_.load(std::memory_order_relaxed), piece_count_);
        const double piece_load = static_cast<double>(piece_rows_ * tiles) / static_cast<double>(split_);
        const double left = static_cast<double>((runs_end_ - row) * tiles) +
                            static_cast<double>(piece_count_ - taken) * piece_load;
        return left * best_.load(std::memory_order_relaxed) / lanes_ > piece_load * cost;
    }

    const uint64_t total_;
    const unsigned lanes_, helpers_;
    const int guide_ = tune("LF_GUIDE", 105);
    uint64_t least_ = 0, piece_rows_ = 0, split_ = 1, runs_end_ = 0, piece_count_ = 0;
    std::atomic<uint64_t> next_row_{0}, next_piece_{0};
    std::atomic<double> best_{1e300};
};

void run_stage(const array::Shape& shape, std::vector<Chain> chains, std::vector<Combine> combine, uint32_t in_dtype,
               uint32_t out_dtype, const void* input, void* output) {
    Stage st;
    st.chains = std::move(chains);
    st.combine = std::move(combine);
    st.out_dtype = out_dtype;
    st.in = rows::ops_of(in_dtype);
    st.out = rows::ops_of(out_dtype);
    st.source = static_cast<const uint8_t*>(input);
    st.target = static_cast<uint8_t*>(output);
    st.doubles_in = in_dtype == SM_FLOAT64;
    const bool floats = out_dtype == SM_FLOAT64 || out_dtype == SM_FLOAT32;
    st.direct = st.chains.size() == 1 && st.combine[0] == Combine::write && floats;
    st.stream = floats && shape.elements * st.out.size >= static_cast<uint64_t>(tune("LF_STREAM", 16)) << 20;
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
        const int64_t ring_bytes = static_cast<int64_t>(tune("LF_RING_KB", 96)) << 10;
        const int64_t fit = ring_bytes / static_cast<int64_t>(8 * st.ring_rows) & ~int64_t{15};
        const int64_t tile = std::clamp<int64_t>(fit, tune("LF_TILE_MIN", 64), tune("LF_TILE_MAX", 2048));
        int64_t next = tile;
        // The first tile also computes the columns before the row.
        if (overlap) next = std::max<int64_t>(16, (tile - st.before - st.after) & ~int64_t{15});
        for (; next + 8 < layout.columns; next += tile) st.cuts.push_back(next);
    }
    st.cuts.push_back(layout.columns);
    for (size_t k = 0; k + 1 < st.cuts.size(); ++k) st.widest = std::max(st.widest, st.cuts[k + 1] - st.cuts[k]);
    st.pitch = static_cast<size_t>(up8(st.widest + (overlap ? st.before + st.after : 0)) + 8);
    st.prefetch_rows = std::clamp<int64_t>((static_cast<int64_t>(tune("LF_PREFETCH_KB", 8)) << 10) / (st.widest * static_cast<int64_t>(st.in.size)), 2, 32);

    st.max_run = tune("LF_MAX_RUN", static_cast<int>(std::clamp<int64_t>((int64_t{1} << 16) / keep, 64, 1024)));

    uint64_t work = 0;
    if (sm_checked_mul(shape.elements, work_per_element, &work) != SM_OK) work = UINT64_MAX;
    const unsigned lanes = static_cast<unsigned>(std::clamp<uint64_t>(
        work / min_work_per_lane, 1, static_cast<uint64_t>(tune("LF_LANES", static_cast<int>(parallel::hardware_lanes())))));
    const unsigned helpers = lanes == parallel::hardware_lanes() && work > (uint64_t{1} << tune("LF_HELP_WORK", 28))
        ? static_cast<unsigned>(tune("LF_HELPERS", 0)) : 0;
    Schedule schedule(static_cast<uint64_t>(layout.rows), layout.sections, st.cuts.size() - 1, layout.columns, keep,
                      lanes, helpers);
    static const bool times = std::getenv("LF_TIMES") != nullptr;
    static uint64_t stamp[64][4];
    const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    struct Report {
        unsigned lanes; uint64_t t0; bool on;
        ~Report() {
            if (!on) return;
            const uint64_t t1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            std::fprintf(stderr, "stage %.3f ms:", (t1 - t0) * 1e-6);
            for (unsigned i = 0; i < lanes; ++i) std::fprintf(stderr, " [%.2f-%.2f %llu %llu]", (stamp[i][0] - t0) * 1e-6, (stamp[i][1] - t0) * 1e-6, stamp[i][2], stamp[i][3]);
            std::fprintf(stderr, "\n");
        }
    } report{lanes + helpers, t0, times};
    parallel::run_lanes(lanes + helpers, [&](unsigned index) {
        struct Mark { unsigned i; uint64_t rows = 0, runs = 0; Mark(unsigned k) : i(k) { stamp[i][0] = clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
                      ~Mark() { stamp[i][1] = clock_gettime_nsec_np(CLOCK_UPTIME_RAW); stamp[i][2] = rows; stamp[i][3] = runs; } } mark(index);
        Lane lane(st);
        Schedule::Pace pace;
        for (Schedule::Run run; schedule.next(pace, run);) {
            for (uint64_t begin = run.begin; begin < run.end;) {
                const uint64_t row = begin % schedule.section_rows;
                const uint64_t end = std::min({row + (run.end - begin), schedule.section_rows,
                                               row + static_cast<uint64_t>(st.max_run)});
                lane.run(begin / schedule.section_rows, static_cast<int64_t>(row), static_cast<int64_t>(end), run.k0,
                         run.k1);
                begin += end - row;
            }
            mark.rows += (run.end - run.begin) * (run.k1 - run.k0) / schedule.tiles; ++mark.runs;
        }
    });
}
} // namespace

size_t fused_stages(const array::Shape& shape, const std::vector<Pass>& passes) {
    if (!shape.elements || passes.empty() || tune("LF_OFF", 0)) return 0;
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

bool run_fused_chains(const array::Shape& shape, const std::vector<std::vector<Pass>>& chains,
                      const std::vector<Combine>& combine, uint32_t in_dtype, uint32_t out_dtype, const void* input,
                      void* output) {
    if (!shape.elements || chains.size() < 2 || chains.size() > 8 || tune("LF_OFF", 0)) return false;
    const Pass *down = nullptr, *across = nullptr;
    for (const auto& chain : chains) {
        if (chain.empty() || chain.size() > 2) return false;
        for (const Pass& pass : chain)
            if (!covers(pass)) return false;
        if (chain.size() == 2 && (across_pass(chain[0]) || !pairs(chain[0], chain[1]))) return false;
        for (const Pass& pass : chain) {
            const Pass*& seen = across_pass(pass) ? across : down;
            if (!seen) seen = &pass;
            if (pass.mode != seen->mode || pass.length != seen->length || pass.inner != seen->inner ||
                std::memcmp(&pass.cval, &seen->cval, sizeof(double)) != 0)
                return false;
            if (!across_pass(pass) && (pass.size != seen->size || pass.before != seen->before)) return false;
        }
    }
    if (!down) return false;
    if (across && down->inner % across->length != 0) return false;
    std::vector<Chain> converted;
    for (const auto& chain : chains) converted.push_back(chain_of(chain.data(), chain.size()));
    run_stage(shape, std::move(converted), combine, in_dtype, out_dtype, input, output);
    return true;
}
#else
size_t fused_stages(const array::Shape&, const std::vector<Pass>&) { return 0; }
void run_fused(const array::Shape&, const std::vector<Pass>&, uint32_t, uint32_t, const void*, void*, void*) {}
bool run_fused_chains(const array::Shape&, const std::vector<std::vector<Pass>>&, const std::vector<Combine>&, uint32_t,
                      uint32_t, const void*, void*) {
    return false;
}
#endif
} // namespace sm::detail::ndimage
