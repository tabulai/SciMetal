// CPU engine of the uniform filters (arm64).
//
// SciPy adds the first window up in order and moves it with
// sum += entering - leaving, so every output depends on all before it in its
// line: a pass down the columns has to walk each column from the top, a pass
// along the rows each row from the left.
//
// Both in one trip through memory: the image is cut into strips of columns.
// The column sums of a strip move down a few rows at a time into a buffer, and
// the row sums of those rows go on once the strip to the left has done them.
// Until then the strip goes on down its columns, so lanes start together, run
// a few rows apart, and hardly ever wait.
//
// Lanes start up to several 100 us apart and do not run equally fast. None owns
// a strip: whichever is free takes the one furthest behind for a run of rows.
#include "filters_cpu_fused.hpp"
#include "core/cpu_neon.hpp"
#include "core/cpu_rows.hpp"
#include "core/cpu_tiles.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

#pragma STDC FP_CONTRACT OFF

namespace sm::detail::ndimage {
#if defined(__aarch64__) && defined(__ARM_NEON)
namespace {
using namespace sm::detail::cpu;

constexpr size_t block_rows = 8;
constexpr size_t block_columns = 16;  // of the down kernel: a cache line of doubles
constexpr int64_t up(int64_t n, int64_t to) noexcept { return (n + to - 1) / to * to; }

// ---- kernels ------------------------------------------------------------------
// Up to four rows of a pass down the columns.
constexpr size_t most_down = 4;
struct DownRows {
    size_t count = 0;
    const void* entering[most_down];
    double* keep[most_down];           // where the entering rows are kept, as doubles, until they leave
    const double* leaving[most_down];
    // The source rows after these. Fetching them line by line between the
    // arithmetic costs nothing; whole rows at once would stall the loads. They
    // are no further ahead than narrow strips need because rows a power of two
    // apart share the few ways of one cache set.
    const uint8_t* ahead[most_down];
};
// Eight elements of a source that is read once, as doubles.
SM_INLINE void load_eight(const double* p, Vec* v) noexcept {
    const auto x = stream_load<Vec>(p), y = stream_load<Vec>(p + 4);
    v[0] = x.a;
    v[1] = x.b;
    v[2] = y.a;
    v[3] = y.b;
}
SM_INLINE void load_eight(const float* p, Vec* v) noexcept {
    const auto x = stream_load<float32x4_t>(p);
    v[0] = vcvt_f64_f32(vget_low_f32(x.a));
    v[1] = vcvt_high_f64_f32(x.a);
    v[2] = vcvt_f64_f32(vget_low_f32(x.b));
    v[3] = vcvt_high_f64_f32(x.b);
}

// out[r][c] = (sums[c] += entering[r][c] - leaving[r][c]) / size; `count` is a
// multiple of 16. Without Keep the entering rows are doubles in their place already.
template<class Source, bool Keep, class Sink>
void sum_down(double* sums, const DownRows& rows, void* const* out, size_t count, double size) noexcept {
    const Vec divisor = vdupq_n_f64(size);
    for (size_t c = 0; c < count; c += block_columns) {
        Vec s[8];
        for (size_t i = 0; i < 8; ++i) s[i] = load(sums + c + 2 * i);
        if constexpr (Keep)
            for (size_t r = 0; r < rows.count; ++r) __builtin_prefetch(rows.ahead[r] + c * sizeof(Source), 0, 0);
        for (size_t r = 0; r < rows.count; ++r) {
            const Source* entering = static_cast<const Source*>(rows.entering[r]) + c;
            const double* leaving = rows.leaving[r] + c;
            Vec x[8];
            if constexpr (Keep) {
                load_eight(entering, x);
                load_eight(entering + 8, x + 4);
                for (size_t i = 0; i < 8; ++i) vst1q_f64(rows.keep[r] + c + 2 * i, x[i]);
            } else {
                for (size_t i = 0; i < 8; ++i) x[i] = load(entering + 2 * i);
            }
            for (size_t i = 0; i < 8; ++i) s[i] = add(s[i], sub(x[i], load(leaving + 2 * i)));
            auto* target = static_cast<typename Sink::Type*>(out[r]) + c;
            Sink::put(target, vdivq_f64(s[0], divisor), vdivq_f64(s[1], divisor), vdivq_f64(s[2], divisor),
                      vdivq_f64(s[3], divisor));
            Sink::put(target + 8, vdivq_f64(s[4], divisor), vdivq_f64(s[5], divisor), vdivq_f64(s[6], divisor),
                      vdivq_f64(s[7], divisor));
        }
        for (size_t i = 0; i < 8; ++i) vst1q_f64(sums + c + 2 * i, s[i]);
    }
}
// The same for a narrow strip: rows after rows of `Columns` columns, whose sums
// stay in registers. The rows that leave are read from the source once more.
struct ColumnRows {
    const uint8_t *entering = nullptr, *leaving = nullptr;
    uint8_t* out = nullptr;
    size_t pitch = 0, out_pitch = 0;  // bytes
    int64_t count = 0;
    bool fetch = false;               // rows further down: the hardware does not see where they are
};
template<class Source, class Sink, size_t Columns>
void sum_columns(const double* sums, double* sums_after, ColumnRows rows, double size) noexcept {
    const Vec divisor = vdupq_n_f64(size);
    Vec s[Columns / 2];
    for (size_t i = 0; i < Columns / 2; ++i) s[i] = load(sums + 2 * i);
    for (; rows.count > 0; --rows.count) {
        if (rows.fetch) {
            const uint8_t* ahead = rows.entering + 32 * rows.pitch;
            __builtin_prefetch(ahead, 0, 3);
            __builtin_prefetch(ahead + Columns * sizeof(Source) - 1, 0, 3);
        }
        for (size_t c = 0; c < Columns; c += 8) {
            Vec x[4], y[4], *own = s + c / 2;
            load_eight(reinterpret_cast<const Source*>(rows.entering) + c, x);
            load_eight(reinterpret_cast<const Source*>(rows.leaving) + c, y);
            for (size_t i = 0; i < 4; ++i) own[i] = add(own[i], sub(x[i], y[i]));
            Sink::put(reinterpret_cast<typename Sink::Type*>(rows.out) + c, vdivq_f64(own[0], divisor),
                      vdivq_f64(own[1], divisor), vdivq_f64(own[2], divisor), vdivq_f64(own[3], divisor));
        }
        rows.entering += rows.pitch;
        rows.leaving += rows.pitch;
        rows.out += rows.out_pitch;
    }
    for (size_t i = 0; i < Columns / 2; ++i) vst1q_f64(sums_after + 2 * i, s[i]);
}
// target = values / size, in whole blocks of eight.
template<class Sink>
void divide(const double* values, void* target, size_t count, double size) noexcept {
    const Vec divisor = vdupq_n_f64(size);
    auto* out = static_cast<typename Sink::Type*>(target);
    for (size_t c = 0; c < count; c += 8)
        Sink::put(out + c, vdivq_f64(load(values + c), divisor), vdivq_f64(load(values + c + 2), divisor),
                  vdivq_f64(load(values + c + 4), divisor), vdivq_f64(load(values + c + 6), divisor));
}
template<class Sink>
void place(const double* values, void* target, size_t count) noexcept {
    auto* out = static_cast<typename Sink::Type*>(target);
    for (size_t c = 0; c < count; c += 8)
        Sink::put(out + c, load(values + c), load(values + c + 2), load(values + c + 4), load(values + c + 6));
}

// Pairs of rows of a pass along them, `pitch` doubles apart: rows[size + c]
// enters output c of a row and rows[c] leaves it. out gets the quotients. Two
// rows share a vector, so that the running sums of eight rows keep the pipes
// busy while each waits for its last addition.
template<size_t Pairs>
void sum_across(const double* rows, size_t pitch, size_t size, double* running, double* out, size_t out_pitch,
                size_t count) noexcept {
    const Vec divisor = vdupq_n_f64(static_cast<double>(size));
    Vec s[Pairs];
    for (size_t p = 0; p < Pairs; ++p) s[p] = load(running + 2 * p);
    size_t c = 0;
    const auto pair_of_rows = [&](size_t p) SM_INLINE_LAMBDA {
        const double *l = rows + 2 * p * pitch + c, *e = l + size;
        double* target = out + 2 * p * out_pitch + c;
        const Vec a = sub(load(e), load(l)), b = sub(load(e + pitch), load(l + pitch));
        const Vec first = add(s[p], vzip1q_f64(a, b)), second = add(first, vzip2q_f64(a, b));
        vst1q_f64(target, vdivq_f64(vzip1q_f64(first, second), divisor));
        vst1q_f64(target + out_pitch, vdivq_f64(vzip2q_f64(first, second), divisor));
        s[p] = second;
    };
    for (; c + 2 <= count; c += 2)
        [&]<size_t... P>(std::index_sequence<P...>) SM_INLINE_LAMBDA { (pair_of_rows(P), ...); }(std::make_index_sequence<Pairs>{});
    if (c < count) {
        for (size_t p = 0; p < Pairs; ++p) {
            const double *l = rows + 2 * p * pitch + c, *e = l + size;
            const Vec entering = vcombine_f64(vld1_f64(e), vld1_f64(e + pitch));
            const Vec leaving = vcombine_f64(vld1_f64(l), vld1_f64(l + pitch));
            s[p] = add(s[p], sub(entering, leaving));
            const Vec quotient = vdivq_f64(s[p], divisor);
            out[2 * p * out_pitch + c] = quotient[0];
            out[(2 * p + 1) * out_pitch + c] = quotient[1];
        }
    }
    for (size_t p = 0; p < Pairs; ++p) vst1q_f64(running + 2 * p, s[p]);
}

// The kernels of a pass by where its quotients go.
struct Kernels {
    using Down = void (*)(double*, const DownRows&, void* const*, size_t, double) noexcept;
    Down doubles = nullptr, floats = nullptr;  // entering rows of the source, kept on the way
    Down kept = nullptr;                       // entering rows already kept
    void (*divide)(const double*, void*, size_t, double) noexcept = nullptr;
    void (*place)(const double*, void*, size_t) noexcept = nullptr;
    using Columns = void (*)(const double*, double*, ColumnRows, double) noexcept;
    Columns columns[2][2] = {};                // of doubles or floats, 8 or 16
};
template<class Sink>
constexpr Kernels kernels_of{&sum_down<double, true, Sink>, &sum_down<float, true, Sink>, &sum_down<double, false, Sink>,
                             &divide<Sink>, &place<Sink>,
                             {{&sum_columns<double, Sink, 8>, &sum_columns<double, Sink, 16>},
                              {&sum_columns<float, Sink, 8>, &sum_columns<float, Sink, 16>}}};

// ---- the work -------------------------------------------------------------------
struct Axis {
    const Pass* pass = nullptr;
    int64_t before = 0, after = 0, length = 0;
    size_t size = 0;
    Axis() = default;
    explicit Axis(const Pass& p)
        : pass(&p), before(static_cast<int64_t>(p.before)), after(static_cast<int64_t>(p.after)),
          length(static_cast<int64_t>(p.length)), size(static_cast<size_t>(p.size)) {}
    int64_t source(int64_t p) const noexcept { return p >= 0 && p < length ? p : extend(p, length, pass->mode); }
};
struct Strip {
    int64_t out0 = 0, out1 = 0;  // output columns
    int64_t in0 = 0, in1 = 0;    // columns it reads (and sums down)
    int64_t base = 0;            // column of a buffer's first element; negative in front of the first strip
    bool direct = false;         // whole blocks of its columns can be read from the source
};
struct Stage {
    unsigned lanes = 1;
    bool has_down = false, has_across = false;
    Axis down, across;
    uint64_t sections = 1;
    int64_t rows = 0, columns = 0;
    RowOps in, out;
    const uint8_t* source = nullptr;
    uint8_t* target = nullptr;
    std::vector<Strip> strips;
    size_t widest = 0;        // columns any strip reads, in whole blocks
    size_t values_pitch = 0;  // of the buffers a pass along the rows reads
    size_t outputs_pitch = 0;
    Kernels into;             // the target; null when it takes a cast
    Kernels between;          // the two passes, for the second to read
    bool settle = false;      // `between` leaves the round trip through the result's dtype to do
    bool converts = false;    // the source or the target is not floating-point

    const uint8_t* source_section(uint64_t section) const noexcept {
        return source + section * static_cast<uint64_t>(rows) * static_cast<uint64_t>(columns) * in.size;
    }
    uint8_t* target_section(uint64_t section) const noexcept {
        return target + section * static_cast<uint64_t>(rows) * static_cast<uint64_t>(columns) * out.size;
    }
    size_t offset(int64_t y, int64_t x) const noexcept { return static_cast<size_t>(y * columns + x); }
};
constexpr int64_t most_columns = 512;  // of a strip's outputs
constexpr size_t most_across = 480;    // window along a row
constexpr int64_t most_narrow = 64;    // of a strip that is summed block of columns by block of columns

// The column sums of a strip on their way down: the window's rows stay in a
// ring, as doubles.
class Down {
public:
    static int64_t ring_rows(const Stage& st) { return static_cast<int64_t>(st.down.size + most_down); }
    static size_t room(const Stage& st) { return static_cast<size_t>(ring_rows(st)) * st.widest; }
    Down(const Stage& st, Workspace& workspace) : st_(st), rows_(ring_rows(st)), ring_(workspace.carve(room(st))) {}

    // The next rows are those from y0 on: fetches what leaves during the first
    // of them (or opens the first window).
    void open(const uint8_t* source, const Strip& strip, int64_t y0) {
        source_ = source + static_cast<size_t>(strip.in0) * st_.in.size;
        strip_ = &strip;
        ahead_ = std::max(static_cast<int64_t>(most_down),
                          2048 / ((strip.in1 - strip.in0) * static_cast<int64_t>(st_.in.size)));
        for (int64_t p = y0 - 1 - st_.down.before; p < y0 + st_.down.after; ++p) keep(p);
    }
    size_t count() const noexcept {
        return static_cast<size_t>(up(strip_->in1 - strip_->in0, static_cast<int64_t>(block_columns)));
    }
    // Moves the sums over rows [y, y + n); out[r] takes count() elements.
    void move(int64_t y, size_t n, double* sums, void* const* out, const Kernels& kernels) {
        const Axis& down = st_.down;
        const double size = static_cast<double>(down.size);
        size_t r = 0;
        if (y == 0) {
            // The first window: its rows in order.
            keep(down.after);
            std::fill_n(sums, count(), 0.0);
            for (int64_t p = -down.before; p <= down.after; ++p) {
                const double* values = kept(p);
                for (size_t c = 0; c < count(); c += 2) vst1q_f64(sums + c, add(load(sums + c), load(values + c)));
            }
            kernels.divide(sums, out[0], count(), size);
            r = 1;
        }
        while (r < n) {
            DownRows rows;
            const size_t first = r;
            bool from_source = strip_->direct;
            for (; r < n && rows.count < most_down; ++r, ++rows.count) {
                const int64_t entering = y + static_cast<int64_t>(r) + down.after;
                const uint8_t* source = source_row(entering);
                from_source = from_source && source;
                rows.entering[rows.count] = source;
                rows.keep[rows.count] = kept(entering);
                rows.leaving[rows.count] = kept(entering - static_cast<int64_t>(down.size));
                rows.ahead[rows.count] =
                    source_ + st_.offset(std::min(std::max<int64_t>(entering, 0) + ahead_, st_.rows - 1), 0) * st_.in.size;
            }
            if (from_source) {
                (st_.in.size == sizeof(double) ? kernels.doubles : kernels.floats)(sums, rows, out + first, count(), size);
                continue;
            }
            for (size_t i = 0; i < rows.count; ++i) {
                keep(y + static_cast<int64_t>(first + i) + down.after);
                rows.entering[i] = rows.keep[i];
                prefetch(rows.ahead[i], static_cast<size_t>(strip_->in1 - strip_->in0) * st_.in.size);
            }
            kernels.kept(sums, rows, out + first, count(), size);
        }
    }

private:
    // The strip's columns of extension row `position`: as they are kept, and in
    // the source (null for rows of the constant).
    double* kept(int64_t position) const noexcept {
        const int64_t slot = position % rows_;
        return ring_ + static_cast<size_t>(slot < 0 ? slot + rows_ : slot) * st_.widest;
    }
    const uint8_t* source_row(int64_t position) const noexcept {
        const int64_t y = st_.down.source(position);
        return y < 0 ? nullptr : source_ + st_.offset(y, 0) * st_.in.size;
    }
    void keep(int64_t position) {
        double* slot = kept(position);
        const size_t n = static_cast<size_t>(strip_->in1 - strip_->in0);
        if (const uint8_t* source = source_row(position)) st_.in.load(source, slot, n);
        else std::fill_n(slot, n, st_.down.pass->cval);
        std::fill(slot + n, slot + count(), 0.0);
    }

    const Stage& st_;
    const int64_t rows_;
    double* ring_;
    const uint8_t* source_ = nullptr;  // the strip's first element
    const Strip* strip_ = nullptr;
    int64_t ahead_ = 0;                // rows
};

// The pass along the rows, for up to eight rows of one strip.
class Across {
public:
    static size_t room(const Stage& st) { return block_rows * st.outputs_pitch; }
    Across(const Stage& st, Workspace& workspace) : st_(st), quotients_(workspace.carve(room(st))) {}

    // values[r * values_pitch + i] is column base + i of row r: the strip's
    // columns are in place, what lies outside the image is added here. running[r]
    // is the sum of the last window to the left of the strip, then the strip's last.
    void run(const Strip& strip, double* values, size_t n, double* running, uint8_t* const* target) {
        const Axis& across = st_.across;
        const size_t size = across.size, pitch = st_.values_pitch;
        const size_t count = static_cast<size_t>(strip.out1 - strip.out0);
        const auto extended = [&](const double* row, int64_t position) {
            const int64_t x = across.source(position);
            return x < 0 ? across.pass->cval : row[x - strip.base];
        };
        if (strip.out1 == st_.columns)
            for (size_t r = 0; r < n; ++r)
                for (int64_t p = st_.columns; p < st_.columns + across.after; ++p)
                    values[static_cast<int64_t>(r * pitch) + p - strip.base] = extended(values + r * pitch, p);
        double* window = values + (strip.out0 - 1 - across.before - strip.base);
        size_t done = 0;
        if (strip.out0 == 0) {
            // The first window, in order.
            for (size_t r = 0; r < n; ++r) {
                double* row = window + r * pitch;
                for (size_t j = 1; j <= static_cast<size_t>(across.before); ++j)
                    row[j] = extended(values + r * pitch, static_cast<int64_t>(j) - 1 - across.before);
                Vec sum = vdupq_n_f64(0.0);
                for (size_t j = 1; j <= size; ++j) sum = add(sum, splat(row + j));
                running[r] = sum[0];
                quotients_[r * st_.outputs_pitch] = running[r] / static_cast<double>(size);
            }
            done = 1;
        }
        // Rows past the n are summed for nothing: every buffer has room for eight.
        const auto sums = n > 4 ? &sum_across<4> : n > 2 ? &sum_across<2> : &sum_across<1>;
        sums(window + done, pitch, size, running, quotients_ + done, st_.outputs_pitch, count - done);
        for (size_t r = 0; r < n; ++r) {
            const double* quotients = quotients_ + r * st_.outputs_pitch;
            const size_t whole = st_.into.place ? count & ~size_t{7} : 0;
            if (whole) st_.into.place(quotients, target[r], whole);
            if (whole < count) st_.out.store(quotients + whole, target[r] + whole * st_.out.size, count - whole);
        }
    }

private:
    const Stage& st_;
    double* quotients_;
};

// ---- order of work ------------------------------------------------------------
// One lane per this many elements.
constexpr uint64_t min_elements_per_lane = uint64_t{1} << 15;

// What lanes write to all the time has lines of its own: two of them in one
// would stall each other.
constexpr size_t cache_line = 128;

// Strips on their way from the first row to the last, shared by lanes. Those
// that are open have a Track each, held by one lane at a time. A lane stays
// with its strip unless one that is free is further behind.
//
// Track::open(i) starts strip i, run(rows) takes it on by about that many rows,
// or as far as it can go, ready() tells whether it can go on at all, and gone()
// how many rows it has come out of whole().
template<class Track>
class Sharing {
public:
    static constexpr size_t most_tracks = 64;
    Sharing(size_t strips, std::vector<std::unique_ptr<Track>> tracks, unsigned lanes, int64_t least, int64_t most)
        : strips_(strips), tracks_(std::move(tracks)), lanes_(lanes), least_(least), most_(most),
          left_(static_cast<int64_t>(strips) * tracks_[0]->whole()), open_(tracks_.size()), next_(tracks_.size()) {
        for (size_t i = 0; i < tracks_.size(); ++i) {
            tracks_[i]->open(i);
            release(i);
        }
    }
    void work() {
        size_t mine = none;
        for (unsigned spins = 0;;) {
            const int64_t left = left_.load(std::memory_order_relaxed);
            const int64_t rows = std::clamp<int64_t>(left / (4 * static_cast<int64_t>(lanes_)), least_, most_);
            const bool stuck = mine == none || !tracks_[mine]->ready();
            if (const uint64_t free = free_.load(std::memory_order_relaxed)) {
                const size_t other = take(free, stuck ? std::numeric_limits<int64_t>::max() : tracks_[mine]->gone() - rows);
                if (other != none) {
                    if (mine != none) release(mine);
                    mine = other;
                    spins = 0;
                    continue;
                }
            }
            if (stuck) {
                if (open_.load(std::memory_order_acquire) == 0) return;
                if (++spins < 4096) __builtin_arm_yield();
                else std::this_thread::yield();
                continue;
            }
            spins = 0;
            Track& track = *tracks_[mine];
            const int64_t before = track.gone();
            track.run(rows);
            left_.fetch_sub(track.gone() - before, std::memory_order_relaxed);
            if (track.gone() < track.whole()) continue;
            const size_t next = next_.fetch_add(1, std::memory_order_relaxed);
            if (next < strips_) {
                track.open(next);
            } else {
                mine = none;
                open_.fetch_sub(1, std::memory_order_release);
            }
        }
    }

private:
    static constexpr size_t none = ~size_t{0};
    static constexpr uint64_t bit(size_t i) noexcept { return uint64_t{1} << i; }
    void release(size_t i) noexcept {
        gone_[i].store(tracks_[i]->gone(), std::memory_order_relaxed);
        free_.fetch_or(bit(i), std::memory_order_release);
    }
    // Takes the one furthest behind of the tracks `free` that have come less
    // than `limit` rows and can go on.
    size_t take(uint64_t free, int64_t limit) noexcept {
        while (free) {
            size_t best = none;
            int64_t least = limit;
            for (uint64_t rest = free; rest; rest &= rest - 1) {
                const size_t i = static_cast<size_t>(__builtin_ctzll(rest));
                if (const int64_t gone = gone_[i].load(std::memory_order_relaxed); gone < least) {
                    least = gone;
                    best = i;
                }
            }
            if (best == none) return none;
            free &= ~bit(best);
            if (!(free_.fetch_and(~bit(best), std::memory_order_acquire) & bit(best))) continue;  // another lane has it
            if (tracks_[best]->ready()) return best;
            release(best);
        }
        return none;
    }

    const size_t strips_;
    const std::vector<std::unique_ptr<Track>> tracks_;
    const unsigned lanes_;
    const int64_t least_, most_;
    alignas(cache_line) std::atomic<uint64_t> free_{0};  // tracks no lane holds
    alignas(cache_line) std::atomic<int64_t> gone_[most_tracks] = {};
    alignas(cache_line) std::atomic<int64_t> left_;  // rows to go, of all strips
    alignas(cache_line) std::atomic<size_t> open_;
    std::atomic<size_t> next_;
};
template<class Track>
void share(size_t strips, std::vector<std::unique_ptr<Track>> tracks, unsigned lanes, int64_t least, int64_t most) {
    lanes = static_cast<unsigned>(std::min<size_t>(lanes, tracks.size()));
    Sharing<Track> sharing(strips, std::move(tracks), lanes, least, most);
    parallel::run_lanes(lanes, [&](unsigned) { sharing.work(); });
}

// A strip with a pass down the columns alone.
class alignas(cache_line) DownTrack {
public:
    DownTrack(const Stage& st, Workspace& workspace)
        : st_(st), down_(st, workspace), sums_(workspace.carve(st.widest)), rows_(workspace.carve(rows_room(st))) {}
    static size_t room(const Stage& st) { return Down::room(st) + st.widest + rows_room(st); }
    void open(size_t i) {
        section_ = i / st_.strips.size();
        strip_ = &st_.strips[i % st_.strips.size()];
        const int64_t columns = strip_->out1 - strip_->out0;
        // Values that need a cast are converted many rows at once, so the strip has to hold the whole rows.
        narrow_ = columns >= 8 && columns <= most_narrow && (!st_.converts || columns == st_.columns);
        y_ = 0;
        behind_ = true;
    }
    int64_t whole() const noexcept { return st_.rows; }
    int64_t gone() const noexcept { return y_; }
    bool ready() const noexcept { return true; }
    void run(int64_t rows) {
        const uint8_t* source = st_.source_section(section_);
        uint8_t* target = st_.target_section(section_);
        const size_t count = static_cast<size_t>(strip_->out1 - strip_->out0);
        void* out[block_rows];
        for (const int64_t end = std::min(y_ + rows, st_.rows); y_ < end;) {
            // Rows whose windows, and that of the row before, lie inside.
            if (const int64_t inside = std::min(end, st_.rows - st_.down.after) - y_;
                narrow_ && inside > 0 && y_ > st_.down.before) {
                const int64_t n = std::min(inside, rows_at_once);
                run_columns(source, target, n, count);
                y_ += n;
                behind_ = true;
                continue;
            }
            if (behind_) down_.open(source, *strip_, y_);
            behind_ = false;
            const bool whole = st_.into.kept && count == down_.count();
            const size_t n = static_cast<size_t>(std::min<int64_t>(block_rows, st_.rows - y_));
            const auto row = [&](size_t r) {
                return target + st_.offset(y_ + static_cast<int64_t>(r), strip_->out0) * st_.out.size;
            };
            for (size_t r = 0; r < n; ++r) out[r] = whole ? static_cast<void*>(row(r)) : rows_ + r * st_.widest;
            down_.move(y_, n, sums_, out, whole ? st_.into : kernels_of<Doubles>);
            if (!whole)
                for (size_t r = 0; r < n; ++r) st_.out.store(rows_ + r * st_.widest, row(r), count);
            y_ += static_cast<int64_t>(n);
        }
    }

private:
    static constexpr int64_t rows_at_once = 64;
    static size_t rows_room(const Stage& st) {
        const size_t converted = st.converts && st.columns <= most_narrow ? 3 * rows_at_once * st.widest : 0;
        return std::max(block_rows * st.widest, converted);
    }
    void run_columns(const uint8_t* source, uint8_t* target, int64_t n, size_t count) {
        const auto rows_of = [&](auto* base, int64_t y, size_t bytes) { return base + st_.offset(y, strip_->out0) * bytes; };
        const uint8_t* entering = rows_of(source, y_ + st_.down.after, st_.in.size);
        const uint8_t* leaving = rows_of(source, y_ - 1 - st_.down.before, st_.in.size);
        uint8_t* out = rows_of(target, y_, st_.out.size);
        ColumnRows rows{entering, leaving, out, static_cast<size_t>(st_.columns) * st_.in.size,
                        static_cast<size_t>(st_.columns) * st_.out.size, n, static_cast<int64_t>(count) < st_.columns};
        size_t in_size = st_.in.size, out_size = st_.out.size;
        const Kernels* kernels = &st_.into;
        const size_t values = static_cast<size_t>(n) * count;
        if (st_.converts) {
            double *x = rows_, *y = x + rows_at_once * st_.widest, *quotients = y + rows_at_once * st_.widest;
            st_.in.load(entering, x, values);
            st_.in.load(leaving, y, values);
            in_size = out_size = sizeof(double);
            rows = {reinterpret_cast<const uint8_t*>(x), reinterpret_cast<const uint8_t*>(y),
                    reinterpret_cast<uint8_t*>(quotients), count * sizeof(double), count * sizeof(double), n, false};
            kernels = &kernels_of<Doubles>;
        }
        // The last block may overlap the one before, which has moved the sums on.
        double sums[most_narrow];
        std::copy_n(sums_, count, sums);
        for (size_t c = 0; c < count;) {
            const size_t block = count - c > 8 && count >= 16 ? 16 : 8;
            const size_t at = std::min(c, count - block);
            ColumnRows own = rows;
            own.entering += at * in_size;
            own.leaving += at * in_size;
            own.out += at * out_size;
            kernels->columns[in_size == sizeof(float)][block == 16](sums + at, sums_ + at, own,
                                                                    static_cast<double>(st_.down.size));
            c = at + block;
        }
        if (st_.converts) st_.out.store(rows_ + 2 * rows_at_once * st_.widest, out, values);
    }

    const Stage& st_;
    Down down_;
    double *sums_, *rows_;
    uint64_t section_ = 0;
    const Strip* strip_ = nullptr;
    int64_t y_ = 0;
    bool narrow_ = false;
    bool behind_ = true;  // `down_` does not hold the rows before y_
};

// How many rows of each strip are done, and the running sum of each row where the strip ends.
class Borders {
public:
    Borders(size_t strips, size_t rows, Workspace& workspace)
        : pitch_(Workspace::room(rows)), sums_(workspace.carve(strips * pitch_)), done_(new Done[strips]) {}
    static size_t room(size_t strips, size_t rows) { return strips * Workspace::room(rows); }
    double* sums(size_t strip) const noexcept { return sums_ + strip * pitch_; }
    int64_t done(size_t strip) const noexcept { return done_[strip].rows.load(std::memory_order_acquire); }
    void set_done(size_t strip, int64_t rows) const noexcept { done_[strip].rows.store(rows, std::memory_order_release); }

private:
    struct alignas(cache_line) Done {
        std::atomic<int64_t> rows{0};
    };
    size_t pitch_;
    double* sums_;
    std::unique_ptr<Done[]> done_;
};

// A strip with both passes.
class alignas(cache_line) BothTrack {
public:
    static constexpr size_t most_units = 32;
    // Of the units of `unit` rows a strip has summed down, up to `units` wait for the strip to the left.
    BothTrack(const Stage& st, const Borders& borders, int64_t unit, size_t units, Workspace& workspace)
        : st_(st), borders_(borders), unit_(unit), units_(units), down_(st, workspace), across_(st, workspace),
          sums_(workspace.carve(st.widest)),
          values_(workspace.carve(units * static_cast<size_t>(unit) * st.values_pitch)) {
        for (; idle_count_ < units; ++idle_count_) idle_[idle_count_] = units - 1 - idle_count_;
    }
    static size_t room(const Stage& st, int64_t unit, size_t units) {
        return Down::room(st) + Across::room(st) + st.widest + units * static_cast<size_t>(unit) * st.values_pitch;
    }
    void open(size_t i) { open(i / st_.strips.size(), i % st_.strips.size()); }
    void open(uint64_t section, size_t k) {
        section_ = section;
        k_ = k;
        strip_ = &st_.strips[k];
        summed_ = done_ = 0;
    }
    int64_t whole() const noexcept { return 2 * st_.rows; }
    int64_t gone() const noexcept { return summed_ + done_; }
    bool ready() const noexcept { return can_sum() || can_finish(); }
    void run(int64_t rows) {
        if (summed_ == 0) down_.open(st_.source_section(section_), *strip_, 0);
        for (const int64_t end = gone() + rows; gone() < end;) {
            if (can_finish()) finish();
            else if (can_sum()) sum();
            else break;
        }
    }

private:
    size_t strip() const noexcept { return section_ * st_.strips.size() + k_; }
    int64_t after(int64_t row) const noexcept { return std::min(row + unit_, st_.rows); }
    bool can_sum() const noexcept { return summed_ < st_.rows && idle_count_; }
    bool can_finish() const noexcept {
        return done_ < summed_ && (k_ == 0 || borders_.done(strip() - 1) >= after(done_));
    }
    size_t& waiting(int64_t row) noexcept { return waiting_[static_cast<size_t>(row / unit_) % units_]; }
    double* values(size_t slot) const noexcept { return values_ + slot * static_cast<size_t>(unit_) * st_.values_pitch; }

    void sum() {
        // The slot used last is the one still in the nearest cache.
        const size_t slot = idle_[--idle_count_];
        waiting(summed_) = slot;
        const int64_t end = after(summed_);
        void* out[block_rows];
        for (double* values = this->values(slot) + (strip_->in0 - strip_->base); summed_ < end;) {
            const size_t n = static_cast<size_t>(std::min<int64_t>(block_rows, end - summed_));
            for (size_t r = 0; r < n; ++r) out[r] = values + r * st_.values_pitch;
            down_.move(summed_, n, sums_, out, st_.between);
            if (st_.settle)
                for (size_t r = 0; r < n; ++r)
                    st_.out.settle(values + r * st_.values_pitch, static_cast<size_t>(strip_->in1 - strip_->in0));
            values += n * st_.values_pitch;
            summed_ += static_cast<int64_t>(n);
        }
    }
    void finish() {
        const size_t slot = waiting(done_);
        const int64_t end = after(done_);
        const double* arriving = k_ ? borders_.sums(strip() - 1) : nullptr;
        double* leaving = borders_.sums(strip());
        uint8_t* target = st_.target_section(section_);
        for (double* values = this->values(slot); done_ < end;) {
            const size_t n = static_cast<size_t>(std::min<int64_t>(block_rows, end - done_));
            uint8_t* out[block_rows];
            for (size_t r = 0; r < n; ++r)
                out[r] = target + st_.offset(done_ + static_cast<int64_t>(r), strip_->out0) * st_.out.size;
            double running[block_rows] = {};
            if (arriving) std::copy_n(arriving + done_, n, running);
            across_.run(*strip_, values, n, running, out);
            std::copy_n(running, n, leaving + done_);
            values += n * st_.values_pitch;
            done_ += static_cast<int64_t>(n);
        }
        idle_[idle_count_++] = slot;
        borders_.set_done(strip(), done_);
    }

    const Stage& st_;
    const Borders& borders_;
    const int64_t unit_;
    const size_t units_;
    Down down_;
    Across across_;
    double *sums_, *values_;
    // Slots of units summed down, in order, and slots of none.
    std::array<size_t, most_units> waiting_{}, idle_{};
    size_t idle_count_ = 0;
    uint64_t section_ = 0;
    size_t k_ = 0;
    const Strip* strip_ = nullptr;
    int64_t summed_ = 0, done_ = 0;
};

// Rows a lane takes a strip on by before it looks for one further behind.
constexpr int64_t most_at_once = 256;

void run_down(const Stage& st, unsigned lanes) {
    const size_t strips = st.sections * st.strips.size();
    const size_t open = std::min<size_t>(strips, lanes == 1 ? 1 : 2 * size_t{lanes});
    Workspace workspace(open * DownTrack::room(st), Workspace::Of::call);
    std::vector<std::unique_ptr<DownTrack>> tracks;
    while (tracks.size() < open) tracks.push_back(std::make_unique<DownTrack>(st, workspace));
    share(strips, std::move(tracks), lanes, 32, most_at_once);
}

void run_both(const Stage& st, unsigned lanes) {
    const size_t strips = st.sections * st.strips.size(), rows = static_cast<size_t>(st.rows);
    const size_t open = std::min<size_t>(strips, lanes);
    constexpr int64_t unit = 16;
    // Enough for the last strip to go on until the row sums have come through to it.
    const size_t units = lanes == 1 ? 2 : std::clamp<size_t>(rows / static_cast<size_t>(unit) + 1, 2, 16);
    Workspace workspace(Borders::room(strips, rows) + open * BothTrack::room(st, unit, units), Workspace::Of::call);
    const Borders borders(strips, rows, workspace);
    std::vector<std::unique_ptr<BothTrack>> tracks;
    while (tracks.size() < open) tracks.push_back(std::make_unique<BothTrack>(st, borders, unit, units, workspace));
    share(strips, std::move(tracks), lanes, 2 * unit, most_at_once);
}

// A pass along the rows alone: runs of rows, eight at a time, or as many as
// give every lane some. One row takes as long as eight.
void run_across(const Stage& st, unsigned lanes) {
    const uint64_t total = st.sections * static_cast<uint64_t>(st.rows);
    const uint64_t block = std::clamp<uint64_t>((total + lanes - 1) / lanes, 1, block_rows);
    const uint64_t least = static_cast<uint64_t>(up(std::max<int64_t>(1, 16384 / st.columns), static_cast<int64_t>(block)));
    std::atomic<uint64_t> next{0};
    parallel::run_lanes(lanes, [&](unsigned) {
        Workspace workspace(Across::room(st) + block_rows * st.values_pitch);
        Across across(st, workspace);
        double* values = workspace.carve(block_rows * st.values_pitch);
        for (;;) {
            uint64_t begin = next.load(std::memory_order_relaxed), end = 0;
            do {
                if (begin >= total) return;
                const uint64_t fair = (total - begin) / (uint64_t{2} * lanes);
                end = std::min(total, begin + std::max(least, fair - fair % block));
            } while (!next.compare_exchange_weak(begin, end, std::memory_order_relaxed));
            for (uint64_t y = begin; y < end; y += block) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(block, end - y));
                double running[block_rows] = {};
                for (const Strip& strip : st.strips) {
                    uint8_t* out[block_rows];
                    for (size_t r = 0; r < n; ++r) {
                        const uint8_t* row = st.source + st.offset(static_cast<int64_t>(y + r), 0) * st.in.size;
                        double* own = values + r * st.values_pitch;
                        st.in.load(row + static_cast<size_t>(strip.in0) * st.in.size, own + (strip.in0 - strip.base),
                                   static_cast<size_t>(strip.in1 - strip.in0));
                        out[r] = st.target + st.offset(static_cast<int64_t>(y + r), strip.out0) * st.out.size;
                    }
                    across.run(strip, values, n, running, out);
                }
            }
        }
    });
}

// ---- plans ---------------------------------------------------------------------
bool across_pass(const Pass& pass) noexcept { return pass.inner == 1; }
bool covers(const Pass& pass, bool converts) noexcept {
    if (pass.kind != SM_NDIMAGE_UNIFORM || !pass.size || !pass.length || !pass.outer || !pass.inner) return false;
    // Opening the window should be a small part of a strip.
    if (!across_pass(pass)) return pass.inner >= 8 && pass.length >= 12 && pass.size <= pass.length / 4;
    // One or two rows cannot keep the pipes busy: buffers only add to the work.
    return pass.length >= 8 && pass.size <= pass.length && (pass.outer > 2 || converts);
}

// Cuts rows into `count` strips (or fewer) for a pass along them. False when a
// strip would have to read what no buffer of it holds.
bool cut_across(Stage& st, int64_t count) {
    const Axis& across = st.across;
    const int64_t columns = st.columns, block = static_cast<int64_t>(block_columns);
    // The first and the last strip make the columns outside the image from their own.
    const int64_t least = static_cast<int64_t>(across.size) + across.after + 1 + block;
    count = std::clamp<int64_t>(count, 1, std::max<int64_t>(1, columns / least));
    if (across.pass->mode == SM_NDIMAGE_WRAP) count = 1;
    if (across.size > most_across || columns > count * most_columns) return false;
    const auto cut = [&](int64_t k) { return k == count ? columns : columns * k / count / block * block; };
    for (int64_t k = 0; k < count; ++k) {
        Strip strip;
        strip.out0 = cut(k);
        strip.out1 = cut(k + 1);
        // From the window that ends left of the first output to the last output's;
        // in whole blocks where the image is wide enough.
        strip.in0 = k ? (strip.out0 - 1 - across.before) / 4 * 4 : 0;
        strip.in1 = std::min(columns, strip.out1 + across.after);
        const int64_t width = up(strip.in1 - strip.in0, block);
        if (width <= columns) {
            strip.in0 = std::min(strip.in0, columns - width);
            strip.in1 = strip.in0 + width;
        }
        strip.base = k ? strip.in0 : -up(across.before + 1, block);
        st.strips.push_back(strip);
    }
    return true;
}

// Sets up the stage of one pass, or of one down and one across. False when it is not covered.
bool plan(Stage& st, const Pass& first, const Pass* second, bool converts, unsigned lanes) {
    const Pass* down = across_pass(first) ? nullptr : &first;
    const Pass* across = down ? second : &first;
    st.lanes = lanes;
    st.converts = converts;
    if (down) {
        st.has_down = true;
        st.down = Axis(*down);
        st.sections = down->outer;
        st.rows = st.down.length;
        st.columns = static_cast<int64_t>(down->inner);
    }
    if (!across) {
        // Two strips or more per lane, if they do not get too narrow.
        const int64_t all = static_cast<int64_t>(std::min<uint64_t>(st.sections, 1u << 20)) * st.columns;
        const int64_t width = std::clamp<int64_t>(up(all / (2 * int64_t{lanes}), static_cast<int64_t>(block_columns)),
                                                  st.converts ? 32 : 16, 256);
        for (int64_t begin = 0; begin < st.columns;) {
            Strip strip;
            strip.out0 = strip.in0 = begin;
            strip.out1 = strip.in1 = st.columns - begin < width + width / 2 ? st.columns : begin + width;
            st.strips.push_back(strip);
            begin = strip.out1;
        }
        return true;
    }
    st.has_across = true;
    st.across = Axis(*across);
    if (!down) {
        st.rows = static_cast<int64_t>(across->outer);
        st.columns = st.across.length;
        return cut_across(st, (st.columns + most_columns - 1) / most_columns);
    }
    if (st.across.length != st.columns) return false;
    // Strips wait for each other here, so all would wait for a lane that has to
    // share its core, or to run on a slow one: a core is left to other work.
    if (lanes >= 8) --lanes;
    st.lanes = lanes;
    // Strips sum the columns around their borders twice.
    if (st.across.size > 64) return false;
    if (st.sections >= uint64_t{2} * lanes) return cut_across(st, (st.columns + 255) / 256);
    // As many strips as lanes, or a multiple. Tall and narrow images have too
    // few of them for the lanes, and in low ones the row sums are too long a
    // chain from strip to strip: pass by pass more lanes find work.
    const int64_t rounds = std::max<int64_t>(1, (st.columns + 160 * lanes) / (320 * lanes));
    const int64_t strips = std::min<int64_t>(rounds * lanes, std::max<int64_t>(1, st.columns / 64));
    const uint64_t rows = st.sections * static_cast<uint64_t>(st.rows);
    const uint64_t busy = std::min<uint64_t>(lanes, rows * static_cast<uint64_t>(st.columns) >> 16);
    return static_cast<uint64_t>(strips) >= busy && rows >= 6 * busy && cut_across(st, strips);
}

void run_stage(Stage& st, uint32_t in_dtype, uint32_t out_dtype, const void* input, void* output) {
    st.source = static_cast<const uint8_t*>(input);
    st.target = static_cast<uint8_t*>(output);
    st.in = ops_of(in_dtype);
    st.out = ops_of(out_dtype);
    const uint64_t elements = st.sections * static_cast<uint64_t>(st.rows) * static_cast<uint64_t>(st.columns);
    const bool stream = elements * st.out.size >= least_streamed;
    if (out_dtype == SM_FLOAT64) st.into = stream ? kernels_of<DoublesStreamed> : kernels_of<Doubles>;
    else if (out_dtype == SM_FLOAT32) st.into = stream ? kernels_of<FloatsStreamed> : kernels_of<Floats>;
    st.between = out_dtype == SM_FLOAT32 ? kernels_of<DoublesViaFloat> : kernels_of<Doubles>;
    st.settle = out_dtype != SM_FLOAT32 && out_dtype != SM_FLOAT64;
    for (Strip& strip : st.strips) {
        const int64_t width = up(strip.in1 - strip.in0, block_columns);
        st.widest = std::max(st.widest, static_cast<size_t>(width));
        st.values_pitch = std::max(st.values_pitch, static_cast<size_t>(strip.in0 - strip.base + width));
        st.outputs_pitch = std::max(st.outputs_pitch, static_cast<size_t>(up(strip.out1 - strip.out0, block_columns)));
        strip.direct = (in_dtype == SM_FLOAT64 || in_dtype == SM_FLOAT32) && strip.in0 + width <= st.columns;
    }
    // Room for the columns right of the image, and rows that do not fall into the same cache sets.
    st.values_pitch += static_cast<size_t>(up(st.across.after, block_columns)) + block_columns;
    if (st.values_pitch % 512 == 0) st.values_pitch += block_columns;
    const unsigned lanes = static_cast<unsigned>(std::clamp<uint64_t>(elements / min_elements_per_lane, 1, st.lanes));
    if (st.has_down && st.has_across) run_both(st, lanes);
    else if (st.has_down) run_down(st, lanes);
    else run_across(st, lanes);
}
} // namespace

size_t uniform_stages(const array::Shape& shape, const std::vector<Pass>& passes, uint32_t in_dtype, uint32_t out_dtype) {
    // The pass by pass engine is as good for small images, unless it has to
    // convert: it takes integers one by one.
    const bool converts = !array::is_float(in_dtype) || !array::is_float(out_dtype);
    if (shape.elements < uint64_t{1} << (converts ? 14 : 16) || passes.empty()) return 0;
    const unsigned lanes = parallel::hardware_lanes();
    size_t stages = 0;
    for (size_t i = 0; i < passes.size(); ++stages) {
        if (!covers(passes[i], converts)) return 0;
        Stage pair, single;
        if (i + 1 < passes.size() && !across_pass(passes[i]) && covers(passes[i + 1], converts) && across_pass(passes[i + 1]) &&
            plan(pair, passes[i], &passes[i + 1], converts, lanes)) {
            i += 2;
        } else if (plan(single, passes[i], nullptr, converts, lanes)) {
            ++i;
        } else {
            return 0;
        }
    }
    return stages;
}

void run_uniform(const array::Shape& shape, const std::vector<Pass>& passes, uint32_t in_dtype, uint32_t out_dtype,
                 const void* input, void* output, void* scratch) {
    const unsigned lanes = parallel::hardware_lanes();
    const size_t stages = uniform_stages(shape, passes, in_dtype, out_dtype);
    size_t i = 0;
    for (size_t stage = 0; stage < stages; ++stage) {
        const bool converts = !array::is_float(in_dtype) || !array::is_float(out_dtype);
        Stage st;
        if (i + 1 < passes.size() && !across_pass(passes[i]) && across_pass(passes[i + 1]) &&
            plan(st, passes[i], &passes[i + 1], converts, lanes)) {
            i += 2;
        } else {
            st = Stage();
            plan(st, passes[i], nullptr, converts, lanes);
            ++i;
        }
        void* target = (stages - 1 - stage) % 2 == 0 ? output : scratch;
        run_stage(st, in_dtype, out_dtype, input, target);
        input = target;
        in_dtype = out_dtype;
    }
}
#else
size_t uniform_stages(const array::Shape&, const std::vector<Pass>&, uint32_t, uint32_t) { return 0; }
void run_uniform(const array::Shape&, const std::vector<Pass>&, uint32_t, uint32_t, const void*, void*, void*) {}
#endif
} // namespace sm::detail::ndimage
