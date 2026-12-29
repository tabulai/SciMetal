// Register-blocked dense correlation of real arrays (arm64).
//
// The general engine (dense_correlate.cpp) sweeps a row of sums once per four
// taps, loading and storing every sum each time. Here a block of outputs goes
// through all taps before anything is stored, and outputs share their loads.
// Each output sees the operations of the general engine in the same order:
// a fused multiply-add per tap from zero, or, for the FIR order of SciPy's 2-D
// signal functions, groups of four taps that are added as one term.
//
// The array is a set of sections, each an image; lanes take rows by tiles of
// columns. In a tile every row the taps reach has one entry in a table: a
// converted and extended copy, made when the first output row needs it.
//
// A short last axis, such as the channels of a picture, does not make the rows:
// the axis before it does, with the short one's lines interleaved. Taps that
// are apart along the short axis read copies of a row whose channels are shifted.
#include "cpu_neon.hpp"
#include "cpu_rows.hpp"
#include "cpu_tiles.hpp"
#include "dense_correlate.hpp"

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#pragma STDC FP_CONTRACT OFF

namespace sm::detail::dense_correlate {
#if defined(__aarch64__) && defined(__ARM_NEON)
namespace {
using cpu::RowOps;

// ---- vectors of the sums' type ------------------------------------------------
template<class T> struct Simd;
template<> struct Simd<double> {
    using V = float64x2_t;
    static constexpr int N = 2;
    static SM_INLINE V zero() noexcept { return vdupq_n_f64(0.0); }
    static SM_INLINE V load(const double* p) noexcept { return vld1q_f64(p); }
    static SM_INLINE V add(V a, V b) noexcept { return cpu::add(a, b); }
    template<int Lane> static SM_INLINE V mul(V x, V weights) noexcept { return cpu::mul<Lane>(x, weights); }
    template<int Lane> static SM_INLINE V fma(V sum, V x, V weights) noexcept { return cpu::fma<Lane>(sum, x, weights); }
    static SM_INLINE bool any_nan(V v) noexcept { return v[0] != v[0] || v[1] != v[1]; }
};
template<> struct Simd<float> {
    using V = float32x4_t;
    static constexpr int N = 4;
    static SM_INLINE V zero() noexcept { return vdupq_n_f32(0.0f); }
    static SM_INLINE V load(const float* p) noexcept { return vld1q_f32(p); }
    static SM_INLINE V add(V a, V b) noexcept { return vaddq_f32(a, b); }
    template<int Lane> static SM_INLINE V mul(V x, V weights) noexcept { return vmulq_laneq_f32(x, weights, Lane); }
    template<int Lane> static SM_INLINE V fma(V sum, V x, V weights) noexcept {
        __asm__("fmla %0.4s, %1.4s, %2.s[%3]" : "+w"(sum) : "w"(x), "w"(weights), "i"(Lane));
        return sum;
    }
    static SM_INLINE bool any_nan(V v) noexcept { return vminvq_u32(vceqq_f32(v, v)) == 0; }
};

// Where four vectors of finished sums go.
struct FloatRow {
    using Type = float;
    static SM_INLINE void put(float* p, float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) noexcept {
        vst1q_f32(p, a);
        vst1q_f32(p + 4, b);
        vst1q_f32(p + 8, c);
        vst1q_f32(p + 12, d);
    }
};
struct FloatRowStreamed {
    using Type = float;
    static SM_INLINE void put(float* p, float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) noexcept {
        cpu::stream_pair(p, vreinterpretq_f64_f32(a), vreinterpretq_f64_f32(b));
        cpu::stream_pair(p + 8, vreinterpretq_f64_f32(c), vreinterpretq_f64_f32(d));
    }
};

// ---- kernels ------------------------------------------------------------------
// The samples that Count neighbouring taps read for four vectors of outputs:
// tap t of vector i lies at x + Dir t + N i, so what a tap reads for one vector
// the tap N places on reads for the next. A tap is taken after the one N before it.
template<class T, int Count, int Dir>
struct Samples {
    using S = Simd<T>;
    using V = typename S::V;
    const T* x;
    V held[Count][4];
    template<int Tap> SM_INLINE const V* tap() noexcept {
        held[Tap][0] = sample<Tap, 0>();
        held[Tap][1] = sample<Tap, 1>();
        held[Tap][2] = sample<Tap, 2>();
        held[Tap][3] = sample<Tap, 3>();
        return held[Tap];
    }

private:
    template<int Tap, int I> SM_INLINE V sample() const noexcept {
        if constexpr (Tap >= S::N && Dir > 0 && I < 3) return held[Tap - S::N][I + 1];
        else if constexpr (Tap >= S::N && Dir < 0 && I > 0) return held[Tap - S::N][I - 1];
        else return S::load(x + Dir * Tap + S::N * I);
    }
};

// The next Count (1 to 7) taps of a run for four vectors of sums. Grouped
// takes the first four as one term, sum += ((w1 x1 + w0 x0) + w2 x2) + w3 x3
// with each step in the group fused; every other tap is sum = fma(sum, x, w).
template<class T, bool Grouped, int Count, int Dir>
SM_INLINE void next_taps(const T* x, const T* w, typename Simd<T>::V* sums) noexcept {
    using S = Simd<T>;
    using V = typename S::V;
    Samples<T, Count, Dir> samples{x, {}};
    // Each register of weights serves N taps.
    const V w0 = S::load(w), w2 = S::N == 2 && Count > 2 ? S::load(w + 2) : w0;
    const auto tap = [&]<int Tap>(V* to, V weights) SM_INLINE_LAMBDA {
        const V* v = samples.template tap<Tap>();
        to[0] = S::template fma<Tap % S::N>(to[0], v[0], weights);
        to[1] = S::template fma<Tap % S::N>(to[1], v[1], weights);
        to[2] = S::template fma<Tap % S::N>(to[2], v[2], weights);
        to[3] = S::template fma<Tap % S::N>(to[3], v[3], weights);
    };
    if constexpr (Grouped && Count >= 4) {
        const V* v = samples.template tap<1>();
        V group[4] = {S::template mul<1>(v[0], w0), S::template mul<1>(v[1], w0), S::template mul<1>(v[2], w0),
                      S::template mul<1>(v[3], w0)};
        tap.template operator()<0>(group, w0);
        tap.template operator()<2>(group, w2);
        tap.template operator()<3>(group, w2);
        sums[0] = S::add(sums[0], group[0]);
        sums[1] = S::add(sums[1], group[1]);
        sums[2] = S::add(sums[2], group[2]);
        sums[3] = S::add(sums[3], group[3]);
    } else {
        tap.template operator()<0>(sums, w0);
        if constexpr (Count > 1) tap.template operator()<1>(sums, w0);
        if constexpr (Count > 2) tap.template operator()<2>(sums, w2);
        if constexpr (Count > 3) tap.template operator()<3>(sums, w2);
    }
    if constexpr (Count > 4) {
        const V w4 = S::load(w + 4);
        tap.template operator()<4>(sums, w4);
        if constexpr (Count > 5) tap.template operator()<5>(sums, w4);
        if constexpr (Count > 6) tap.template operator()<6>(sums, S::N == 2 ? S::load(w + 6) : w4);
    }
}

// Taps that follow each other along the rows.
template<class T>
struct Run {
    const T* weights = nullptr;  // readable up to three past the end
    uint32_t count = 0;
    uint32_t row = 0;            // of the taps: which of the table's rows it reads
    int64_t column = 0;          // the first tap's, relative to the output's
};

// Outputs [column, column + count) of a row: starts[r] is where run r's first
// tap reads for column 0, `count` a multiple of 4 vectors. Grouped is the FIR
// order; it returns whether all results are finite. Every run has Fixed taps,
// or any number when it is 0.
template<class T, class Sink, bool Grouped, int Dir, int Fixed>
bool kernel(const std::vector<Run<T>>& runs, const T* const* starts, int64_t column, int64_t count, void* target) noexcept {
    using S = Simd<T>;
    using V = typename S::V;
    constexpr int64_t four = 4 * S::N;  // outputs of four vectors
    auto* out = static_cast<typename Sink::Type*>(target);
    V invalid = S::zero();
    const auto blocks = [&]<int... F>(std::integer_sequence<int, F...>) SM_INLINE_LAMBDA {
        constexpr int fours = sizeof...(F);
        for (; count >= fours * four; count -= fours * four, column += fours * four, out += fours * four) {
            V sums[4 * fours];
            for (V& sum : sums) sum = S::zero();
            for (size_t r = 0; r < runs.size(); ++r) {
                const T* x = starts[r] + column;
                const T* w = runs[r].weights;
                // Written out over the fours: a loop would keep the sums in memory.
                const auto next = [&]<int Count>() SM_INLINE_LAMBDA {
                    (next_taps<T, Grouped, Count, Dir>(x + F * four, w, sums + 4 * F), ...);
                };
                if constexpr (Fixed > 0) {
                    next.template operator()<Fixed>();
                    continue;
                }
                uint32_t left = runs[r].count;
                for (; left >= 8; left -= 4, x += 4 * Dir, w += 4) next.template operator()<4>();
                switch (left) {
                case 1: next.template operator()<1>(); break;
                case 2: next.template operator()<2>(); break;
                case 3: next.template operator()<3>(); break;
                case 4: next.template operator()<4>(); break;
                case 5: next.template operator()<5>(); break;
                case 6: next.template operator()<6>(); break;
                default: next.template operator()<7>(); break;
                }
            }
            const auto finish = [&](int f) SM_INLINE_LAMBDA {
                const V* s = sums + 4 * f;
                Sink::put(out + f * four, s[0], s[1], s[2], s[3]);
                // 0 * s is NaN for an infinity or a NaN.
                if constexpr (Grouped)
                    for (int i = 0; i < 4; ++i) invalid = S::template fma<0>(invalid, s[i], S::zero());
            };
            (finish(F), ...);
        }
    };
    // One dependent operation of four cycles per tap: it takes 16 sums to keep
    // four pipes busy, and floats, which load more, gain from a few more. The
    // groups of the FIR order depend on each other only through their sums.
    blocks(std::make_integer_sequence<int, Grouped ? 2 : S::N == 2 ? 4 : 6>{});
    if constexpr (!Grouped) blocks(std::make_integer_sequence<int, 2>{});
    blocks(std::make_integer_sequence<int, 1>{});
    return !Grouped || !S::any_nan(invalid);
}
template<class T>
using Kernel = bool (*)(const std::vector<Run<T>>&, const T* const*, int64_t, int64_t, void*) noexcept;

// ---- the work -------------------------------------------------------------------
// Rows of taps with the same offsets along all axes but the last two read
// successive rows of one image: they share a ring of table entries.
struct Group {
    int64_t offset[SM_MAX_NDIM] = {};  // along those axes
    int64_t channel = 0;               // along interleaved lines
    int64_t low = 0, high = 0;         // rows reached, relative to the output's
    size_t slot = 0;                   // of its first table entry
    int64_t span() const noexcept { return high - low + 1; }
};
struct TapRow {
    uint32_t group = 0;
    int64_t row = 0;
};
struct Tile {
    int64_t begin = 0, end = 0;  // output columns
};

template<class T>
struct Stage {
    const StencilSpec* spec = nullptr;
    std::vector<T> weights;  // of all runs
    std::vector<Run<T>> runs;
    std::vector<TapRow> tap_rows;
    std::vector<Group> groups;
    std::vector<Tile> tiles;
    Kernel<T> plain = nullptr;   // sums as they are: into a tail, or a row of values to cast
    Kernel<T> into = nullptr;    // whole blocks into the target; null when the target takes a cast
    RowOps in, out;
    bool grouped = false;
    const uint8_t* source = nullptr;
    uint8_t* target = nullptr;
    int64_t in_columns = 0, in_rows = 1, columns = 0, rows = 1;
    int64_t lines = 1;                  // interleaved in a row
    uint32_t channel_mode = 0;          // the boundary from line to line
    int64_t stride[SM_MAX_NDIM] = {};   // of the input, in elements
    int64_t least = 0, most = 0;        // first and last column the taps reach, relative to the output's
    int64_t widest = 0;                 // tile
    size_t entries = 0;                 // of the table
    int64_t prefetch_rows = 0;
};
constexpr int64_t most_interleaved = 16;
template<class T> constexpr int64_t unit = 4 * Simd<T>::N;  // outputs a kernel makes at once
template<class T> constexpr int64_t whole_units(int64_t n) noexcept { return n - n % unit<T>; }

template<class T>
class Lane {
public:
    explicit Lane(const Stage<T>& stage)
        : st_(stage), pitch_(room(stage.widest + stage.most - stage.least + 2 * (stage.lines - 1) + unit<T>)) {
        using cpu::Workspace;
        const size_t values = static_cast<size_t>(st_.widest + unit<T>);
        const size_t copies = st_.entries * pitch_;
        workspace_ = std::make_unique<Workspace>(Workspace::room(copies) + Workspace::room(pitch_) +
                                                 Workspace::room(values) + Workspace::room(st_.entries) +
                                                 Workspace::room(st_.runs.size()));
        copies_ = reinterpret_cast<T*>(workspace_->carve(copies));
        constant_ = reinterpret_cast<T*>(workspace_->carve(pitch_));
        values_ = reinterpret_cast<T*>(workspace_->carve(values));
        table_ = reinterpret_cast<const T**>(workspace_->carve(st_.entries));
        starts_ = reinterpret_cast<const T**>(workspace_->carve(st_.runs.size()));
        std::fill_n(constant_, pitch_ * sizeof(double) / sizeof(T), static_cast<T>(st_.spec->cval_real));
    }
    void run(uint64_t section, int64_t y0, int64_t y1, size_t k0, size_t k1) {
        place(section);
        for (size_t k = k0; k < k1; ++k) run(section, y0, y1, st_.tiles[k]);
    }

private:
    // Doubles that hold n elements of T.
    static size_t room(int64_t n) noexcept {
        return (static_cast<size_t>(n) * sizeof(T) + sizeof(double) - 1) / sizeof(double);
    }
    // The images the groups read for a section of the output: null outside a constant boundary.
    void place(uint64_t section) {
        const StencilSpec& spec = *st_.spec;
        const uint32_t ndim = spec.out_shape.ndim;
        int64_t at[SM_MAX_NDIM] = {};
        for (int32_t d = static_cast<int32_t>(ndim) - 3; d >= 0; --d) {
            at[d] = static_cast<int64_t>(section % spec.out_shape.dims[d]);
            section /= spec.out_shape.dims[d];
        }
        images_.resize(st_.groups.size());
        for (size_t g = 0; g < images_.size(); ++g) {
            const uint8_t* image = st_.source;
            for (uint32_t d = 0; image && d + 2 < ndim; ++d) {
                const int64_t q = extend(at[d] + st_.groups[g].offset[d], static_cast<int64_t>(spec.in_shape.dims[d]),
                                         spec.mode[d]);
                image = q < 0 ? nullptr : image + static_cast<size_t>(q * st_.stride[d]) * st_.in.size;
            }
            images_[g] = image;
        }
    }
    const uint8_t* source_row(size_t group, int64_t position) const {
        const uint32_t ndim = st_.spec->out_shape.ndim;
        const uint8_t* image = images_[group];
        if (!image || ndim < 2) return image;
        const int64_t y = extend(position, st_.in_rows, st_.spec->mode[ndim - 2]);
        return y < 0 ? nullptr : image + static_cast<size_t>(y * st_.in_columns) * st_.in.size;
    }
    void convert(const uint8_t* row, T* out, int64_t n) const {
        if constexpr (std::is_same_v<T, double>) {
            st_.in.load(row, out, static_cast<size_t>(n));
        } else if (st_.spec->in_dtype == SM_FLOAT32) {
            std::memcpy(out, row, static_cast<size_t>(n) * sizeof(T));
        } else {
            double values[64];
            for (int64_t i = 0; i < n; i += 64) {
                const size_t count = static_cast<size_t>(std::min<int64_t>(64, n - i));
                st_.in.load(row + static_cast<size_t>(i) * st_.in.size, values, count);
                for (size_t j = 0; j < count; ++j) out[static_cast<size_t>(i) + j] = static_cast<T>(values[j]);
            }
        }
        // The signal functions take a bool as 0 or 1, ndimage as the byte it is.
        if (st_.grouped && st_.spec->in_dtype == SM_BOOL)
            for (int64_t i = 0; i < n; ++i) out[i] = static_cast<T>(out[i] != T{0});
    }
    // Input columns [from, to), extended, then zeros for the columns a last block reads too many.
    void copy_row(const uint8_t* row, int64_t from, int64_t to, T* out) const {
        const uint32_t mode = st_.spec->mode[st_.spec->out_shape.ndim - 1];
        const int64_t lines = st_.lines;
        const auto outside = [&](int64_t position) {
            const int64_t at = position >= 0 ? position / lines : (position + 1) / lines - 1;
            const int64_t x = extend(at, st_.in_columns / lines, mode);
            if (x < 0) *out++ = constant_[0];
            else convert(row + static_cast<size_t>(x * lines + (position - at * lines)) * st_.in.size, out++, 1);
        };
        for (; from < std::min<int64_t>(to, 0); ++from) outside(from);
        const int64_t inside = std::min(to, st_.in_columns);
        if (from < inside) {
            convert(row + static_cast<size_t>(from) * st_.in.size, out, inside - from);
            out += inside - from;
            from = inside;
        }
        for (; from < to; ++from) outside(from);
        std::fill_n(out, unit<T>, T{0});
    }
    // Every line of a copied row replaced by the one `channel` places on.
    void shift_channels(T* values, int64_t count, int64_t channel) const {
        T held[most_interleaved + 1];
        size_t from[most_interleaved];
        const size_t lines = static_cast<size_t>(st_.lines);
        held[lines] = constant_[0];
        for (size_t c = 0; c < lines; ++c) {
            const int64_t x = extend(static_cast<int64_t>(c) + channel, st_.lines, st_.channel_mode);
            from[c] = x < 0 ? lines : static_cast<size_t>(x);
        }
        for (T* const end = values + count; values < end; values += lines) {
            for (size_t c = 0; c < lines; ++c) held[c] = values[c];
            for (size_t c = 0; c < lines; ++c) values[c] = held[from[c]];
        }
    }
    void run(uint64_t section, int64_t y0, int64_t y1, const Tile& tile) {
        int64_t from = tile.begin + st_.least, to = tile.end + st_.most;
        if (st_.lines > 1) {  // no line's place in the row alone
            const int64_t lines = st_.lines;
            from = (from >= 0 ? from / lines : (from + 1) / lines - 1) * lines;
            to = (to >= 0 ? (to + lines - 1) / lines : to / lines) * lines;
        }
        const int64_t count = tile.end - tile.begin;
        // Entry of extension row `position` of a group: column 0 of that row.
        const auto entry = [&](size_t g, int64_t position) {
            const int64_t span = st_.groups[g].span();
            const int64_t m = position % span;
            return st_.groups[g].slot + static_cast<size_t>(m < 0 ? m + span : m);
        };
        const auto fill = [&](size_t g, int64_t position) {
            const size_t slot = entry(g, position);
            const uint8_t* row = source_row(g, position);
            if (!row) {
                table_[slot] = constant_ - from;
                return;
            }
            if (st_.prefetch_rows && position >= 0 && position + st_.prefetch_rows < st_.in_rows) {
                const int64_t left = std::max<int64_t>(from, 0), right = std::min(to, st_.in_columns);
                if (left < right)
                    cpu::prefetch(images_[g] + static_cast<size_t>((position + st_.prefetch_rows) * st_.in_columns + left) *
                                                   st_.in.size, static_cast<size_t>(right - left) * st_.in.size);
            }
            T* copy = reinterpret_cast<T*>(reinterpret_cast<double*>(copies_) + slot * pitch_);
            copy_row(row, from, to, copy);
            if (const int64_t channel = st_.groups[g].channel) shift_channels(copy, to - from, channel);
            table_[slot] = copy - from;
        };
        for (size_t g = 0; g < st_.groups.size(); ++g)
            for (int64_t dy = st_.groups[g].low; dy < st_.groups[g].high; ++dy) fill(g, y0 + dy);
        uint8_t* out = st_.target + (static_cast<size_t>(section) * static_cast<size_t>(st_.rows) +
                                     static_cast<size_t>(y0)) * static_cast<size_t>(st_.columns) * st_.out.size +
                       static_cast<size_t>(tile.begin) * st_.out.size;
        for (int64_t y = y0; y < y1; ++y, out += static_cast<size_t>(st_.columns) * st_.out.size) {
            for (size_t g = 0; g < st_.groups.size(); ++g) fill(g, y + st_.groups[g].high);
            for (size_t r = 0; r < st_.runs.size(); ++r) {
                const Run<T>& run = st_.runs[r];
                const TapRow& taps = st_.tap_rows[run.row];
                starts_[r] = table_[entry(taps.group, y + taps.row)] + run.column;
            }
            bool finite = true;
            if (st_.into) {
                const int64_t whole = whole_units<T>(count);
                if (whole) finite = st_.into(st_.runs, starts_, tile.begin, whole, out);
                if (whole < count) {
                    finite &= st_.plain(st_.runs, starts_, tile.begin + whole, unit<T>, values_);
                    store(out + static_cast<size_t>(whole) * st_.out.size, count - whole);
                }
            } else {
                finite = st_.plain(st_.runs, starts_, tile.begin, whole_units<T>(count + unit<T> - 1), values_);
                store(out, count);
            }
            if (!finite) throw Error(SM_ENOTSUP, "strict FIR delegates nonfinite results to SciPy");
        }
    }
    void store(uint8_t* out, int64_t count) const {
        if constexpr (std::is_same_v<T, double>) st_.out.store(values_, out, static_cast<size_t>(count));
        else std::memcpy(out, values_, static_cast<size_t>(count) * sizeof(T));
    }

    const Stage<T>& st_;
    const size_t pitch_;  // doubles per copied row
    std::unique_ptr<cpu::Workspace> workspace_;
    T* copies_ = nullptr;
    T* constant_ = nullptr;
    T* values_ = nullptr;
    const T** table_ = nullptr;
    const T** starts_ = nullptr;
    std::vector<const uint8_t*> images_;
};

// Lanes: one per so many taps times outputs.
constexpr uint64_t min_work_per_lane = uint64_t{1} << 17;

template<class T, bool Grouped, int Dir, int Fixed>
void set_kernels(Stage<T>& st, uint32_t out_dtype, bool stream) {
    if constexpr (std::is_same_v<T, double>) {
        st.plain = &kernel<T, cpu::Doubles, Grouped, Dir, Fixed>;
        if (out_dtype == SM_FLOAT64)
            st.into = stream ? &kernel<T, cpu::DoublesStreamed, Grouped, Dir, Fixed> : st.plain;
        if constexpr (!Grouped)
            if (out_dtype == SM_FLOAT32)
                st.into = stream ? &kernel<T, cpu::FloatsStreamed, Grouped, Dir, Fixed>
                                 : &kernel<T, cpu::Floats, Grouped, Dir, Fixed>;
    } else {
        st.plain = &kernel<T, FloatRow, Grouped, Dir, Fixed>;
        st.into = stream ? &kernel<T, FloatRowStreamed, Grouped, Dir, Fixed> : st.plain;
    }
}
template<class T, bool Grouped, int Dir>
void choose_kernels(Stage<T>& st, uint32_t out_dtype, bool stream) {
    uint32_t taps = st.runs[0].count;
    for (const Run<T>& run : st.runs)
        if (run.count != taps) taps = 0;
    switch (taps) {
    case 1: return set_kernels<T, Grouped, Dir, 1>(st, out_dtype, stream);
    case 3: return set_kernels<T, Grouped, Dir, 3>(st, out_dtype, stream);
    case 5: return set_kernels<T, Grouped, Dir, 5>(st, out_dtype, stream);
    case 7: return set_kernels<T, Grouped, Dir, 7>(st, out_dtype, stream);
    default: return set_kernels<T, Grouped, Dir, 0>(st, out_dtype, stream);
    }
}

// The taps' runs are in place: the rest of the stage, and the sweep.
template<class T>
bool run_stage(Stage<T>& st, const StencilSpec& spec, const void* input, void* output, void (*enter_lane)()) {
    const uint32_t ndim = spec.out_shape.ndim;
    st.spec = &spec;
    st.source = static_cast<const uint8_t*>(input);
    st.target = static_cast<uint8_t*>(output);
    st.in = cpu::ops_of<true>(spec.in_dtype);
    st.out = cpu::ops_of<true>(spec.out_dtype);
    st.in_columns = static_cast<int64_t>(spec.in_shape.dims[ndim - 1]);
    st.columns = static_cast<int64_t>(spec.out_shape.dims[ndim - 1]);
    if (ndim > 1) {
        st.in_rows = static_cast<int64_t>(spec.in_shape.dims[ndim - 2]);
        st.rows = static_cast<int64_t>(spec.out_shape.dims[ndim - 2]);
    }
    st.stride[ndim - 1] = 1;
    for (int32_t d = static_cast<int32_t>(ndim) - 2; d >= 0; --d)
        st.stride[d] = st.stride[d + 1] * static_cast<int64_t>(spec.in_shape.dims[d + 1]);
    for (Group& group : st.groups) {
        group.slot = st.entries;
        st.entries += static_cast<size_t>(group.span());
    }

    // Tiles whose rows stay in the L1 cache, of a width that all blocks of the kernels divide.
    constexpr int64_t step = 96;
    constexpr int64_t budget = (96 << 10) / static_cast<int64_t>(sizeof(T));
    const int64_t tile = std::clamp<int64_t>(budget / static_cast<int64_t>(st.entries) / step * step, step, 960);
    // One tile for a remainder of up to half a tile more.
    for (int64_t begin = 0; begin < st.columns;) {
        const int64_t left = st.columns - begin, end = left <= tile + tile / 2 ? st.columns : begin + tile;
        st.tiles.push_back({begin, end});
        st.widest = std::max(st.widest, end - begin);
        begin = end;
    }
    if (st.entries * static_cast<size_t>(st.widest + st.most - st.least) > size_t{1} << 27) return false;
    st.prefetch_rows = cpu::rows_ahead(st.widest * static_cast<int64_t>(st.in.size));

    uint64_t work = 0, taps = 0;
    for (const Run<T>& run : st.runs) taps += run.count;
    if (sm_checked_mul(spec.out_shape.elements, taps, &work) != SM_OK) work = UINT64_MAX;
    const unsigned lanes =
        static_cast<unsigned>(std::clamp<uint64_t>(work / min_work_per_lane, 1, parallel::hardware_lanes()));
    cpu::Grid grid;
    grid.rows = static_cast<uint64_t>(st.rows);
    grid.columns = st.columns;
    grid.sections = spec.out_shape.elements / grid.rows / static_cast<uint64_t>(st.columns);
    grid.tiles = st.tiles.size();
    grid.operations = taps;
    grid.neighbours = st.entries > st.groups.size();
    cpu::Schedule schedule(grid, lanes);
    parallel::run_lanes(lanes, [&](unsigned) {
        if (enter_lane) enter_lane();
        Lane<T> lane(st);
        for (cpu::Schedule::Block block; schedule.next(block);) {
            for (uint64_t at = block.begin; at < block.end;) {
                const uint64_t row = at % grid.rows, last = std::min(row + (block.end - at), grid.rows);
                lane.run(at / grid.rows, static_cast<int64_t>(row), static_cast<int64_t>(last), block.k0, block.k1);
                at += last - row;
            }
        }
    });
    return true;
}

template<class T>
bool run_taps(const StencilSpec& spec, const TapTable& table, const void* input, void* output) {
    Stage<T> st;
    StencilSpec view = spec;  // the arrays as the lanes see them
    const uint32_t last = spec.out_shape.ndim - 1;
    const uint64_t lines = spec.in_shape.dims[last];
    const bool interleaved = last > 0 && lines <= most_interleaved && spec.out_shape.dims[last] == lines;
    if (interleaved) {
        st.lines = static_cast<int64_t>(lines);
        st.channel_mode = spec.mode[last];
        for (array::Shape* shape : {&view.in_shape, &view.out_shape}) {
            shape->dims[last - 1] *= lines;
            --shape->ndim;
        }
    }
    const uint32_t ndim = view.out_shape.ndim;
    const size_t count = table.taps.size();
    st.weights.assign(count + 4, T{0});
    const auto column_of = [&](const Tap& tap) { return tap.coord[ndim - 1] * st.lines; };
    st.least = st.most = column_of(table.taps[0]);
    // Where rows of taps with the same offsets as `tap`, but for the channel, begin.
    size_t first_group = 0, first_row = 0;
    for (size_t k = 0; k < count; ++k) {
        const Tap& tap = table.taps[k];
        if constexpr (std::is_same_v<T, double>) st.weights[k] = tap.weight_re_f64;
        else st.weights[k] = tap.weight_re_f32;
        const int64_t column = column_of(tap), channel = interleaved ? tap.coord[last] : 0;
        const int64_t row = ndim > 1 ? tap.coord[ndim - 2] : 0;
        st.least = std::min(st.least, column);
        st.most = std::max(st.most, column);
        // Taps are in raster order, so rows of one group follow each other.
        const Tap& before = table.taps[k ? k - 1 : 0];
        if (ndim > 2 && !std::equal(tap.coord, tap.coord + (ndim - 2), before.coord)) first_group = st.groups.size();
        if (ndim > 1 && !std::equal(tap.coord, tap.coord + (ndim - 1), before.coord)) first_row = st.tap_rows.size();
        size_t g = first_group;
        while (g < st.groups.size() && st.groups[g].channel != channel) ++g;
        if (g == st.groups.size()) {
            Group group;
            for (uint32_t d = 0; d + 2 < ndim; ++d) group.offset[d] = tap.coord[d];
            group.channel = channel;
            group.low = row;
            st.groups.push_back(group);
        }
        st.groups[g].high = row;
        size_t r = first_row;
        while (r < st.tap_rows.size() && st.tap_rows[r].group != g) ++r;
        if (r == st.tap_rows.size()) st.tap_rows.push_back({static_cast<uint32_t>(g), row});
        if (!st.runs.empty() && st.runs.back().row == r && st.lines == 1 &&
            column == st.runs.back().column + st.runs.back().count)
            ++st.runs.back().count;
        else st.runs.push_back({&st.weights[k], 1, static_cast<uint32_t>(r), column});
    }
    // Taps that read every row at one place share nothing. When each output row
    // also needs new rows from many images, the general engine, which reads long
    // rows in place, is ahead of tiles of copies; but it converts integers slowly.
    if (st.runs.size() == count && !interleaved && st.groups.size() >= 7 && view.in_shape.dims[ndim - 1] >= 64 &&
        array::is_float(spec.in_dtype))
        return false;
    const bool stream = spec.out_shape.elements * array::dtype_size(spec.out_dtype) >= cpu::least_streamed;
    choose_kernels<T, false, 1>(st, spec.out_dtype, stream);
    return run_stage(st, view, input, output, nullptr);
}
} // namespace

bool run_blocks(const StencilSpec& spec, const TapTable& table, const void* input, void* output) {
    if (!spec.in_shape.elements || !spec.out_shape.elements || table.taps.empty() || table.is_complex_weights ||
        !array::is_real(spec.in_dtype) || !array::is_real(spec.out_dtype))
        return false;
    // Taps that skip the outside rather than read a constant there.
    if (spec.omit_oob && !table.all_interior) return false;
    if (spec.cpu_accum == AccumMode::InputDtype && spec.in_dtype == SM_FLOAT32 && spec.out_dtype == SM_FLOAT32)
        return run_taps<float>(spec, table, input, output);
    return run_taps<double>(spec, table, input, output);
}

template<class T>
static bool run_fir(const StencilSpec& spec, const void* input, void* output, bool correlate, void (*enter_lane)()) {
    // SciPy visits the weights in increasing order for both operations. Only
    // the direction of the samples changes.
    const int64_t height = spec.wshape[0], width = spec.wshape[1];
    Stage<T> st;
    st.grouped = true;
    const T* weights = static_cast<const T*>(spec.weights);
    st.weights.assign(weights, weights + height * width);
    st.weights.resize(st.weights.size() + 4);
    st.least = spec.start[1];
    st.most = spec.start[1] + width - 1;
    Group group;
    group.low = spec.start[0];
    group.high = spec.start[0] + height - 1;
    st.groups.push_back(group);
    for (int64_t j = 0; j < height; ++j) {
        st.tap_rows.push_back({0, correlate ? group.low + j : group.high - j});
        st.runs.push_back({&st.weights[static_cast<size_t>(j * width)], static_cast<uint32_t>(width),
                           static_cast<uint32_t>(j), correlate ? st.least : st.most});
    }
    const bool stream = spec.out_shape.elements * sizeof(T) >= cpu::least_streamed;
    if (correlate) choose_kernels<T, true, 1>(st, spec.out_dtype, stream);
    else choose_kernels<T, true, -1>(st, spec.out_dtype, stream);
    return run_stage(st, spec, input, output, enter_lane);
}

bool run_fir_blocks(const StencilSpec& spec, const void* input, void* output, bool correlate, void (*enter_lane)()) {
    if (!spec.in_shape.elements || !spec.out_shape.elements) return false;
    return spec.out_dtype == SM_FLOAT32 ? run_fir<float>(spec, input, output, correlate, enter_lane)
                                        : run_fir<double>(spec, input, output, correlate, enter_lane);
}
#else
bool run_blocks(const StencilSpec&, const TapTable&, const void*, void*) { return false; }
bool run_fir_blocks(const StencilSpec&, const void*, void*, bool, void (*)()) { return false; }
#endif
} // namespace sm::detail::dense_correlate
