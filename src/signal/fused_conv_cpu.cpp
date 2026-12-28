// FFT convolution on the performance cores, for calls that would spend most of
// their time on the way to the GPU and back.
//
// Transforms run on several sequences at once, one per vector lane, and in
// pieces that fit the first-level cache (lane_fft.hpp). One axis and a short
// second input: overlap-save, a few blocks at a time from the input to the
// result. One axis and two long inputs: n = rows * columns points; transform the
// columns of both inputs, convolve the rows, transform the columns back. Two
// axes: rows of both inputs, columns there and back, rows of the result.
#include "fused_conv.hpp"

#if defined(__ARM_NEON)
#include "lane_fft.hpp"
#include "sm/detail/parallel.hpp"

#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>

namespace sm::detail::signal::fused {
namespace {
using namespace lane_fft;

// ---------------------------------------------------------------------------
// Values in and out.

inline float32x4_t load_as(const float* p, float) { return vld1q_f32(p); }
inline float32x4_t load_as(const double* p, float) { return vcvt_high_f32_f64(vcvt_f32_f64(vld1q_f64(p)), vld1q_f64(p + 2)); }
inline float64x2_t load_as(const float* p, double) { return vcvt_f64_f32(vld1_f32(p)); }
inline float64x2_t load_as(const double* p, double) { return vld1q_f64(p); }
inline void store_as(float* p, float32x4_t v) { vst1q_f32(p, v); }
inline void store_as(double* p, float32x4_t v) {
    vst1q_f64(p, vcvt_f64_f32(vget_low_f32(v)));
    vst1q_f64(p + 2, vcvt_high_f64_f32(v));
}
inline void store_as(double* p, float64x2_t v) { vst1q_f64(p, v); }
inline void store_as(float* p, float64x2_t v) { vst1_f32(p, vcvt_f32_f64(v)); }
inline float32x4_t magnitude(float32x4_t v) { return vabsq_f32(v); }
inline float64x2_t magnitude(float64x2_t v) { return vabsq_f64(v); }
inline float32x4_t larger(float32x4_t a, float32x4_t b) { return vmaxq_f32(a, b); } // NaN if either is
inline float64x2_t larger(float64x2_t a, float64x2_t b) { return vmaxq_f64(a, b); }
inline float32x4_t even(float32x4_t a, float32x4_t b) { return vuzp1q_f32(a, b); }
inline float32x4_t odd(float32x4_t a, float32x4_t b) { return vuzp2q_f32(a, b); }
inline float64x2_t even(float64x2_t a, float64x2_t b) { return vuzp1q_f64(a, b); }
inline float64x2_t odd(float64x2_t a, float64x2_t b) { return vuzp2q_f64(a, b); }
inline float32x4_t low(float32x4_t a, float32x4_t b) { return vzip1q_f32(a, b); }
inline float32x4_t high(float32x4_t a, float32x4_t b) { return vzip2q_f32(a, b); }
inline float64x2_t low(float64x2_t a, float64x2_t b) { return vzip1q_f64(a, b); }
inline float64x2_t high(float64x2_t a, float64x2_t b) { return vzip2q_f64(a, b); }

// Reals to `re`, or complex values to `re` and `im`; `peak` collects the largest magnitudes.
template <class T, class From>
inline void read_values(const From* from, int64_t count, bool complex, T* re, T* im, Vec<T>& peak) {
    constexpr int64_t L = lanes<T>;
    Vec<T> top = peak; // a local one stays in a register
    const auto step = [&](const From* at, T* to_re, T* to_im) __attribute__((always_inline)) {
        const Vec<T> a = load_as(at, T{});
        top = larger(top, magnitude(a));
        if (!complex) return store(to_re, a);
        const Vec<T> b = load_as(at + L, T{});
        top = larger(top, magnitude(b));
        store(to_re, even(a, b));
        store(to_im, odd(a, b));
    };
    const int64_t width = complex ? 2 : 1;
    int64_t k = 0;
    for (; k + L <= count; k += L) step(from + k * width, re + k, im + k);
    if (k < count) {
        From rest[2 * L] = {};
        T last_re[L], last_im[L];
        std::memcpy(rest, from + k * width, static_cast<size_t>((count - k) * width) * sizeof(From));
        step(rest, last_re, last_im);
        std::copy_n(last_re, count - k, re + k);
        if (complex) std::copy_n(last_im, count - k, im + k);
    }
    peak = top;
}
template <class T, class To>
inline void write_values(const T* re, const T* im, int64_t count, bool complex, Vec<T> scale, To* to) {
    constexpr int64_t L = lanes<T>;
    const auto step = [&](const T* from_re, const T* from_im, To* at) __attribute__((always_inline)) {
        const Vec<T> a = load(from_re) * scale;
        if (!complex) return store_as(at, a);
        const Vec<T> b = load(from_im) * scale;
        store_as(at, low(a, b));
        store_as(at + L, high(a, b));
    };
    const int64_t width = complex ? 2 : 1;
    int64_t k = 0;
    for (; k + L <= count; k += L) step(re + k, im + k, to + k * width);
    if (k == count) return;
    T last_re[L] = {}, last_im[L] = {};
    To rest[2 * L];
    std::copy_n(re + k, count - k, last_re);
    if (complex) std::copy_n(im + k, count - k, last_im);
    step(last_re, last_im, rest);
    std::memcpy(to + k * width, rest, static_cast<size_t>((count - k) * width) * sizeof(To));
}

struct Input { // zero outside its rows and columns
    const void* data = nullptr;
    bool wide = false, complex = false, reverse = false; // reverse: backwards and conjugated
    int64_t rows = 1, cols = 1;
};
struct Output {
    void* data = nullptr;
    bool wide = false, complex = false, reverse = false;
    int64_t rows = 1, cols = 1;
};

template <class T> void turn(T* re, T* im, int64_t count, bool complex) { // backwards and conjugated
    std::reverse(re, re + count);
    if (!complex) return;
    std::reverse(im, im + count);
    for (int64_t k = 0; k < count; ++k) im[k] = -im[k];
}
template <class T>
void fetch(const Input& in, int64_t row, int64_t first, int64_t count, T* re, T* im, Vec<T>& peak) {
    if (in.reverse) {
        row = in.rows - 1 - row;
        first = in.cols - first - count;
    }
    const bool there = row >= 0 && row < in.rows;
    const int64_t begin = there ? std::clamp<int64_t>(-first, 0, count) : count;
    const int64_t end = there ? std::clamp<int64_t>(in.cols - first, begin, count) : count;
    const auto clear = [&](int64_t from, int64_t to) {
        std::fill(re + from, re + to, T{0});
        if (in.complex) std::fill(im + from, im + to, T{0});
    };
    if (begin > 0) clear(0, begin);
    if (end < count) clear(end, count);
    if (begin < end) {
        const int64_t at = (row * in.cols + first + begin) * (in.complex ? 2 : 1);
        T* const im_at = in.complex ? im + begin : nullptr;
        if (in.wide) read_values(static_cast<const double*>(in.data) + at, end - begin, in.complex, re + begin, im_at, peak);
        else read_values(static_cast<const float*>(in.data) + at, end - begin, in.complex, re + begin, im_at, peak);
    }
    if (in.reverse) turn(re, im, count, in.complex);
}
// The caller keeps to the result's columns. Overwrites `re` and `im` if the result is reversed.
template <class T>
void deliver(const Output& out, int64_t row, int64_t first, int64_t count, T* re, T* im, Vec<T> scale) {
    if (count <= 0) return;
    if (out.reverse) {
        row = out.rows - 1 - row;
        first = out.cols - first - count;
        turn(re, im, count, out.complex);
    }
    const int64_t at = (row * out.cols + first) * (out.complex ? 2 : 1);
    if (out.wide) write_values(re, im, count, out.complex, scale, static_cast<double*>(out.data) + at);
    else write_values(re, im, count, out.complex, scale, static_cast<float*>(out.data) + at);
}

// ---------------------------------------------------------------------------
// Plans.

struct Cut { // of one axis into transforms
    int log2 = 0;
    int64_t blocks = 1;
    int64_t step = 0; // overlap-save: values from block to block; 0 for a single block
    bool overlap() const { return step != 0; }
    int64_t points() const { return int64_t{1} << log2; }
};
struct Plan {
    enum Kind { Line, Long, Plane } kind = Line;
    Cut x, y; // Long: transforms of the columns and of the rows
    double ns = INFINITY; // expected time of a call; infinite: no plan
    unsigned lanes = 1;
};
constexpr int max_log2 = 2 * Table<float>::max_passes;
constexpr int64_t row_batch = 16;                   // rows that go to the columns of a spectrum together: runs of 512 bytes
template <class T> constexpr int64_t chunk = 128 / sizeof(T); // columns that fill a cache line

// Costs in cycles per point of all lanes, measured on Firestorm cores.
double passes(int log2) { return 2.1 * (log2 / 2) + 1.4 * (log2 % 2); }
constexpr double product_cycles = 2, copy_cycles = 1;
constexpr double block_io_cycles = 3.5; // between memory and the points of a few blocks
constexpr double spread_io_cycles = 11; // the same for points that are regrouped for the other axis

struct Work { // of one phase
    int64_t items;
    double cycles;    // per item
    double bytes = 0; // that go from core to core, in all
};
void schedule(Plan& plan, std::initializer_list<Work> phases) {
    constexpr double ns_per_cycle = 1 / 3.1, worth_a_lane_ns = 10e3, exchange_ns_per_byte = 0.016;
    double serial = 2e3;
    for (const Work& w : phases) serial += static_cast<double>(w.items) * w.cycles * ns_per_cycle;
    plan.lanes = static_cast<unsigned>(std::clamp(serial / worth_a_lane_ns, 1.0, static_cast<double>(parallel::hardware_lanes())));
    plan.ns = serial;
    if (plan.lanes == 1) return;
    plan.ns = 10e3 + 2e3 * plan.lanes; // to wake them
    for (const Work& w : phases)
        plan.ns += 0.6e3 * plan.lanes + static_cast<double>(ceil_div(w.items, plan.lanes)) * w.cycles * ns_per_cycle * (1.0 + 0.01 * (plan.lanes - 1)) +
                   w.bytes * exchange_ns_per_byte;
}

std::vector<Cut> cuts(const Axis& axis, int64_t scalars) {
    std::vector<Cut> found;
    for (int log2 = 5; log2 <= max_log2; ++log2) {
        Cut cut;
        cut.log2 = log2;
        const int64_t block = cut.points() * scalars;
        if (axis.single_block() <= block) {
            found.push_back(cut);
            break; // longer transforms only cost more
        }
        cut.step = block - axis.n2 + 1;
        if (cut.step < block / 4) continue;
        cut.blocks = ceil_div(axis.out, cut.step);
        found.push_back(cut);
    }
    return found;
}

template <class T> Plan make_plan(const Problem& p) {
    constexpr int64_t L = lanes<T>;
    Plan best;
    const auto consider = [&](Plan::Kind kind, const Cut& x, const Cut& y, std::initializer_list<Work> phases) {
        Plan plan;
        plan.kind = kind;
        plan.x = x;
        plan.y = y;
        schedule(plan, phases);
        if (plan.ns < best.ns) best = plan;
    };
    if (p.plane) {
        const std::vector<Cut> ys = cuts(p.rows, 1);
        for (const Cut& x : cuts(p.cols, p.scalars())) {
            for (const Cut& y : ys) {
                const double nx = static_cast<double>(x.points()), ny = static_cast<double>(y.points()), bx = static_cast<double>(x.blocks);
                const double rows = bx * nx * static_cast<double>(row_batch / L) * (passes(x.log2) + spread_io_cycles);
                const double block = 2 * passes(y.log2) + product_cycles + 2 * copy_cycles;
                const double row_bytes = nx * 2 * sizeof(T); // of a row of points
                consider(Plan::Plane, x, y,
                         {{ceil_div(p.rows.n1, row_batch) + ceil_div(ceil_div(p.rows.n2, row_batch), x.blocks), rows,
                           row_bytes * static_cast<double>(p.rows.n1 * x.blocks + p.rows.n2)},
                          {x.points() / L, ny * (passes(y.log2) + copy_cycles + bx * static_cast<double>(y.blocks) * block)},
                          {ceil_div(p.rows.out, row_batch), rows, row_bytes * static_cast<double>(p.rows.out * x.blocks)}});
            }
        }
        return best;
    }
    for (const Cut& x : cuts(p.cols, p.scalars()))
        consider(Plan::Line, x, {},
                 {{1 + ceil_div(x.blocks, L), static_cast<double>(x.points()) * (2 * passes(x.log2) + product_cycles + 2 * block_io_cycles)}});
    for (int down = 4; down <= max_log2; ++down) {
        for (int across = 6; across <= max_log2; across += 2) {
            Cut x, y;
            x.log2 = down;
            y.log2 = across;
            if (p.cols.single_block() > x.points() * y.points() * p.scalars()) continue;
            const int64_t chunks = y.points() / chunk<T>;
            const double columns = static_cast<double>(x.points() * (chunk<T> / L)) * (passes(down) + spread_io_cycles);
            const double bytes = static_cast<double>(x.points() * y.points()) * 2 * sizeof(T);
            consider(Plan::Long, x, y,
                     {{2 * chunks, columns, 2 * bytes},
                      {x.points() / L, static_cast<double>(y.points()) * (3 * passes(across) + 2 * product_cycles)},
                      {chunks, columns, bytes}});
            break; // more columns only make coarser items
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Execution.

// Runs body(phase, item, lane) for all items of one phase after the other. A
// phase starts when the items of the one before are done, whether or not all
// lanes have arrived by then. Lanes take several items at a time: on two dies
// an atomic counter that all of them write to costs some 100 ns per access.
template <size_t Phases, class Body>
void run_phases(unsigned lanes, const std::array<int64_t, Phases>& items, const Body& body) {
    struct Counter {
        alignas(128) std::atomic<int64_t> next{0};
        alignas(128) std::atomic<int64_t> done{0};
    };
    std::array<Counter, Phases> counters;
    parallel::run_lanes(lanes, [&](unsigned lane) noexcept {
        for (size_t phase = 0; phase < Phases; ++phase) {
            Counter& counter = counters[phase];
            const int64_t total = items[phase], grain = std::max<int64_t>(1, total / (8 * static_cast<int64_t>(lanes)));
            int64_t own = 0;
            for (int64_t begin; (begin = counter.next.fetch_add(grain, std::memory_order_relaxed)) < total;) {
                const int64_t end = std::min(begin + grain, total);
                for (int64_t item = begin; item < end; ++item) body(static_cast<int>(phase), item, lane);
                own += end - begin;
            }
            if (phase + 1 == Phases) return;
            if (own) counter.done.fetch_add(own, std::memory_order_release);
            for (int spins = 0; counter.done.load(std::memory_order_acquire) < total; ++spins) {
                if (spins < 4096) __builtin_arm_yield();
                else std::this_thread::yield();
            }
        }
    });
}

template <class T> class Run {
    static constexpr int64_t L = lanes<T>, P = point_scalars<T>;

public:
    Run(sm_context* context, const Problem& problem, const Plan& plan)
        : context_(context), p_(problem), plan_(plan), threads_(plan.lanes),
          table_(problem.complex ? plain_table<T>() : paired_table<T>()), in1_(input(*problem.in1, problem.rows.n1, problem.cols.n1, false)),
          in2_(input(*problem.in2, problem.rows.n2, problem.cols.n2, problem.reverse2)), peaks_(plan.lanes) {
        out_.wide = problem.wide;
        out_.complex = problem.complex;
        out_.reverse = problem.reverse_out;
        out_.rows = problem.rows.out;
        out_.cols = problem.cols.out;
        const uint64_t bytes = static_cast<uint64_t>(out_.rows * out_.cols) * (problem.complex ? 2 : 1) * (problem.wide ? 8 : 4);
        result_ = array::allocate(context, bytes);
        out_.data = mutable_data(result_.get());
    }
    BufferPtr run() {
        if (!reached(false)) survey(in1_, 0);
        if (!reached(true)) survey(in2_, 1);
        if (!usable(false)) return {};
        switch (plan_.kind) {
        case Plan::Line: line(); break;
        case Plan::Long: long_line(); break;
        case Plan::Plane: plane(); break;
        }
        return usable(true) ? std::move(result_) : BufferPtr{};
    }

private:
    struct alignas(128) Peaks {
        Vec<T> of[2] = {};
    };
    struct Region { // of scratch memory: one part per lane, or shared
        BufferPtr buffer;
        T* data = nullptr;
        int64_t part = 0;
        T* of(unsigned lane) const { return data + lane * part; }
    };
    Region region(int64_t scalars, unsigned parts = 1) { // parts start on pages of their own
        constexpr int64_t page = 16384 / sizeof(T);
        Region r;
        r.part = ceil_div(scalars, page) * page;
        r.buffer = allocate_scratch(context_, static_cast<uint64_t>(r.part * parts + page) * sizeof(T), Fill::scratch);
        const auto address = reinterpret_cast<uintptr_t>(mutable_data(r.buffer.get()));
        r.data = reinterpret_cast<T*>((address + 16383) & ~uintptr_t{16383});
        return r;
    }
    static Input input(const sm_array& array, int64_t rows, int64_t cols, bool reverse) {
        return {array.data, array::is_double(array.dtype), array::is_complex(array.dtype), reverse, rows, cols};
    }

    // --- range of the inputs ------------------------------------------------
    bool usable(bool complete) const { // whether the engine can take all values seen so far
        double peak[2] = {};
        for (const Peaks& lane : peaks_)
            for (int k = 0; k < 2; ++k)
                for (int64_t l = 0; l < L; ++l) {
                    const double value = lane.of[k][l];
                    if (!(value <= 0x1p127)) return false; // NaN or infinite
                    peak[k] = std::max(peak[k], value);
                }
        if (complete && ((peak[0] == 0 && vanished(in1_)) || (peak[1] == 0 && vanished(in2_)))) return false;
        return in_range(p_, peak[0], peak[1]);
    }
    // For an input of nothing but zeros in T: whether it held doubles too small for T.
    bool vanished(const Input& in) const {
        if (!in.wide || sizeof(T) == sizeof(double)) return false;
        constexpr int64_t part = 1 << 15;
        const int64_t total = in.rows * in.cols * (in.complex ? 2 : 1);
        const double* const values = static_cast<const double*>(in.data);
        std::atomic<bool> found{false};
        run_phases<1>(threads_, {ceil_div(total, part)}, [&](int, int64_t item, unsigned) noexcept {
            if (found.load(std::memory_order_relaxed)) return;
            const int64_t begin = item * part, end = std::min(begin + part, total);
            uint32_t any = 0;
            for (int64_t i = begin; i < end; ++i) any |= values[i] != 0.0;
            if (any) found.store(true, std::memory_order_relaxed);
        });
        return found.load();
    }
    // Whether each value of an input takes part in some kept value of the
    // result. The transforms leave out the others, but SciPy multiplies them
    // by zeros: infinities and NaN among them must still be found.
    bool reached(bool second) const {
        const auto along = [&](const Axis& a) { return a.crop < (second ? a.n1 : a.n2) && a.crop + a.out >= (second ? a.n2 : a.n1); };
        return along(p_.rows) && along(p_.cols);
    }
    void survey(const Input& in, int which) { // adds all values of `in` to the peaks
        constexpr int64_t part = 1 << 15;
        const int64_t total = in.rows * in.cols * (in.complex ? 2 : 1);
        run_phases<1>(threads_, {ceil_div(total, part)}, [&](int, int64_t item, unsigned lane) noexcept {
            const int64_t begin = item * part, count = std::min(part, total - begin);
            Vec<T>& peak = peaks_[lane].of[which];
            peak = in.wide ? largest(static_cast<const double*>(in.data) + begin, count, peak)
                           : largest(static_cast<const float*>(in.data) + begin, count, peak);
        });
    }
    template <class From> static Vec<T> largest(const From* from, int64_t count, Vec<T> top) {
        int64_t k = 0;
        for (; k + L <= count; k += L) top = larger(top, magnitude(load_as(from + k, T{})));
        if (k < count) {
            From rest[L] = {};
            std::copy(from + k, from + count, rest);
            top = larger(top, magnitude(load_as(rest, T{})));
        }
        return top;
    }

    // --- between rows of values and the lanes' points -----------------------
    static constexpr int64_t piece = 32;
    // Points [0, n) of lane l are the block of row[l] that starts at first[l].
    void gather(const Input& in, const int64_t (&row)[L], const int64_t (&first)[L], int64_t n, T* x, Vec<T>& peak) const {
        const int64_t scalars = in.complex ? 2 : 1;
        int64_t begin = 0, end = in.cols, reach = in.cols, start = 0; // values that all lanes have; that any lane has
        bool plain = !in.reverse;
        for (int64_t l = 0; l < L; ++l) {
            plain = plain && row[l] >= 0 && row[l] < in.rows;
            begin = std::max(begin, -first[l]);
            end = std::min(end, in.cols - first[l]);
            start = std::min(start, -first[l]);
            reach = std::max(reach, in.cols - first[l]);
        }
        const void* from[L] = {};
        if (plain)
            for (int64_t l = 0; l < L; ++l)
                from[l] = static_cast<const char*>(in.data) + (row[l] * in.cols + first[l]) * scalars * (in.wide ? 8 : 4);
        enum Part { None, Whole, Some };
        const auto part = [&](int64_t at, int64_t count) {
            if (plain && at >= begin && at + count <= end) return Whole;
            return plain && (at + count <= start || at >= reach) ? None : Some;
        };
        T re[L][piece], im[L][piece];
        for (int64_t k = 0; k < n; k += piece, x += piece * P) {
            const int64_t count = std::min(piece, n - k);
            const Part real = part(k, count), imaginary = in.complex ? real : part(n + k, count);
            if (real != Some && imaginary != Some) {
                if (in.wide) gather_inside<double>(from, in.complex, k, n + k, count, real == Whole, imaginary == Whole, x, peak);
                else gather_inside<float>(from, in.complex, k, n + k, count, real == Whole, imaginary == Whole, x, peak);
                continue;
            }
            for (int64_t l = 0; l < L; ++l) {
                fetch(in, row[l], first[l] + k, count, re[l], im[l], peak);
                if (!in.complex) fetch(in, row[l], first[l] + n + k, count, im[l], re[l], peak);
            }
            for (int64_t j = 0; j < count; j += L) {
                Vec<T> a[L], b[L];
                for (int64_t l = 0; l < L; ++l) {
                    a[l] = load(re[l] + j);
                    b[l] = load(im[l] + j);
                }
                store_turned(a, b, x + j * P);
            }
        }
    }
    // `count` points whose real parts, or complex values, start at at1 and whose imaginary parts start at at2; zero if absent.
    template <class From>
    static void gather_inside(const void* const (&source)[L], bool complex, int64_t at1, int64_t at2, int64_t count, bool real, bool imaginary,
                              T* x, Vec<T>& peak) {
        const auto from = [&](int64_t l) { return static_cast<const From*>(source[l]); };
        Vec<T> top = peak;
        for (int64_t j = 0; j < count; j += L, x += L * P) {
            Vec<T> a[L] = {}, b[L] = {};
            if (complex) {
                for (int64_t l = 0; l < L && real; ++l) {
                    const Vec<T> u = load_as(from(l) + 2 * (at1 + j), T{}), v = load_as(from(l) + 2 * (at1 + j) + L, T{});
                    top = larger(top, larger(magnitude(u), magnitude(v)));
                    a[l] = even(u, v);
                    b[l] = odd(u, v);
                }
            } else {
                for (int64_t l = 0; l < L && real; ++l) top = larger(top, magnitude(a[l] = load_as(from(l) + at1 + j, T{})));
                for (int64_t l = 0; l < L && imaginary; ++l) top = larger(top, magnitude(b[l] = load_as(from(l) + at2 + j, T{})));
            }
            store_turned(a, b, x);
        }
        peak = top;
    }
    static void store_turned(Vec<T> (&a)[L], Vec<T> (&b)[L], T* x) {
        transpose(a);
        transpose(b);
        for (int64_t i = 0; i < L; ++i) store_point<T>(x + i * P, {a[i], b[i]});
    }
    static void load_turned(const T* x, Vec<T> (&a)[L], Vec<T> (&b)[L]) {
        for (int64_t i = 0; i < L; ++i) {
            const Point<T> z = load_point(x + i * P);
            a[i] = z.re;
            b[i] = z.im;
        }
        transpose(a);
        transpose(b);
    }

    // Values [lead, lead + count[l]) of lane l's block go to row[l] of the result, from column first[l].
    void scatter(const T* x, int64_t n, int64_t lead, const int64_t (&row)[L], const int64_t (&first)[L], const int64_t (&count)[L],
                 Vec<T> scale) const {
        int64_t least = count[0], most = count[0];
        for (int64_t l = 1; l < L; ++l) {
            least = std::min(least, count[l]);
            most = std::max(most, count[l]);
        }
        for (int64_t k = 0; k < n; k += piece, x += piece * P) {
            const int64_t width = std::min(piece, n - k);
            const auto needed = [&](int64_t at) { return at < lead + most && at + width > lead; };
            const auto whole = [&](int64_t at) { return !out_.reverse && at >= lead && at + width <= lead + least; };
            if (out_.complex) {
                if (!needed(k)) continue;
                if (whole(k)) {
                    if (out_.wide) scatter_inside<double>(x, width, k - lead, 0, row, first, scale, true, true);
                    else scatter_inside<float>(x, width, k - lead, 0, row, first, scale, true, true);
                    continue;
                }
            } else {
                const bool here = needed(k), there = needed(n + k), direct = whole(k), direct2 = whole(n + k);
                if (!here && !there) continue;
                if ((direct || !here) && (direct2 || !there)) {
                    if (out_.wide) scatter_inside<double>(x, width, k - lead, n + k - lead, row, first, scale, here, there);
                    else scatter_inside<float>(x, width, k - lead, n + k - lead, row, first, scale, here, there);
                    continue;
                }
            }
            T re[L][piece], im[L][piece];
            for (int64_t j = 0; j < width; j += L) {
                Vec<T> a[L], b[L];
                load_turned(x + j * P, a, b);
                for (int64_t l = 0; l < L; ++l) {
                    store(re[l] + j, a[l]);
                    store(im[l] + j, b[l]);
                }
            }
            for (int64_t l = 0; l < L; ++l) hand_out(re[l], im[l], k, width, n, lead, row[l], first[l], count[l], scale);
        }
    }
    // `width` points; their real parts belong at column at1 of the kept values, real results' imaginary parts at at2.
    template <class To>
    void scatter_inside(const T* x, int64_t width, int64_t at1, int64_t at2, const int64_t (&row)[L], const int64_t (&first)[L],
                        Vec<T> scale, bool real, bool imaginary) const {
        const int64_t scalars = out_.complex ? 2 : 1;
        To* to[L];
        for (int64_t l = 0; l < L; ++l) to[l] = static_cast<To*>(out_.data) + (row[l] * out_.cols + first[l]) * scalars;
        for (int64_t j = 0; j < width; j += L) {
            Vec<T> a[L], b[L];
            load_turned(x + j * P, a, b);
            for (int64_t l = 0; l < L; ++l) {
                const Vec<T> u = a[l] * scale, v = b[l] * scale;
                if (out_.complex) {
                    store_as(to[l] + 2 * (at1 + j), low(u, v));
                    store_as(to[l] + 2 * (at1 + j) + L, high(u, v));
                } else {
                    if (real) store_as(to[l] + at1 + j, u);
                    if (imaginary) store_as(to[l] + at2 + j, v);
                }
            }
        }
    }
    // Points [k, k + width) of a block of n points: the values of it that the result keeps.
    void hand_out(T* re, T* im, int64_t k, int64_t width, int64_t n, int64_t lead, int64_t row, int64_t first, int64_t count, Vec<T> scale) const {
        const auto part = [&](T* values, T* imaginary, int64_t at) { // `values` are [at, at + width) of the block
            const int64_t begin = std::max(at, lead), end = std::min(at + width, lead + count);
            if (begin < end) deliver(out_, row, first + begin - lead, end - begin, values + (begin - at), imaginary ? imaginary + (begin - at) : nullptr, scale);
        };
        if (out_.complex) return part(re, im, k);
        part(re, nullptr, k);
        part(im, nullptr, n + k);
    }
    static Vec<T> scale_of(int64_t points) {
        const T scale = static_cast<T>(1.0 / static_cast<double>(points));
        return splat(&scale);
    }

    // --- one axis, overlap-save ---------------------------------------------
    void line() {
        const Cut& cut = plan_.x;
        const Axis& axis = p_.cols;
        const Length length = Length::of(cut.log2);
        const int64_t n = cut.points(), lead = cut.overlap() ? axis.n2 - 1 : axis.crop, start = cut.overlap() ? axis.crop - lead : 0;
        const int64_t step = cut.overlap() ? cut.step : axis.out;
        const Region points = region(n * P, threads_), spectrum = region(2 * n);
        const Vec<T> scale = scale_of(n);
        std::atomic<bool> ready{false};
        run_phases<1>(threads_, {1 + ceil_div(cut.blocks, L)}, [&](int, int64_t item, unsigned lane) noexcept {
            T* const x = points.of(lane);
            int64_t row[L] = {}, first[L] = {}, count[L] = {};
            if (item == 0) {
                gather(in2_, row, first, n, x, peaks_[lane].of[1]);
                forward(x, length, table_);
                for (int64_t k = 0; k < n; ++k) {
                    spectrum.data[2 * k] = x[k * P];
                    spectrum.data[2 * k + 1] = x[k * P + L];
                }
                ready.store(true, std::memory_order_release);
                return;
            }
            const int64_t block = (item - 1) * L;
            for (int64_t l = 0; l < L; ++l) first[l] = block + l < cut.blocks ? start + (block + l) * step : axis.n1;
            gather(in1_, row, first, n, x, peaks_[lane].of[0]);
            convolve(x, length, table_, SameSpectrum<T>{spectrum.data}, [&] {
                while (!ready.load(std::memory_order_acquire)) __builtin_arm_yield();
            });
            for (int64_t l = 0; l < L; ++l) {
                first[l] = (block + l) * step;
                count[l] = std::clamp<int64_t>(axis.out - first[l], 0, step);
            }
            scatter(x, n, lead, row, first, count, scale);
        });
    }

    // --- one axis, two long inputs ------------------------------------------
    // Point j + columns * k of a transform is in row k, column j. After the
    // transforms along the columns, row k is a sequence of its own with its own
    // root. Rows are stored in groups of L as the points of L lanes.
    static constexpr int64_t chunk = fused::chunk<T>;
    void long_line() {
        const Axis& axis = p_.cols;
        const Length down = Length::of(plan_.x.log2), across = Length::of(plan_.y.log2);
        const int64_t rows = down.points(), columns = across.points(), n = rows * columns;
        const int64_t stride = columns * P + chunk, chunks = columns / chunk;
        const Region spectra[2] = {region(rows / L * stride), region(rows / L * stride)};
        const Region local = region(rows * chunk * 2, threads_);
        const Vec<T> scale = scale_of(n);
        std::vector<double> turns(static_cast<size_t>(rows));
        for (int64_t r = 0; r < rows; ++r) {
            const std::vector<double>& blocks = table_.turns[down.passes];
            turns[static_cast<size_t>(r)] = down.odd ? blocks[static_cast<size_t>(r / 2)] / 2 + 0.5 * static_cast<double>(r % 2) : blocks[static_cast<size_t>(r)];
        }
        run_phases<3>(threads_, {2 * chunks, rows / L, chunks}, [&](int phase, int64_t item, unsigned lane) noexcept {
            T* const x = local.of(lane);
            if (phase == 0) {
                const int64_t which = item / chunks, column = item % chunks * chunk;
                const Input& in = which ? in2_ : in1_;
                Vec<T> peak = peaks_[lane].of[which];
                for (int64_t r = 0; r < rows; ++r) {
                    T re[chunk], im[chunk];
                    fetch(in, 0, r * columns + column, chunk, re, im, peak);
                    if (!in.complex) fetch(in, 0, n + r * columns + column, chunk, im, re, peak);
                    for (int64_t v = 0; v < chunk; v += L) store_point<T>(x + v * 2 * rows + r * P, {load(re + v), load(im + v)});
                }
                peaks_[lane].of[which] = peak;
                for (int64_t v = 0; v < chunk; v += L) forward(x + v * 2 * rows, down, table_);
                for (int64_t g = 0; g < rows / L; ++g)
                    for (int64_t v = 0; v < chunk; v += L)
                        turn_points(x + v * 2 * rows + g * L * P, spectra[which].data + g * stride + (column + v) * P);
            } else if (phase == 1) {
                double own[L];
                for (int64_t l = 0; l < L; ++l) own[l] = turns[static_cast<size_t>(item * L + l)];
                const LaneRoots<T> roots(own, across.passes);
                T *const a = spectra[0].data + item * stride, *const b = spectra[1].data + item * stride;
                const int last = across.passes - 1;
                for (int l = 0; l <= last; ++l) run_pass<true>(b, l, columns >> (2 * l + 2), roots);
                for (int l = 0; l < last; ++l) run_pass<true>(a, l, columns >> (2 * l + 2), roots);
                run_middle4(a, last, roots, LaneSpectrum<T>{b});
                for (int l = last - 1; l >= 0; --l) run_pass<false>(a, l, columns >> (2 * l + 2), roots);
            } else {
                const int64_t column = item * chunk;
                for (int64_t g = 0; g < rows / L; ++g)
                    for (int64_t v = 0; v < chunk; v += L)
                        turn_points(spectra[0].data + g * stride + (column + v) * P, x + v * 2 * rows + g * L * P);
                for (int64_t v = 0; v < chunk; v += L) inverse(x + v * 2 * rows, down, table_);
                for (int64_t r = 0; r < rows; ++r) {
                    T re[chunk], im[chunk];
                    for (int64_t v = 0; v < chunk; v += L) {
                        const Point<T> z = load_point(x + v * 2 * rows + r * P);
                        store(re + v, z.re);
                        store(im + v, z.im);
                    }
                    hand_out(re, im, r * columns + column, chunk, n, axis.crop, 0, 0, axis.out, scale);
                }
            }
        });
    }
    // L points of L lanes, with lanes and points exchanged.
    static void turn_points(const T* from, T* to) {
        Vec<T> a[L], b[L];
        load_turned(from, a, b);
        for (int64_t i = 0; i < L; ++i) store_point<T>(to + i * P, {a[i], b[i]});
    }

    // --- two axes -----------------------------------------------------------
    // Between the phases the spectra of the rows are stored by columns: L
    // neighbouring ones are the lanes of a transform along the other axis.
    void plane() {
        const Cut &cut_x = plan_.x, &cut_y = plan_.y;
        const Axis &rows = p_.rows, &cols = p_.cols;
        const Length across = Length::of(cut_x.log2), down = Length::of(cut_y.log2);
        const int64_t nx = cut_x.points(), ny = cut_y.points(), groups = nx / L;
        const int64_t lead_x = cut_x.overlap() ? cols.n2 - 1 : cols.crop, start_x = cut_x.overlap() ? cols.crop - lead_x : 0;
        const int64_t lead_y = cut_y.overlap() ? rows.n2 - 1 : rows.crop, start_y = cut_y.overlap() ? rows.crop - lead_y : 0;
        const int64_t step_x = cut_x.overlap() ? cut_x.step : cols.out, step_y = cut_y.overlap() ? cut_y.step : rows.out;
        const auto column = [](int64_t count) { return (ceil_div(count, row_batch) * row_batch + 4) * P; }; // of `count` points
        const int64_t stride1 = column(rows.n1), stride2 = column(rows.n2), stride_out = column(rows.out);
        const Region spectrum1 = region(cut_x.blocks * groups * stride1), spectrum2 = region(groups * stride2);
        const Region product = region(cut_x.blocks * groups * stride_out);
        const Region local = region((std::max(row_batch / L * nx, 2 * ny) + 64) * P, threads_);
        const Vec<T> scale = scale_of(nx * ny);
        const int64_t batches1 = ceil_div(rows.n1, row_batch);
        run_phases<3>(threads_, {batches1 + ceil_div(rows.n2, row_batch), groups, ceil_div(rows.out, row_batch)},
                      [&](int phase, int64_t item, unsigned lane) noexcept {
            T* const bank = local.of(lane); // the points of row_batch rows, or of a column and the second input's
            if (phase == 0) {
                const bool second = item >= batches1;
                const Input& in = second ? in2_ : in1_;
                const int64_t top = (second ? item - batches1 : item) * row_batch;
                for (int64_t block = 0; block < (second ? 1 : cut_x.blocks); ++block) {
                    for (int64_t r = 0; r < row_batch; r += L) {
                        int64_t row[L], first[L];
                        for (int64_t l = 0; l < L; ++l) {
                            row[l] = top + r + l < in.rows ? top + r + l : -1 - in.rows; // none, read forwards or backwards
                            first[l] = second ? 0 : start_x + block * step_x;
                        }
                        gather(in, row, first, nx, bank + r * groups * P, peaks_[lane].of[second]);
                        forward(bank + r * groups * P, across, table_);
                    }
                    T* to = (second ? spectrum2.data : spectrum1.data + block * groups * stride1) + top * P;
                    for (int64_t g = 0; g < groups; ++g, to += second ? stride2 : stride1) {
                        for (int64_t r = 0; r < row_batch; r += L) turn_points(bank + (r * groups + g * L) * P, to + r * P);
                    }
                }
            } else if (phase == 1) {
                const auto copy = [&](const T* from, int64_t count, int64_t first, T* to) { // points [first, first + ny), zero where there are none
                    const int64_t begin = std::clamp<int64_t>(-first, 0, ny), end = std::clamp<int64_t>(count - first, begin, ny);
                    std::fill(to, to + begin * P, T{0});
                    std::copy(from + (first + begin) * P, from + (first + end) * P, to + begin * P);
                    std::fill(to + end * P, to + ny * P, T{0});
                };
                T *const x = bank, *const kernel = bank + (ny + 32) * P;
                copy(spectrum2.data + item * stride2, rows.n2, 0, kernel);
                forward(kernel, down, plain_table<T>());
                for (int64_t bx = 0; bx < cut_x.blocks; ++bx) {
                    for (int64_t by = 0; by < cut_y.blocks; ++by) {
                        copy(spectrum1.data + (bx * groups + item) * stride1, rows.n1, start_y + by * step_y, x);
                        convolve(x, down, plain_table<T>(), LaneSpectrum<T>{kernel}, [] {});
                        const int64_t count = std::min(step_y, rows.out - by * step_y);
                        std::copy(x + lead_y * P, x + (lead_y + count) * P, product.data + (bx * groups + item) * stride_out + by * step_y * P);
                    }
                }
            } else {
                const int64_t top = item * row_batch;
                for (int64_t block = 0; block < cut_x.blocks; ++block) {
                    const T* from = product.data + block * groups * stride_out + top * P;
                    for (int64_t g = 0; g < groups; ++g, from += stride_out)
                        for (int64_t r = 0; r < row_batch; r += L) turn_points(from + r * P, bank + (r * groups + g * L) * P);
                    for (int64_t r = 0; r < row_batch; r += L) {
                        inverse(bank + r * groups * P, across, table_);
                        int64_t row[L], first[L], count[L];
                        for (int64_t l = 0; l < L; ++l) {
                            row[l] = top + r + l;
                            first[l] = block * step_x;
                            count[l] = row[l] < rows.out ? std::clamp<int64_t>(cols.out - first[l], 0, step_x) : 0;
                        }
                        scatter(bank + r * groups * P, nx, lead_x, row, first, count, scale);
                    }
                }
            }
        });
    }

    sm_context* context_;
    const Problem& p_;
    const Plan& plan_;
    unsigned threads_;
    const Table<T>& table_; // along the rows; columns of spectra are complex
    Input in1_, in2_;
    Output out_;
    BufferPtr result_;
    std::vector<Peaks> peaks_;
};

} // namespace

double cpu_time(const Problem& problem, bool exact) {
    return exact && problem.wide ? make_plan<double>(problem).ns : make_plan<float>(problem).ns;
}

BufferPtr run_cpu(sm_context* context, const Problem& problem, double time_limit, bool exact, uint32_t& compute_dtype) {
    // There is no plan, and its time infinite, if an axis is too long for one block and in2 too long for several.
    const auto within = [](const Plan& plan, double limit) { return std::isfinite(plan.ns) && plan.ns <= limit; };
    exact = exact && problem.wide;
    const Plan plan = exact ? Plan{} : make_plan<float>(problem);
    if (problem.wide) {
        const Plan wide = make_plan<double>(problem);
        if (within(wide, exact ? time_limit : std::min(1.25 * plan.ns + 40e3, time_limit))) {
            compute_dtype = problem.complex ? SM_COMPLEX128 : SM_FLOAT64;
            return Run<double>(context, problem, wide).run();
        }
    }
    if (exact || !within(plan, time_limit)) return {};
    compute_dtype = problem.complex ? SM_COMPLEX64 : SM_FLOAT32;
    return Run<float>(context, problem, plan).run();
}

} // namespace sm::detail::signal::fused
#else
#include <limits>

namespace sm::detail::signal::fused {
double cpu_time(const Problem&, bool) { return std::numeric_limits<double>::infinity(); }
BufferPtr run_cpu(sm_context*, const Problem&, double, bool, uint32_t&) { return {}; }
} // namespace sm::detail::signal::fused
#endif
