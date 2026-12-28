// Minimum and maximum passes over floating-point arrays that hold NaNs or
// zeros of both signs, where a result depends on SciPy's order of comparisons.
//
// With NaNs the queues of candidates are followed step by step, for many lines
// at once (minmax_heads.hpp). Without, only the signs of zeros are in doubt:
// the extremes are computed in bulk, and zeros get their signs afterwards.
// SciPy keeps the last of equal values, so that is the sign of the last zero in
// the window. The passes of filters_cpu.cpp, whose results these reproduce,
// split the windows of lines along the innermost axes at multiples of the size:
// there it is the last zero before the split, or else the first one after it.
#include "minmax_heads.hpp"
#include "minmax_rows.hpp"
#include "sm/detail/parallel.hpp"
#include "shares.hpp"

#include <atomic>
#include <cmath>
#include <memory>

namespace sm::detail::ndimage {
namespace {

using extreme::Heads;
using extreme::Stage;
using extreme::StagePlan;

template<class T> extreme::Window<T> window_of(const Pass& pass) {
    return {static_cast<int64_t>(pass.size), static_cast<int64_t>(pass.before), pass.mode, static_cast<T>(pass.cval)};
}
// The position in its line of extended sample t, or -1 for the constant. Result y
// of a line is that of samples y .. y + size - 1.
int64_t source(const Pass& pass, int64_t t) noexcept {
    const int64_t position = t - static_cast<int64_t>(pass.before), length = static_cast<int64_t>(pass.length);
    return position >= 0 && position < length ? position : extend(position, length, pass.mode);
}
// Whether filters_cpu.cpp splits the windows of a line without NaNs: not if each of
// them covers the whole line, nor if the constant beside the line is a NaN.
bool splits_windows(const Pass& pass) noexcept {
    if (pass.mode == SM_NDIMAGE_CONSTANT && std::isnan(pass.cval)) return false;
    if (pass.size / 2 < pass.length) return true;
    if (pass.mode != SM_NDIMAGE_NEAREST && pass.mode != SM_NDIMAGE_CONSTANT) return false;
    return pass.before + 1 < pass.length || pass.after + 1 < pass.length;
}
uint64_t elements(const Pass& pass) noexcept { return pass.outer * pass.length * pass.inner; }

// Adds results to what is there, or subtracts them from it. The sum of two NaNs
// is the first operand, which is not the same one in both types of filters_cpu.cpp.
template<class T> void merge(int sign, T* __restrict to, const T* __restrict from, int64_t n) noexcept {
    if (sign < 0) for (int64_t i = 0; i < n; ++i) to[i] = to[i] - from[i];
    else if (sizeof(T) == 8) for (int64_t i = 0; i < n; ++i) to[i] = from[i] + to[i];
    else for (int64_t i = 0; i < n; ++i) to[i] = to[i] + from[i];
}

template<class T> bool any_nan(const T* in, uint64_t n) {
    std::atomic<bool> found{false};
    parallel::run_lanes(parallel::choose_lanes(n, (uint64_t{1} << 20) / sizeof(T)), [&, next = std::make_shared<std::atomic<uint64_t>>(0)](unsigned) {
        constexpr uint64_t block = 16384;
        while (!found.load(std::memory_order_relaxed)) {
            const uint64_t begin = next->fetch_add(block, std::memory_order_relaxed);
            if (begin >= n) return;
            uint32_t numbers = 1;
            for (uint64_t i = begin; i < std::min(begin + block, n); ++i) numbers &= in[i] == in[i];
            if (!numbers) found.store(true, std::memory_order_relaxed);
        }
    });
    return found.load();
}

// Arrays with NaNs, whose lines run down the rows of planes.
template<class T, bool Max> void follow_down(const Pass& pass, const T* in, T* out, int sign) {
    const int64_t width = static_cast<int64_t>(pass.inner), length = static_cast<int64_t>(pass.length), planes = static_cast<int64_t>(pass.outer);
    const int64_t samples = length + static_cast<int64_t>(pass.size) - 1, wide = 1024 / static_cast<int64_t>(sizeof(T));
    const int64_t lanes = parallel::choose_lanes(elements(pass), 65536 / sizeof(T));
    const int64_t strip = std::clamp<int64_t>(width * planes / (4 * lanes) / 16 * 16, wide / 4, wide);
    const int64_t strips = std::max<int64_t>(1, width / strip), items = strips * planes;  // the last strip takes the rest
    const unsigned used = static_cast<unsigned>(std::min(lanes, items));
    parallel::Shares shares(static_cast<uint64_t>(items), used, 2);
    parallel::run_lanes(used, [&](unsigned lane) {
        std::unique_ptr<Heads<T, Max>> heads;
        std::vector<T> fill(static_cast<size_t>(2 * strip), static_cast<T>(pass.cval)), results(static_cast<size_t>(sign ? 2 * strip : 0));
        int64_t lines = 0;
        uint64_t item = 0, end = 0;
        bool fresh = false;
        while (shares.next(lane, 1, item, end, fresh)) for (; item < end; ++item) {
            const int64_t s = static_cast<int64_t>(item) % strips, n = s == strips - 1 ? width - s * strip : strip;
            const int64_t first = static_cast<int64_t>(item) / strips * length * width + s * strip;
            if (n != lines) heads = std::make_unique<Heads<T, Max>>(static_cast<int64_t>(pass.size), static_cast<size_t>(n)), lines = n;
            // Hardware prefetching does not follow narrow strips of long rows.
            const auto fetch = [&](const T* p) { for (int64_t c = 0; c < n; c += wide / 8) __builtin_prefetch(p + c); };
            const auto row = [&](int64_t t) { const int64_t r = source(pass, t); return r < 0 ? fill.data() : in + first + r * width; };
            heads->run(samples, [&](int64_t t) { fetch(row(std::min(t + 4, samples - 1))); return row(t); },
                       [&](int64_t y) { fetch(out + first + std::min(y + 4, length - 1) * width); return sign ? results.data() : out + first + y * width; },
                       [&](int64_t y) { if (sign) merge(sign, out + first + y * width, results.data(), n); });
        }
    });
}

// The signs of zeros among the results of one line without NaNs.
template<class T> class SignedZeros {
public:
    explicit SignedZeros(const Pass& pass) : pass_(pass), size_(static_cast<int64_t>(pass.size)), split_(splits_windows(pass)) {}
    bool split() const noexcept { return split_; }
    // For results first .. last - 1, which `out` holds. The line is in[0], in[stride], ...
    void repair(const T* in, int64_t stride, int64_t first, int64_t last, T* out, int64_t out_stride) {
        const int64_t end = last + size_ - 1, before = static_cast<int64_t>(pass_.before), inside = std::min(end, before + static_cast<int64_t>(pass_.length));
        samples_.resize(static_cast<size_t>(end - first));
        T* const x = samples_.data();  // from sample `first` on
        for (int64_t t = first; t < end; ++t) {
            const int64_t r = t >= before && t < inside ? t - before : source(pass_, t);
            x[t - first] = r < 0 ? static_cast<T>(pass_.cval) : in[r * stride];
        }
        if (!simd::has_negative_zero(x, samples_.size())) return;
        split_ ? by_halves(first, last - first, out, out_stride) : by_last(last - first, out, out_stride);
    }

private:
    void by_last(int64_t n, T* out, int64_t out_stride) const noexcept {
        const T* const x = samples_.data();
        T zero = 0;
        for (int64_t t = 0; t < size_ - 1; ++t) zero = x[t] == 0 ? x[t] : zero;
        for (int64_t y = 0; y < n; ++y, out += out_stride) {
            zero = x[y + size_ - 1] == 0 ? x[y + size_ - 1] : zero;
            if (*out == 0) *out = zero;
        }
    }
    // Windows that begin in one block share its end as the place where they are split.
    void by_halves(int64_t first, int64_t n, T* out, int64_t out_stride) const noexcept {
        const T* const x = samples_.data();
        for (int64_t from = 0, split = size_ - first % size_; from < n; from = split, split += size_) {
            const int64_t to = std::min(split, n), middle = std::min(split, n + size_ - 1), end = std::min(split, n) + size_ - 1;
            int64_t before = middle - 1, after = middle;
            while (before >= from && x[before] != 0) --before;
            while (after < end && x[after] != 0) ++after;
            for (int64_t y = from; y < to; ++y) {
                T& result = out[y * out_stride];
                if (result == 0 && (y <= before || after < end)) result = x[y <= before ? before : after];
            }
        }
    }

    const Pass& pass_;
    int64_t size_;
    bool split_;
    std::vector<T> samples_;
};

// Arrays with NaNs, whose lines run along the rows: several of these at a time, with
// their samples side by side.
template<class T, bool Max> void follow_along(const Pass& pass, const T* in, T* out, int sign) {
    const int64_t channels = static_cast<int64_t>(pass.inner), length = static_cast<int64_t>(pass.length), rows = static_cast<int64_t>(pass.outer), width = length * channels;
    const int64_t batch = std::max<int64_t>(1, 128 / static_cast<int64_t>(sizeof(T)) / channels), items = (rows + batch - 1) / batch;
    const int64_t pitch = std::max<int64_t>(batch * channels, extreme::Bits<T>::count);
    const unsigned used = static_cast<unsigned>(std::min<int64_t>(parallel::choose_lanes(elements(pass), 65536 / sizeof(T)), items));
    parallel::Shares shares(static_cast<uint64_t>(items), used, 2);
    parallel::run_lanes(used, [&](unsigned lane) {
        Heads<T, Max> heads(static_cast<int64_t>(pass.size), static_cast<size_t>(pitch));
        SignedZeros<T> zeros(pass);
        const std::unique_ptr<T[]> samples(new T[static_cast<size_t>(length * pitch)]()), results(new T[static_cast<size_t>(length * pitch)]);
        std::vector<T> fill(static_cast<size_t>(pitch), static_cast<T>(pass.cval)), some(sign ? static_cast<size_t>(batch * width) : 0);
        uint64_t item = 0, end = 0;
        bool fresh = false;
        while (shares.next(lane, 1, item, end, fresh)) for (; item < end; ++item) {
            const int64_t first = static_cast<int64_t>(item) * batch, count = std::min(batch, rows - first);
            const T* const x = in + first * width;
            T* const target = out + first * width;
            T* const made = sign ? some.data() : target;
            if (channels == 1) extreme::transpose(x, width, count, length, samples.get(), pitch);
            else for (int64_t r = 0; r < count; ++r)
                for (int64_t t = 0; t < length; ++t) std::copy_n(x + r * width + t * channels, channels, samples.get() + t * pitch + r * channels);
            heads.run(length + static_cast<int64_t>(pass.size) - 1,
                      [&](int64_t t) { const int64_t i = source(pass, t); return i < 0 ? fill.data() : samples.get() + i * pitch; },
                      [&](int64_t y) { return results.get() + y * pitch; }, [](int64_t) {});
            if (channels == 1) extreme::transpose(results.get(), pitch, length, count, made, width);
            else for (int64_t r = 0; r < count; ++r)
                for (int64_t t = 0; t < length; ++t) std::copy_n(results.get() + t * pitch + r * channels, channels, made + r * width + t * channels);
            for (int64_t r = 0; r < count; ++r) {
                // Lines without a NaN have the signs of their zeros by the other rule.
                if (zeros.split() && !simd::all_nonzero_numbers(made + r * width, static_cast<size_t>(width)))
                    for (int64_t c = 0; c < channels; ++c) {
                        const T* const line = x + r * width + c;
                        bool numbers = true;
                        for (int64_t t = 0; t < length && numbers; ++t) numbers = line[t * channels] == line[t * channels];
                        if (numbers) zeros.repair(line, channels, 0, length, made + r * width + c, channels);
                    }
                if (sign) merge(sign, target + r * width, made + r * width, width);
            }
        }
    });
}

// Columns [left, right) of a pass down the rows of its planes, without NaNs.
template<class T> class Down {
public:
    Down(const Pass& pass, bool is_max, int64_t left, int64_t right)
        : pass_(pass), stage_(plan(pass, is_max), static_cast<int64_t>(pass.length), static_cast<int64_t>(pass.inner), 1, left, right),
          left_(left), n_(right - left), negative_(pass.length), zeros_(static_cast<size_t>(n_)) {}
    void begin(const T* plane) {
        plane_ = plane;
        stage_.begin(plane);
        std::fill(negative_.begin(), negative_.end(), int8_t{-1});
        time_ = -1;
    }
    void row(int64_t y, T* __restrict out) {
        stage_.row(y, out);
        if (simd::all_nonzero_numbers(out, static_cast<size_t>(n_)) || !negative_zero(y)) return;
        // The last zero of every column, kept from row to row.
        T* const __restrict zeros = zeros_.data();
        const int64_t last = y + static_cast<int64_t>(pass_.size) - 1;
        for (int64_t t = time_ == last - 1 ? last : y; t <= last; ++t) {
            const int64_t r = source(pass_, t);
            if (r < 0) {
                if (pass_.cval == 0) std::fill(zeros_.begin(), zeros_.end(), static_cast<T>(pass_.cval));
                continue;
            }
            const T* const __restrict x = row_of(r);
            for (int64_t c = 0; c < n_; ++c) zeros[c] = x[c] == 0 ? x[c] : zeros[c];
        }
        time_ = last;
        for (int64_t c = 0; c < n_; ++c) out[c] = out[c] == 0 ? zeros[c] : out[c];
    }

private:
    static StagePlan<T> plan(const Pass& pass, bool is_max) {
        StagePlan<T> plan;
        plan.is_max = is_max;
        plan.rows = window_of<T>(pass);
        return plan;
    }
    const T* row_of(int64_t r) const noexcept { return plane_ + r * static_cast<int64_t>(pass_.inner) + left_; }
    // Whether the samples of a row of results hold a -0.0.
    bool negative_zero(int64_t y) noexcept {
        for (int64_t t = y; t < y + static_cast<int64_t>(pass_.size); ++t) {
            const int64_t r = source(pass_, t);
            if (r < 0) {
                if (pass_.cval == 0 && std::signbit(pass_.cval)) return true;
                continue;
            }
            int8_t& negative = negative_[static_cast<size_t>(r)];
            if (negative < 0) negative = simd::has_negative_zero(row_of(r), static_cast<size_t>(n_));
            if (negative) return true;
        }
        return false;
    }

    const Pass& pass_;
    Stage<T> stage_;
    int64_t left_, n_;
    const T* plane_ = nullptr;
    std::vector<int8_t> negative_;  // per source row; -1 is not known yet
    std::vector<T> zeros_;          // up to sample time_
    int64_t time_ = -1;
};

template<class T> void run_down(const Pass& pass, bool is_max, const T* in, T* out, int sign) {
    const int64_t width = static_cast<int64_t>(pass.inner), length = static_cast<int64_t>(pass.length), rows = static_cast<int64_t>(pass.outer) * length;
    const unsigned lanes = parallel::choose_lanes(elements(pass), 65536 / sizeof(T));
    // Strips of columns keep the rows that a window holds in the L2 cache.
    int64_t strip = std::max<int64_t>((int64_t{4} << 20) / static_cast<int64_t>((2 * pass.size + 16) * sizeof(T)), 512);
    if (rows < 2 * static_cast<int64_t>(lanes)) strip = std::min(strip, std::max<int64_t>(width * rows / (4 * static_cast<int64_t>(lanes)) + 1, 512));
    strip = (strip + 63) / 64 * 64;
    if (strip * 5 / 4 >= width) strip = width;
    const int64_t items = (width + strip - 1) / strip * rows, most = std::clamp<int64_t>((int64_t{1} << 20) / (strip * static_cast<int64_t>(sizeof(T))), 8, 64);
    const unsigned used = static_cast<unsigned>(std::min<int64_t>(lanes, items));
    parallel::Shares shares(static_cast<uint64_t>(items), used, 4 + 4 * pass.size);
    parallel::run_lanes(used, [&](unsigned lane) {
        std::unique_ptr<Down<T>> down;
        std::vector<T> results(sign ? static_cast<size_t>(strip) : 0);
        int64_t current = -1;
        uint64_t item = 0, end = 0;
        bool fresh = false;
        while (shares.next(lane, static_cast<uint64_t>(most), item, end, fresh))
            for (; item < end; ++item) {
                const int64_t left = static_cast<int64_t>(item) / rows * strip, row = static_cast<int64_t>(item) % rows, y = row % length, right = std::min(width, left + strip);
                if (left != current) down = std::make_unique<Down<T>>(pass, is_max, left, right), current = left, fresh = true;
                if (std::exchange(fresh, false) || y == 0) down->begin(in + (row - y) * width);
                T* const target = out + row * width + left;
                down->row(y, sign ? results.data() : target);
                if (sign) merge(sign, target, results.data(), right - left);
            }
    });
}

template<class T> void run_along(const Pass& pass, bool is_max, const T* in, T* out, int sign) {
    const int64_t channels = static_cast<int64_t>(pass.inner), length = static_cast<int64_t>(pass.length), rows = static_cast<int64_t>(pass.outer), width = length * channels;
    const unsigned lanes = parallel::choose_lanes(elements(pass), 65536 / sizeof(T));
    StagePlan<T> plan;
    plan.is_max = is_max;
    const bool groups = channels == 1 && length <= 4;  // short lines, many at a time
    int64_t strip = groups ? 1024 * length : width;
    if (groups) plan.group = window_of<T>(pass), plan.group_length = length;
    else plan.columns = window_of<T>(pass);
    if (!groups && rows < 2 * static_cast<int64_t>(lanes)) {
        strip = std::max({width * rows / (4 * static_cast<int64_t>(lanes)) + 1, 4 * static_cast<int64_t>(pass.size) * channels, int64_t{4096}});
        strip = (strip + 63) / 64 * 64;
        if (strip * 5 / 4 >= width) strip = width;
    }
    const int64_t all = groups ? rows * length : width, strips = (all + strip - 1) / strip, items = groups ? strips : strips * rows;
    const unsigned used = static_cast<unsigned>(std::min<int64_t>(lanes, items));
    parallel::Shares shares(static_cast<uint64_t>(items), used, 2);
    parallel::run_lanes(used, [&](unsigned lane) {
        std::unique_ptr<Stage<T>> stage;
        SignedZeros<T> zeros(pass);
        std::vector<T> results(sign ? static_cast<size_t>(strip) : 0);
        int64_t current = -1;
        uint64_t item = 0, end = 0;
        bool fresh = false;
        while (shares.next(lane, 1, item, end, fresh)) for (; item < end; ++item) {
            const int64_t r = static_cast<int64_t>(item) / strips, left = static_cast<int64_t>(item) % strips * strip, n = std::min(strip, all - left);
            const T* const x = in + r * width;
            T* const target = out + r * width + left;
            T* const made = sign ? results.data() : target;
            if (left != current) stage = std::make_unique<Stage<T>>(plan, 1, all, channels, left, left + n), current = left;
            stage->begin(x);
            stage->row(0, made);
            if (!simd::all_nonzero_numbers(made, static_cast<size_t>(n))) {
                if (groups) {
                    for (int64_t i = 0; i < n; i += length)
                        if (!simd::all_nonzero_numbers(made + i, static_cast<size_t>(length))) zeros.repair(x + left + i, 1, 0, length, made + i, 1);
                } else {
                    for (int64_t c = 0; c < channels; ++c) {
                        const int64_t first = (left - c + channels - 1) / channels, last = (left + n - c + channels - 1) / channels;
                        if (first < last) zeros.repair(x + c, channels, first, last, made + (first * channels + c - left), channels);
                    }
                }
            }
            if (sign) merge(sign, target, made, n);
        }
    });
}

template<class T> bool run(const Pass& pass, const T* in, T* out, int sign) {
    const bool is_max = pass.kind == SM_NDIMAGE_MAXIMUM, along = pass.inner < 8, constant = pass.mode == SM_NDIMAGE_CONSTANT;
    if (any_nan(in, elements(pass)) || (constant && std::isnan(pass.cval))) {
        // SciPy compares the constant in double.
        if (constant && !std::isnan(pass.cval) && static_cast<double>(static_cast<T>(pass.cval)) != pass.cval) return false;
        if (along) is_max ? follow_along<T, true>(pass, in, out, sign) : follow_along<T, false>(pass, in, out, sign);
        else is_max ? follow_down<T, true>(pass, in, out, sign) : follow_down<T, false>(pass, in, out, sign);
        return true;
    }
    if (constant && pass.cval != 0 && static_cast<T>(pass.cval) == 0) return false;  // it must not become a zero here
    along ? run_along(pass, is_max, in, out, sign) : run_down(pass, is_max, in, out, sign);
    return true;
}

} // namespace

bool run_cpu_minmax_exact(const Pass& pass, uint32_t dtype, const void* in, void* out, int sign) {
    if (pass.size < 2 || pass.size > 4096 || pass.length < 2 || pass.size > 2 * pass.length + 1) return false;
    if (dtype == SM_FLOAT64) return run(pass, static_cast<const double*>(in), static_cast<double*>(out), sign);
    if (dtype == SM_FLOAT32) return run(pass, static_cast<const float*>(in), static_cast<float*>(out), sign);
    return false;
}

} // namespace sm::detail::ndimage
