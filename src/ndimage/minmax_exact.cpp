// Minimum and maximum passes over floating-point arrays that hold NaNs or
// zeros of both signs, where a result depends on SciPy's order of comparisons.
//
// Without NaNs only the signs of zeros are in doubt: SciPy keeps the last of equal
// values, and so do the ordered kernels. Where a window holds a NaN, SciPy's queue
// of candidates is followed step by step: line by line around the NaNs if there
// are few of them, and for many lines at once (minmax_heads.hpp) otherwise.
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
uint64_t elements(const Pass& pass) noexcept { return pass.outer * pass.length * pass.inner; }

// Adds results to what is there, or subtracts them from it. The sum of two NaNs
// is the first operand, which is not the same one in both types of filters_cpu.cpp.
template<class T> void merge(int sign, T* __restrict to, const T* __restrict from, int64_t n) noexcept {
    if (sign < 0) for (int64_t i = 0; i < n; ++i) to[i] = to[i] - from[i];
    else if (sizeof(T) == 8) for (int64_t i = 0; i < n; ++i) to[i] = from[i] + to[i];
    else for (int64_t i = 0; i < n; ++i) to[i] = to[i] + from[i];
}

// How many NaNs there are; stops at the first unless they are `all` to be counted.
template<class T> uint64_t count_nans(const T* in, uint64_t n, bool all) {
    std::atomic<uint64_t> found{0};
    parallel::run_lanes(parallel::choose_lanes(n, (uint64_t{1} << 20) / sizeof(T)), [&, next = std::make_shared<std::atomic<uint64_t>>(0)](unsigned) {
        constexpr uint64_t block = 16384;
        while (all || !found.load(std::memory_order_relaxed)) {
            const uint64_t begin = next->fetch_add(block, std::memory_order_relaxed);
            if (begin >= n) return;
            const uint64_t end = std::min(begin + block, n);
            if (!simd::has_nan(in + begin, static_cast<size_t>(end - begin))) continue;
            uint32_t nans = 0;
            for (uint64_t i = begin; i < end; ++i) nans += in[i] != in[i];
            if (nans) found.fetch_add(nans, std::memory_order_relaxed);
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
            if (sign) merge(sign, target, made, count * width);
        }
    });
}

// Arrays without NaNs. Where there are some after all, results whose window holds one are
// to be replaced.
template<class T> void run_down(const Pass& pass, bool is_max, const T* in, T* out, int sign) {
    const int64_t width = static_cast<int64_t>(pass.inner), length = static_cast<int64_t>(pass.length), rows = static_cast<int64_t>(pass.outer) * length;
    const unsigned lanes = parallel::choose_lanes(elements(pass), 65536 / sizeof(T));
    // Strips of columns keep the rows that a window holds in the L2 cache.
    int64_t strip = std::max<int64_t>((int64_t{4} << 20) / static_cast<int64_t>((2 * pass.size + 16) * sizeof(T)), 512);
    if (rows < 2 * static_cast<int64_t>(lanes)) strip = std::min(strip, std::max<int64_t>(width * rows / (4 * static_cast<int64_t>(lanes)) + 1, 512));
    strip = (strip + 63) / 64 * 64;
    if (strip * 5 / 4 >= width) strip = width;
    StagePlan<T> plan;
    plan.is_max = is_max;
    plan.rows = window_of<T>(pass);
    const int64_t items = (width + strip - 1) / strip * rows, most = std::clamp<int64_t>((int64_t{1} << 20) / (strip * static_cast<int64_t>(sizeof(T))), 8, 64);
    const unsigned used = static_cast<unsigned>(std::min<int64_t>(lanes, items));
    parallel::Shares shares(static_cast<uint64_t>(items), used, 4 + 4 * pass.size);
    parallel::run_lanes(used, [&](unsigned lane) {
        std::unique_ptr<Stage<T>> stage;
        std::vector<T> results(sign ? static_cast<size_t>(strip) : 0);
        int64_t current = -1;
        uint64_t item = 0, end = 0;
        bool fresh = false;
        while (shares.next(lane, static_cast<uint64_t>(most), item, end, fresh))
            for (; item < end; ++item) {
                const int64_t left = static_cast<int64_t>(item) / rows * strip, row = static_cast<int64_t>(item) % rows, y = row % length, right = std::min(width, left + strip);
                if (left != current) {
                    stage = std::make_unique<Stage<T>>(plan, length, width, 1, left, right);
                    stage->keep_order();
                    current = left, fresh = true;
                }
                if (std::exchange(fresh, false) || y == 0) stage->begin(in + (row - y) * width);
                T* const target = out + row * width + left;
                stage->row(y, sign ? results.data() : target);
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
        std::vector<T> results(sign ? static_cast<size_t>(strip) : 0);
        int64_t current = -1;
        uint64_t item = 0, end = 0;
        bool fresh = false;
        while (shares.next(lane, 1, item, end, fresh)) for (; item < end; ++item) {
            const int64_t r = static_cast<int64_t>(item) / strips, left = static_cast<int64_t>(item) % strips * strip, n = std::min(strip, all - left);
            T* const target = out + r * width + left;
            T* const made = sign ? results.data() : target;
            if (left != current) {
                stage = std::make_unique<Stage<T>>(plan, 1, all, channels, left, left + n);
                stage->keep_order();
                current = left;
            }
            stage->begin(in + r * width);
            stage->row(0, made);
            if (sign) merge(sign, target, made, n);
        }
    });
}

// The results of one line that a NaN may affect, by SciPy's own steps. A queue of candidates
// without NaNs is that of the samples in the window, whatever came before: so it is enough to
// start `size` samples before a NaN. While one is in the queue, a sample that is as good as the
// head throws out better ones behind the NaN, and results are off until these would have left:
// at most 2 size - 2 samples after it. A longer gap to the next NaN allows a new start.
template<class T, bool Max> class Follower {
public:
    explicit Follower(const Pass& pass)
        : pass_(pass), size_(static_cast<int64_t>(pass.size)), before_(static_cast<int64_t>(pass.before)), length_(static_cast<int64_t>(pass.length)),
          samples_(length_ + size_ - 1), queue_(static_cast<size_t>(size_)) {}
    int64_t samples() const noexcept { return samples_; }
    // For the NaNs from extended sample `from` on, before sample `to`, that begin a stretch;
    // the stretches may end later. The line is in[0], in[stride], ..., and out likewise.
    void line(const T* in, T* out, int64_t stride, int64_t from, int64_t to) {
        in_ = in, stride_ = stride;
        int64_t nan = from;
        if (from > 0) {  // one that has begun before is not ours
            int64_t last = previous_nan(from, std::max<int64_t>(from - 2 * size_, 0));
            while (last >= 0) {
                nan = next_nan(last + 1, std::min(last + 2 * size_ + 1, samples_));
                if (nan == std::min(last + 2 * size_ + 1, samples_)) break;
                last = nan;
            }
        }
        for (nan = next_nan(nan, to); nan < to; nan = next_nan(nan, to)) {
            int64_t last = nan;
            for (;;) {
                const int64_t limit = std::min(last + 2 * size_ + 1, samples_), next = next_nan(last + 1, limit);
                if (next == limit) break;
                last = next;
            }
            follow(std::max<int64_t>(nan - size_, 0), std::max(nan, size_ - 1), std::min(last + 2 * size_ - 1, samples_), out);
            nan = last + 1;
        }
    }

private:
    struct Candidate {
        double value;
        int64_t death;
    };
    bool is_nan(int64_t t) const noexcept { return std::isnan(sample(t)); }
    double sample(int64_t t) const noexcept {
        int64_t position = t - before_;
        if (position < 0 || position >= length_) position = extend(position, length_, pass_.mode);
        return position < 0 ? pass_.cval : static_cast<double>(in_[position * stride_]);
    }
    // The first sample from t on that is a NaN, or `end`.
    int64_t next_nan(int64_t t, int64_t end) const noexcept {
        for (; t < end; ++t) {
            const int64_t position = t - before_, some = 64 / stride_;
            if (position >= 0 && some > 0 && t + some <= end && position + some <= length_ && !simd::has_nan(in_ + position * stride_, static_cast<size_t>((some - 1) * stride_ + 1))) t += some - 1;
            else if (is_nan(t)) return t;
        }
        return end;
    }
    // The last one before t, not before `begin`, or -1.
    int64_t previous_nan(int64_t t, int64_t begin) const noexcept {
        while (--t >= begin) if (is_nan(t)) return t;
        return -1;
    }
    static bool as_good(double a, double b) noexcept { return Max ? a >= b : a <= b; }
    void follow(int64_t from, int64_t write, int64_t end, T* out) noexcept {
        Candidate *const first = queue_.data(), *const past = first + size_, *head = first, *tail = first;
        *head = {sample(from), from + size_};
        if (from >= write) out[(from - size_ + 1) * stride_] = static_cast<T>(head->value);
        for (int64_t t = from + 1; t < end; ++t) {
            const double value = sample(t);
            if (head->death == t && ++head == past) head = first;
            if (as_good(value, head->value)) {
                tail = head;
            } else {
                while (as_good(value, tail->value)) {
                    if (tail == first) tail = past;
                    --tail;
                }
                if (++tail == past) tail = first;
            }
            *tail = {value, t + size_};
            if (t >= write) out[(t - size_ + 1) * stride_] = static_cast<T>(head->value);
        }
    }

    const Pass& pass_;
    int64_t size_, before_, length_, samples_;  // samples of an extended line
    std::vector<Candidate> queue_;
    const T* in_ = nullptr;
    int64_t stride_ = 1;
};

template<class T, bool Max> void follow_lines(const Pass& pass, const T* in, T* out) {
    const int64_t stride = static_cast<int64_t>(pass.inner), length = static_cast<int64_t>(pass.length), lines = static_cast<int64_t>(pass.outer) * stride;
    const int64_t samples = length + static_cast<int64_t>(pass.size) - 1, part = std::max<int64_t>(16384, 4 * static_cast<int64_t>(pass.size));
    const int64_t parts = std::max<int64_t>(1, samples / part), items = lines * parts;  // the last part takes the rest
    const unsigned used = static_cast<unsigned>(std::min<int64_t>(parallel::choose_lanes(elements(pass), 65536 / sizeof(T)), items));
    parallel::Shares shares(static_cast<uint64_t>(items), used, 2);
    parallel::run_lanes(used, [&](unsigned lane) {
        Follower<T, Max> follower(pass);
        const bool every = pass.mode == SM_NDIMAGE_CONSTANT && std::isnan(pass.cval);
        uint64_t item = 0, end = 0;
        bool fresh = false;
        while (shares.next(lane, 1, item, end, fresh)) for (; item < end; ++item) {
            const int64_t line = static_cast<int64_t>(item) / parts, k = static_cast<int64_t>(item) % parts;
            const int64_t first = line / stride * length * stride + line % stride;
            if (parts == 1 && stride == 1 && !every && !simd::has_nan(in + first, static_cast<size_t>(length))) continue;
            follower.line(in + first, out + first, stride, k * part, k + 1 == parts ? samples : (k + 1) * part);
        }
    });
}

// Whether to go line by line: how long that takes on so many lanes, and how long it takes many
// lines at once, in nanoseconds. NaNs in one cluster are taken for spread out ones.
bool few_nans(const Pass& pass, uint64_t nans, size_t width) {
    const double size = static_cast<double>(pass.size), length = static_cast<double>(pass.length), lines = static_cast<double>(pass.outer * pass.inner);
    const double count = static_cast<double>(elements(pass)), lanes = parallel::choose_lanes(elements(pass), 65536 / width);
    const double ends = pass.mode == SM_NDIMAGE_CONSTANT && std::isnan(pass.cval) ? 5.0 * size * lines : 0.0;
    const double covered = std::min(1.0, (3.0 * size * static_cast<double>(nans) + ends) / count);
    const double looked = pass.inner == 1 ? 0.15 : 0.15 * static_cast<double>(pass.inner);
    const double line = count * (7.0 * covered + looked) / std::min(lanes, covered > 0.5 ? lines : lanes);
    const double together = 128.0 / static_cast<double>(width), groups = std::ceil(lines / together);
    return line < 34.0 * length * std::ceil(groups / lanes);
}

template<class T> bool run(const Pass& pass, const T* in, T* out, int sign) {
    const bool is_max = pass.kind == SM_NDIMAGE_MAXIMUM, along = pass.inner < 8, narrow = pass.inner <= 64, constant = pass.mode == SM_NDIMAGE_CONSTANT;
    const uint64_t nans = count_nans(in, elements(pass), narrow);
    if (nans || (constant && std::isnan(pass.cval))) {
        // SciPy compares the constant in double.
        if (constant && !std::isnan(pass.cval) && static_cast<double>(static_cast<T>(pass.cval)) != pass.cval) return false;
        if (narrow && few_nans(pass, nans, sizeof(T))) {
            std::unique_ptr<T[]> results(sign ? new T[elements(pass)] : nullptr);
            T* const made = sign ? results.get() : out;
            along ? run_along(pass, is_max, in, made, 0) : run_down(pass, is_max, in, made, 0);
            is_max ? follow_lines<T, true>(pass, in, made) : follow_lines<T, false>(pass, in, made);
            if (sign) parallel::parallel_for(elements(pass), 65536, [&](unsigned, uint64_t begin, uint64_t end) {
                merge(sign, out + begin, made + begin, static_cast<int64_t>(end - begin));
            });
        } else if (along) is_max ? follow_along<T, true>(pass, in, out, sign) : follow_along<T, false>(pass, in, out, sign);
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
