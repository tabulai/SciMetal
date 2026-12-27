#pragma once
// A rectangular minimum or maximum filter as a source of rows, computed in
// the array's own type. Stages chain: the rows of one are the input of the
// next, made as they are needed, so that the intermediate arrays of an opening
// never leave the L2 cache.
#include "extreme_kernels.hpp"
#include "filters.hpp"

#include <algorithm>
#include <memory>
#include <vector>

namespace sm::detail::ndimage::extreme {

template<class T> struct Window {
    int64_t size = 1, before = 0;  // positions p - before .. p - before + size - 1
    uint32_t mode = SM_NDIMAGE_REFLECT;
    T fill{};
};

template<class T> struct StagePlan {
    bool is_max = false;
    Window<T> rows, columns;
};

// Uninitialized storage that is kept between uses.
template<class T> class Scratch {
public:
    T* reserve(size_t n) {
        if (n > size_) {
            data_.reset(new T[n]);
            size_ = n;
        }
        return data_.get();
    }
    T* get() const noexcept { return data_.get(); }

private:
    std::unique_ptr<T[]> data_;
    size_t size_ = 0;
};

// The largest extreme of `size` neighbours in few steps: each step joins up to
// eight runs of the length reached so far, at the given distances.
struct RunStep {
    int count = 1;
    int64_t length = 1;  // after the step
    std::array<int64_t, max_inputs> shifts{};
};
inline std::vector<RunStep> plan_runs(int64_t size) {
    // A step of n inputs costs about n loads. Try every number for the last step.
    const auto cost = [](const auto& self, int64_t length) -> std::pair<double, int> {
        if (length <= 1) return {0.0, 1};
        std::pair<double, int> best{1e30, 2};
        for (int n = 2; n <= max_inputs; ++n) {
            const int64_t before = (length + n - 1) / n;
            if (before >= length) continue;
            const double total = n / 3.0 + 0.45 + self(self, before).first;
            if (total < best.first) best = {total, n};
            if (before == 1) break;
        }
        return best;
    };
    std::vector<RunStep> steps;
    for (int64_t length = size; length > 1;) {
        RunStep step;
        step.count = cost(cost, length).second;
        step.length = length;
        const int64_t before = (length + step.count - 1) / step.count;
        for (int i = 0; i < step.count; ++i) step.shifts[static_cast<size_t>(i)] = std::min(i * before, length - before);
        steps.push_back(step);
        length = before;
    }
    std::reverse(steps.begin(), steps.end());
    return steps;
}

template<class T> class Stage {
public:
    // Columns [left, right) of a height x width array. `below` makes the
    // input rows; without it they come from the array given to begin().
    Stage(const StagePlan<T>& plan, int64_t height, int64_t width, int64_t left, int64_t right)
        : plan_(plan), height_(height), width_(width), left_(left), right_(right), steps_(plan_runs(plan.columns.size)) {
        // The input columns needed: those of the window, and those the
        // boundary mode repeats beyond the ends of the row.
        const Window<T>& w = plan.columns;
        first_ = left - w.before;
        const int64_t last = right - w.before + w.size - 1;
        input_left_ = std::max<int64_t>(first_, 0);
        input_right_ = std::min(last, width);
        const auto include = [&](int64_t from, int64_t to) {
            for (int64_t c = from; c < to; ++c) {
                const int64_t source = extend(c, width, w.mode);
                if (source < 0) continue;
                input_left_ = std::min(input_left_, source);
                input_right_ = std::max(input_right_, source + 1);
            }
        };
        // An extension repeats itself after two lengths at most.
        include(std::max(first_, -2 * width), std::min<int64_t>(0, last));
        include(std::max(width, first_), std::min(last, 3 * width));
        base_ = std::min(input_left_, first_);
        const size_t count = static_cast<size_t>(input_right_ - input_left_);
        pitch_ = (count * sizeof(T) + 127) / 128 * 128 / sizeof(T) + 64 / sizeof(T);
        if (w.size > 1) {
            extended_.reserve(static_cast<size_t>(std::max(input_right_, last) - base_));
            const size_t runs = static_cast<size_t>(right - left + w.size);
            if (steps_.size() > 1) runs_[0].reserve(runs);
            if (steps_.size() > 2) runs_[1].reserve(runs);
        }
        if (plan.rows.size > 1 && plan.rows.mode == SM_NDIMAGE_CONSTANT)
            std::fill_n(constant_.reserve(count), count, plan.rows.fill);
        if (by_blocks()) {
            suffixes_.reserve(pitch_ * static_cast<size_t>(plan.rows.size));
            carry_.reserve(pitch_);
        }
    }
    int64_t input_left() const noexcept { return input_left_; }
    int64_t input_right() const noexcept { return input_right_; }

    void connect(Stage* below) {
        below_ = below;
        if (!below) return;
        tags_.assign(static_cast<size_t>(std::min(plan_.rows.size, height_)) + 2, -1);
        stamps_.assign(tags_.size(), 0);
        ring_.reserve(pitch_ * tags_.size());
    }
    // Starts on a new array.
    void begin(const T* input) {
        input_ = input;
        next_row_ = -1;
        std::fill(tags_.begin(), tags_.end(), -1);
        if (below_) below_->begin(input);
    }

    // Writes output row r. Consecutive rows are cheap; others start afresh.
    void row(int64_t r, T* out) {
        if (plan_.is_max) row_of<Kernels<T, true>>(r, out);
        else row_of<Kernels<T, false>>(r, out);
    }

private:
    bool by_blocks() const noexcept { return plan_.rows.size > max_inputs; }
    T* suffix(int64_t i) const noexcept { return suffixes_.get() + static_cast<size_t>(i) * pitch_; }

    template<class K> void row_of(int64_t r, T* out) {
        const size_t count = static_cast<size_t>(input_right_ - input_left_);
        const bool sideways = plan_.columns.size > 1;
        T* const down = sideways ? extended_.get() + (input_left_ - base_) : out;
        const int64_t top = r - plan_.rows.before, size = plan_.rows.size;
        if (size == 1) {
            std::memcpy(down, input_row(top), count * sizeof(T));
        } else if (by_blocks()) {
            blocks<K>(r, top, down, count);
        } else {
            if (r != next_row_) gather(top, size);
            const T* rows[max_inputs];
            for (int64_t i = 0; i < size; ++i) rows[i] = input_row(top + i);
            K::reduces[static_cast<size_t>(size)](rows, down, count);
        }
        next_row_ = r + 1;
        if (sideways) across<K>(out);
    }

    // van Herk and Gil-Werman: a window of `size` rows is the end of one block
    // of rows and the beginning of the next. Running extremes of both take
    // three operations per result, whatever the size.
    template<class K> void blocks(int64_t r, int64_t top, T* out, size_t n) {
        const int64_t size = plan_.rows.size;
        if (r != next_row_ || top == block_ + size) {
            if (r != next_row_) gather(top, size);
            block_ = top;
            std::memcpy(suffix(size - 1), input_row(top + size - 1), n * sizeof(T));
            for (int64_t i = size - 2; i >= 0; --i) {
                const T* two[2] = {input_row(top + i), suffix(i + 1)};
                K::reduces[2](two, i ? suffix(i) : out, n);
            }
            return;
        }
        const int64_t i = top - block_;
        const T* row = input_row(block_ + size + i - 1);
        if (i == 1) {
            const T* two[2] = {row, suffix(1)};
            K::reduces[2](two, out, n);
            std::memcpy(carry_.get(), row, n * sizeof(T));
        } else {
            K::advance(carry_.get(), row, suffix(i), carry_.get(), out, n);
        }
    }

    // Extends the row past its ends, then joins ever longer runs.
    template<class K> void across(T* out) {
        const Window<T>& w = plan_.columns;
        T* const at = extended_.get() - base_;
        const int64_t last = right_ - w.before + w.size - 1;
        const auto fill = [&](int64_t c) {
            const int64_t source = extend(c, width_, w.mode);
            at[c] = source < 0 ? w.fill : at[source];
        };
        for (int64_t c = first_; c < std::min<int64_t>(0, last); ++c) fill(c);
        for (int64_t c = std::max(width_, first_); c < last; ++c) fill(c);
        const T* from = at + first_;
        for (size_t s = 0; s < steps_.size(); ++s) {
            const RunStep& step = steps_[s];
            const T* runs[max_inputs];
            for (int i = 0; i < step.count; ++i) runs[i] = from + step.shifts[static_cast<size_t>(i)];
            T* const to = s + 1 == steps_.size() ? out : runs_[s % 2].get();
            K::reduces[static_cast<size_t>(step.count)](runs, to, static_cast<size_t>(right_ - left_ + w.size - step.length));
            from = to;
        }
    }

    // The input row at position t, which the boundary mode may move; columns from input_left().
    const T* input_row(int64_t t) {
        if (t < 0 || t >= height_) {
            t = extend(t, height_, plan_.rows.mode);
            if (t < 0) return constant_.get();
        }
        if (!below_) return input_ + t * width_ + input_left_;
        ++clock_;
        size_t oldest = 0;
        for (size_t k = 0; k < tags_.size(); ++k) {
            if (tags_[k] == t) {
                stamps_[k] = clock_;
                return ring_.get() + k * pitch_;
            }
            if (stamps_[k] < stamps_[oldest]) oldest = k;
        }
        T* const row = ring_.get() + oldest * pitch_;
        tags_[oldest] = t;
        stamps_[oldest] = clock_;
        below_->row(t, row);
        return row;
    }
    // Has the rows of a window made in ascending order, which is the cheap one
    // for the stage below. (With wrap, the window's own order is.)
    void gather(int64_t top, int64_t size) {
        if (!below_ || plan_.rows.mode == SM_NDIMAGE_WRAP) return;
        order_.clear();
        for (int64_t t = top; t < top + size; ++t) {
            const int64_t source = t >= 0 && t < height_ ? t : extend(t, height_, plan_.rows.mode);
            if (source >= 0) order_.push_back(source);
        }
        std::sort(order_.begin(), order_.end());
        order_.erase(std::unique(order_.begin(), order_.end()), order_.end());
        for (int64_t source : order_) input_row(source);
    }

    StagePlan<T> plan_;
    int64_t height_, width_, left_, right_;
    int64_t first_ = 0;                           // leftmost column of any window
    int64_t input_left_ = 0, input_right_ = 0;    // columns read
    int64_t base_ = 0;                            // column of extended_[0]
    std::vector<RunStep> steps_;
    size_t pitch_ = 0;                            // between stored input rows
    Scratch<T> extended_, runs_[2], constant_, suffixes_, carry_, ring_;
    std::vector<int64_t> tags_, order_;
    std::vector<uint64_t> stamps_;
    uint64_t clock_ = 0;
    Stage* below_ = nullptr;
    const T* input_ = nullptr;
    int64_t next_row_ = -1, block_ = 0;
};

} // namespace sm::detail::ndimage::extreme
