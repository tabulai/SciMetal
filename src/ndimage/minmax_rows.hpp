#pragma once
// A rectangular minimum or maximum filter as a source of rows, computed in
// the array's own type. Stages chain: the rows of one are the input of the
// next, made as they are needed, so that the intermediate arrays of an opening
// never leave the L2 cache.
//
// A NaN in the window makes a result NaN here, until expect_nans(): from then on every
// pass gives the NaN a window begins with and ignores all others, as the GPU's kernels do.
// Zeros come out with either sign, until keep_order(): then with SciPy's, that of the
// last zero in the window, as long as there is no NaN.
#include "core/lane_memory.hpp"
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
    // Last, a window over each group of 2 to 4 neighbouring samples: an axis
    // too short to be a row, such as the colours of an image.
    Window<T> group;
    int64_t group_length = 1;
};

template<class T> using Scratch = cpu::LaneArray<T>;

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
    // Columns [left, right) of a height x width array whose rows hold pixels
    // of `channels` samples each. `below` makes the input rows; without it they
    // come from the array given to begin().
    Stage(const StagePlan<T>& plan, int64_t height, int64_t width, int64_t channels, int64_t left, int64_t right)
        : plan_(plan), height_(height), width_(width), channels_(channels), left_(left), right_(right),
          steps_(plan_runs(plan.columns.size)) {
        // The input columns needed: those of the window, and those the
        // boundary mode repeats beyond the ends of the row.
        const Window<T>& w = plan.columns;
        first_ = left - w.before * channels;
        last_ = right + (w.size - 1 - w.before) * channels;
        input_left_ = std::max<int64_t>(first_, 0);
        input_right_ = std::min(last_, width);
        const auto include = [&](int64_t from, int64_t to, std::vector<int64_t>& sources) {
            for (int64_t c = from; c < to; ++c) {
                int64_t pixel = c / channels, channel = c % channels;
                if (channel < 0) --pixel, channel += channels;
                pixel = extend(pixel, width / channels, w.mode);
                sources.push_back(pixel < 0 ? -1 : pixel * channels + channel);
                if (pixel < 0) continue;
                input_left_ = std::min(input_left_, sources.back());
                input_right_ = std::max(input_right_, sources.back() + 1);
            }
        };
        include(first_, std::min<int64_t>(0, last_), before_);
        include(std::max(width, first_), last_, after_);
        base_ = std::min(input_left_, first_);
        const size_t count = static_cast<size_t>(input_right_ - input_left_);
        pitch_ = (count * sizeof(T) + 127) / 128 * 128 / sizeof(T) + 64 / sizeof(T);
        if (w.size > 1) {
            extended_.reserve(static_cast<size_t>(std::max(input_right_, last_) - base_));
            const size_t runs = static_cast<size_t>(last_ - first_);
            if (steps_.size() > 1) runs_[0].reserve(runs);
            if (steps_.size() > 2) runs_[1].reserve(runs);
        } else {
            extended_.reserve(count);
        }
        if (plan.rows.size > 1 && plan.rows.mode == SM_NDIMAGE_CONSTANT)
            std::fill_n(constant_.reserve(count), count, plan.rows.fill);
        for (int64_t j = 0; j < plan.group_length; ++j) {
            members_[j] = 0;
            extra_[j] = plan.is_max ? Kernels<T, true>::neutral() : Kernels<T, false>::neutral();
            for (int64_t i = 0; i < plan.group.size; ++i) {
                const int64_t k = j - plan.group.before + i;
                const int64_t source = k >= 0 && k < plan.group_length ? k : extend(k, plan.group_length, plan.group.mode);
                if (i == 0) leader_[j] = static_cast<int8_t>(source);
                if (source < 0) extra_[j] = plan.group.fill;
                else members_[j] |= static_cast<uint8_t>(1 << source);
                // The members by their last places in the window, the first of them repeated.
                const int8_t member = static_cast<int8_t>(source < 0 ? plan.group_length : source);
                int8_t* const order = order_of_[j];
                if (i == 0) std::fill_n(order, 5, member);
                int64_t from = plan.group_length;
                while (from > 0 && order[from] != member) --from;
                std::copy(order + from + 1, order + plan.group_length + 1, order + from);
                order[plan.group_length] = member;
            }
        }
        if (by_blocks()) {
            suffixes_.reserve(pitch_ * static_cast<size_t>(plan.rows.size));
            carry_.reserve(pitch_);
        }
    }
    int64_t input_left() const noexcept { return input_left_; }
    int64_t input_right() const noexcept { return input_right_; }

    void connect(Stage* below) {
        below_ = below;
        if (below) hold_rows();
    }
    // To be followed by begin().
    void expect_nans() {
        nans_ = true;
        if (plan_.rows.size > 1) {
            hold_rows();
            nan_rows_.assign(tags_.size(), 0);
            raw_.reserve(pitch_ * tags_.size());
        }
        if (plan_.columns.size > 1) raw_line_.reserve(static_cast<size_t>(last_ - first_));
        if (plan_.group.size > 1) raw_group_.reserve(static_cast<size_t>(right_ - left_));
        if (below_) below_->expect_nans();
    }
    // To be followed by begin().
    void keep_order() {
        ordered_ = true;
        if (below_) below_->keep_order();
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
        if constexpr (std::is_floating_point_v<T>)
            if (ordered_) return plan_.is_max ? whole_row<Kernels<T, true, true>>(r, out) : whole_row<Kernels<T, false, true>>(r, out);
        if (plan_.is_max) whole_row<Kernels<T, true>>(r, out);
        else whole_row<Kernels<T, false>>(r, out);
    }

    // Writes output row r with optional fused tophat combine (store_mode: 0=store, 1=v-orig, 2=orig-v),
    // returning true when every stored floating-point output is guaranteed to be a nonzero number.
    // Falls back to non-fused path and sets *checked=false when not applicable.
    bool row_fused(int64_t r, int store_mode, const T* orig, T* out, bool& checked, bool stream = false) {
        const bool fast_horiz = plan_.columns.size <= 15 || sizeof(T) == 8;
        const bool can_fuse = !nans_ && plan_.group.size < 2 && channels_ == 1 && plan_.columns.size <= 512 &&
                              (fast_horiz || store_mode != 0);
        if (!can_fuse) {
            checked = false;
            if (store_mode == 0) {
                row(r, out);
                return false;
            }
            return false;
        }
        checked = true;
        auto dispatch_mode = [&]<class K>() __attribute__((always_inline)) -> bool {
            if (stream) {
                if (store_mode == 0) return row_of_fused<K, 0, true>(r, orig, out);
                if (store_mode == 1) return row_of_fused<K, 1, true>(r, orig, out);
                return row_of_fused<K, 2, true>(r, orig, out);
            }
            if (store_mode == 0) return row_of_fused<K, 0, false>(r, orig, out);
            if (store_mode == 1) return row_of_fused<K, 1, false>(r, orig, out);
            return row_of_fused<K, 2, false>(r, orig, out);
        };
        if constexpr (std::is_floating_point_v<T>)
            if (ordered_) return plan_.is_max ? dispatch_mode.template operator()<Kernels<T, true, true>>()
                                              : dispatch_mode.template operator()<Kernels<T, false, true>>();
        return plan_.is_max ? dispatch_mode.template operator()<Kernels<T, true>>()
                            : dispatch_mode.template operator()<Kernels<T, false>>();
    }

private:
    template<class K> void whole_row(int64_t r, T* out) {
        row_of<K>(r, out);
        const size_t n = static_cast<size_t>(right_ - left_);
        if constexpr (K::ordered) {
            if (plan_.group.size < 2) return;
            if (plan_.group_length == 2) K::template mix_in_order<2>(out, n, order_of_, plan_.group.fill);
            else if (plan_.group_length == 3) K::template mix_in_order<3>(out, n, order_of_, plan_.group.fill);
            else if (plan_.group_length == 4) K::template mix_in_order<4>(out, n, order_of_, plan_.group.fill);
            return;
        }
        const bool nans = nans_ && plan_.group.size > 1 && take_nans<K>(out, raw_group_.get(), n);
        if (plan_.group_length == 2) K::template mix<2>(out, n, members_, extra_);
        else if (plan_.group_length == 3) K::template mix<3>(out, n, members_, extra_);
        else if (plan_.group_length == 4) K::template mix<4>(out, n, members_, extra_);
        if (!nans) return;
        const size_t length = static_cast<size_t>(plan_.group_length);
        for (size_t x = 0; x < n; ++x) {
            const int leader = leader_[x % length];
            if (leader < 0) continue;
            const T first = raw_group_[x - x % length + static_cast<size_t>(leader)];
            if (first != first) out[x] = first + first;
        }
    }
    // Moves the NaNs of a row out of the way, if it has any.
    template<class K> static bool take_nans(T* row, T* raw, size_t n) {
        if constexpr (std::is_floating_point_v<T>) {
            if (!simd::has_nan(row, n)) return false;
            std::memcpy(raw, row, n * sizeof(T));
            simd::replace_nans(row, n, K::neutral());
            return true;
        } else return false;
    }
    void hold_rows() {
        if (!tags_.empty()) return;
        tags_.assign(static_cast<size_t>(std::min(plan_.rows.size, height_)) + 2, -1);
        stamps_.assign(tags_.size(), 0);
        ring_.reserve(pitch_ * tags_.size());
    }
    bool by_blocks() const noexcept { return plan_.rows.size > max_inputs; }
    T* suffix(int64_t i) const noexcept { return suffixes_.get() + static_cast<size_t>(i) * pitch_; }

    template<class K> void row_of(int64_t r, T* out) {
        const size_t count = static_cast<size_t>(input_right_ - input_left_);
        const bool sideways = plan_.columns.size > 1;
        T* const down = sideways ? extended_.get() + (input_left_ - base_) : out;
        const int64_t top = r - plan_.rows.before, size = plan_.rows.size;
        if (size == 1) {
            const T* const row = input_row(top);
            next_row_ = r + 1;
            if (sideways && !nans_ && across_in_place<K>(row - input_left_, out)) return;
            std::memcpy(down, row, count * sizeof(T));
        } else if (by_blocks()) {
            blocks<K>(r, top, down, count);
        } else {
            if (r != next_row_) gather(top, size);
            const T* rows[max_inputs];
            for (int64_t i = 0; i < size; ++i) rows[i] = input_row(top + i);
            K::reduces[static_cast<size_t>(size)](rows, down, count);
        }
        if constexpr (std::is_floating_point_v<T>)
            if (nans_ && size > 1) put_nans_of(top, down, count);
        next_row_ = r + 1;
        if (sideways) across<K>(out);
    }

    template<class K, int StoreMode, bool Stream = false> bool row_of_fused(int64_t r, const T* orig, T* out) {
        const size_t count = static_cast<size_t>(input_right_ - input_left_);
        const size_t out_n = static_cast<size_t>(right_ - left_);
        const bool sideways = plan_.columns.size > 1;
        T* const down = (sideways || StoreMode != 0) ? extended_.get() + (input_left_ - base_) : out;
        const int64_t top = r - plan_.rows.before, size = plan_.rows.size;
        if (size == 1) {
            const T* const row = input_row(top);
            next_row_ = r + 1;
            if (sideways) {
                bool ok = true;
                if (across_in_place_fused<K, StoreMode, Stream>(row - input_left_, orig, out, ok)) return ok;
                std::memcpy(down, row, count * sizeof(T));
                return across_fused<K, StoreMode, Stream>(orig, out);
            }
            return K::template slide_horizontal<StoreMode, Stream>(row, orig, out, out_n, 1);
        }
        if (by_blocks()) {
            blocks<K>(r, top, down, count);
        } else {
            if (r != next_row_) gather(top, size);
            const T* rows[max_inputs];
            for (int64_t i = 0; i < size; ++i) rows[i] = input_row(top + i);
            K::reduces[static_cast<size_t>(size)](rows, down, count);
        }
        next_row_ = r + 1;
        if (sideways) return across_fused<K, StoreMode, Stream>(orig, out);
        if constexpr (StoreMode != 0) return K::template slide_horizontal<StoreMode, Stream>(down, orig, out, out_n, 1);
        if constexpr (std::is_floating_point_v<T>) return simd::all_nonzero_numbers(out, out_n);
        return true;
    }

    template<class K, int StoreMode, bool Stream = false> bool across_fused(const T* orig, T* out) {
        T* const at = extended_.get() - base_;
        extend_row(at, at, first_, last_);
        return K::template slide_horizontal<StoreMode, Stream>(at + first_, orig, out, static_cast<size_t>(right_ - left_),
                                                               plan_.columns.size);
    }

    template<class K, int StoreMode, bool Stream = false> bool across_in_place_fused(const T* row, const T* orig, T* out, bool& all_nonzero) {
        const int64_t csize = plan_.columns.size;
        const int64_t span = csize - 1;
        const int64_t out_n = right_ - left_;
        const int64_t from = std::max<int64_t>(0, -first_);
        const int64_t to = std::min(out_n, width_ - span - first_);
        if (to - from < 128) return false;
        T* const at = extended_.get() - base_;
        bool ok = true;
        if (from > 0) {
            extend_row(row, at, first_, first_ + from + span);
            std::copy(row, row + first_ + from + span, at);
            ok &= K::template slide_horizontal<StoreMode, false>(at + first_, orig, out, static_cast<size_t>(from), csize);
        }
        ok &= K::template slide_horizontal<StoreMode, Stream>(row + first_ + from, orig ? orig + from : nullptr, out + from,
                                                              static_cast<size_t>(to - from), csize);
        if (to < out_n) {
            extend_row(row, at, first_ + to, last_);
            std::copy(row + first_ + to, row + width_, at + first_ + to);
            ok &= K::template slide_horizontal<StoreMode, false>(at + first_ + to, orig ? orig + to : nullptr, out + to,
                                                                 static_cast<size_t>(out_n - to), csize);
        }
        all_nonzero = ok;
        return true;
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
            // The rows that windows begin with are needed again: let the ring drop them in that order.
            for (int64_t i = 0; nans_ && i < size; ++i) input_row(top + i);
            return;
        }
        const int64_t i = top - block_;
        const T* row = input_row(block_ + size + i - 1);
        if (i == 1) {
            const T* two[2] = {K::ordered ? suffix(1) : row, K::ordered ? row : suffix(1)};
            K::reduces[2](two, out, n);
            std::memcpy(carry_.get(), row, n * sizeof(T));
        } else {
            K::advance(carry_.get(), row, suffix(i), carry_.get(), out, n);
        }
    }

    // Extends the row past its ends, then joins ever longer runs.
    template<class K> void across(T* out) {
        T* const at = extended_.get() - base_;
        extend_row(at, at, first_, last_);
        const bool nans = nans_ && take_nans<K>(at + first_, raw_line_.get(), static_cast<size_t>(last_ - first_));
        if (channels_ == 1 && plan_.columns.size >= 2 && (plan_.columns.size <= 15 || (sizeof(T) == 8 && plan_.columns.size <= 512))) {
            K::template slide_horizontal<-1>(at + first_, nullptr, out, static_cast<size_t>(right_ - left_), plan_.columns.size);
        } else {
            join_runs<K>(0, at + first_, out);
        }
        if constexpr (std::is_floating_point_v<T>)
            if (nans) simd::put_nans(raw_line_.get(), out, static_cast<size_t>(right_ - left_));
    }
    // The same without copying the row: only the first runs near its ends need extended copies.
    template<class K> bool across_in_place(const T* row, T* out) {
        const RunStep& step = steps_[0];
        const int64_t span = (step.length - 1) * channels_;  // from the first to the last sample of a run
        const int64_t runs = last_ - span - first_;          // run x starts at column first_ + x
        const int64_t from = std::max<int64_t>(0, -first_), to = std::min(runs, width_ - span - first_);
        if (to - from < 256) return false;
        T* const store = steps_.size() == 1 ? out : runs_[0].get();
        const auto piece = [&](const T* samples, int64_t begin, int64_t end) {
            const T* inputs[max_inputs];
            for (int i = 0; i < step.count; ++i) inputs[i] = samples + first_ + begin + step.shifts[static_cast<size_t>(i)] * channels_;
            K::reduces[static_cast<size_t>(step.count)](inputs, store + begin, static_cast<size_t>(end - begin));
        };
        T* const at = extended_.get() - base_;
        if (from > 0) {
            extend_row(row, at, first_, first_ + from + span);
            std::copy(row, row + first_ + from + span, at);
            piece(at, 0, from);
        }
        piece(row, from, to);
        if (to < runs) {
            extend_row(row, at, first_ + to, last_);
            std::copy(row + first_ + to, row + width_, at + first_ + to);
            piece(at, to, runs);
        }
        if (steps_.size() > 1) join_runs<K>(1, store, out);
        return true;
    }
    // Writes the columns of [from, to) that lie outside the row.
    void extend_row(const T* row, T* at, int64_t from, int64_t to) const {
        const T fill = plan_.columns.fill;
        for (int64_t c = std::max(from, first_); c < std::min<int64_t>(0, to); ++c) {
            const int64_t source = before_[static_cast<size_t>(c - first_)];
            at[c] = source < 0 ? fill : row[source];
        }
        const int64_t start = std::max(width_, first_);
        for (int64_t c = std::max(from, start); c < to; ++c) {
            const int64_t source = after_[static_cast<size_t>(c - start)];
            at[c] = source < 0 ? fill : row[source];
        }
    }
    template<class K> void join_runs(size_t s, const T* from, T* out) {
        for (; s < steps_.size(); ++s) {
            const RunStep& step = steps_[s];
            const T* runs[max_inputs];
            for (int i = 0; i < step.count; ++i) runs[i] = from + step.shifts[static_cast<size_t>(i)] * channels_;
            T* const to = s + 1 == steps_.size() ? out : runs_[s % 2].get();
            K::reduces[static_cast<size_t>(step.count)](runs, to, static_cast<size_t>(last_ - first_ - (step.length - 1) * channels_));
            from = to;
        }
    }

    // The input row at position t, which the boundary mode may move; columns from input_left().
    const T* input_row(int64_t t) {
        if (t < 0 || t >= height_) {
            t = extend(t, height_, plan_.rows.mode);
            if (t < 0) return constant_.get();
        }
        if (!below_ && !(nans_ && plan_.rows.size > 1)) return input_ + t * width_ + input_left_;
        return ring_.get() + held_row(t) * pitch_;
    }
    // Where the ring holds input row t; makes it if it does not. The ring drops the row that was
    // asked for longest ago, not counting a mere look at one.
    size_t held_row(int64_t t, bool look = false) {
        ++clock_;
        size_t oldest = 0;
        for (size_t k = 0; k < tags_.size(); ++k) {
            if (tags_[k] == t) {
                if (!look) stamps_[k] = clock_;
                return k;
            }
            if (stamps_[k] < stamps_[oldest]) oldest = k;
        }
        T* const row = ring_.get() + oldest * pitch_;
        tags_[oldest] = t;
        stamps_[oldest] = clock_;
        const size_t count = static_cast<size_t>(input_right_ - input_left_);
        if (below_) below_->row(t, row);
        else std::memcpy(row, input_ + t * width_ + input_left_, count * sizeof(T));
        if (nans_ && plan_.rows.size > 1) {
            T* const raw = raw_.get() + oldest * pitch_;
            nan_rows_[oldest] = plan_.is_max ? take_nans<Kernels<T, true>>(row, raw, count) : take_nans<Kernels<T, false>>(row, raw, count);
        }
        return oldest;
    }
    // The windows that begin in row t, if it holds a NaN there.
    void put_nans_of(int64_t t, T* out, size_t n) {
        if (t < 0 || t >= height_) t = extend(t, height_, plan_.rows.mode);
        if (t < 0) return;
        // Rows leave the ring in the order that windows begin with them, so this one must not move back.
        const size_t k = held_row(t, true);
        if (nan_rows_[k]) simd::put_nans(raw_.get() + k * pitch_, out, n);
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
    int64_t height_, width_, channels_, left_, right_;
    int64_t first_ = 0, last_ = 0;                // columns of all windows
    int64_t input_left_ = 0, input_right_ = 0;    // columns read
    int64_t base_ = 0;                            // column of extended_[0]
    std::vector<RunStep> steps_;
    std::vector<int64_t> before_, after_;         // sources of the columns beyond the ends
    uint8_t members_[4] = {};                     // of the window over a group, per sample
    T extra_[4] = {};
    int8_t leader_[4] = {};                       // its first member, -1 for the padding
    int8_t order_of_[4][5] = {};                  // see Kernels::mix_in_order
    size_t pitch_ = 0;                            // between stored input rows
    Scratch<T> extended_, runs_[2], constant_, suffixes_, carry_, ring_;
    Scratch<T> raw_, raw_line_, raw_group_;       // rows with NaNs before those were taken out
    std::vector<uint8_t> nan_rows_;               // per row of the ring
    bool nans_ = false, ordered_ = false;
    std::vector<int64_t> tags_, order_;
    std::vector<uint64_t> stamps_;
    uint64_t clock_ = 0;
    Stage* below_ = nullptr;
    const T* input_ = nullptr;
    int64_t next_row_ = -1, block_ = 0;
};

// Joint Min + Max stage for morphological_gradient (Mode 0: max - min) and
// morphological_laplace (Mode 1: ((max + min) - x) - x) over identical rectangular
// windows. Reads each input row ONCE and computes both extrema simultaneously in NEON.
template<class T> class DualStage {
public:
    DualStage(const StagePlan<T>& plan, int64_t height, int64_t width, int64_t left, int64_t right, bool laplace)
        : plan_(plan), height_(height), width_(width), left_(left), right_(right), laplace_(laplace) {
        const Window<T>& w = plan.columns;
        first_ = left - w.before;
        last_ = right + (w.size - 1 - w.before);
        input_left_ = std::max<int64_t>(first_, 0);
        input_right_ = std::min(last_, width);
        const auto include = [&](int64_t from, int64_t to, std::vector<int64_t>& sources) {
            for (int64_t c = from; c < to; ++c) {
                const int64_t pixel = extend(c, width, w.mode);
                sources.push_back(pixel);
                if (pixel < 0) continue;
                input_left_ = std::min(input_left_, pixel);
                input_right_ = std::max(input_right_, pixel + 1);
            }
        };
        include(first_, std::min<int64_t>(0, last_), before_);
        include(std::max(width, first_), last_, after_);
        base_ = std::min(input_left_, first_);
        const size_t count = static_cast<size_t>(input_right_ - input_left_);
        pitch_ = (count * sizeof(T) + 127) / 128 * 128 / sizeof(T) + 64 / sizeof(T);
        const size_t ext_len = static_cast<size_t>(std::max(input_right_, last_) - base_);
        ext_lo_.reserve(ext_len);
        ext_hi_.reserve(ext_len);
        if (plan.rows.size > 1 && plan.rows.mode == SM_NDIMAGE_CONSTANT)
            std::fill_n(constant_.reserve(count), count, plan.rows.fill);
        if (by_blocks()) {
            suf_lo_.reserve(pitch_ * static_cast<size_t>(plan.rows.size));
            suf_hi_.reserve(pitch_ * static_cast<size_t>(plan.rows.size));
            carry_lo_.reserve(pitch_);
            carry_hi_.reserve(pitch_);
        }
    }

    int64_t input_left() const noexcept { return input_left_; }
    int64_t input_right() const noexcept { return input_right_; }
    void keep_order() noexcept { ordered_ = true; }
    void begin(const T* input) noexcept { input_ = input; next_row_ = -1; }

    // Writes combined gradient/laplace output row r; returns true when every float output is nonzero.
    bool row(int64_t r, const T* orig, T* out, bool stream = false) {
        if constexpr (std::is_floating_point_v<T>)
            if (ordered_) return laplace_ ? run_row<true, 1, false>(r, orig, out) : run_row<true, 0, false>(r, orig, out);
        if (stream) return laplace_ ? run_row<false, 1, true>(r, orig, out) : run_row<false, 0, true>(r, orig, out);
        return laplace_ ? run_row<false, 1, false>(r, orig, out) : run_row<false, 0, false>(r, orig, out);
    }

private:
    bool by_blocks() const noexcept { return plan_.rows.size > max_inputs; }
    T* suf_lo(int64_t i) const noexcept { return suf_lo_.get() + static_cast<size_t>(i) * pitch_; }
    T* suf_hi(int64_t i) const noexcept { return suf_hi_.get() + static_cast<size_t>(i) * pitch_; }

    const T* input_row(int64_t t) const noexcept {
        if (t < 0 || t >= height_) {
            t = extend(t, height_, plan_.rows.mode);
            if (t < 0) return constant_.get();
        }
        return input_ + t * width_ + input_left_;
    }

    void extend_pair(const T* row_lo, const T* row_hi, T* at_lo, T* at_hi, int64_t from, int64_t to) const noexcept {
        const T fill = plan_.columns.fill;
        for (int64_t c = std::max(from, first_); c < std::min<int64_t>(0, to); ++c) {
            const int64_t s = before_[static_cast<size_t>(c - first_)];
            at_lo[c] = s < 0 ? fill : row_lo[s];
            at_hi[c] = s < 0 ? fill : row_hi[s];
        }
        const int64_t start = std::max(width_, first_);
        for (int64_t c = std::max(from, start); c < to; ++c) {
            const int64_t s = after_[static_cast<size_t>(c - start)];
            at_lo[c] = s < 0 ? fill : row_lo[s];
            at_hi[c] = s < 0 ? fill : row_hi[s];
        }
    }

    template<bool Ordered, int Mode, bool Stream = false> bool run_row(int64_t r, const T* orig, T* out) {
        using DK = DualKernels<T, Ordered>;
        const size_t count = static_cast<size_t>(input_right_ - input_left_);
        const size_t out_n = static_cast<size_t>(right_ - left_);
        const int64_t top = r - plan_.rows.before, size = plan_.rows.size;
        T* const down_lo = ext_lo_.get() + (input_left_ - base_);
        T* const down_hi = ext_hi_.get() + (input_left_ - base_);
        if (size == 1) {
            const T* const src = input_row(top);
            next_row_ = r + 1;
            std::memcpy(down_lo, src, count * sizeof(T));
            std::memcpy(down_hi, src, count * sizeof(T));
        } else if (by_blocks()) {
            if (r != next_row_ || top == block_ + size) {
                block_ = top;
                const T* const last = input_row(top + size - 1);
                std::memcpy(suf_lo(size - 1), last, count * sizeof(T));
                std::memcpy(suf_hi(size - 1), last, count * sizeof(T));
                for (int64_t i = size - 2; i >= 0; --i) {
                    DK::reduce2(input_row(top + i), suf_lo(i + 1), suf_hi(i + 1),
                                i ? suf_lo(i) : down_lo, i ? suf_hi(i) : down_hi, count);
                }
            } else {
                const int64_t i = top - block_;
                const T* const row = input_row(block_ + size + i - 1);
                if (i == 1) {
                    // For Ordered: suffix precedes row in window order; swap operands cleanly via reduce_many.
                    if constexpr (Ordered) {
                        const T* p_lo[2] = {suf_lo(1), row};
                        const T* p_hi[2] = {suf_hi(1), row};
                        Kernels<T, false, true>::reduces[2](p_lo, down_lo, count);
                        Kernels<T, true, true>::reduces[2](p_hi, down_hi, count);
                    } else {
                        DK::reduce2(row, suf_lo(1), suf_hi(1), down_lo, down_hi, count);
                    }
                    std::memcpy(carry_lo_.get(), row, count * sizeof(T));
                    std::memcpy(carry_hi_.get(), row, count * sizeof(T));
                } else {
                    DK::advance(carry_lo_.get(), carry_hi_.get(), row, suf_lo(i), suf_hi(i),
                                carry_lo_.get(), carry_hi_.get(), down_lo, down_hi, count);
                }
            }
            next_row_ = r + 1;
        } else {
            const T* rows[max_inputs];
            for (int64_t i = 0; i < size; ++i) rows[i] = input_row(top + i);
            DK::reduce_many(rows, static_cast<size_t>(size), down_lo, down_hi, count);
            next_row_ = r + 1;
        }
        if (plan_.columns.size > 1) {
            T* const at_lo = ext_lo_.get() - base_;
            T* const at_hi = ext_hi_.get() - base_;
            extend_pair(at_lo, at_hi, at_lo, at_hi, first_, last_);
            return DK::template slide_horizontal_combine<Mode, Stream>(at_lo + first_, at_hi + first_, orig, out, out_n,
                                                                       plan_.columns.size);
        }
        return DK::template slide_horizontal_combine<Mode, Stream>(down_lo, down_hi, orig, out, out_n, 1);
    }

    StagePlan<T> plan_;
    int64_t height_, width_, left_, right_;
    bool laplace_;
    int64_t first_ = 0, last_ = 0, input_left_ = 0, input_right_ = 0, base_ = 0;
    std::vector<int64_t> before_, after_;
    size_t pitch_ = 0;
    Scratch<T> ext_lo_, ext_hi_, constant_, suf_lo_, suf_hi_, carry_lo_, carry_hi_;
    bool ordered_ = false;
    const T* input_ = nullptr;
    int64_t next_row_ = -1, block_ = 0;
};

} // namespace sm::detail::ndimage::extreme
