#include "stream_plan.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <numeric>

namespace sm::detail::fft::stream {
namespace {
constexpr uint32_t max_radix = 16;
constexpr uint32_t max_digit = 256;      // points of a strided pass: more streams than the memory system follows
constexpr uint32_t max_columns = 128;    // per threadgroup
constexpr uint32_t max_threads = 256;    // per threadgroup: more leave too few registers for radix 16
constexpr uint64_t max_points = uint64_t{1} << 31;

// The memory system, as measured on an M1 Ultra. A pass over S points a long
// stride apart touches S pages at a time. Up to calm_streams of them are free
// of trouble. More need the address translation's second level, which behaves
// like page_sets sets of a few ways: streams that crowd into the same sets make
// a pass two to twenty times slower. A stride_pad more elements between the
// streams, a page and a cache line, spread them over all sets.
constexpr uint32_t calm_streams = 32;
constexpr uint64_t page_bytes = 16384;
constexpr uint32_t page_sets = 64;
constexpr uint64_t stride_pad = 2064;

// The cost model, in nanoseconds. Only ratios matter to the plans.
constexpr double pass_ns = 0.0205;       // per point of a pass that stores float2
constexpr double wide_pass_ns = 0.037;   // ... double2
constexpr double dispatch_ns = 8e3;      // per dispatch: barrier, start-up and the last threadgroups
constexpr double exact_dispatch_ns = 18e3; // ... of an exact plan's long passes
constexpr double exact_band_ns = 45e3;     // per band of an exact plan
constexpr double load_ns = 0.032;        // per point (8 bytes) the CPU copies
constexpr double wide_load_ns = 0.072;   // ... narrows
constexpr double load_fixed_ns = 30e3;

// Pages that streams `stride` bytes apart have in each set.
using Crowd = std::array<uint16_t, page_sets>;
void add_streams(Crowd& crowd, uint64_t stride, uint32_t streams) {
    uint64_t previous = UINT64_MAX;
    for (uint32_t i = 0; i < streams; ++i) {
        const uint64_t page = i * stride / page_bytes;
        if (page != previous) ++crowd[page % page_sets];
        previous = page;
    }
}
// The slowdown of streams that share their sets like that.
double crowd_factor(const Crowd& crowd) {
    double sum = 0, pages = 0;
    for (const uint32_t n : crowd) {
        sum += n * (n <= 2 ? 1.0 : n <= 4 ? 1.6 : n <= 8 ? 3.5 : 6.0);
        pages += n;
    }
    return pages > 0 ? sum / pages : 1.0;
}
// `stride` float2 elements, or a little more where that serves `streams` streams better.
uint64_t spread_streams(uint64_t stride, uint32_t streams) {
    if (streams <= calm_streams) return stride;
    const auto factor = [&](uint64_t elements) {
        Crowd crowd{};
        add_streams(crowd, elements * 8, streams);
        return crowd_factor(crowd);
    };
    uint64_t best = stride;
    double least = factor(stride);
    for (uint64_t pad = stride_pad; pad <= 4 * stride_pad && least > (streams > 2 * page_sets ? 1.6 : 1.1); pad += stride_pad) {
        if (const double now = factor(stride + pad); now < least - 0.01) {
            least = now;
            best = stride + pad;
        }
    }
    return best;
}

// Radices of a digit, largest first: fewest stages, then the smallest sum.
void search_radices(uint32_t rest, uint32_t stages, uint32_t largest, uint32_t used, uint32_t sum, uint32_t* path,
                    uint32_t& best_count, uint32_t& best_sum, uint32_t* best) {
    if (rest == 1) {
        if (used < best_count || (used == best_count && sum < best_sum)) {
            best_count = used;
            best_sum = sum;
            std::copy(path, path + used, best);
        }
        return;
    }
    if (stages == 0 || used + 1 > best_count) return;
    for (uint32_t q = std::min(largest, rest); q >= 2; --q) {
        if (rest % q) continue;
        path[used] = q;
        search_radices(rest / q, stages - 1, q, used + 1, sum + q, path, best_count, best_sum, best);
    }
}
constexpr uint32_t row_capacity = 4096;
// Radix lists of all digits up to row_capacity, four at most, five bits each
// (less one); bit 31 marks a computed entry, all others clear one without a list.
uint32_t packed_radices(uint32_t digit) {
    static std::array<std::atomic<uint32_t>, row_capacity + 1> table{};
    uint32_t entry = table[digit].load(std::memory_order_relaxed);
    if (!entry) {
        uint32_t path[4], best[4] = {}, count = 5, sum = 0;
        search_radices(digit, 4, max_radix, 0, 0, path, count, sum, best);
        entry = 1u << 31;
        if (count <= 4) {
            entry |= count << 20;
            for (uint32_t i = 0; i < count; ++i) entry |= (best[i] - 1) << (5 * i);
        }
        table[digit].store(entry, std::memory_order_relaxed);
    }
    return entry;
}
uint32_t stage_count(uint32_t digit) { return packed_radices(digit) >> 20 & 7u; } // 0: none

bool strided_digit(uint64_t digit) {
    if (digit < 2 || digit > max_digit) return false;
    const uint32_t stages = stage_count(static_cast<uint32_t>(digit));
    return stages == 1 || stages == 2;
}

// The ways to split `length` into `count` strided digits, in every order. Lengths
// with many divisors keep to the few closest to each power of two.
void add_splits(uint64_t length, uint32_t count, std::vector<uint32_t>& path, std::vector<std::vector<uint32_t>>& out) {
    if (count == 1) {
        if (!strided_digit(length)) return;
        path.push_back(static_cast<uint32_t>(length));
        out.push_back(path);
        path.pop_back();
        return;
    }
    if (length > uint64_t{1} << 8 * count) return;
    uint32_t previous = 0;
    for (uint32_t target = max_digit; target >= 8; target /= 2) {
        uint32_t digit = target;
        while (digit > 1 && !(length % digit == 0 && strided_digit(digit))) --digit;
        if (digit < 2) return;
        if (digit == previous) continue;
        previous = digit;
        path.push_back(digit);
        add_splits(length / digit, count - 1, path, out);
        path.pop_back();
    }
}

// Candidates for the digits of an axis, those with the fewest digits first.
std::vector<std::vector<uint32_t>> axis_options(uint64_t length, bool rows, uint32_t capacity) {
    std::vector<std::vector<uint32_t>> options;
    if (rows && length <= std::min(capacity, row_capacity) && stage_count(static_cast<uint32_t>(length))) {
        options.push_back({static_cast<uint32_t>(length)});
        return options;
    }
    std::vector<uint32_t> path;
    uint32_t fewest = 0;
    for (uint32_t count = 1; count <= 5 && (!fewest || count <= fewest + 1); ++count) {
        add_splits(length, count, path, options);
        if (!fewest && !options.empty()) fewest = count;
    }
    return options;
}

// A radix stage of an exact axis.
struct ExactStage {
    uint32_t radix = 1;
    uint32_t cut = 0;    // SM_FFT_CUT_*: what follows it, if an older pass ends there
    uint64_t before = 1; // points of the axis transformed before it ...
    uint64_t start = 1;  // ... and before its older pass
};
std::vector<ExactStage> exact_stages(const ExactAxis& axis) {
    std::vector<ExactStage> stages;
    uint64_t before = 1;
    for (size_t i = 0; i < axis.passes.size(); ++i) {
        const uint64_t start = before;
        for (const uint32_t radix : axis.passes[i].radices) {
            stages.push_back({radix, 0, before, start});
            before *= radix;
        }
        if (i + 1 < axis.passes.size()) stages.back().cut = axis.passes[i].cut | (axis.length / start <= SM_FFT_ROOTS ? SM_FFT_CUT_TABLE : 0u);
    }
    return stages;
}

// The register groups for `count` stages from `first` on: as few as possible
// and then of the fewest points. Empty if they are more than a pass has.
std::vector<uint32_t> exact_groups(const std::vector<ExactStage>& stages, size_t first, size_t count) {
    const auto pairs = [](uint32_t a, uint32_t b) { return a * b <= max_radix && a * b > 4; }; // SM_GROUPS in fft_exact.metal
    // best[i]: groups for the stages from first + i on.
    std::vector<std::vector<uint32_t>> best(count + 1);
    std::vector<uint32_t> points(count + 1, 0);
    for (size_t i = count; i-- > 0;) {
        const ExactStage& a = stages[first + i];
        best[i] = best[i + 1];
        best[i].insert(best[i].begin(), SM_FFT_GROUP(a.radix, 1u, 0u, a.cut));
        points[i] = points[i + 1] + a.radix;
        if (i + 1 < count && pairs(a.radix, stages[first + i + 1].radix)) {
            const ExactStage& b = stages[first + i + 1];
            const uint32_t sum = points[i + 2] + a.radix * b.radix;
            if (best[i + 2].size() + 1 < best[i].size() || (best[i + 2].size() + 1 == best[i].size() && sum < points[i])) {
                best[i] = best[i + 2];
                best[i].insert(best[i].begin(), SM_FFT_GROUP(a.radix, b.radix, a.cut, b.cut));
                points[i] = sum;
            }
        }
    }
    if (best[0].size() > 4) best[0].clear();
    return best[0];
}

// The ways to deal the stages from `first` on out to `digits` digits. Only an
// older pass by itself may be longer than a strided digit.
void add_deals(const std::vector<ExactStage>& stages, size_t first, uint32_t digits, uint32_t capacity, std::vector<uint32_t>& path,
               std::vector<std::vector<uint32_t>>& out) {
    if (first == stages.size() || digits == 0) {
        if (first == stages.size() && digits == 0) out.push_back(path);
        return;
    }
    uint64_t points = 1;
    for (size_t count = 1; first + count <= stages.size(); ++count) {
        points *= stages[first + count - 1].radix;
        if (points > capacity) break;
        const bool whole = stages[first].before == stages[first].start && stages[first + count - 1].start == stages[first].start &&
                           (first + count == stages.size() || stages[first + count - 1].cut);
        if ((points > max_digit && !whole) || exact_groups(stages, first, count).empty()) continue;
        path.push_back(static_cast<uint32_t>(points));
        add_deals(stages, first + count, digits - 1, capacity, path, out);
        path.pop_back();
    }
}
std::vector<std::vector<uint32_t>> exact_options(const ExactAxis& axis, bool rows, uint32_t capacity) {
    const std::vector<ExactStage> stages = exact_stages(axis);
    std::vector<std::vector<uint32_t>> options;
    std::vector<uint32_t> path;
    // One digit more than strided ones need at least.
    const uint32_t enough = (static_cast<uint32_t>(std::bit_width(axis.length - 1)) + 7) / 8 + 1;
    for (uint32_t digits = 1; digits <= stages.size() && (digits <= enough || options.empty()); ++digits) {
        add_deals(stages, 0, digits, capacity, path, options);
        if (rows && digits == 1 && !options.empty()) break;
    }
    return options;
}

bool smooth(uint64_t n) {
    for (const uint64_t p : {2u, 3u, 5u, 7u, 11u, 13u}) {
        while (n % p == 0) n /= p;
    }
    return n == 1;
}

// A digit of a transformed axis, or a run of axes that are not.
struct Digit {
    uint64_t extent = 1;
    int32_t axis = -1;        // its transformed axis, -1 for none
    int32_t position = 0;     // among the digits of that axis
    uint64_t weight = 1;      // of one step, in points of the axis
    uint64_t loaded = 1;      // its stride in the caller's rows
    uint64_t stride[3] = {1, 1, 1}; // by Slot; the result's is the frequency's
};

struct Step {
    int32_t digit = 0;        // -1: the split of a real transform
    Slot from = Slot::staging, to = Slot::staging;
    bool hidden = false;      // runs band by band
};

struct Loop {
    uint64_t count = 1;       // iterations of this dispatch
    uint64_t extent = 1;      // ... without bands
    uint64_t granule = 1;     // divides the count of every band
    uint32_t in = 0, out = 0, point = 0, mirror = 0, prior = 0;
};

class Planner {
public:
    Planner(const Request& request, const Limits& limits, const Tuning* tuning, const Exact* exact = nullptr)
        : request_(request), tuning_(tuning), exact_(exact), capacity_(static_cast<uint32_t>(limits.group_elements)) {}

    // The call in terms of axes. False when it is not covered.
    bool describe() {
        const Request& r = request_;
        real_ = r.transform != Transform::c2c;
        if (r.exact != (exact_ != nullptr)) return false;
        if (r.direct && r.exact && (real_ || !r.packed)) return false;
        if (r.n < 1 || (r.last && r.n == 1) || r.outer.size() > 7) return false;
        if (real_ && (!r.last || r.n % 2 || r.n < 4)) return false;
        // The buffers hold real rows as n / 2 points. So does the transform,
        // unless it is to be exact: the older engine transforms n, two rows
        // at a time or a long one alone.
        points_ = real_ ? r.n / 2 : r.n;
        spectrum_row_ = points_ + 1;
        in_row_ = r.transform == Transform::c2r ? points_ + 1 : points_;
        out_row_ = r.transform == Transform::r2c ? points_ + 1 : points_;
        row_work_ = points_;
        if (real_ && exact_) points_ = r.n;
        rows_ = 1;
        bool any = r.last && points_ > 1;
        for (size_t i = 0; i < r.outer.size(); ++i) {
            if (r.outer[i] == 0 || rows_ > max_points / r.outer[i]) return false;
            rows_ *= r.outer[i];
            if (r.axes >> i & 1u) {
                if (!smooth(r.outer[i])) return false;
                any = any || r.outer[i] > 1;
            }
        }
        if (!any || (r.last && !smooth(points_))) return false;
        if (points_ + 1 > max_points / rows_) return false;
        if (exact_) {
            for (const ExactAxis& each : *exact_) {
                if (real_ && static_cast<int32_t>(each.axis) == last_axis()) long_real_ = each.passes.size() > 1;
            }
            if (long_real_ && exact_->size() > 1) return false;
            if (long_real_) row_work_ = points_;
        }
        return true;
    }

    std::shared_ptr<const Plan> build() {
        if (!describe()) return nullptr;
        choose();
        if (!(best_cost_ < 1e300)) return nullptr;
        lay_out(best_digits_);
        schedule(best_band_);
        return emit();
    }

private:
    static constexpr int32_t no_band = -1;
    int32_t columns_band() const { return static_cast<int32_t>(digits_.size()); } // bands over the H + 1 points of c2r rows

    uint32_t axis_count() const { return static_cast<uint32_t>(request_.outer.size()) + 1; }
    bool transformed(uint32_t axis) const {
        return axis + 1 < axis_count() ? (request_.axes >> axis & 1u) && request_.outer[axis] > 1 : request_.last && points_ > 1;
    }
    uint64_t length(uint32_t axis) const { return axis + 1 < axis_count() ? request_.outer[axis] : points_; }
    int32_t last_axis() const { return static_cast<int32_t>(axis_count()) - 1; }

    uint64_t spread(uint64_t stride, uint64_t streams) const {
        if (tuning_ && tuning_->pad != UINT32_MAX) return stride + tuning_->pad;
        return spread_streams(stride, static_cast<uint32_t>(streams));
    }

    // Neighbouring points of a staged row between which the first digit of the row does not change.
    uint64_t staged_run() const {
        const uint64_t weight = digits_[first_row_digit_].weight;
        return exact_ && request_.transform == Transform::r2c ? weight / 2 : weight; // two samples a point
    }

    // Digits and strides for one split of every transformed axis.
    void lay_out(const std::vector<std::vector<uint32_t>>& splits) {
        digits_.clear();
        const uint32_t axes = axis_count();
        for (uint32_t axis = 0; axis < axes; ++axis) {
            if (transformed(axis)) {
                uint64_t weight = length(axis);
                int32_t position = 0;
                for (const uint32_t extent : splits[axis]) {
                    weight /= extent;
                    Digit digit;
                    digit.extent = extent;
                    digit.axis = static_cast<int32_t>(axis);
                    digit.position = position++;
                    digit.weight = weight;
                    digits_.push_back(digit);
                }
            } else if (length(axis) > 1) {
                if (!digits_.empty() && digits_.back().axis < 0 && axis + 1 < axes) {
                    digits_.back().extent *= length(axis);
                } else {
                    Digit digit;
                    digit.extent = length(axis);
                    digits_.push_back(digit);
                }
            }
        }
        first_row_digit_ = digits_.size();
        while (first_row_digit_ > 0 && request_.last && points_ > 1 && digits_[first_row_digit_ - 1].axis == last_axis()) --first_row_digit_;
        const bool tail = !(request_.last && points_ > 1) && points_ > 1; // the last digit is the untransformed last axis
        if (tail) first_row_digit_ = digits_.size() - 1;
        const size_t row_digits = digits_.size() - first_row_digit_;
        const bool outer_transform = std::any_of(digits_.begin(), digits_.begin() + static_cast<ptrdiff_t>(first_row_digit_),
                                                 [](const Digit& d) { return d.axis >= 0; });

        // Along the rows. Only the longest stride can be a bad one.
        slab_pad_ = scratch_slab_pad_ = 0;
        uint64_t place = 1;
        for (size_t i = first_row_digit_; i < digits_.size(); ++i) {
            Digit& d = digits_[i];
            d.loaded = tail ? 1 : d.weight;
            d.stride[0] = d.stride[1] = d.loaded;
            d.stride[2] = place;
            place *= d.extent;
        }
        uint64_t staged_row = in_row_, scratch_row = std::max(in_row_, out_row_);
        if (exact_ && real_) {
            if (row_digits > 1) { // whole complex rows between the passes
                Digit& first = digits_[first_row_digit_];
                first.stride[1] = spread(first.weight, first.extent);
                scratch_row = first.extent * first.stride[1];
                // n / 2 points to load: a slab for every value of the digit,
                // or half as many, twice as long.
                const uint64_t run = staged_run(), slabs = (spectrum_row_ - 1) / run;
                first.stride[0] = spread(run, slabs);
                slab_pad_ = first.stride[0] - run;
                if (slab_pad_) staged_row = slabs * first.stride[0];
            }
        } else if (row_digits > 1) {
            Digit& first = digits_[first_row_digit_];
            const uint64_t slab = spread(first.weight, first.extent);
            const bool bad = slab != first.weight;
            if (bad && !(request_.transform == Transform::c2r && outer_transform)) {
                slab_pad_ = slab - first.weight;
                first.stride[0] = slab;
                staged_row = first.extent * slab;
            }
            if (request_.transform == Transform::r2c) {
                // The last digit's pass leaves the scratch buffer in the frequencies' natural order.
                for (size_t i = first_row_digit_; i < digits_.size(); ++i) digits_[i].stride[1] = digits_[i].stride[2];
                Digit& final = digits_.back();
                const uint64_t spaced = spread(final.stride[1], final.extent);
                if (spaced != final.stride[1] && !outer_transform) {
                    scratch_slab_pad_ = spaced - final.stride[1];
                    final.stride[1] = spaced;
                    scratch_row = std::max(scratch_row, final.extent * spaced);
                }
            } else if (request_.transform == Transform::c2r && bad) {
                first.stride[1] = slab;
                scratch_row = std::max(scratch_row, first.extent * slab);
            }
        }

        // Rows and what is outside them.
        uint64_t loaded = in_row_, staged = staged_row, scratch = scratch_row, result = out_row_;
        for (size_t i = first_row_digit_; i-- > 0;) {
            Digit& d = digits_[i];
            if (d.axis >= 0) {
                // Outer passes of a forward real transform run in the scratch
                // buffer: the staging buffer is then a plain copy.
                if (request_.transform != Transform::r2c) staged = spread(staged, d.extent);
                scratch = spread(scratch, d.extent);
            }
            d.loaded = loaded;
            d.stride[0] = staged;
            d.stride[1] = scratch;
            d.stride[2] = result;
            loaded *= d.extent;
            staged *= d.extent;
            scratch *= d.extent;
            result *= d.extent;
        }
        // Along a transformed outer axis the result has the frequency's digits
        // in the opposite order.
        for (size_t i = 0; i < first_row_digit_;) {
            if (digits_[i].axis < 0) {
                ++i;
                continue;
            }
            size_t end = i + 1;
            while (end < first_row_digit_ && digits_[end].axis == digits_[i].axis) ++end;
            uint64_t stride = digits_[end - 1].stride[2];
            for (size_t j = i; j < end; ++j) {
                digits_[j].stride[2] = stride;
                stride *= digits_[j].extent;
            }
            i = end;
        }
        staging_points_ = staged;
        scratch_points_ = scratch;
        result_points_ = result;
        staged_row_ = staged_row;
    }

    // The order of the passes when the input comes in bands of digit `band`.
    void schedule(int32_t band) {
        steps_.clear();
        const int32_t last = last_axis();
        const bool rows = request_.last && points_ > 1;
        const int32_t band_axis = band >= 0 && band < columns_band() ? digits_[static_cast<size_t>(band)].axis : -1;
        const auto add_axis = [&](int32_t axis) {
            for (size_t i = 0; i < digits_.size(); ++i) {
                if (digits_[i].axis == axis) steps_.push_back({static_cast<int32_t>(i)});
            }
        };
        const auto add_outer = [&] {
            for (int32_t axis = 0; axis < last; ++axis) {
                if (transformed(static_cast<uint32_t>(axis)) && axis != band_axis) add_axis(axis);
            }
        };
        const size_t row_digits = rows ? digits_.size() - first_row_digit_ : 0;
        if (exact_) {
            for (const ExactAxis& axis : *exact_) add_axis(static_cast<int32_t>(axis.axis));
        } else if (request_.transform == Transform::c2c) {
            add_outer();
            if (rows && band_axis != last) add_axis(last);
            if (band_axis >= 0) add_axis(band_axis);
        } else if (request_.transform == Transform::r2c) {
            add_axis(last);
            if (row_digits > 1) steps_.push_back({-1});
            add_outer();
            if (band_axis >= 0 && band_axis != last) add_axis(band_axis);
        } else {
            add_outer();
            if (band_axis >= 0 && band_axis != last) add_axis(band_axis);
            add_axis(last);
        }
        // Buffers.
        Slot now = Slot::staging;
        for (size_t i = 0; i < steps_.size(); ++i) {
            Step& step = steps_[i];
            step.from = now;
            step.to = now;
            const bool row_digit = step.digit >= static_cast<int32_t>(first_row_digit_);
            if (request_.transform == Transform::r2c && (exact_ ? i == 0 : step.digit + 1 == static_cast<int32_t>(digits_.size()))) {
                step.to = Slot::scratch; // H + 1 frequencies a row
            }
            if (request_.transform == Transform::c2r && row_digits > 1 && row_digit && now == Slot::staging) step.to = Slot::scratch;
            if (i + 1 == steps_.size()) step.to = Slot::result;
            now = step.to;
        }
        bool hidden = band != no_band;
        for (Step& step : steps_) {
            if (step.digit == band && band >= 0) hidden = false;
            // The columns of c2r rows become digits of the row transform.
            if (band == columns_band() && step.digit >= static_cast<int32_t>(first_row_digit_)) hidden = false;
            step.hidden = hidden;
        }
        band_ = band;
    }

    // Columns per threadgroup of a step, before the loops' extents limit them.
    uint32_t columns_for(const Step& step) const {
        const uint32_t size = static_cast<uint32_t>(digits_[static_cast<size_t>(step.digit)].extent);
        const uint64_t out_stride = digits_[static_cast<size_t>(step.digit)].stride[static_cast<size_t>(step.to)];
        // Long strided passes, which only exact plans have, need all there is.
        uint32_t elements = size > 2 * max_digit && out_stride != 1 ? capacity_ : std::min(2048u, capacity_);
        // A last pass cannot choose its strides: long runs make up for it.
        const bool natural = step.to == Slot::result && size > 16 && size <= calm_streams && out_stride * result_bytes() >= page_bytes;
        if (size > elements || natural) elements = capacity_;
        uint32_t columns = std::min(elements / size, max_columns);
        if (columns >= 8) columns &= ~7u;
        return std::max(columns, 1u);
    }
    uint64_t result_bytes() const { return request_.wide ? 16 : 8; }

    double load_cost(uint64_t chunk_points) const {
        const double points = static_cast<double>(rows_ * in_row_);
        // Short pieces break the prefetchers' streams: below 32 KB (or 64 KB for wide
        // multi-thousand-piece loads) every halving costs another quarter.
        const double halvings = 12.0 - std::log2(static_cast<double>(chunk_points)) - (request_.wide ? 0.25 : 0.0);
        const double penalty = 1.0 + 0.27 * std::clamp(halvings, 0.0, 6.0);
        return load_fixed_ns + points * (request_.wide ? wide_load_ns : load_ns) * penalty;
    }
    // How much slower than the memory's bandwidth a step is.
    double memory_factor(const Step& step, bool direct_first = false) const {
        if (step.digit < 0) return 1.0;
        const Digit& d = digits_[static_cast<size_t>(step.digit)];
        const uint32_t size = static_cast<uint32_t>(d.extent);
        const uint64_t in = direct_first ? d.loaded : d.stride[static_cast<size_t>(step.from)];
        const uint64_t out = d.stride[static_cast<size_t>(step.to)];
        const uint64_t in_bytes = direct_first ? (request_.wide ? 8u : 4u) * (request_.packed ? 2u : 1u) : 8u;
        const uint64_t out_bytes = step.to == Slot::result ? result_bytes() : 8;
        if (in == 1 && out == 1) return 1.05;
        // Cache lines used in part.
        const uint32_t columns = columns_for(step);
        const auto run = [&](uint64_t stride, uint64_t elem_bytes) {
            const uint64_t bytes = elem_bytes * std::min<uint64_t>(stride, columns);
            return bytes >= 64 ? 1.0 : bytes >= 32 ? 1.6 : bytes >= 16 ? 3.0 : 6.0;
        };
        if (in == 1) {
            // Rows in, columns out: every threadgroup is somewhere else on
            // one of the two sides, so few of the pages are still known.
            // Short rows (<= 2^17) fit inside the GPU TLB so 2-pass splits
            // (e.g. 256x256 for 65536) avoid an entire third DRAM round-trip.
            static constexpr double transposing[6][5] = {{1.05, 1.10, 1.15, 1.20, 1.25},  // up to 2^17 (e.g. 65536 -> 256x256)
                                                         {1.10, 1.25, 1.40, 1.65, 2.20},  // up to 2^20 (e.g. 10^6 -> 100x100x100, 2^20 -> 128x128x64)
                                                         {1.15, 1.40, 1.70, 2.20, 2.80},  // up to 2^21 (e.g. rfft 2^22)
                                                         {1.20, 2.20, 2.30, 1.85, 3.60},  // 2^22 (3-pass 128x256x128)
                                                         {1.20, 3.40, 5.60, 9.00, 11.0},  // 2^23
                                                         {1.30, 4.20, 7.00, 12.0, 22.0}}; // more
            const size_t length_class = points_ <= (1u << 17) ? 0
                                      : points_ <= (1u << 20) ? 1
                                      : points_ <= (1u << 21) ? 2
                                      : points_ <= (1u << 22) ? 3
                                      : points_ <= (1u << 23) ? 4 : 5;
            const size_t size_class = size <= 16 ? 0 : size <= 32 ? 1 : size <= 64 ? 2 : size <= 128 ? 3 : 4;
            const uint64_t first = digits_[first_row_digit_].extent; // runs of the result
            const bool huge_batch = length_class == 0 && rows_ * row_work_ >= (uint64_t{32} << 20);
            const double runs = huge_batch ? (first < 64 ? 1.35 : 1.0)
                              : length_class == 0 ? 1.0
                              : first < 64 ? 1.7 : first > 128 && length_class > 3 ? 1.5 : first > 64 ? 1.15 : 1.0;
            // On huge batched outputs (>= 256 MiB, e.g. 1024x65536), a 256-stream
            // transposing final write blows the GPU TLB and DRAM banks; 3-pass SLC-ring
            // splits ending in 8/16-stream zero-TG passes run 15-20% faster.
            const double huge_256 = (huge_batch && size > 128) ? 2.6 : 1.0;
            return transposing[length_class][size_class] * runs * huge_256;
        }
        const double lines = std::max(run(in, in_bytes), out == 1 ? 1.0 : run(out, out_bytes));
        // Unpadded mega-stride result writes contend on GPU TLB/DRAM banks;
        // 32-pt passes run via zero-TG coalesced sm_fft_simd32 across all transforms.
        const double result_tlb =
            (step.to == Slot::result && out * out_bytes >= (uint64_t{2} << 20) && size >= 64u) ? 1.55 : 1.0;
        // Zero-TG simd_shuffle_xor passes (sm_fft_simd32 / sm_fft_simd64) avoid all
        // threadgroup memory and barriers on large-stride stages (stride >= 512 points).
        const double simd_bonus = (in >= 512 && out > 1 && (size == 32 || size == 64)) ? 0.88 : 1.0;
        // Large strided double2 result writes contend on GPU TLB/DRAM banks compared to
        // contiguous axis-1 final passes (e.g. 4096^2 c128). Only applies to >= 2^23 points.
        const double wide_strided_out =
            (step.to == Slot::result && request_.wide && out > 1 && rows_ * row_work_ >= (uint64_t{1} << 23)) ? 1.85 : 1.0;
        if (size <= calm_streams) return lines * result_tlb * simd_bonus * wide_strided_out * (!direct_first && step.from == step.to ? 1.0 : 1.1);
        Crowd crowd{};
        add_streams(crowd, in * in_bytes, size);
        if (direct_first || step.from != step.to || in != out) add_streams(crowd, out * out_bytes, size);
        // 256-point strided passes (16x16) suffer heavy register pressure and low occupancy
        // (<= 8 columns/TG) compared to 64/128-point passes.
        const double wide_span = (size > 128) ? 1.32 : 1.0;
        return lines * result_tlb * simd_bonus * wide_strided_out * wide_span * std::max(1.05, crowd_factor(crowd));
    }
    // The same for exact passes, which come in powers of two only. They differ
    // most in what they do to cache lines (16 points) and to the pages.
    double exact_factor(const Step& step, bool direct_first = false) const {
        const Digit& d = digits_[static_cast<size_t>(step.digit)];
        const uint32_t size = static_cast<uint32_t>(d.extent);
        const uint64_t in = direct_first ? d.loaded : d.stride[static_cast<size_t>(step.from)];
        const uint64_t out = d.stride[static_cast<size_t>(step.to)];
        if (in == 1 && out == 1) return (size <= 256 ? 1.1 : size <= 1024 ? 1.3 : 1.6) * (real_ ? 2.1 : 1.0);
        const auto size_class = [&](uint32_t n) { return n <= 8 ? 0 : n <= 16 ? 1 : n <= 32 ? 2 : n <= 64 ? 3 : n <= 128 ? 4 : n <= 256 ? 5 : 6; };
        if (in == 1) {
            // Rows in, columns out, by the length of the rows ...
            static constexpr double transposing[4][7] = {{0.8, 0.9, 0.9, 1.0, 2.0, 2.5, 8.0},     // up to 2^21 points
                                                         {1.2, 1.5, 2.2, 2.2, 3.7, 4.5, 9.0},     // 2^22
                                                         {1.4, 1.6, 3.4, 5.6, 9.0, 11.0, 20.0},   // 2^23
                                                         {1.9, 2.4, 3.6, 7.0, 12.0, 22.0, 40.0}}; // more
            // ... and the first digit, which is what neighbours in the result have in common.
            static constexpr double runs[4][3] = {{1.6, 1.3, 1.4}, {1.0, 2.0, 1.15}, {1.6, 2.5, 1.0}, {0.85, 2.0, 1.0}};
            const size_t length_class = points_ <= (1u << 21) ? 0 : points_ <= (1u << 22) ? 1 : points_ <= (1u << 23) ? 2 : 3;
            const uint64_t first = digits_[first_row_digit_].extent;
            return transposing[length_class][size_class(size)] * runs[length_class][first <= 16 ? 0 : first <= 64 ? 1 : 2] *
                   (!real_ ? 1.0 : size <= 8 ? 0.95 : 0.7);
        }
        static constexpr double strided[7] = {0.75, 0.8, 0.95, 0.95, 1.05, 1.25, 1.45};
        double factor = strided[size_class(size)];
        if (size == 64 && in >= 512 && out > 1) factor *= 0.82; // coalesced 8x8 exact pass (32 cols/TG)
        const uint32_t columns = columns_for(step);
        if (real_ && row_work_ + 1 == spectrum_row_) factor *= columns >= 128 ? 1.25 : columns >= 32 ? 1.3 : 2.0; // rows of n / 2 + 1 points begin anywhere in a line
        else if (columns < 16 && in == 16) factor *= 1.5;
        if (size > 8 && size <= calm_streams && in % 65536 == 0) factor *= in < (1u << 20) ? 2.0 : 1.25; // multiples of 512 KB
        if (size > calm_streams) {
            Crowd crowd{};
            add_streams(crowd, in * 8, size);
            if (direct_first || step.from != step.to || in != out) add_streams(crowd, out * 8, size);
            double sum = 0, pages = 0;
            for (const uint32_t n : crowd) {
                sum += n * (n <= 4 ? 1.0 : n <= 8 ? 1.2 : n <= 16 ? 1.5 : n <= 32 ? 2.1 : n <= 64 ? 2.8 : n <= 128 ? 4.0 : 5.0);
                pages += n;
            }
            double crowd_mult = sum / pages * (pages <= 128 ? 1.0 : pages <= 256 ? 1.4 : 2.0);
            if (size == 64 && in >= 512 && out > 1) crowd_mult = std::min(crowd_mult, 1.35); // coalesced 8x8 exact pass
            factor *= crowd_mult;
        }
        if (step.to == Slot::result && rows_ * row_work_ > (1u << 23)) factor *= 1.35;
        return factor;
    }
    double step_cost(size_t index) const {
        const Step& step = steps_[index];
        const bool direct_first = request_.direct && index == 0;
        const double points = static_cast<double>(rows_ * row_work_);
        if (exact_) return points * pass_ns * exact_factor(step, direct_first);
        const bool wide_out = step.to == Slot::result && request_.wide;
        const bool wide_in = direct_first && request_.wide;
        const double base_ns = (wide_in && wide_out) ? wide_pass_ns * 1.45 : (wide_in || wide_out) ? wide_pass_ns : pass_ns;
        return points * base_ns * memory_factor(step, direct_first);
    }
    // Bands of the current schedule: extent, and points per step of it in the caller's rows.
    uint64_t band_extent() const {
        return band_ == no_band ? 1 : band_ == columns_band() ? in_row_ : digits_[static_cast<size_t>(band_)].extent;
    }
    uint64_t band_inner() const { return band_ == columns_band() ? 1 : digits_[static_cast<size_t>(band_)].loaded; }

    double cost(uint32_t bands) const {
        double hidden = 0, exposed = 0, hidden_steps = 0, exposed_steps = 0;
        for (size_t i = 0; i < steps_.size(); ++i) {
            const Step& step = steps_[i];
            (step.hidden ? hidden : exposed) += step_cost(i);
            (step.hidden ? hidden_steps : exposed_steps) += 1;
        }
        const double start = exact_ ? exact_dispatch_ns : dispatch_ns;
        if (band_ == no_band)
            return (request_.direct ? 0.0 : load_cost(rows_ * in_row_)) + hidden + exposed + start * (hidden_steps + exposed_steps);
        const double load = load_cost(std::max<uint64_t>(1, band_extent() / bands * band_inner()));
        // Multi-pass independent-row batches stay L2/SLC-resident when each band
        // fits inside the 48 MiB SLC (<= 32 MiB staged bytes per band).
        double slc_scale = 1.0;
        if (band_ >= 0 && band_ < static_cast<int32_t>(first_row_digit_) &&
            digits_[static_cast<size_t>(band_)].axis < 0 && hidden_steps >= 2) {
            const uint64_t total_staged_bytes = rows_ * row_work_ * 8;
            if (total_staged_bytes > (uint64_t{64} << 20)) {
                const uint64_t band_bytes = total_staged_bytes / bands;
                slc_scale = band_bytes <= (uint64_t{16} << 20) ? 0.58
                          : band_bytes <= (uint64_t{32} << 20) ? 0.72 : 1.0;
            }
        }
        const double ring_band_ns = slc_scale < 1.0 ? 5e3 : exact_band_ns;
        const double nonring_band_ns = slc_scale < 1.0 ? 0.0 : 25e3;
        const double band_work = exact_ ? 1.1 * hidden * slc_scale / bands + dispatch_ns * hidden_steps + ring_band_ns
                                        : hidden * slc_scale / bands + dispatch_ns * (hidden_steps + 1) + nonring_band_ns;
        const double contention =
            (!exact_ && slc_scale == 1.0) ? ((!request_.wide || hidden_steps <= 1) ? 0.80 : 0.18) * std::min(load, hidden) : 0.0;
        return std::max(load + band_work, load / bands + bands * band_work) + contention + exposed + start * exposed_steps;
    }

    void choose() {
        const uint32_t axes = axis_count();
        std::vector<std::vector<std::vector<uint32_t>>> options(axes);
        std::vector<std::vector<uint32_t>> splits(axes);
        for (uint32_t axis = 0; axis < axes; ++axis) {
            if (!transformed(axis)) continue;
            if (tuning_ && axis < tuning_->digits.size() && !tuning_->digits[axis].empty()) {
                options[axis] = {tuning_->digits[axis]};
            } else if (exact_) {
                if (const ExactAxis* passes = exact_axis(static_cast<int32_t>(axis))) options[axis] = exact_options(*passes, axis + 1 == axes, capacity_);
            } else {
                options[axis] = axis_options(length(axis), axis + 1 == axes, capacity_);
            }
            if (options[axis].empty()) return;
            // On its own: the fewest digits.
            splits[axis] = *std::min_element(options[axis].begin(), options[axis].end(),
                                             [](const auto& x, const auto& y) { return x.size() < y.size(); });
        }
        const auto consider = [&](const std::vector<std::vector<uint32_t>>& candidate) {
            lay_out(candidate);
            const int32_t paired = pair_digit();
            if (exact_ && real_ && !long_real_ && (paired < 0 || digits_[static_cast<size_t>(paired)].extent % 2)) return;
            const int32_t count = static_cast<int32_t>(digits_.size());
            const int32_t band_limit = request_.direct ? no_band : count;
            for (int32_t band = no_band; band <= band_limit; ++band) {
                if (tuning_ && tuning_->band_digit >= no_band && band != tuning_->band_digit) continue;
                if (long_real_ && band != no_band) continue; // columns of a real row are not neighbours of whole points
                const bool row_digit = band >= static_cast<int32_t>(first_row_digit_) && band < count;
                if (band == count && request_.transform != Transform::c2r) continue;
                if (band == count && slab_pad_) continue;
                if (row_digit && request_.transform == Transform::c2r) continue;
                schedule(band);
                if (band >= 0 && !steps_.front().hidden) continue; // nothing gained
                const uint32_t max_bands =
                    band == no_band ? 1u
                    : (band < static_cast<int32_t>(first_row_digit_) && digits_[static_cast<size_t>(band)].axis < 0 &&
                       rows_ * row_work_ * 8 >= (uint64_t{256} << 20)) ? 32u : 16u;
                for (uint32_t bands = band == no_band ? 1 : 2; bands <= max_bands; bands *= 2) {
                    if (tuning_ && tuning_->bands && band != no_band && bands != tuning_->bands) continue;
                    if (bands > band_extent() / (band >= 0 && band == paired ? 2 : 1)) break;
                    const double ns = cost(bands);
                    if (ns < best_cost_) {
                        best_cost_ = ns;
                        best_digits_ = candidate;
                        best_band_ = band;
                        best_bands_ = bands;
                    }
                }
            }
        };
        // One axis at a time takes its other splits: only the axis that is
        // transformed last gains from them.
        consider(splits);
        for (uint32_t axis = 0; axis < axes; ++axis) {
            std::vector<std::vector<uint32_t>> candidate = splits;
            for (const auto& option : options[axis]) {
                if (option == splits[axis]) continue;
                candidate[axis] = option;
                consider(candidate);
            }
        }
    }

    // ---- Dispatches -------------------------------------------------------
    static uint32_t wrap(uint64_t value) { return static_cast<uint32_t>(value); }

    static void merge(std::vector<Loop>& loops) {
        std::erase_if(loops, [](const Loop& loop) { return loop.extent == 1; });
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t i = 0; i < loops.size() && !changed; ++i) {
                for (size_t j = 0; j < loops.size() && !changed; ++j) {
                    const Loop &inner = loops[i], &outer = loops[j];
                    const uint32_t n = wrap(inner.extent);
                    if (i == j || inner.count != inner.extent || outer.in != inner.in * n || outer.out != inner.out * n ||
                        outer.point != inner.point * n || outer.mirror != inner.mirror * n || outer.prior != inner.prior * n)
                        continue;
                    Loop joined = inner;
                    joined.count *= outer.count;
                    joined.extent *= outer.extent;
                    joined.granule = inner.extent * outer.granule;
                    loops[i] = joined;
                    loops.erase(loops.begin() + static_cast<ptrdiff_t>(j));
                    changed = true;
                }
            }
        }
    }

    static MSFFTForm form(uint32_t base, const std::vector<Loop>& grid, const Loop& a, const Loop& b, uint32_t Loop::*stride,
                          uint32_t chunk_a, uint32_t chunk_b, int grid_b) {
        MSFFTForm f{};
        f.base = base;
        f.a = a.*stride;
        f.b = b.*stride;
        f.x = a.*stride * chunk_a;
        uint32_t* const places[3] = {&f.y, &f.z, &f.w};
        for (size_t i = 0; i < grid.size(); ++i) *places[i] = grid[i].*stride * (static_cast<int>(i) == grid_b ? chunk_b : 1u);
        return f;
    }

    static uint64_t largest_divisor(uint64_t n, uint64_t ceiling) {
        for (uint64_t d = std::min(n, ceiling); d > 1; --d) {
            if (n % d == 0) return d;
        }
        return 1;
    }

    // The first and the last stage have their own places, those between follow the first.
    static void place_stages(Pass& pass, const uint32_t* list, size_t count, uint32_t unused) {
        pass.radix[0] = list[0];
        pass.radix[1] = count > 2 ? list[1] : unused;
        pass.radix[2] = count > 3 ? list[2] : unused;
        pass.radix[3] = count > 1 ? list[count - 1] : unused;
    }

    // Completes `pass`, whose size, steps and bases are set, for the columns
    // `loops` count: picks the columns of a threadgroup and numbers the rest.
    // More loops than the grid has room for become several dispatches.
    bool dispatch(std::vector<Pass>& out, Pass pass, std::vector<Loop> loops, uint32_t size, uint32_t columns) {
        merge(loops);
        const bool in_rows = pass.params.in_step == 1, out_rows = pass.params.out_step == 1;
        const auto take = [&](auto&& better) {
            Loop best;
            size_t index = loops.size();
            for (size_t i = 0; i < loops.size(); ++i) {
                if (index == loops.size() || better(loops[i], loops[index])) index = i;
            }
            if (index < loops.size()) {
                best = loops[index];
                loops.erase(loops.begin() + static_cast<ptrdiff_t>(index));
            }
            return best;
        };
        const auto by_out = [](const Loop& x, const Loop& y) { return x.out < y.out; };
        const auto by_in = [](const Loop& x, const Loop& y) { return x.in < y.in; };
        Loop a, b;
        uint32_t chunk_a = 1, chunk_b = 1;
        if (!pass.split) {
            // Runs of columns that are neighbours where the pass writes (rather
            // than reads) come first; both sides need runs of 64 bytes.
            a = out_rows && !in_rows ? take(by_in) : take(by_out);
            chunk_a = static_cast<uint32_t>(std::min<uint64_t>(columns, a.extent));
            const bool transposing = !in_rows && !out_rows && a.in != 1 &&
                                     std::any_of(loops.begin(), loops.end(), [](const Loop& loop) { return loop.in == 1; });
            if (transposing) {
                b = take(by_in);
                chunk_a = std::min(chunk_a, 8u);
                chunk_b = static_cast<uint32_t>(largest_divisor(b.granule, columns / chunk_a));
                if (chunk_b > 1) pass.flags |= SM_FFT_PASS_IN_B;
            } else if (chunk_a < columns && columns / chunk_a > 1 && !loops.empty()) {
                b = take(by_out);
                chunk_b = static_cast<uint32_t>(largest_divisor(b.granule, columns / chunk_a));
            }
            pass.a = chunk_a;
            pass.b = chunk_b;
            if (a.extent % chunk_a || a.granule % chunk_a) pass.flags |= SM_FFT_PASS_LIMIT;
            pass.params.limit_x = chunk_a;
            pass.params.limit = wrap(a.count);
            pass.groups[0] = wrap((a.count + chunk_a - 1) / chunk_a);
        }
        int grid_b = -1;
        if (b.extent > 1) {
            grid_b = static_cast<int>(loops.size());
            loops.push_back(b);
        }
        if (in_rows && !out_rows) {
            // Transposing: neighbouring threadgroups read neighbours.
            std::vector<size_t> order(loops.size());
            std::iota(order.begin(), order.end(), size_t{0});
            std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return loops[x].in < loops[y].in; });
            std::vector<Loop> sorted;
            int moved = -1;
            for (const size_t i : order) {
                if (static_cast<int>(i) == grid_b) moved = static_cast<int>(sorted.size());
                sorted.push_back(loops[i]);
            }
            loops = std::move(sorted);
            grid_b = moved;
        }
        const auto counted = [&](size_t i) { return loops[i].count / (static_cast<int>(i) == grid_b ? chunk_b : 1u); };
        if (loops.size() > 3) {
            size_t extra = 0;
            for (size_t i = 0; i < loops.size(); ++i) {
                if (static_cast<int>(i) != grid_b && (static_cast<int>(extra) == grid_b || loops[i].count < loops[extra].count)) extra = i;
            }
            const Loop loop = loops[extra];
            if (loop.count > 64) return false;
            loops.erase(loops.begin() + static_cast<ptrdiff_t>(extra));
            std::vector<Loop> rest = loops;
            if (b.extent > 1) std::erase_if(rest, [&](const Loop& x) { return x.in == b.in && x.out == b.out && x.extent == b.extent; });
            for (uint64_t i = 0; i < loop.count; ++i) {
                Pass one = pass;
                one.flags &= ~(SM_FFT_PASS_IN_B | SM_FFT_PASS_LIMIT);
                one.params.in.base += wrap(i) * loop.in;
                one.params.out.base += wrap(i) * loop.out;
                one.params.point.base += wrap(i) * loop.point;
                one.params.mirror.base += wrap(i) * loop.mirror;
                one.params.prior.base += wrap(i) * loop.prior;
                std::vector<Loop> inner = rest;
                if (a.extent > 1) inner.push_back(a);
                if (b.extent > 1) inner.push_back(b);
                if (!dispatch(out, one, inner, size, columns)) return false;
            }
            return true;
        }
        pass.params.in = form(pass.params.in.base, loops, a, b, &Loop::in, chunk_a, chunk_b, grid_b);
        pass.params.out = form(pass.params.out.base, loops, a, b, &Loop::out, chunk_a, chunk_b, grid_b);
        pass.params.point = form(pass.params.point.base, loops, a, b, &Loop::point, chunk_a, chunk_b, grid_b);
        pass.params.mirror = form(pass.params.mirror.base, loops, a, b, &Loop::mirror, chunk_a, chunk_b, grid_b);
        pass.params.prior = form(pass.params.prior.base, loops, a, b, &Loop::prior, chunk_a, chunk_b, grid_b);
        const uint64_t y = loops.size() > 0 ? counted(0) : 1, z = loops.size() > 1 ? counted(1) : 1, w = loops.size() > 2 ? counted(2) : 1;
        pass.groups[1] = wrap(y);
        pass.groups[2] = wrap(z * w);
        pass.params.split_z = wrap(z);
        if (!pass.split) {
            const uint32_t points = size * chunk_a * chunk_b;
            uint32_t stages = 0, smallest = max_radix;
            if (pass.exact) {
                for (const uint32_t group : pass.radix) {
                    if (SM_FFT_GROUP_POINTS(group) == 1) continue;
                    smallest = std::min(smallest, SM_FFT_GROUP_POINTS(group));
                    ++stages;
                }
            } else {
                const uint32_t packed = packed_radices(size);
                uint32_t list[4] = {1, 1, 1, 1};
                stages = packed >> 20 & 7u;
                for (uint32_t i = 0; i < stages; ++i) {
                    list[i] = (packed >> (5 * i) & 31u) + 1;
                    smallest = std::min(smallest, list[i]);
                }
                place_stages(pass, list, stages, 1);
            }
            const uint32_t butterflies = points / smallest;
            const uint32_t rounds = (butterflies + max_threads - 1) / max_threads;
            pass.threads = (butterflies + rounds - 1) / rounds;
            const bool shares = stages > 1 || (pass.flags & SM_FFT_PASS_HALF) || pass.out_kind == SM_FFT_OUT_SPECTRUM_PAIR;
            for (const uint32_t elements : {256u, 1024u, 2048u, 4096u}) {
                pass.elements = elements;
                if (!shares || points <= elements) break;
            }
            if (pass.elements > capacity_) return false;
        }
        out.push_back(pass);
        return true;
    }

    // The digit whose neighbouring values are rows the older engine transforms
    // together: those of an exact real transform go in pairs, in natural
    // order. An inverse finds them transformed along the axis outside the
    // rows, with the low digit of the frequency where the point's first was.
    int32_t pair_digit() const {
        if (!exact_ || !real_ || long_real_) return -1;
        int32_t i = static_cast<int32_t>(first_row_digit_) - 1;
        if (i >= 0 && request_.transform == Transform::c2r) i -= digits_[static_cast<size_t>(i)].position;
        return i;
    }

    const ExactAxis* exact_axis(int32_t axis) const {
        for (const ExactAxis& each : *exact_) {
            if (static_cast<int32_t>(each.axis) == axis) return &each;
        }
        return nullptr;
    }

    // The same step of an exact plan.
    bool emit_exact_step(std::vector<Pass>& out, size_t index, uint64_t begin, uint64_t end, uint64_t granule) {
        const Step& step = steps_[index];
        const size_t from = static_cast<size_t>(step.from), to = static_cast<size_t>(step.to);
        const Digit& own = digits_[static_cast<size_t>(step.digit)];
        const ExactAxis& axis = *exact_axis(own.axis);
        const bool first = own.position == 0, final = own.weight == 1;
        const bool real_rows = real_ && own.axis == last_axis(), pairs = real_rows && !long_real_;
        const bool forward = request_.transform == Transform::r2c;
        const bool direct_first = request_.direct && index == 0;
        Pass pass;
        pass.exact = true;
        pass.source = step.from;
        pass.target = step.to;
        pass.direct_in = direct_first;
        pass.last = step.to == Slot::result;
        if (final) pass.ends = static_cast<int32_t>(&axis - exact_->data());

        // The stages that make up this digit.
        const auto before = [&](const Digit& d) { return axis.length / (d.extent * d.weight); }; // points transformed before it
        const std::vector<ExactStage> stages = exact_stages(axis);
        size_t stage = 0, count = 0;
        while (stage < stages.size() && stages[stage].before < before(own)) ++stage;
        while (stage + count < stages.size() && stages[stage + count].before < before(own) * own.extent) ++count;
        if (!count || stages[stage].before != before(own)) return false;
        const std::vector<uint32_t> groups = exact_groups(stages, stage, count);
        if (groups.empty()) return false;
        place_stages(pass, groups.data(), groups.size(), SM_FFT_GROUP(1u, 1u, 0u, 0u));
        const uint64_t start = stages[stage].start; // of the older pass under way
        pass.prior = wrap(before(own) / start);

        MSFFTPassParams& p = pass.params;
        p.split_z = 1;
        p.scale = 1.0f;
        p.half_points = wrap(spectrum_row_ - 1);
        p.after = wrap(own.weight);
        p.period = wrap(axis.length / start);
        p.length = static_cast<sm_i32>(axis.length);
        p.in_step = wrap(direct_first ? own.loaded : own.stride[from]);
        p.out_step = wrap(own.stride[to]);
        p.key_step = wrap(own.weight);
        if (final && axis.divides) pass.flags |= SM_FFT_PASS_DIVIDE;
        if (pairs) {
            pass.in_kind = forward ? SM_FFT_IN_REAL_PAIR : SM_FFT_IN_SPECTRUM_PAIR;
            pass.out_kind = forward ? SM_FFT_OUT_SPECTRUM_PAIR : SM_FFT_OUT_REAL_PAIR;
            const Digit& rows = digits_[static_cast<size_t>(pair_digit())];
            p.pair_in = wrap(rows.stride[from]);
            p.pair_out = wrap(rows.stride[to]);
        } else if (real_rows) {
            if (first) pass.in_kind = forward ? SM_FFT_IN_REAL : SM_FFT_IN_SPECTRUM;
            if (first && forward) p.in_step *= 2;
            if (first) p.in_gap = wrap(slab_pad_);
            if (final) pass.out_kind = forward ? SM_FFT_OUT_HALF : SM_FFT_OUT_REAL;
        } else if (request_.inverse) {
            if (first) pass.flags |= SM_FFT_PASS_CONJ_IN;
            if (final) pass.flags |= SM_FFT_PASS_CONJ_OUT;
        }
        const bool keyed_in = pass.in_kind == SM_FFT_IN_REAL || pass.in_kind == SM_FFT_IN_SPECTRUM;
        const bool keyed_out = pass.out_kind == SM_FFT_OUT_REAL;
        if (p.in_step == 1 && !keyed_in) pass.flags |= SM_FFT_PASS_ROWS;

        std::vector<Loop> loops;
        const auto add = [&](const Digit& d, bool banded, bool paired) {
            const bool row_digit = real_rows && d.axis == own.axis;
            Loop loop;
            loop.extent = d.extent;
            loop.count = banded ? end - begin : d.extent;
            loop.granule = banded ? granule : d.extent;
            loop.in = row_digit && keyed_in ? 0u : wrap(direct_first ? d.loaded : d.stride[from]);
            loop.out = row_digit && keyed_out ? 0u : wrap(d.stride[to]);
            if (d.axis >= 0 && d.axis == own.axis && d.weight < own.weight) loop.point = wrap(d.weight);
            if (row_digit && final) loop.mirror = wrap(d.stride[static_cast<size_t>(Slot::result)]);
            if (banded) {
                p.in.base += wrap(begin) * loop.in;
                p.out.base += wrap(begin) * loop.out;
                p.point.base += wrap(begin) * loop.point;
                p.mirror.base += wrap(begin) * loop.mirror;
            }
            if (paired) {
                loop.extent /= 2;
                loop.count /= 2;
                loop.granule = std::max<uint64_t>(loop.granule / 2, 1);
                loop.in *= 2;
                loop.out *= 2;
            }
            // Frequencies of the older pass under way. If that pass starts
            // within the digit, only the digit's high part counts.
            if (d.axis >= 0 && d.axis == own.axis && d.position < own.position && before(d) * d.extent > start) {
                const uint64_t low = before(d) < start ? start / before(d) : 1;
                if (low > 1) {
                    Loop high = loop;
                    loop.extent = loop.count = loop.granule = low;
                    high.extent = high.count = high.granule = d.extent / low;
                    for (uint32_t Loop::*const stride : {&Loop::in, &Loop::out, &Loop::point, &Loop::mirror}) high.*stride *= wrap(low);
                    high.prior = 1;
                    loops.push_back(high);
                } else {
                    loop.prior = wrap(before(d) / start);
                }
            }
            loops.push_back(loop);
        };
        const bool half_rows = real_ && !real_rows;
        const size_t digit_loops = half_rows ? first_row_digit_ : digits_.size();
        for (size_t i = 0; i < digit_loops; ++i) {
            if (static_cast<int32_t>(i) != step.digit)
                add(digits_[i], step.hidden && static_cast<int32_t>(i) == band_, pairs && static_cast<int32_t>(i) == pair_digit());
        }
        if (half_rows) {
            Digit columns;
            columns.extent = spectrum_row_;
            add(columns, step.hidden && band_ == columns_band(), false);
        }
        return dispatch(out, pass, std::move(loops), static_cast<uint32_t>(own.extent), columns_for(step));
    }

    // One step over the band [begin, end), or everything.
    bool emit_step(std::vector<Pass>& out, size_t index, uint64_t begin, uint64_t end, uint64_t granule) {
        if (exact_) return emit_exact_step(out, index, begin, end, granule);
        const Step& step = steps_[index];
        const size_t from = static_cast<size_t>(step.from), to = static_cast<size_t>(step.to);
        const Transform transform = request_.transform;
        const bool rows = request_.last && points_ > 1;
        const bool row_step = step.digit < 0 || step.digit >= static_cast<int32_t>(first_row_digit_);
        const bool single_row = rows && digits_.size() - first_row_digit_ == 1;
        const bool direct_first = request_.direct && index == 0;
        Pass pass;
        pass.source = step.from;
        pass.target = step.to;
        pass.direct_in = direct_first;
        pass.last = step.to == Slot::result;
        MSFFTPassParams& p = pass.params;
        p.split_z = 1;
        p.scale = 1.0f;
        p.half_points = wrap(points_);
        if (step.to == Slot::result) {
            pass.flags |= SM_FFT_PASS_SCALE;
            if (request_.wide) pass.out_kind = SM_FFT_OUT_C128;
            if (request_.inverse) pass.flags |= SM_FFT_PASS_CONJ_OUT;
        }
        if (index == 0 && request_.inverse) pass.flags |= SM_FFT_PASS_CONJ_IN;

        // The digits' loops: which of them the rows are made of depends on
        // whether a real transform has been split (or not yet been formed).
        const bool half_rows = (transform == Transform::r2c && !row_step) || (transform == Transform::c2r && !row_step);
        std::vector<Loop> loops;
        const auto add = [&](const Digit& d, bool banded) {
            Loop loop;
            loop.extent = d.extent;
            loop.count = banded ? end - begin : d.extent;
            loop.granule = banded ? granule : d.extent;
            loop.in = wrap(direct_first ? d.loaded : d.stride[from]);
            loop.out = wrap(d.stride[to]);
            if (step.digit >= 0) {
                const Digit& own = digits_[static_cast<size_t>(step.digit)];
                if (d.axis >= 0 && d.axis == own.axis && d.weight < own.weight) loop.point = wrap(d.weight);
                if (index_of_merge() == static_cast<int64_t>(index)) loop.mirror = row_step && d.axis == own.axis ? 0u - loop.in : loop.in;
            }
            if (banded) {
                p.in.base += wrap(begin) * loop.in;
                p.out.base += wrap(begin) * loop.out;
                p.point.base += wrap(begin) * loop.point;
                p.mirror.base += wrap(begin) * loop.mirror;
            }
            loops.push_back(loop);
        };
        const size_t digit_loops = half_rows || step.digit < 0 ? first_row_digit_ : digits_.size();
        for (size_t i = 0; i < digit_loops; ++i) {
            if (static_cast<int32_t>(i) != step.digit) add(digits_[i], step.hidden && static_cast<int32_t>(i) == band_);
        }
        if (half_rows) {
            Digit columns;
            columns.extent = points_ + 1;
            add(columns, step.hidden && band_ == columns_band());
        }

        if (step.digit < 0) {
            pass.split = true;
            pass.threads = SM_FFT_SPLIT_THREADS;
            pass.groups[0] = wrap(((points_ + 1) / 2 + SM_FFT_SPLIT_GROUP - 1) / SM_FFT_SPLIT_GROUP);
            p.in_step = p.out_step = 1;
            p.limit_x = scratch_slab_pad_ ? wrap(points_ / digits_.back().extent) : UINT32_MAX;
            p.limit = wrap(scratch_slab_pad_);
            return dispatch(out, pass, std::move(loops), 0, 0);
        }
        const Digit& d = digits_[static_cast<size_t>(step.digit)];
        const uint64_t in_stride = direct_first ? d.loaded : d.stride[from];
        p.in_step = wrap(in_stride);
        p.out_step = wrap(d.stride[to]);
        p.period = wrap(d.weight * d.extent);
        if (d.weight > 1 && d.axis >= 0) pass.flags |= SM_FFT_PASS_TWIDDLE;
        if (p.in_step == 1) pass.flags |= SM_FFT_PASS_ROWS;
        if (index_of_merge() == static_cast<int64_t>(index)) {
            pass.in_kind = direct_first && request_.wide ? SM_FFT_IN_HERMITIAN_C128 : SM_FFT_IN_HERMITIAN;
            p.key_step = wrap(d.weight);
            // Element H of a row: the start of the slab after the last.
            p.mirror.base += wrap((d.extent - 1) * in_stride + d.weight);
        } else if (direct_first) {
            if (request_.wide) pass.in_kind = request_.packed ? SM_FFT_IN_C128 : SM_FFT_IN_F64;
            else if (!request_.packed) pass.in_kind = SM_FFT_IN_F32;
        }
        if (transform == Transform::r2c && row_step && single_row) pass.flags |= SM_FFT_PASS_HALF;
        return dispatch(out, pass, std::move(loops), static_cast<uint32_t>(d.extent), columns_for(step));
    }
    // The step that forms the packed points of an inverse real transform.
    int64_t index_of_merge() const {
        if (request_.transform != Transform::c2r) return -1;
        for (size_t i = 0; i < steps_.size(); ++i) {
            if (steps_[i].digit == static_cast<int32_t>(first_row_digit_)) return static_cast<int64_t>(i);
        }
        return -1;
    }

    std::shared_ptr<const Plan> emit() {
        auto plan = std::make_shared<Plan>();
        const bool uses_staging =
            !request_.direct ||
            std::any_of(steps_.begin(), steps_.end(), [](const Step& s) { return s.to == Slot::staging; }) ||
            std::any_of(steps_.begin() + 1, steps_.end(), [](const Step& s) { return s.from == Slot::staging; });
        plan->uses_staging = uses_staging;
        plan->staging_points = uses_staging ? staging_points_ : 0;
        const bool scratch = std::any_of(steps_.begin(), steps_.end(), [](const Step& s) { return s.to == Slot::scratch; });
        plan->scratch_points = scratch ? scratch_points_ : 0;
        plan->result_points = result_points_;
        plan->passes = static_cast<uint32_t>(steps_.size());
        plan->predicted_ns = best_cost_;
        if (exact_) {
            plan->axes = *exact_;
            plan->description = "exact ";
        }
        if ((uses_staging && staging_points_ >= max_points) || scratch_points_ >= max_points || result_points_ >= max_points)
            return nullptr;

        // Where the points go.
        Load& load = plan->load;
        load.rows = rows_;
        for (size_t i = 0; i < first_row_digit_; ++i) load.levels.push_back({digits_[i].extent, digits_[i].stride[0]});
        if (slab_pad_) {
            load.run = staged_run();
            load.row = real_ ? spectrum_row_ - 1 : points_;
            load.levels.push_back({load.row / load.run, digits_[first_row_digit_].stride[0]});
            load.overlap = in_row_ - load.row;
        } else {
            load.run = load.row = in_row_;
        }
        while (!load.levels.empty() && load.overlap == 0 && load.levels.back().stride == load.run) {
            load.run *= load.levels.back().count;
            load.levels.pop_back();
        }
        for (size_t i = load.levels.size(); i-- > 1;) {
            if (load.levels[i - 1].stride == load.levels[i].stride * load.levels[i].count) {
                load.levels[i - 1] = {load.levels[i - 1].count * load.levels[i].count, load.levels[i].stride};
                load.levels.erase(load.levels.begin() + static_cast<ptrdiff_t>(i));
            }
        }

        // Bands start at multiples of 64 columns where neighbours are neighbours in memory.
        const uint64_t extent = band_extent();
        std::vector<uint64_t> edges = {0};
        if (band_ != no_band) {
            const uint64_t unit = band_inner() == 1 ? 64 : band_ == pair_digit() ? 2 : 1;
            for (uint32_t i = 1; i < best_bands_; ++i) {
                const uint64_t edge = extent * i / best_bands_ / unit * unit;
                if (edge > edges.back()) edges.push_back(edge);
            }
            load.inner = band_inner();
            // Whole rows of a padded inverse real transform: H points and the overlap.
            if (load.overlap && band_ < static_cast<int32_t>(first_row_digit_)) load.inner = load.inner / in_row_ * load.row;
            load.extent = extent;
            load.outer = load.rows * load.row / (load.extent * load.inner);
        } else {
            load.inner = load.rows * load.row;
        }
        edges.push_back(extent);
        uint64_t granule = 0;
        for (size_t i = 0; i + 1 < edges.size(); ++i) granule = std::gcd(granule, edges[i + 1] - edges[i]);
        for (size_t i = 0; i + 1 < edges.size(); ++i) {
            Band band;
            band.begin = edges[i];
            band.end = edges[i + 1];
            for (size_t step = 0; step < steps_.size(); ++step) {
                if (steps_[step].hidden && !emit_step(band.passes, step, band.begin, band.end, granule)) return nullptr;
            }
            plan->bands.push_back(std::move(band));
        }
        for (size_t step = 0; step < steps_.size(); ++step) {
            if (!steps_[step].hidden && !emit_step(plan->rest, step, 0, extent, extent)) return nullptr;
        }

        // "axis 0: 128x32; axis 1: 4096; 4 bands of axis 0"
        int32_t axis = -2;
        for (const Step& step : steps_) {
            if (step.digit < 0) {
                plan->description += " split";
                continue;
            }
            const Digit& d = digits_[static_cast<size_t>(step.digit)];
            if (d.axis != axis) {
                plan->description += (axis == -2 ? "axis " : "; axis ") + std::to_string(d.axis) + ": ";
                axis = d.axis;
            } else {
                plan->description += "x";
            }
            plan->description += std::to_string(d.extent);
        }
        if (plan->bands.size() > 1) {
            plan->description += "; " + std::to_string(plan->bands.size()) + " bands of ";
            plan->description += std::to_string(load.outer) + "x" + std::to_string((edges[1] - edges[0]) * load.inner) + " points";
        }
        return plan;
    }

    const Request& request_;
    const Tuning* tuning_;
    const Exact* exact_;
    uint32_t capacity_;
    bool real_ = false;
    bool long_real_ = false; // exact: real rows of several passes
    uint64_t points_ = 0;    // complex points along the last axis: n, or n / 2 for real transforms unless exact
    uint64_t spectrum_row_ = 0; // n / 2 + 1
    uint64_t row_work_ = 0;  // points per row that a pass moves
    uint64_t in_row_ = 0, out_row_ = 0, rows_ = 0;

    std::vector<Digit> digits_;       // outermost first
    size_t first_row_digit_ = 0;      // those of the last axis
    uint64_t slab_pad_ = 0, scratch_slab_pad_ = 0;
    uint64_t staged_row_ = 0, staging_points_ = 0, scratch_points_ = 0, result_points_ = 0;
    std::vector<Step> steps_;
    int32_t band_ = no_band;

    double best_cost_ = 1e301;
    std::vector<std::vector<uint32_t>> best_digits_;
    int32_t best_band_ = no_band;
    uint32_t best_bands_ = 1;
};
} // namespace

std::vector<uint32_t> radices(uint32_t digit, uint32_t stages) {
    std::vector<uint32_t> result;
    if (digit < 2 || digit > row_capacity || stage_count(digit) == 0 || stage_count(digit) > stages) return result;
    const uint32_t packed = packed_radices(digit);
    for (uint32_t i = 0; i < stage_count(digit); ++i) result.push_back((packed >> (5 * i) & 31u) + 1);
    return result;
}

bool covers(const Request& request) { return Planner(request, Limits{}, nullptr).describe(); }

std::shared_ptr<const Plan> build(const Request& request, const Limits& limits, const Tuning* tuning, const Exact* exact) {
    return Planner(request, limits, tuning, exact).build();
}
} // namespace sm::detail::fft::stream
