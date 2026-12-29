// CPU rank filters by selection networks (rank_network.hpp): many windows at
// once in the input's own type. Rows are extended by the boundary mode and
// split into the program's phases once, then shared by all windows they meet.
// The channels of a pixel are filtered one after the other.
// Results of windows with NaNs or zeros of both signs depend on SciPy's order of
// comparisons: these are recomputed, in bulk where all samples of a window compare
// alike, as in masked images, and else one window at a time. In loose calls a zero may
// be of either sign, and NaNs rank above every number, as numpy.sort has them.
#include "core/lane_memory.hpp"
#include "morphology.hpp"
#include "rank_machine.hpp"
#include "rank_select.hpp"
#include "row_layout.hpp"
#include "sm/detail/parallel.hpp"
#include "shares.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <list>
#include <mutex>
#include <type_traits>

namespace sm::detail::ndimage {
namespace {

using network::Machine;
using network::Program;

// Everything the lanes share about one call.
struct Layout {
    RowLayout rows;
    std::vector<std::vector<network::Tap>> taps;  // per output row computed together, in footprint order

    explicit Layout(const RankPlan& plan) : rows(plan.shape, plan.taps.taps, 32) {
        // Two output rows share most samples of every column of a tall window.
        const size_t sources = rows.sources.size();
        bool tall = false;
        for (size_t s = 1; s < sources && rows.axes; ++s) tall |= rows.sources[s][rows.axes - 1] != rows.sources[0][rows.axes - 1];
        taps.resize(tall && rows.height > 1 ? 2 : 1);
        std::vector<int> below(sources);  // the source one row further down
        for (size_t s = 0; s < sources && taps.size() == 2; ++s) {
            RowLayout::Offsets offsets = rows.sources[s];
            ++offsets[rows.axes - 1];
            below[s] = rows.source(offsets);
        }
        for (const RowLayout::Tap& tap : rows.taps) {
            const int column = static_cast<int>(tap.column - rows.left);
            taps[0].push_back({tap.source, column});
            if (taps.size() == 2) taps[1].push_back({below[static_cast<size_t>(tap.source)], column});
        }
    }
};

// Planning takes longer than filtering a small array: the last programs are
// kept, and one that is not worth its planning for a single call (`once`) is
// only planned when it is asked for again. Null if there is none yet.
std::shared_ptr<const Program> find_program(const Layout& layout, int rank, bool once) {
    std::vector<int32_t> key{rank, static_cast<int32_t>(layout.taps.size())};
    for (const auto& taps : layout.taps)
        for (const network::Tap& tap : taps) key.push_back(tap.row), key.push_back(tap.column);
    using Entry = std::pair<std::vector<int32_t>, std::shared_ptr<const Program>>;
    static std::mutex mutex;
    static std::list<Entry> recent;
    {
        std::lock_guard lock(mutex);
        const auto entry = std::find_if(recent.begin(), recent.end(), [&](const Entry& e) { return e.first == key; });
        if (entry != recent.end()) {
            recent.splice(recent.begin(), recent, entry);
            if (entry->second) return entry->second;
        } else {
            recent.emplace_front(key, nullptr);
            if (recent.size() > 32) recent.pop_back();
            if (once) return nullptr;
        }
    }
    auto program = std::make_shared<const Program>(network::plan(layout.taps, static_cast<int>(layout.rows.sources.size()), rank));
    std::lock_guard lock(mutex);
    const auto entry = std::find_if(recent.begin(), recent.end(), [&](const Entry& e) { return e.first == key; });
    if (entry != recent.end()) entry->second = program;
    return program;
}

// Estimated cycles for each pixel of the output rows computed together.
double cycles_per_group(const Program& program, size_t simd_lanes) noexcept {
    return program.cycles / (program.phases * static_cast<double>(simd_lanes)) + 2.0 * program.rows;
}

// One lane: its machine and the source rows it has prepared.
template<class In> class Lane {
    using T = typename Samples<In>::T;
    static constexpr size_t vector = simd::Lanes<T>::count;

public:
    // `segment` is the most pixels a run gets.
    Lane(const RankPlan& plan, const Layout& layout, const Program& program, const In* input, In cval, size_t segment, bool loose, bool stream_out)
        : plan_(plan), loose_(loose), stream_out_(stream_out), rows_(layout.rows), taps_(layout.taps), program_(program), machine_(program), input_(input), cval_(cval),
          phases_(static_cast<size_t>(program.phases)), channels_(static_cast<size_t>(layout.rows.channels)),
          sources_(layout.rows.sources.size()), slots_(2 * sources_ * channels_), at_(sources_ * channels_), wanted_(sources_),
          pointers_(sources_ * phases_), window_(plan.taps.taps.size()), samples_of_(window_.size()), alike_(machine_.tiles()) {
        const size_t tiles = segment / phases_ + 1 + static_cast<size_t>(program.reach) + 2 * vector;
        stride_ = (tiles * sizeof(T) + 127) / 128 * 128 / sizeof(T);
        samples_.reserve(stride_ * phases_ * slots_.size() + 128 / sizeof(T));
        const size_t chunk = machine_.tiles() * phases_;
        buffer_.reserve(chunk * channels_ * taps_.size());
        if (channels_ > 1) {
            gathered_.reserve(stride_ * phases_);
            pixels_.reserve(chunk * channels_);
        }
    }

    // Output rows r .. r + program.rows - 1, which lie in one plane if they exist, pixels x .. x + n - 1.
    void run(int64_t r, int64_t x, size_t n, void* output) {
        const RowLayout::Offsets at = rows_.position(r);
        for (size_t s = 0; s < sources_; ++s) wanted_[s] = rows_.row_of(at, rows_.sources[s], plan_.mode);
        for (size_t c = 0; c < channels_; ++c) prepare(c, x, n);
        const int rows = rows_.axes ? static_cast<int>(std::min<int64_t>(program_.rows, rows_.height - at[rows_.axes - 1])) : 1;
        const size_t tiles = (n + phases_ - 1) / phases_, step = machine_.tiles();
        for (size_t t = 0; t < tiles; t += step) {
            const size_t count = std::min(step, tiles - t), pixels = std::min(count * phases_, n - t * phases_);
            for (size_t c = 0; c < channels_; ++c) {
                for (size_t s = 0; s < sources_; ++s)
                    for (size_t phase = 0; phase < phases_; ++phase)
                        pointers_[s * phases_ + phase] = row(at_[c * sources_ + s]) + phase * stride_ + t;
                machine_.run(pointers_.data(), count);
                if constexpr (std::is_floating_point_v<In>) {
                    if (loose_ && !expect_nans_ && gave_nan(count)) {
                        expect_nans_ = true;
                        for (size_t slot = 0; slot < slots_.size(); ++slot)
                            if (slots_[slot].n) take_nans(slot);
                        machine_.run(pointers_.data(), count);
                    }
                }
                for (int k = 0; k < rows; ++k) {
                    T* values = buffer_.get() + (static_cast<size_t>(k) * channels_ + c) * step * phases_;
                    const size_t to = place(r + k, x, t);
                    const bool direct = std::is_same_v<In, T> && plan_.in_dtype == plan_.out_dtype && channels_ == 1;
                    if (direct) values = static_cast<T*>(output) + to;
                    const bool stream = direct && stream_out_;
                    const bool all_nonzero = stream ? join<true>(static_cast<size_t>(k), values, pixels)
                                                    : join<false>(static_cast<size_t>(k), values, pixels);
                    if constexpr (std::is_floating_point_v<In>) {
                        if (loose_) {
                            if (expect_nans_) put_nans(c, static_cast<size_t>(k), t * phases_, values, pixels);
                        } else if (!all_nonzero) {
                            repair(c, static_cast<size_t>(k), t * phases_, values, pixels);
                        }
                    }
                    if (channels_ == 1 && !direct) write(values, pixels, output, to);
                }
            }
            if (channels_ == 1) continue;
            for (int k = 0; k < rows; ++k) {
                interleave(buffer_.get() + static_cast<size_t>(k) * channels_ * step * phases_, step * phases_, pixels);
                write(pixels_.get(), pixels * channels_, output, place(r + k, x, t));
            }
        }
    }

private:
    struct Slot {
        int64_t row = INT64_MIN, x = -1;
        size_t n = 0;
        uint64_t used = 0;
        int8_t negative_zero = -1;  // not known yet
        bool nans = false;          // which row() has infinities for, and raw() has not
    };
    T* row(size_t slot) const noexcept { return samples_.get() + slot * phases_ * stride_; }
    T* raw(size_t slot) const noexcept { return slots_[slot].nans ? raw_.get() + slot * phases_ * stride_ : row(slot); }
    // The output element of tile t of a run.
    size_t place(int64_t r, int64_t x, size_t t) const noexcept {
        return (static_cast<size_t>(r * rows_.pixels + x) + t * phases_) * channels_;
    }

    // Finds or loads one channel of every source row.
    void prepare(size_t c, int64_t x, size_t n) {
        const auto slots = slots_.begin() + static_cast<ptrdiff_t>(c * 2 * sources_);
        const auto at = at_.begin() + static_cast<ptrdiff_t>(c * sources_);
        ++clock_;
        const auto find = [&](size_t s) {
            for (size_t k = 0; k < 2 * sources_; ++k) {
                Slot& slot = slots[static_cast<ptrdiff_t>(k)];
                if (slot.row != wanted_[s] || slot.x != x || slot.n != n) continue;
                slot.used = clock_;
                return static_cast<size_t>(&slot - slots_.data());
            }
            return SIZE_MAX;
        };
        for (size_t s = 0; s < sources_; ++s) at[static_cast<ptrdiff_t>(s)] = find(s);
        size_t next = 0;
        for (size_t s = 0; s < sources_; ++s) {
            size_t& found = at[static_cast<ptrdiff_t>(s)];
            if (found != SIZE_MAX) continue;
            found = find(s);  // boundary modes repeat rows
            if (found != SIZE_MAX) continue;
            while (slots[static_cast<ptrdiff_t>(next)].used == clock_) ++next;
            Slot& slot = slots[static_cast<ptrdiff_t>(next)];
            slot = {wanted_[s], x, n, clock_, -1, false};
            found = static_cast<size_t>(&slot - slots_.data());
            load(wanted_[s], c, x, n, row(found));
            if constexpr (std::is_floating_point_v<In>)
                if (expect_nans_) take_nans(found);
        }
    }
    size_t held(size_t n) const noexcept { return (n + phases_ - 1) / phases_ + static_cast<size_t>(program_.reach) + vector; }  // of each phase

    // Sample i of a segment is channel c of the extended row's pixel x + left - lead + i.
    void load(int64_t id, size_t c, int64_t x, size_t n, T* to) const {
        const size_t count = held(n) * phases_;
        const int64_t start = x + rows_.left - program_.lead, width = rows_.pixels;
        const auto put = [&](size_t i, In value) { to[i % phases_ * stride_ + i / phases_] = Samples<In>::load(value); };
        if (id < 0) {
            for (size_t i = 0; i < count; ++i) put(i, cval_);
            return;
        }
        const In* const from = input_ + id * rows_.width() + c;
        const int64_t step = rows_.channels;
        const auto edge = [&](size_t i) {
            const int64_t pixel = extend(start + static_cast<int64_t>(i), width, plan_.mode);
            put(i, pixel < 0 ? cval_ : from[pixel * step]);
        };
        size_t inside = static_cast<size_t>(std::clamp<int64_t>(-start, 0, static_cast<int64_t>(count)));
        const size_t outside = static_cast<size_t>(std::clamp<int64_t>(width - start, static_cast<int64_t>(inside), static_cast<int64_t>(count)));
        for (size_t i = 0; i < inside; ++i) edge(i);
        for (size_t i = outside; i < count; ++i) edge(i);
        for (; inside < outside && inside % phases_; ++inside) put(inside, from[(start + static_cast<int64_t>(inside)) * step]);
        const size_t tiles = (outside - inside) / phases_;
        const In* first = from + (start + static_cast<int64_t>(inside)) * step;
        if (step > 1) {
            gather(first, tiles * phases_, gathered_.get());
            first = gathered_.get();
        }
        T* const split = to + inside / phases_;
        if (phases_ == 1) split_phases<1>(first, tiles, split);
        else if (phases_ == 2) split_phases<2>(first, tiles, split);
        else split_phases<4>(first, tiles, split);
        for (inside += tiles * phases_; inside < outside; ++inside) put(inside, from[(start + static_cast<int64_t>(inside)) * step]);
    }
    template<size_t P> void split_phases(const In* __restrict from, size_t tiles, T* __restrict to) const {
        const size_t stride = stride_;
        size_t t = 0;
        if constexpr (std::is_same_v<In, T> && P == 1) {
            std::memcpy(to, from, tiles * sizeof(T));
            return;
        }
        if constexpr (std::is_same_v<In, T> && (P == 2 || P == 4)) {
            using L = simd::Lanes<T>;
            using V = typename L::V;
            constexpr size_t W = L::count;
            for (; t + W <= tiles; t += W) {
                V v[P];
                simd::Interleaved<static_cast<int>(P)>::load(from + t * P, v);
                for (size_t phase = 0; phase < P; ++phase) L::store(to + phase * stride + t, v[phase]);
            }
        }
        for (; t < tiles; ++t)
            for (size_t phase = 0; phase < P; ++phase) to[phase * stride + t] = Samples<In>::load(from[t * P + phase]);
    }
    // Loops over channels, with the number known to the compiler where it is common.
    template<class F> void with_channels(F&& f) const {
        if (channels_ == 2) f(std::integral_constant<size_t, 2>{});
        else if (channels_ == 3) f(std::integral_constant<size_t, 3>{});
        else if (channels_ == 4) f(std::integral_constant<size_t, 4>{});
        else f(channels_);
    }
    void gather(const In* __restrict from, size_t n, In* __restrict to) const {
        with_channels([&](auto step) { for (size_t i = 0; i < n; ++i) to[i] = from[i * step]; });
    }
    void interleave(const T* __restrict from, size_t distance, size_t pixels) const {
        In* const __restrict to = pixels_.get();
        with_channels([&](auto step) {
            for (size_t i = 0; i < pixels; ++i)
                for (size_t c = 0; c < step; ++c) to[i * step + c] = Samples<In>::value(from[c * distance + i]);
        });
    }

    // Interleaves the phases of output row k, tracking whether all floating-point outputs are nonzero.
    template<bool Stream = false>
    bool join(size_t k, T* __restrict to, size_t pixels) const {
        using L = simd::Lanes<T>;
        using V = typename L::V;
        constexpr size_t W = L::count;
        simd::NonzeroTracker<T> tracker;
        const T* phase[4];
        for (size_t p = 0; p < phases_; ++p) phase[p] = machine_.result(k * phases_ + p);
        if (phases_ == 1) {
            size_t x = 0;
            for (; x + 4 * W <= pixels; x += 4 * W) {
                const V v0 = L::load(phase[0] + x), v1 = L::load(phase[0] + x + W);
                const V v2 = L::load(phase[0] + x + 2 * W), v3 = L::load(phase[0] + x + 3 * W);
                simd::store_pair<T, Stream>(to + x, v0, v1);
                simd::store_pair<T, Stream>(to + x + 2 * W, v2, v3);
                tracker.update4(v0, v1, v2, v3);
            }
            for (; x + W <= pixels; x += W) {
                const V v = L::load(phase[0] + x);
                L::store(to + x, v);
                tracker.update(v);
            }
            for (; x < pixels; ++x) {
                const T v = phase[0][x];
                to[x] = v;
                tracker.update_scalar(v);
            }
            return tracker.all_nonzero();
        }
        const size_t whole = pixels / phases_;
        if (phases_ == 2) {
            const T *__restrict a = phase[0], *__restrict b = phase[1];
            size_t t = 0;
            for (; t + W <= whole; t += W) {
                const V v0 = L::load(a + t), v1 = L::load(b + t);
                if constexpr (Stream && sizeof(T) <= 8) {
                    if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>) {
                        const V v[2] = {v0, v1};
                        simd::Interleaved<2>::store(to + 2 * t, v);
                    } else {
                        simd::store_pair<T, true>(to + 2 * t, L::zip1(v0, v1), L::zip2(v0, v1));
                    }
                } else {
                    const V v[2] = {v0, v1};
                    simd::Interleaved<2>::store(to + 2 * t, v);
                }
                tracker.update2(v0, v1);
            }
            for (; t < whole; ++t) {
                const T va = a[t], vb = b[t];
                to[2 * t] = va; to[2 * t + 1] = vb;
                tracker.update_scalar(va); tracker.update_scalar(vb);
            }
        } else {
            const T *__restrict a = phase[0], *__restrict b = phase[1], *__restrict c = phase[2], *__restrict d = phase[3];
            size_t t = 0;
            for (; t + W <= whole; t += W) {
                const V va = L::load(a + t), vb = L::load(b + t), vc = L::load(c + t), vd = L::load(d + t);
                if constexpr (Stream && sizeof(T) <= 4) {
                    const V ac0 = L::zip1(va, vc), ac1 = L::zip2(va, vc);
                    const V bd0 = L::zip1(vb, vd), bd1 = L::zip2(vb, vd);
                    simd::store_pair<T, true>(to + 4 * t, L::zip1(ac0, bd0), L::zip2(ac0, bd0));
                    simd::store_pair<T, true>(to + 4 * t + 2 * W, L::zip1(ac1, bd1), L::zip2(ac1, bd1));
                } else if constexpr (Stream && std::is_same_v<T, double>) {
                    const V ab0 = L::zip1(va, vb), ab1 = L::zip2(va, vb);
                    const V cd0 = L::zip1(vc, vd), cd1 = L::zip2(vc, vd);
                    simd::store_pair<T, true>(to + 4 * t, ab0, cd0);
                    simd::store_pair<T, true>(to + 4 * t + 2 * W, ab1, cd1);
                } else {
                    const V v[4] = {va, vb, vc, vd};
                    simd::Interleaved<4>::store(to + 4 * t, v);
                }
                tracker.update4(va, vb, vc, vd);
            }
            for (; t < whole; ++t) {
                const T va = a[t], vb = b[t], vc = c[t], vd = d[t];
                to[4 * t] = va; to[4 * t + 1] = vb; to[4 * t + 2] = vc; to[4 * t + 3] = vd;
                tracker.update_scalar(va); tracker.update_scalar(vb);
                tracker.update_scalar(vc); tracker.update_scalar(vd);
            }
        }
        for (size_t x = whole * phases_; x < pixels; ++x) {
            const T v = phase[x % phases_][whole];
            to[x] = v;
            tracker.update_scalar(v);
        }
        return tracker.all_nonzero();
    }

    // Puts infinities in the place of a row's NaNs.
    void take_nans(size_t slot) {
        T* const samples = row(slot);
        bool nans = false;
        for (size_t phase = 0; phase < phases_ && !nans; ++phase) nans = simd::has_nan(samples + phase * stride_, held(slots_[slot].n));
        if (!nans) return;
        raw_.reserve(stride_ * phases_ * slots_.size());
        std::memcpy(raw_.get() + slot * phases_ * stride_, samples, phases_ * stride_ * sizeof(T));
        simd::replace_nans(samples, phases_ * stride_, std::numeric_limits<T>::infinity());
        slots_[slot].nans = true;
    }
    // Whether some window of the machine's last run held a NaN: the result is then one.
    bool gave_nan(size_t count) const noexcept {
        for (size_t i = 0; i < taps_.size() * phases_; ++i)
            if (simd::has_nan(machine_.result(i), count)) return true;
        return false;
    }
    // Results of infinity are NaN where a window has too few numbers.
    void put_nans(size_t c, size_t k, size_t x, T* values, size_t pixels) {
        bool nans = false, infinite = false;
        for (size_t s = 0; s < sources_; ++s) nans |= slots_[at_[c * sources_ + s]].nans;
        if (!nans) return;
        for (size_t i = 0; i < pixels; ++i) infinite |= values[i] == std::numeric_limits<T>::infinity();
        if (!infinite) return;
        const std::vector<network::Tap>& taps = taps_[k];
        for (size_t phase = 0; phase < std::min(phases_, pixels); ++phase) {
            const size_t count = (pixels - phase + phases_ - 1) / phases_;
            Mark* const __restrict numbers = alike_.data();
            std::fill_n(numbers, count, Mark{0});
            for (const network::Tap& tap : taps) {
                const size_t at = x + phase + static_cast<size_t>(program_.lead + tap.column);
                const T* const __restrict from = raw(at_[c * sources_ + static_cast<size_t>(tap.row)]) + at % phases_ * stride_ + at / phases_;
                for (size_t i = 0; i < count; ++i) numbers[i] += from[i] == from[i];
            }
            for (size_t i = 0; i < count; ++i)
                if (values[phase + i * phases_] == std::numeric_limits<T>::infinity() && numbers[i] <= plan_.rank)
                    values[phase + i * phases_] = std::numeric_limits<T>::quiet_NaN();
        }
    }

    // A network gives NaN for a window that holds any NaN, and a zero of
    // unspecified sign for one with both. The latter needs a -0.0 in some source row.
    void repair(size_t c, size_t k, size_t x, T* values, size_t pixels) {
        bool nans = false, zeros = false;
        for (size_t i = 0; i < pixels; ++i) nans |= values[i] != values[i], zeros |= values[i] == 0;
        // Zeros first: windows with NaNs may turn out to give one.
        if (zeros && any_negative_zero(c)) repair(c, k, x, values, pixels, false);
        if (nans) repair(c, k, x, values, pixels, true);
    }
    void repair(size_t c, size_t k, size_t x, T* values, size_t pixels, bool nan) {
        const std::vector<network::Tap>& taps = taps_[k];
        const auto wrong = [&](T value) { return nan ? value != value : value == 0; };
        const auto samples_of = [&](size_t tap, size_t phase) {
            const size_t at = x + phase + static_cast<size_t>(program_.lead + taps[tap].column);
            return row(at_[c * sources_ + static_cast<size_t>(taps[tap].row)]) + at % phases_ * stride_ + at / phases_;
        };
        const bool uniform = all_alike(c, x / phases_, (pixels + phases_ - 1) / phases_, nan);
        for (size_t phase = 0; phase < std::min(phases_, pixels); ++phase) {
            const size_t count = (pixels - phase + phases_ - 1) / phases_;
            if (uniform) {
                const T* const chosen = samples_of(tap_among_alike(nan), phase);
                for (size_t i = 0; i < count; ++i) values[phase + i * phases_] = nan ? quiet(chosen[i]) : chosen[i];
                continue;
            }
            size_t left = 0;
            for (size_t i = 0; i < count; ++i) left += wrong(values[phase + i * phases_]);
            if (!left) continue;
            for (size_t t = 0; t < taps.size(); ++t) samples_of_[t] = samples_of(t, phase);
            const T* const chosen = left > 1 && find_alike(count, nan) ? samples_of_[tap_among_alike(nan)] : nullptr;
            for (size_t i = 0; i < count; ++i) {
                T& value = values[phase + i * phases_];
                if (!wrong(value)) continue;
                if (chosen && alike_[i]) {
                    value = nan ? quiet(chosen[i]) : chosen[i];
                    continue;
                }
                for (size_t t = 0; t < taps.size(); ++t) window_[t] = static_cast<double>(samples_of_[t][i]);
                value = static_cast<T>(select_rank(window_.data(), window_.size(), plan_.rank, Order::scipy));
            }
        }
    }
    static T quiet(T value) noexcept {  // as float32 becomes on the way through double
        if constexpr (std::is_same_v<T, float>) return std::bit_cast<float>(std::bit_cast<uint32_t>(value) | 0x00400000u);
        else return value;
    }
    // Whether tiles t .. t + count - 1 see nothing but zeros, or nothing but NaNs.
    bool all_alike(size_t c, size_t t, size_t count, bool nan) const noexcept {
        for (size_t s = 0; s < sources_; ++s)
            for (size_t phase = 0; phase < phases_; ++phase) {
                const T* const from = row(at_[c * sources_ + s]) + phase * stride_ + t;
                bool alike = true;
                if (nan) for (size_t i = 0; i < count + static_cast<size_t>(program_.reach); ++i) alike &= from[i] != from[i];
                else for (size_t i = 0; i < count + static_cast<size_t>(program_.reach); ++i) alike &= from[i] == 0;
                if (!alike) return false;
            }
        return true;
    }
    // Marks the windows of nothing but zeros, or nothing but NaNs. False if there are none.
    bool find_alike(size_t count, bool nan) noexcept {
        Mark* const __restrict alike = alike_.data();
        std::fill_n(alike, count, ~Mark{0});
        for (size_t t = 0; t < window_.size(); ++t) {
            const T* const __restrict from = samples_of_[t];
            Mark any = 0;
            if (nan) for (size_t i = 0; i < count; ++i) any |= alike[i] &= from[i] != from[i] ? ~Mark{0} : Mark{0};
            else for (size_t i = 0; i < count; ++i) any |= alike[i] &= from[i] == 0 ? ~Mark{0} : Mark{0};
            if (!any) return false;
        }
        return true;
    }
    // The tap whose sample the scalar selection returns if all compare alike: its
    // comparisons then have the same outcomes whatever the samples are.
    size_t tap_among_alike(bool nan) {
        size_t& tap = among_alike_[nan];
        if (tap != SIZE_MAX) return tap;
        const size_t n = window_.size();
        if (nan) {  // the payload tells
            constexpr uint64_t pattern = uint64_t{0x7ff8} << 48;
            for (size_t t = 0; t < n; ++t) window_[t] = std::bit_cast<double>(pattern | t);
            return tap = static_cast<size_t>(std::bit_cast<uint64_t>(select_rank(window_.data(), n, plan_.rank, Order::scipy)) & ~pattern);
        }
        size_t found = 0;  // bit by bit from the sign
        for (size_t bit = 1; bit < n; bit *= 2) {
            for (size_t t = 0; t < n; ++t) window_[t] = t & bit ? -0.0 : 0.0;
            if (std::signbit(select_rank(window_.data(), n, plan_.rank, Order::scipy))) found |= bit;
        }
        return tap = found;
    }
    bool any_negative_zero(size_t c) {
        for (size_t s = 0; s < sources_; ++s) {
            Slot& slot = slots_[at_[c * sources_ + s]];
            if (slot.negative_zero < 0)
                slot.negative_zero = simd::has_negative_zero(row(at_[c * sources_ + s]),
                                                             (phases_ - 1) * stride_ + slot.n / phases_ + 1 + static_cast<size_t>(program_.reach));
            if (slot.negative_zero) return true;
        }
        return false;
    }

    template<class V> void write(const V* values, size_t n, void* output, size_t at) const {
        const auto value = [](V v) {
            if constexpr (std::is_same_v<V, In>) return v;
            else return Samples<In>::value(v);
        };
        if (plan_.in_dtype == plan_.out_dtype) {
            In* const to = static_cast<In*>(output) + at;
            for (size_t i = 0; i < n; ++i) to[i] = value(values[i]);
            return;
        }
        double wide[256];
        for (size_t i = 0; i < n; i += 256) {
            const size_t m = std::min<size_t>(256, n - i);
            for (size_t j = 0; j < m; ++j) wide[j] = static_cast<double>(value(values[i + j]));
            store_dense_row(plan_.out_dtype, output, at + i, wide, m);
        }
    }

    const RankPlan& plan_;
    const bool loose_;
    const bool stream_out_;
    bool expect_nans_ = false;
    const RowLayout& rows_;
    const std::vector<std::vector<network::Tap>>& taps_;
    const Program& program_;
    Machine<T> machine_;
    const In* input_;
    In cval_;
    size_t phases_, channels_, sources_, stride_ = 0;
    std::vector<Slot> slots_;           // per channel, twice as many as sources
    std::vector<size_t> at_;            // slot of each source row, per channel
    std::vector<int64_t> wanted_;       // row number of each source, or -1 for the constant
    std::vector<const T*> pointers_;
    std::vector<double> window_;
    using Mark = std::conditional_t<sizeof(T) == 8, uint64_t, std::conditional_t<sizeof(T) == 4, uint32_t, T>>;
    std::vector<const T*> samples_of_;  // of a repair: per tap
    std::vector<Mark> alike_;           // per window
    size_t among_alike_[2] = {SIZE_MAX, SIZE_MAX};
    cpu::LaneArray<T> samples_, raw_, buffer_;
    cpu::LaneArray<In> gathered_, pixels_;
    uint64_t clock_ = 0;
};

// False if more than `patience` samples have to be selected from one window at a time.
template<class In> void filter(const RankPlan& plan, const Layout& layout, const Program& program, const void* input, void* output, bool loose) {
    using T = typename Samples<In>::T;
    const RowLayout& all = layout.rows;
    const In cval = array::cast_double_ndimage<In>(plan.cval);
    const int64_t rows = program.rows, groups = (all.height + rows - 1) / rows, planes = all.rows / all.height;
    const double cycles = cycles_per_group(program, simd::Lanes<T>::count);

    // Rows are cut where the prepared samples would outgrow the L2 cache, and
    // finer where there are too few of them for all lanes.
    const uint64_t wanted = 4 * parallel::hardware_lanes(), stacks = static_cast<uint64_t>(planes * groups);
    const uint64_t width = static_cast<uint64_t>(all.pixels), channels = static_cast<uint64_t>(all.channels);
    uint64_t segment = std::max<uint64_t>((uint64_t{64} << 10) / sizeof(T) / channels, 256);
    if (stacks < wanted) segment = std::min<uint64_t>(segment, std::max<uint64_t>(1024 / channels, width / ((wanted + stacks - 1) / stacks)));
    segment = (segment + 63) / 64 * 64;
    const uint64_t segments = (width + segment - 1) / segment;
    const double unit = cycles * static_cast<double>(std::min(segment, width) * channels) + 300.0;
    const uint64_t items = static_cast<uint64_t>(planes) * segments * static_cast<uint64_t>(groups);
    const unsigned lanes = parallel::choose_lanes(items, 1 + static_cast<uint64_t>(40000.0 / unit));
    const uint64_t most = 1 + static_cast<uint64_t>(15000.0 / unit);

    const bool stream_out = plan.shape.elements * sizeof(T) >= (uint64_t{12} << 20) && input != output;
    parallel::Shares shares(items, lanes, 2 * most);
    parallel::run_sharing_lanes(lanes, [&](unsigned index) {
        uint64_t begin, end;
        bool fresh;
        if (!shares.next(index, most, begin, end, fresh)) return;
        Lane<In> lane(plan, layout, program, static_cast<const In*>(input), cval, std::min(segment, width), loose, stream_out);
        do {
            for (uint64_t i = begin; i < end; ++i) {
                const uint64_t group = i % static_cast<uint64_t>(groups), strip = i / static_cast<uint64_t>(groups);
                const uint64_t x = strip % segments * segment;
                const int64_t plane = static_cast<int64_t>(strip / segments);
                lane.run(plane * all.height + static_cast<int64_t>(group) * rows, static_cast<int64_t>(x), std::min(segment, width - x), output);
            }
        } while (shares.next(index, most, begin, end, fresh));
        if (stream_out) simd::stream_fence();
    });
}

// --- Direct zero-copy fused NEON microkernel for 2D 3x3 median ---
namespace direct {

template<class L> SM_SIMD_INLINE typename L::V median3(typename L::V a, typename L::V b, typename L::V c) noexcept {
    const typename L::V lo = L::min(a, b);
    const typename L::V hi = L::max(a, b);
    return L::max(lo, L::min(hi, c));
}

template<class T>
inline T eval_box_2d(const T* src, int64_t H, int64_t Wd, int64_t y, int64_t x,
                     int64_t sy, int64_t sx, int S, uint32_t rank, uint32_t mode, T cval, bool loose, bool interior) noexcept {
    double win[49];
    int n = 0;
    if (interior) {
        for (int dy = 0; dy < S; ++dy) {
            const T* const r = src + (y + sy + dy) * Wd + (x + sx);
            for (int dx = 0; dx < S; ++dx) win[n++] = static_cast<double>(r[dx]);
        }
    } else {
        for (int dy = 0; dy < S; ++dy) {
            const int64_t py = y + sy + dy;
            const int64_t qy = (py >= 0 && py < H) ? py : extend(py, H, mode);
            for (int dx = 0; dx < S; ++dx) {
                if (qy < 0) { win[n++] = static_cast<double>(cval); continue; }
                const int64_t px = x + sx + dx;
                const int64_t qx = (px >= 0 && px < Wd) ? px : extend(px, Wd, mode);
                win[n++] = static_cast<double>(qx < 0 ? cval : src[qy * Wd + qx]);
            }
        }
    }
    return static_cast<T>(select_rank(win, static_cast<size_t>(n), rank, loose ? Order::nans_last : Order::scipy));
}

// Compact 1-accumulator nonzero/not-NaN tracker (keeps register pressure minimal inside sorting networks).
template<class T> struct FastNonzero {
    SM_SIMD_INLINE void update(typename simd::Lanes<T>::V) noexcept {}
    SM_SIMD_INLINE void update2(typename simd::Lanes<T>::V, typename simd::Lanes<T>::V) noexcept {}
    SM_SIMD_INLINE bool all_nonzero() const noexcept { return true; }
};
template<> struct FastNonzero<float> {
    uint32x4_t ok = vdupq_n_u32(~0u);
    SM_SIMD_INLINE void update(float32x4_t v) noexcept { ok = vandq_u32(ok, vcagtq_f32(v, vdupq_n_f32(0.0f))); }
    SM_SIMD_INLINE void update2(float32x4_t a, float32x4_t b) noexcept {
        const float32x4_t z = vdupq_n_f32(0.0f);
        ok = vandq_u32(ok, vandq_u32(vcagtq_f32(a, z), vcagtq_f32(b, z)));
    }
    SM_SIMD_INLINE bool all_nonzero() const noexcept { return vminvq_u32(ok) != 0; }
};
template<> struct FastNonzero<double> {
    uint64x2_t ok = vdupq_n_u64(~uint64_t{0});
    SM_SIMD_INLINE void update(float64x2_t v) noexcept { ok = vandq_u64(ok, vcagtq_f64(v, vdupq_n_f64(0.0))); }
    SM_SIMD_INLINE void update2(float64x2_t a, float64x2_t b) noexcept {
        const float64x2_t z = vdupq_n_f64(0.0);
        ok = vandq_u64(ok, vandq_u64(vcagtq_f64(a, z), vcagtq_f64(b, z)));
    }
    SM_SIMD_INLINE bool all_nonzero() const noexcept { return (vgetq_lane_u64(ok, 0) & vgetq_lane_u64(ok, 1)) != 0; }
};

template<class T>
inline void fill_ext_row(const T* src_row, int64_t Wd, int64_t x_start, int64_t count,
                         uint32_t mode, T cval, T* dst) noexcept {
    if (!src_row) {
        std::fill_n(dst, static_cast<size_t>(count), cval);
        return;
    }
    const int64_t inside = std::clamp<int64_t>(-x_start, 0, count);
    const int64_t outside = std::clamp<int64_t>(Wd - x_start, inside, count);
    for (int64_t i = 0; i < inside; ++i) {
        const int64_t q = extend(x_start + i, Wd, mode);
        dst[i] = q < 0 ? cval : src_row[q];
    }
    if (outside > inside) {
        std::memcpy(dst + inside, src_row + x_start + inside, static_cast<size_t>(outside - inside) * sizeof(T));
    }
    for (int64_t i = outside; i < count; ++i) {
        const int64_t q = extend(x_start + i, Wd, mode);
        dst[i] = q < 0 ? cval : src_row[q];
    }
}

template<class T>
inline void repair_row_2d(const T* src, T* out, int64_t H, int64_t Wd, int64_t y,
                          int64_t x_begin, int64_t x_end, int64_t sy, int64_t sx, int S,
                          uint32_t rank, uint32_t mode, T cval, bool loose) noexcept {
    if constexpr (std::is_floating_point_v<T>) {
        const bool y_in = (y + sy >= 0 && y + sy + S <= H);
        bool has_neg0 = false;
        if (!loose) {
            has_neg0 = (mode == SM_NDIMAGE_CONSTANT && cval == T(0) && std::signbit(cval));
            for (int dy = 0; dy < S && !has_neg0; ++dy) {
                const int64_t py = y + sy + dy;
                const int64_t qy = (py >= 0 && py < H) ? py : extend(py, H, mode);
                if (qy >= 0) has_neg0 = simd::has_negative_zero(src + qy * Wd, static_cast<size_t>(Wd));
            }
        }
        const int64_t x_lo = std::max<int64_t>(0, -sx), x_hi = std::min<int64_t>(Wd, Wd - (sx + S - 1));
        for (int64_t x = x_begin; x < x_end; ++x) {
            const T v = out[x];
            if (v != v || (!loose && has_neg0 && v == T(0))) {
                out[x] = eval_box_2d(src, H, Wd, y, x, sy, sx, S, rank, mode, cval, loose, y_in && x >= x_lo && x < x_hi);
            }
        }
    } else {
        (void)src; (void)out; (void)H; (void)Wd; (void)y; (void)x_begin; (void)x_end;
        (void)sy; (void)sx; (void)S; (void)rank; (void)mode; (void)cval; (void)loose;
    }
}

// Direct zero-copy 1-row 2x-unrolled pure-register sliding NEON 3x3 median kernel.
// Peak live NEON regs = 16 (ZERO stack spills!), ZERO vld2q/vst2q, 100% contiguous loads/stores!
template<class T, bool Stream = false>
__attribute__((noinline))
static void run_span_3x3(const T* __restrict r0, const T* __restrict r1, const T* __restrict r2,
                         int64_t base, int64_t vecs, T* __restrict out, FastNonzero<T>& tr) noexcept {
    using L = simd::Lanes<T>;
    using V = typename L::V;
    constexpr int64_t W = static_cast<int64_t>(L::count);
    auto sort_col = [&](int64_t off, V& s0, V& s1, V& s2) __attribute__((always_inline)) noexcept {
        const V a = L::load(r0 + off), b = L::load(r1 + off), c = L::load(r2 + off);
        const V lo = L::min(a, b), hi = L::max(a, b);
        const V t = L::min(hi, c);
        s2 = L::max(hi, c);
        s0 = L::min(lo, t);
        s1 = L::max(lo, t);
    };
    auto med3col = [](V p0, V p1, V p2, V c0, V c1, V c2, V n0, V n1, V n2) __attribute__((always_inline)) noexcept -> V {
        const V a = L::max(L::max(L::template ext<W - 1>(p0, c0), c0), L::template ext<1>(c0, n0));
        const V b = L::min(L::min(L::template ext<W - 1>(p2, c2), c2), L::template ext<1>(c2, n2));
        const V m = median3<L>(L::template ext<W - 1>(p1, c1), c1, L::template ext<1>(c1, n1));
        return median3<L>(a, m, b);
    };
    V p0, p1, p2, c0, c1, c2;
    sort_col(base - W, p0, p1, p2);
    sort_col(base, c0, c1, c2);
    int64_t v = 0;
    for (; v + 1 < vecs; v += 2) {
        V n0, n1, n2, m0, m1, m2;
        sort_col(base + (v + 1) * W, n0, n1, n2);
        sort_col(base + (v + 2) * W, m0, m1, m2);
        const V res0 = med3col(p0, p1, p2, c0, c1, c2, n0, n1, n2);
        const V res1 = med3col(c0, c1, c2, n0, n1, n2, m0, m1, m2);
        simd::store_pair<T, Stream>(out + v * W, res0, res1);
        tr.update2(res0, res1);
        p0 = n0; p1 = n1; p2 = n2;
        c0 = m0; c1 = m1; c2 = m2;
    }
    if (v < vecs) {
        V n0, n1, n2;
        sort_col(base + (v + 1) * W, n0, n1, n2);
        const V res0 = med3col(p0, p1, p2, c0, c1, c2, n0, n1, n2);
        L::store(out + v * W, res0);
        tr.update(res0);
    }
}

template<class T>
bool run_median_3x3(const RankPlan& plan, const void* input_raw, void* output_raw, bool loose) {
    using L = simd::Lanes<T>;
    constexpr int64_t W = static_cast<int64_t>(L::count);
    const int64_t H = static_cast<int64_t>(plan.shape.dims[0]);
    const int64_t Wd = static_cast<int64_t>(plan.shape.dims[1]);
    if (H < 1 || Wd < 4 * W) return false;
    const int64_t sy = plan.start[0], sx = plan.start[1];
    const int64_t x_vlo = std::max<int64_t>(0, W - 1 - sx);
    const int64_t x_vhi = std::min<int64_t>(Wd, Wd - sx - W);
    if (x_vhi - x_vlo < W) return false;
    const int64_t v_end = x_vlo + ((x_vhi - x_vlo) / W) * W;

    const T* const src = static_cast<const T*>(input_raw);
    T* const dst = static_cast<T*>(output_raw);
    const T cval = array::cast_double_ndimage<T>(plan.cval, false);

    const bool stream_out = plan.shape.elements * sizeof(T) >= (uint64_t{12} << 20) && input_raw != output_raw;
    const unsigned lanes = parallel::choose_lanes(plan.shape.elements, uint64_t{65536} / sizeof(T));
    parallel::parallel_for(static_cast<uint64_t>(H), std::max<uint64_t>(2, static_cast<uint64_t>(H) / (lanes * 4 + 1)),
                           [&](unsigned, uint64_t y0, uint64_t y1) {
        std::vector<T> cval_row;
        auto get_row = [&](int64_t py) __attribute__((always_inline)) noexcept -> const T* {
            const int64_t qy = (py >= 0 && py < H) ? py : extend(py, H, plan.mode);
            return qy < 0 ? nullptr : src + qy * Wd;
        };
        auto ensure_row = [&](const T* p) -> const T* {
            if (p) return p;
            if (cval_row.empty()) cval_row.assign(static_cast<size_t>(Wd), cval);
            return cval_row.data();
        };

        alignas(64) T edge_in[3][8 * W];
        alignas(64) T edge_o[6 * W];

        for (int64_t y = static_cast<int64_t>(y0); y < static_cast<int64_t>(y1); ++y) {
            const T* const raw[3] = {get_row(y + sy + 0), get_row(y + sy + 1), get_row(y + sy + 2)};
            const T* const rr[3] = {ensure_row(raw[0]), ensure_row(raw[1]), ensure_row(raw[2])};
            T* const out = dst + y * Wd;
            FastNonzero<T> tr;
            if (x_vlo > 0) {
                const int64_t vecs = (x_vlo + W - 1) / W;
                for (int k = 0; k < 3; ++k)
                    fill_ext_row(raw[k], Wd, sx + 1 - W, (vecs + 2) * W, plan.mode, cval, edge_in[k]);
                run_span_3x3(edge_in[0], edge_in[1], edge_in[2], W, vecs, edge_o, tr);
                std::memcpy(out, edge_o, static_cast<size_t>(x_vlo) * sizeof(T));
            }
            if (stream_out) run_span_3x3<T, true>(rr[0], rr[1], rr[2], x_vlo + sx + 1, (v_end - x_vlo) / W, out + x_vlo, tr);
            else run_span_3x3<T, false>(rr[0], rr[1], rr[2], x_vlo + sx + 1, (v_end - x_vlo) / W, out + x_vlo, tr);
            if (v_end < Wd) {
                const int64_t rem = Wd - v_end;
                const int64_t vecs = (rem + W - 1) / W;
                for (int k = 0; k < 3; ++k)
                    fill_ext_row(raw[k], Wd, v_end + sx + 1 - W, (vecs + 2) * W, plan.mode, cval, edge_in[k]);
                run_span_3x3(edge_in[0], edge_in[1], edge_in[2], W, vecs, edge_o, tr);
                std::memcpy(out + v_end, edge_o, static_cast<size_t>(rem) * sizeof(T));
            }
            if (!tr.all_nonzero()) repair_row_2d(src, out, H, Wd, y, 0, Wd, sy, sx, 3, 4, plan.mode, cval, loose);
        }
        if (stream_out) simd::stream_fence();
    });
    return true;
}

template<class T>
bool try_direct_typed(const RankPlan& plan, const void* input, void* output, bool loose) {
    if (plan.shape.ndim == 2 && plan.all_true_footprint &&
        plan.fshape[0] == 3 && plan.fshape[1] == 3 && plan.rank == 4)
        return run_median_3x3<T>(plan, input, output, loose);
    return false;
}

bool try_direct(const RankPlan& plan, const void* input, void* output, bool loose) {
    if (plan.in_dtype != plan.out_dtype) return false;
    switch (plan.in_dtype) {
    case SM_FLOAT64: return try_direct_typed<double>(plan, input, output, loose);
    case SM_FLOAT32: return try_direct_typed<float>(plan, input, output, loose);
    case SM_BOOL:
        if (plan.mode == SM_NDIMAGE_CONSTANT && plan.cval != 0.0 && plan.cval != 1.0) return false;
        return try_direct_typed<uint8_t>(plan, input, output, loose);
    case SM_UINT8:   return try_direct_typed<uint8_t>(plan, input, output, loose);
    case SM_INT8:    return try_direct_typed<int8_t>(plan, input, output, loose);
    case SM_UINT16:  return try_direct_typed<uint16_t>(plan, input, output, loose);
    case SM_INT16:   return try_direct_typed<int16_t>(plan, input, output, loose);
    case SM_UINT32:  return try_direct_typed<uint32_t>(plan, input, output, loose);
    case SM_INT32:   return try_direct_typed<int32_t>(plan, input, output, loose);
    default: return false;
    }
}

} // namespace direct

} // namespace

double cpu_rank_time(const RankPlan& plan) {
    const double elements = static_cast<double>(plan.shape.elements), taps = static_cast<double>(plan.taps.taps.size());
    double picoseconds = 300.0 * taps;
    if (elements * taps < 0x1p21) return 0; // no matter for the router, and planning would cost more than it could save
    if (plan.in_dtype == plan.out_dtype && plan.shape.ndim == 2 && plan.all_true_footprint &&
        plan.fshape[0] == 3 && plan.fshape[1] == 3 && plan.rank == 4 &&
        plan.in_dtype != SM_INT64 && plan.in_dtype != SM_UINT64) {
        const double bytes = static_cast<double>(array::dtype_size(plan.in_dtype));
        // Zero-spill pure-register sliding NEON 3x3 median (~9 ps/elem/byte for <=4B, ~12 ps for f64).
        return 50e3 + elements * ((bytes <= 4.0 ? 9.0 : 12.0) * bytes) * 1e-3;
    }
    if (const Layout layout(plan); taps <= 4096) {
        if (const auto program = find_program(layout, static_cast<int>(plan.rank), false))
            picoseconds = 19.5 * cycles_per_group(*program, 16 / array::dtype_size(plan.in_dtype)) / program->rows;
    }
    return 60e3 + elements * picoseconds * 1e-3;
}

// The program for a call that this engine supports, or null.
static std::shared_ptr<const Program> fitting_program(const RankPlan& plan, const Layout& layout) {
    const size_t count = plan.taps.taps.size();
    if (count < 3 || count > 4096) return nullptr;
    // Half of a register at least must be left for the chunk itself, beside
    // the entries that windows reach to the right (network::Program::reach).
    const int64_t most = static_cast<int64_t>(network::register_bytes / array::dtype_size(plan.in_dtype)) / 2 - 4;
    if ((layout.rows.right - layout.rows.left) / 4 + 2 > most) return nullptr;
    std::shared_ptr<const Program> program = find_program(layout, static_cast<int>(plan.rank), plan.shape.elements < 8192);
    return program && program->reach <= most ? program : nullptr;
}
bool cpu_ranks_by_network(const RankPlan& plan) { return fitting_program(plan, Layout(plan)) != nullptr; }

bool run_cpu_rank_network(const RankPlan& plan, const void* input, void* output, bool loose) {
    if (direct::try_direct(plan, input, output, loose)) return true;
    const Layout layout(plan);
    const std::shared_ptr<const Program> program = fitting_program(plan, layout);
    if (!program) return false;
    const auto run = [&]<class In>(In) {
        filter<In>(plan, layout, *program, input, output, loose);
        return true;
    };
    switch (plan.in_dtype) {
    case SM_FLOAT64: return run(double{});
    case SM_FLOAT32: return run(float{});
    case SM_BOOL:
    case SM_UINT8: return run(uint8_t{});
    case SM_UINT16: return run(uint16_t{});
    case SM_UINT32: return run(uint32_t{});
    case SM_UINT64: return run(uint64_t{});
    case SM_INT8: return run(int8_t{});
    case SM_INT16: return run(int16_t{});
    case SM_INT32: return run(int32_t{});
    case SM_INT64: return run(int64_t{});
    default: return false;
    }
}

} // namespace sm::detail::ndimage
