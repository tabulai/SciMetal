// CPU minimum and maximum filters over rectangles, and the morphology built
// from them, in the array's own type. The passes of a call run together: each
// lane streams once over its rows, holding intermediate rows in its L2 cache,
// and dilation and erosion of a gradient or Laplacian share that sweep.
//
// Zeros of both signs, and NaNs, make a result depend on SciPy's order of
// comparisons. A lane that meets such zeros goes on with kernels that keep it.
// One that meets a NaN stops the call, and the caller repeats it with the exact
// passes of minmax_exact.cpp. Calls that need only be like the GPU's go on
// either way: a zero may be of either sign, and NaNs are treated as the GPU does.
#include "combine_rows.hpp"
#include "minmax_rows.hpp"
#include "minmax_tiles.hpp"
#include "minmax_tiles_kernels.h"
#include "sm/detail/parallel.hpp"
#include "shares.hpp"

#include <atomic>
#include <cmath>
#include <limits>
#include <mutex>
#include <type_traits>

namespace sm::detail::ndimage {
namespace {

using extreme::DualStage;
using extreme::Stage;
using extreme::StagePlan;

template<class T> bool same_window(const extreme::Window<T>& a, const extreme::Window<T>& b) noexcept {
    if (a.size != b.size) return false;
    if (a.size == 1) return true;
    return a.before == b.before && a.mode == b.mode &&
           (a.mode != SM_NDIMAGE_CONSTANT || a.fill == b.fill);
}

// The array as one group of passes sees it: `planes` independent images of
// height x width samples, `channels` of them to a pixel. Passes run down the
// columns or, pixel by pixel, along the rows.
struct View {
    int64_t planes = 1, height = 1, width = 1, channels = 1;
    bool operator==(const View&) const = default;
};

template<class T> using Chain = std::vector<StagePlan<T>>;

// The padding value as an element: SciPy compares it in double and converts
// results. Rounding or truncating it first gives the same results if it is in range.
template<class T> bool padding_fits(double cval) {
    if constexpr (std::is_floating_point_v<T>) return !std::isnan(cval);
    else {
        const double value = std::trunc(cval);
        return value >= static_cast<double>(std::numeric_limits<T>::min()) &&
               value < std::ldexp(1.0, std::numeric_limits<T>::digits);
    }
}

// A window along a last axis of 2 to 4 samples: it moves within groups of
// neighbours, whatever the axes before it are.
bool within_groups(const Pass& pass) { return pass.inner == 1 && pass.length <= 4; }

// Turns the passes of one view into stages. A stage takes a pass down the
// columns, one along the rows and one within groups, in this order and of one kind.
template<class T> bool make_chain(const Pass* passes, size_t count, const View& view, Chain<T>& chain) {
    for (size_t i = 0; i < count; ++i) {
        const Pass& pass = passes[i];
        if (pass.mode == SM_NDIMAGE_CONSTANT && !padding_fits<T>(pass.cval)) return false;
        const bool is_max = pass.kind == SM_NDIMAGE_MAXIMUM, grouped = within_groups(pass);
        const bool across = !grouped && static_cast<int64_t>(pass.inner) == view.channels && view.channels < view.width;
        extreme::Window<T> window;
        window.size = static_cast<int64_t>(pass.size);
        window.before = static_cast<int64_t>(pass.before);
        window.mode = pass.mode;
        if (pass.mode == SM_NDIMAGE_CONSTANT) window.fill = static_cast<T>(pass.cval);
        const bool joins = !chain.empty() && chain.back().is_max == is_max && chain.back().group_length == 1 &&
                           (grouped || (across && chain.back().columns.size == 1));
        if (!joins) {
            chain.emplace_back();
            chain.back().is_max = is_max;
        }
        StagePlan<T>& stage = chain.back();
        (grouped ? stage.group : across ? stage.columns : stage.rows) = window;
        if (grouped) stage.group_length = static_cast<int64_t>(pass.length);
    }
    return true;
}

// What to do about zeros of both signs and NaNs: as the GPU does; as SciPy does; or leave them to
// the exact passes, because shortened windows do not have the samples in the same order.
enum class Order { like_gpu, scipy, none };

// One lane's stages for one strip of columns.
template<class T> class Pipeline {
public:
    Pipeline(const std::vector<Chain<T>>& chains, Combine combine, const View& view, int64_t left, int64_t right, Order order, bool stream = false)
        : combine_(combine), view_(view), like_gpu_(order == Order::like_gpu), can_order_(order == Order::scipy), stream_(stream), left_(left), count_(static_cast<size_t>(right - left)), input_left_(left), input_right_(right) {
        stages_.resize(chains.size());
        inputs_.resize(chains.size());
        for (size_t c = 0; c < chains.size(); ++c) {
            int64_t from = left, to = right, reach = 0;
            stages_[c].reserve(chains[c].size());
            for (size_t k = chains[c].size(); k-- > 0;) {
                const StagePlan<T>& plan = chains[c][k];
                stages_[c].emplace_back(plan, view.height, view.width, view.channels, from, to);
                from = stages_[c].back().input_left();
                to = stages_[c].back().input_right();
                reach += plan.rows.size - 1;
                if constexpr (std::is_floating_point_v<T>) {
                    for (const extreme::Window<T>& w : {plan.rows, plan.columns, plan.group})
                        negative_zero_ |= w.mode == SM_NDIMAGE_CONSTANT && w.size > 1 && w.fill == 0 && std::signbit(w.fill);
                }
            }
            for (size_t k = 0; k < stages_[c].size(); ++k)
                stages_[c][k].connect(k + 1 < stages_[c].size() ? &stages_[c][k + 1] : nullptr);
            input_left_ = std::min(input_left_, from);
            input_right_ = std::max(input_right_, to);
            reach_ = std::max(reach_, reach);
        }
        if (combine != Combine::none) temporary_.reserve(2 * count_ + 64);
        if constexpr (!(std::is_integral_v<T> && sizeof(T) == 8)) {
            if (chains.size() == 2 && (combine == Combine::subtract || combine == Combine::laplace) &&
                chains[0].size() == 1 && chains[1].size() == 1 &&
                chains[0][0].is_max && !chains[1][0].is_max &&
                view.channels == 1 && chains[0][0].group_length == 1 && chains[1][0].group_length == 1 &&
                chains[0][0].columns.size <= 512 &&
                same_window(chains[0][0].rows, chains[1][0].rows) &&
                same_window(chains[0][0].columns, chains[1][0].columns)) {
                dual_ = std::make_unique<DualStage<T>>(chains[0][0], view.height, view.width, left, right,
                                                       combine == Combine::laplace);
            }
        }
    }

    // Starts on a plane: each chain filters its own input, `original` joins the combination.
    void begin(const std::vector<const T*>& inputs, const T* original, int64_t offset) {
        original_ = original + offset;
        for (size_t c = 0; c < stages_.size(); ++c) inputs_[c] = inputs[c] + offset;
        use_dual_ = dual_ && !nans_ && inputs_.size() == 2 && inputs_[0] == inputs_[1];
        begin();
        if constexpr (std::is_floating_point_v<T>) scanned_.assign(like_gpu_ ? 0 : static_cast<size_t>(view_.height) * stages_.size(), 0);
    }
    // Writes row r of the result; false if a NaN has turned up that SciPy's order of comparisons matters for.
    bool row(int64_t r, T* out) {
        if constexpr (std::is_floating_point_v<T>)
            if (ordered_ && !none_around(r, no_nan)) return false;
        bool checked_nonzero = false;
        const bool all_nonzero = combined_row(r, out, checked_nonzero);
        if constexpr (std::is_floating_point_v<T>) {
            if (nans_ || ordered_ || (checked_nonzero ? all_nonzero : simd::all_nonzero_numbers(out, count_))) return true;
            const bool nan = simd::has_nan(out, count_);
            if (like_gpu_ ? !nan : !nan && !negative_zero_ && none_around(r, no_negative_zero)) return true;
            if (!like_gpu_ && (nan || !can_order_ || !none_around(r, no_nan))) return false;
            (like_gpu_ ? nans_ : ordered_) = true;
            if (like_gpu_) use_dual_ = false;
            if (use_dual_) {
                dual_->keep_order();
            } else {
                for (auto& chain : stages_) {
                    if (chain.empty()) continue;
                    if (like_gpu_) chain.front().expect_nans();
                    else chain.front().keep_order();
                }
            }
            begin();
            bool unused = false;
            combined_row(r, out, unused);
        }
        return true;
    }

private:
    void begin() {
        if (use_dual_) {
            dual_->begin(inputs_[0]);
            return;
        }
        for (size_t c = 0; c < stages_.size(); ++c)
            if (!stages_[c].empty()) stages_[c].front().begin(inputs_[c]);
    }
    bool combined_row(int64_t r, T* out, bool& checked_nonzero) {
        const int64_t at = r * view_.width + left_;
        if (use_dual_) {
            checked_nonzero = true;
            return dual_->row(r, original_ + at, out, stream_);
        }
        if constexpr (!(std::is_integral_v<T> && sizeof(T) == 8)) {
            if (combine_ == Combine::none) {
                return stages_[0].front().row_fused(r, 0, nullptr, out, checked_nonzero, stream_);
            }
            if (combine_ == Combine::subtract) {
                if (stages_[0].empty() && !stages_[1].empty()) {
                    const bool ok = stages_[1].front().row_fused(r, 2, inputs_[0] + at, out, checked_nonzero, stream_);
                    if (checked_nonzero) return ok;
                } else if (!stages_[0].empty() && stages_[1].empty()) {
                    const bool ok = stages_[0].front().row_fused(r, 1, inputs_[1] + at, out, checked_nonzero, stream_);
                    if (checked_nonzero) return ok;
                }
            }
        }
        checked_nonzero = false;
        if (combine_ == Combine::none) {
            chain_row(0, r, out);
        } else {
            T* const store = temporary_.get();
            const T* const x = original_ + at;
            const T* const a = stages_[0].empty() ? inputs_[0] + at : store;
            const T* const b = stages_[1].empty() ? inputs_[1] + at : store + count_ + 32;
            if (!stages_[0].empty()) chain_row(0, r, store);
            if (!stages_[1].empty()) chain_row(1, r, store + count_ + 32);
            combine_row(combine_, a, b, x, out, count_);
        }
        return false;
    }
    void chain_row(size_t c, int64_t r, T* out) {
        stages_[c].front().row(r, out);
        if constexpr (std::is_integral_v<T> && sizeof(T) == 8)  // SciPy compares in double
            for (size_t i = 0; i < count_; ++i) out[i] = array::cast_double_ndimage<T>(static_cast<double>(out[i]));
    }
    // Whether the inputs of result row r are free of NaNs or of -0.0. No boundary mode moves a row
    // further from r than it was, except wrap, which moves it around the array.
    static constexpr uint8_t no_negative_zero = 1, no_nan = 2;
    bool none_around(int64_t r, uint8_t what) {
        for (int64_t t = r - reach_; t <= r + reach_; ++t) {
            const int64_t source = extend(t, view_.height, SM_NDIMAGE_WRAP);
            for (size_t c = 0; c < inputs_.size(); ++c) {
                if (c > 0 && inputs_[c] == inputs_[0]) continue;
                uint8_t& known = scanned_[c * static_cast<size_t>(view_.height) + static_cast<size_t>(source)];
                if (known & what) continue;
                const T* const samples = inputs_[c] + source * view_.width + input_left_;
                const size_t n = static_cast<size_t>(input_right_ - input_left_);
                if (what == no_nan ? simd::has_nan(samples, n) : simd::has_negative_zero(samples, n)) return false;
                known |= what;
            }
        }
        return true;
    }

    std::vector<std::vector<Stage<T>>> stages_;  // per chain, last stage first
    std::unique_ptr<DualStage<T>> dual_;
    bool use_dual_ = false;
    Combine combine_;
    View view_;
    const bool like_gpu_, can_order_, stream_;
    bool nans_ = false, ordered_ = false;
    int64_t left_;
    size_t count_;
    int64_t input_left_, input_right_, reach_ = 0;
    bool negative_zero_ = false;
    std::vector<const T*> inputs_;  // per chain
    const T* original_ = nullptr;
    std::vector<uint8_t> scanned_;
    extreme::Scratch<T> temporary_;
};

template<class T>
bool run_chains(const std::vector<Chain<T>>& chains, Combine combine, const View& view, const std::vector<const T*>& inputs,
                const T* original, T* output, Order order) {
    // Rows a lane holds at a time, extra columns a strip has to compute, and rough cycles per vector and per row.
    int64_t actual_held = 1, halo = 0, warmup = 0;
    double cycles = 2.0, row_cycles = 0;
    bool wraps = false, groups = false;
    const bool will_dual =
        !(std::is_integral_v<T> && sizeof(T) == 8) &&
        chains.size() == 2 && (combine == Combine::subtract || combine == Combine::laplace) &&
        chains[0].size() == 1 && chains[1].size() == 1 &&
        chains[0][0].is_max && !chains[1][0].is_max &&
        view.channels == 1 && chains[0][0].group_length == 1 && chains[1][0].group_length == 1 &&
        chains[0][0].columns.size <= 512 &&
        same_window(chains[0][0].rows, chains[1][0].rows) &&
        same_window(chains[0][0].columns, chains[1][0].columns);
    for (const Chain<T>& chain : chains) {
        int64_t chain_halo = 0, chain_warmup = 0;
        for (size_t s = 0; s < chain.size(); ++s) {
            const StagePlan<T>& stage = chain[s];
            const int64_t suf_rows = stage.rows.size > extreme::max_inputs ? stage.rows.size : 0;
            const int64_t ring_rows = s > 0 ? (stage.rows.size + 2) : 0;
            actual_held += suf_rows + ring_rows + 2;
            chain_halo += (stage.columns.size - 1) * view.channels;
            chain_warmup += stage.rows.size - 1;
            wraps |= stage.columns.size > 1 && stage.columns.mode == SM_NDIMAGE_WRAP;
            cycles += (stage.rows.size > 1 ? 2.5 : 0.7) + (stage.columns.size > 1 ? 3.5 : 0.0) + (stage.group_length > 1 ? 3.0 : 0.0);
            row_cycles += 10;
            groups |= stage.group_length > 1;
        }
        halo = std::max(halo, chain_halo);
        warmup = std::max(warmup, chain_warmup);
    }
    if (will_dual) {
        const int64_t rsz = chains[0][0].rows.size;
        actual_held = 2 * (rsz > extreme::max_inputs ? rsz : 0) + 4;
    }
    const int64_t rows = view.planes * view.height;
    const double vectors = static_cast<double>(rows * view.width) / static_cast<double>(simd::Lanes<T>::count);
    const unsigned lanes = parallel::choose_lanes(static_cast<uint64_t>(vectors * cycles + static_cast<double>(rows) * row_cycles) + 1, 60000);

    // Whole rows stream best from DRAM on Apple Silicon (sequential row-buffer hits & prefetcher).
    // Only cut rows when the lane's true working set exceeds per-core L2 (~3-4 MiB), or when
    // there are too few rows to keep all lanes busy; always equalize strips to avoid imbalance.
    const int64_t multiple = groups ? 192 : 64;  // keeps groups of 2, 3 or 4 together
    constexpr int64_t budget = int64_t{4} << 20;
    const int64_t smallest = std::max<int64_t>(4 * halo, 4096 / static_cast<int64_t>(sizeof(T)));
    int64_t strip = std::max(budget / (actual_held * static_cast<int64_t>(sizeof(T))), smallest);
    if (rows < 2 * lanes) strip = std::min(strip, std::max(view.width * rows / (4 * static_cast<int64_t>(lanes)) + 1, smallest));
    strip = (strip + multiple - 1) / multiple * multiple;
    if (strip * 5 / 4 >= view.width || (wraps && view.width <= (1 << 16) && rows >= lanes)) {
        strip = view.width;
    } else {
        const int64_t strips_est = (view.width + strip - 1) / strip;
        strip = ((view.width + strips_est - 1) / strips_est + multiple - 1) / multiple * multiple;
        if (strip >= view.width) strip = view.width;
    }
    const int64_t strips = (view.width + strip - 1) / strip, items = strips * rows;
    const unsigned used = static_cast<unsigned>(std::min<int64_t>(lanes, items));
    // A range that a lane takes over costs `warmup` rows to get going.
    parallel::Shares shares(static_cast<uint64_t>(items), used, static_cast<uint64_t>(4 + 2 * warmup));
    std::atomic<bool> exact{false};
    const bool stream_out =
        static_cast<uint64_t>(rows) * static_cast<uint64_t>(view.width) * sizeof(T) >= (uint64_t{12} << 20) &&
        output != original &&
        std::none_of(inputs.begin(), inputs.end(), [&](const T* p) { return p == output; });
    parallel::run_lanes(used, [&](unsigned lane) {
        std::unique_ptr<Pipeline<T>> pipeline;
        int64_t current = -1;
        uint64_t begin = 0, end = 0;
        bool fresh = false;
        while (shares.next(lane, 8, begin, end, fresh)) {
            for (int64_t item = static_cast<int64_t>(begin); item < static_cast<int64_t>(end); ++item) {
                const int64_t at = item / rows * strip, r = item % rows;
                if (at != current) {
                    pipeline = std::make_unique<Pipeline<T>>(chains, combine, view, at, std::min(view.width, at + strip), order, stream_out);
                    current = at;
                }
                if (fresh || r % view.height == 0) pipeline->begin(inputs, original, r / view.height * view.height * view.width);
                fresh = false;
                if (exact.load(std::memory_order_relaxed)) return;
                if (pipeline->row(r % view.height, output + r * view.width + at)) continue;
                exact.store(true, std::memory_order_relaxed);
                return;
            }
        }
        if (stream_out) simd::stream_fence();
    });
    return !exact.load();
}

// Splits a chain where the axes of its passes no longer fit one view. Every
// piece is one sweep over the array.
struct Piece {
    View view;
    size_t begin = 0, end = 0;
};

// The view of the innermost axis filtered and the one outside it. Axes after
// them are channels, unless they are long enough to be the rows themselves.
View main_view(const array::Shape& shape, const std::vector<std::vector<Pass>>& chains, size_t item) {
    const Pass *across = nullptr, *down = nullptr;
    for (const auto& chain : chains)
        for (const Pass& pass : chain)
            if (!within_groups(pass) && (!across || pass.inner < across->inner)) across = &pass;
    const int64_t elements = static_cast<int64_t>(shape.elements);
    if (!across) return {1, 1, elements, elements};
    const int64_t inner = static_cast<int64_t>(across->inner), length = static_cast<int64_t>(across->length);
    if (across->inner * item > 512) return {static_cast<int64_t>(across->outer), length, inner, inner};
    View view{1, 1, inner * length, inner};
    for (const auto& chain : chains)
        for (const Pass& pass : chain)
            if (static_cast<int64_t>(pass.inner) == view.width) down = &pass;
    view.height = down ? static_cast<int64_t>(down->length) : elements / view.width;
    view.planes = elements / (view.height * view.width);
    return view;
}
View view_of(const Pass& pass, const View& main) {
    const int64_t inner = static_cast<int64_t>(pass.inner);
    if (within_groups(pass) || inner == main.channels || inner == main.width) return main;
    return {static_cast<int64_t>(pass.outer), static_cast<int64_t>(pass.length), inner, inner};
}

std::vector<Piece> split(const std::vector<Pass>& passes, const View& main) {
    std::vector<Piece> pieces;
    for (size_t i = 0; i < passes.size(); ++i) {
        const View view = view_of(passes[i], main);
        if (pieces.empty() || !(pieces.back().view == view)) pieces.push_back({view, i, i});
        pieces.back().end = i + 1;
    }
    return pieces;
}

bool supported(const std::vector<Pass>& passes) {
    return std::all_of(passes.begin(), passes.end(), [](const Pass& pass) {
        return (pass.kind == SM_NDIMAGE_MINIMUM || pass.kind == SM_NDIMAGE_MAXIMUM) &&
               pass.size <= 4096 && pass.size <= 2 * pass.length + 1 && pass.length > 1;
    });
}

template<class T>
bool run_typed(sm_context* context, const array::Shape& shape, const std::vector<std::vector<Pass>>& chains, Combine combine,
               const void* input, void* output, Order order) {
    const View main = main_view(shape, chains, sizeof(T));
    if (main.width > main.channels && static_cast<size_t>(main.width) * sizeof(T) < 8) return false;  // hardly a vector per row
    std::vector<std::vector<Piece>> pieces;
    for (const auto& chain : chains) pieces.push_back(split(chain, main));
    const T* const source = static_cast<const T*>(input);
    T* const target = static_cast<T*>(output);

    // The last piece of every chain and the combination share a sweep if they
    // share a view. The pieces before them take one each.
    const View* final_view = nullptr;
    for (const auto& list : pieces) {
        if (list.empty()) continue;
        if (final_view && !(list.back().view == *final_view)) return false;
        final_view = &list.back().view;
    }
    if (!final_view) return false;
    std::vector<Chain<T>> last(chains.size());
    std::vector<std::vector<Chain<T>>> before(chains.size());
    for (size_t c = 0; c < chains.size(); ++c) {
        for (size_t i = 0; i < pieces[c].size(); ++i) {
            const Piece& piece = pieces[c][i];
            Chain<T>& chain = i + 1 == pieces[c].size() ? last[c] : before[c].emplace_back();
            if (!make_chain(chains[c].data() + piece.begin, piece.end - piece.begin, piece.view, chain)) return false;
        }
    }
    std::vector<const T*> inputs(chains.size(), source);
    std::vector<BufferPtr> scratch;
    for (size_t c = 0; c < chains.size(); ++c) {
        T* spare[2] = {};
        for (size_t i = 0; i < before[c].size(); ++i) {
            T*& to = spare[i % 2];
            if (!to) {
                scratch.push_back(array::allocate(context, shape.elements * sizeof(T)));
                to = reinterpret_cast<T*>(mutable_data(scratch.back().get()));
            }
            if (!run_chains<T>({before[c][i]}, Combine::none, pieces[c][i].view, {inputs[c]}, source, to, order)) return false;
            inputs[c] = to;
        }
    }
    return run_chains(last, combine, *final_view, inputs, source, target, order);
}

bool run(sm_context* context, const array::Shape& shape, uint32_t dtype, const std::vector<std::vector<Pass>>& all,
         Combine combine, const void* input, void* output, bool like_gpu) {
    if (!shape.elements) return false;
    // Passes that only copy drop out. (They round 64-bit integers, which matters if nothing else does.)
    std::vector<std::vector<Pass>> chains = all;
    Order order = like_gpu ? Order::like_gpu : Order::scipy;
    for (size_t c = 0; c < chains.size(); ++c) {
        std::erase_if(chains[c], minmax_identity);
        if (order == Order::scipy && shortens(chains[c])) order = Order::none;
        for (Pass& pass : chains[c]) pass = shortened(pass);
        if (chains[c].empty() && !all[c].empty() && (dtype == SM_INT64 || dtype == SM_UINT64)) return false;
        if (!supported(chains[c])) return false;
    }
    switch (dtype) {
    case SM_FLOAT64: return run_typed<double>(context, shape, chains, combine, input, output, order);
    case SM_FLOAT32: return run_typed<float>(context, shape, chains, combine, input, output, order);
    case SM_BOOL:
    case SM_UINT8: return run_typed<uint8_t>(context, shape, chains, combine, input, output, order);
    case SM_UINT16: return run_typed<uint16_t>(context, shape, chains, combine, input, output, order);
    case SM_UINT32: return run_typed<uint32_t>(context, shape, chains, combine, input, output, order);
    case SM_UINT64: return run_typed<uint64_t>(context, shape, chains, combine, input, output, order);
    case SM_INT8: return run_typed<int8_t>(context, shape, chains, combine, input, output, order);
    case SM_INT16: return run_typed<int16_t>(context, shape, chains, combine, input, output, order);
    case SM_INT32: return run_typed<int32_t>(context, shape, chains, combine, input, output, order);
    case SM_INT64: return run_typed<int64_t>(context, shape, chains, combine, input, output, order);
    default: return false;
    }
}

} // namespace

bool run_cpu_minmax(sm_context* context, const Plan& plan, const void* input, void* output, bool like_gpu) {
    if ((plan.out_dtype && plan.out_dtype != plan.dtype) || plan.passes.empty()) return false;
    return run(context, plan.shape, plan.dtype, {plan.passes}, Combine::none, input, output, like_gpu);
}

bool run_cpu_minmax_composite(sm_context* context, const CompositePlan& plan, const void* input, void* output, bool like_gpu) {
    if (plan.out_dtype != plan.in_dtype || plan.chains.size() != 2) return false;
    Combine combine;
    switch (plan.combine_op) {
    case SM_NDIMAGE_COMBINE_SUB: combine = Combine::subtract; break;
    case SM_NDIMAGE_COMBINE_MORPH_LAPLACE: combine = Combine::laplace; break;
    case SM_NDIMAGE_COMBINE_XOR: combine = Combine::exclusive_or; break;
    default: return false;
    }
    if ((plan.in_dtype == SM_BOOL) != (combine == Combine::exclusive_or)) return false;
    return run(context, plan.shape, plan.in_dtype, plan.chains, combine, input, output, like_gpu);
}

bool run_cpu_minmax_tiles_rows(const TileProgram& program, const sm_array& input, void* output,
                               uint64_t y_begin, uint64_t y_end, array::ConvertReport& report) {
    if (y_begin >= y_end || program.stages.empty() || program.stages.size() > 2) return false;
    if (input.dtype != SM_FLOAT64 && input.dtype != SM_FLOAT32) return false;
    if (program.out_dtype != input.dtype) return false;

    const TileStage& s0 = program.stages[0];
    const int64_t H = static_cast<int64_t>(s0.height);
    const int64_t Wd = static_cast<int64_t>(s0.width);
    if (s0.slices != 1 || s0.stride_x != 1 || s0.mode_y == SM_NDIMAGE_WRAP) return false;

    auto to_plan = [](const TileStage& st, bool is_max) {
        StagePlan<float> sp;
        sp.is_max = is_max;
        if (st.size_y > 1) {
            sp.rows.size = static_cast<int64_t>(st.size_y);
            sp.rows.before = static_cast<int64_t>(st.before_y);
            sp.rows.mode = st.mode_y;
            if (st.mode_y == SM_NDIMAGE_CONSTANT) sp.rows.fill = static_cast<float>(st.cval);
        }
        if (st.size_x > 1) {
            sp.columns.size = static_cast<int64_t>(st.size_x);
            sp.columns.before = static_cast<int64_t>(st.before_x);
            sp.columns.mode = st.mode_x;
            if (st.mode_x == SM_NDIMAGE_CONSTANT) sp.columns.fill = static_cast<float>(st.cval);
        }
        return sp;
    };

    std::vector<Chain<float>> chains;
    Combine combine = Combine::none;
    int64_t top_halo = 0, bot_halo = 0;

    if (program.stages.size() == 1) {
        if (s0.op == SM_NDIMAGE_TILES_BOTH) {
            if (s0.combine == SM_NDIMAGE_TILES_RANGE) combine = Combine::subtract;
            else if (s0.combine == SM_NDIMAGE_TILES_RANGE_LAPLACE) combine = Combine::laplace;
            else return false;
            chains.resize(2);
            chains[0].push_back(to_plan(s0, true));
            chains[1].push_back(to_plan(s0, false));
        } else if (s0.op == SM_NDIMAGE_TILES_MIN || s0.op == SM_NDIMAGE_TILES_MAX) {
            if (s0.combine != SM_NDIMAGE_TILES_STORE) return false;
            chains.resize(1);
            chains[0].push_back(to_plan(s0, s0.op == SM_NDIMAGE_TILES_MAX));
        } else {
            return false;
        }
        top_halo = static_cast<int64_t>(s0.before_y);
        bot_halo = static_cast<int64_t>(s0.size_y - 1 - s0.before_y);
    } else {
        const TileStage& s1 = program.stages[1];
        if (s0.combine != SM_NDIMAGE_TILES_STORE || s1.source != s0.destination ||
            s1.slices != 1 || s1.height != s0.height || s1.width != s0.width ||
            s1.stride_x != 1 || s1.mode_y == SM_NDIMAGE_WRAP) return false;
        if (s0.op != SM_NDIMAGE_TILES_MIN && s0.op != SM_NDIMAGE_TILES_MAX) return false;
        if (s1.op != SM_NDIMAGE_TILES_MIN && s1.op != SM_NDIMAGE_TILES_MAX) return false;
        Chain<float> ch;
        if (s0.op == s1.op && s0.size_x == 1 && s1.size_y == 1) {
            StagePlan<float> sp = to_plan(s0, s0.op == SM_NDIMAGE_TILES_MAX);
            sp.columns.size = static_cast<int64_t>(s1.size_x);
            sp.columns.before = static_cast<int64_t>(s1.before_x);
            sp.columns.mode = s1.mode_x;
            if (s1.mode_x == SM_NDIMAGE_CONSTANT) sp.columns.fill = static_cast<float>(s1.cval);
            ch.push_back(sp);
        } else {
            ch.push_back(to_plan(s0, s0.op == SM_NDIMAGE_TILES_MAX));
            ch.push_back(to_plan(s1, s1.op == SM_NDIMAGE_TILES_MAX));
        }
        if (s1.combine == SM_NDIMAGE_TILES_STORE) {
            chains.push_back(std::move(ch));
            combine = Combine::none;
        } else if (s1.combine == SM_NDIMAGE_TILES_A_MINUS_V) {
            chains.push_back({});
            chains.push_back(std::move(ch));
            combine = Combine::subtract;
        } else if (s1.combine == SM_NDIMAGE_TILES_V_MINUS_A) {
            chains.push_back(std::move(ch));
            chains.push_back({});
            combine = Combine::subtract;
        } else {
            return false;
        }
        top_halo = static_cast<int64_t>(s0.before_y + s1.before_y);
        bot_halo = static_cast<int64_t>((s0.size_y - 1 - s0.before_y) + (s1.size_y - 1 - s1.before_y));
    }

    if (static_cast<int64_t>(y_begin) < top_halo || H < top_halo + 2 * bot_halo + 2) return false;
    const uint64_t total_rows = y_end - y_begin;
    const unsigned lanes = parallel::choose_lanes(total_rows * static_cast<uint64_t>(Wd), uint64_t{65536});
    const uint64_t min_chunk = std::max<uint64_t>(64, 3 * static_cast<uint64_t>(top_halo + bot_halo + 1));
    const uint64_t chunk = std::max<uint64_t>(min_chunk, (total_rows + lanes - 1) / lanes);

    std::mutex rep_mutex;
    std::atomic<bool> failed{false};
    constexpr double f32_ovf = 0x1.ffffffp127;

    if (input.dtype == SM_FLOAT32) {
        const float* const src = static_cast<const float*>(input.data);
        float* const dst = static_cast<float*>(output);
        const View full_view{1, H, Wd, 1};
        const std::vector<const float*> ptrs(chains.size(), src);
        parallel::parallel_for(total_rows, chunk, [&](unsigned, uint64_t o0, uint64_t o1) {
            if (failed.load(std::memory_order_relaxed)) return;
            const int64_t r0 = static_cast<int64_t>(y_begin + o0);
            const int64_t r1 = static_cast<int64_t>(y_begin + o1);
            float32x4_t vmax = vdupq_n_f32(0.0f);
            uint32x4_t vfin = vdupq_n_u32(~0u);
            const float32x4_t vinf = vdupq_n_f32(std::numeric_limits<float>::infinity());
            bool has_nf = false;
            float max_f = 0.0f;
            for (int64_t r = r0; r < r1; ++r) {
                const float* const p = src + r * Wd;
                int64_t x = 0;
                for (; x + 4 <= Wd; x += 4) {
                    const float32x4_t a = vabsq_f32(vld1q_f32(p + x));
                    const uint32x4_t fin = vcltq_f32(a, vinf);
                    vfin = vandq_u32(vfin, fin);
                    vmax = vmaxq_f32(vmax, vbslq_f32(fin, a, vdupq_n_f32(0.0f)));
                }
                for (; x < Wd; ++x) {
                    const float a = std::fabs(p[x]);
                    if (std::isfinite(a)) { if (a > max_f) max_f = a; }
                    else has_nf = true;
                }
            }
            if (vminvq_u32(vfin) == 0u) has_nf = true;
            max_f = std::max(max_f, vmaxvq_f32(vmax));
            {
                std::lock_guard lock(rep_mutex);
                report.has_nonfinite |= has_nf;
                report.max_finite = std::max(report.max_finite, static_cast<double>(max_f));
                report.max_magnitude = has_nf ? std::numeric_limits<double>::infinity()
                                              : std::max(report.max_magnitude, static_cast<double>(max_f));
            }
            if (has_nf) return;
            Pipeline<float> pipe(chains, combine, full_view, 0, Wd, Order::like_gpu);
            pipe.begin(ptrs, src, 0);
            for (int64_t r = r0; r < r1; ++r) {
                if (!pipe.row(r, dst + r * Wd)) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        });
    } else {
        const double* const src = static_cast<const double*>(input.data);
        double* const dst = static_cast<double*>(output);
        parallel::parallel_for(total_rows, chunk, [&](unsigned, uint64_t o0, uint64_t o1) {
            if (failed.load(std::memory_order_relaxed)) return;
            const int64_t r0 = static_cast<int64_t>(y_begin + o0);
            const int64_t r1 = static_cast<int64_t>(y_begin + o1);
            const int64_t in1 = std::min<int64_t>(H, r1 + bot_halo);
            const int64_t in0 = std::max<int64_t>(0, std::min(r0 - top_halo, in1 - (top_halo + 2 * bot_halo + 2)));
            const int64_t local_H = in1 - in0;

            cpu::LaneArray<float> local_in(static_cast<size_t>(local_H * Wd));
            cpu::LaneArray<float> out_row(static_cast<size_t>(Wd));
            float* const buf = local_in.get();
            float64x2_t vmax = vdupq_n_f64(0.0);
            uint64x2_t vfin = vdupq_n_u64(~uint64_t{0});
            const float64x2_t vinf = vdupq_n_f64(std::numeric_limits<double>::infinity());
            bool has_nf = false;
            double max_f = 0.0;
            for (int64_t r = in0; r < in1; ++r) {
                const double* const s = src + r * Wd;
                float* const d = buf + (r - in0) * Wd;
                int64_t x = 0;
                for (; x + 4 <= Wd; x += 4) {
                    const float64x2_t d0 = vld1q_f64(s + x);
                    const float64x2_t d1 = vld1q_f64(s + x + 2);
                    const float64x2_t a0 = vabsq_f64(d0), a1 = vabsq_f64(d1);
                    const uint64x2_t f0 = vcltq_f64(a0, vinf), f1 = vcltq_f64(a1, vinf);
                    vfin = vandq_u64(vfin, vandq_u64(f0, f1));
                    vmax = vmaxq_f64(vmax, vmaxq_f64(vbslq_f64(f0, a0, vdupq_n_f64(0.0)),
                                                     vbslq_f64(f1, a1, vdupq_n_f64(0.0))));
                    const float32x4_t fv = vcombine_f32(vcvt_f32_f64(d0), vcvt_f32_f64(d1));
                    vst1q_f32(d + x, fv);
                }
                for (; x < Wd; ++x) {
                    const double v = s[x], a = std::fabs(v);
                    if (std::isfinite(a)) { if (a > max_f) max_f = a; }
                    else has_nf = true;
                    d[x] = static_cast<float>(v);
                }
            }
            if ((vgetq_lane_u64(vfin, 0) & vgetq_lane_u64(vfin, 1)) == 0) has_nf = true;
            max_f = std::max({max_f, vgetq_lane_f64(vmax, 0), vgetq_lane_f64(vmax, 1)});
            const bool ovf = max_f >= f32_ovf;
            {
                std::lock_guard lock(rep_mutex);
                report.has_nonfinite |= has_nf;
                report.overflowed |= ovf;
                report.max_finite = std::max(report.max_finite, max_f);
                report.max_magnitude = has_nf ? std::numeric_limits<double>::infinity()
                                              : std::max(report.max_magnitude, max_f);
            }
            if (has_nf || ovf) return;

            const View local_view{1, local_H, Wd, 1};
            const std::vector<const float*> ptrs(chains.size(), buf);
            Pipeline<float> pipe(chains, combine, local_view, 0, Wd, Order::like_gpu);
            pipe.begin(ptrs, buf, 0);
            float* const o = out_row.get();
            for (int64_t r = r0; r < r1; ++r) {
                if (!pipe.row(r - in0, o)) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                double* const out_d = dst + r * Wd;
                int64_t x = 0;
                for (; x + 4 <= Wd; x += 4) {
                    const float32x4_t fv = vld1q_f32(o + x);
                    vst1q_f64(out_d + x, vcvt_f64_f32(vget_low_f32(fv)));
                    vst1q_f64(out_d + x + 2, vcvt_high_f64_f32(fv));
                }
                for (; x < Wd; ++x) out_d[x] = static_cast<double>(o[x]);
            }
        });
    }
    return !failed.load(std::memory_order_relaxed);
}

} // namespace sm::detail::ndimage
