// CPU minimum and maximum filters over rectangles, and the morphology built
// from them, in the array's own type. The passes of a call run together: each
// lane streams once over its rows, holding intermediate rows in its L2 cache,
// and dilation and erosion of a gradient or Laplacian share that sweep.
//
// NaNs, and zeros of both signs, make a result depend on SciPy's order of
// comparisons. They are rare: a lane that meets one stops the call, and the
// caller repeats it with the exact passes of filters_cpu.cpp.
#include "minmax_rows.hpp"
#include "shares.hpp"

#include <atomic>
#include <cmath>
#include <limits>
#include <type_traits>

namespace sm::detail::ndimage {
namespace {

using extreme::Stage;
using extreme::StagePlan;

// The array as one group of passes sees it: `planes` independent images of
// height x width samples, `channels` of them to a pixel. Passes run down the
// columns or, pixel by pixel, along the rows.
struct View {
    int64_t planes = 1, height = 1, width = 1, channels = 1;
    bool operator==(const View&) const = default;
};

enum class Combine : uint8_t { none, subtract, laplace, exclusive_or };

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

// One lane's stages for one strip of columns.
template<class T> class Pipeline {
public:
    Pipeline(const std::vector<Chain<T>>& chains, Combine combine, const View& view, int64_t left, int64_t right)
        : combine_(combine), view_(view), left_(left), count_(static_cast<size_t>(right - left)), input_left_(left), input_right_(right) {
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
    }

    // Starts on a plane: each chain filters its own input, `original` joins the combination.
    void begin(const std::vector<const T*>& inputs, const T* original, int64_t offset) {
        original_ = original + offset;
        for (size_t c = 0; c < stages_.size(); ++c) {
            inputs_[c] = inputs[c] + offset;
            if (!stages_[c].empty()) stages_[c].front().begin(inputs_[c]);
        }
        if constexpr (std::is_floating_point_v<T>) scanned_.assign(static_cast<size_t>(view_.height) * stages_.size(), 0);
    }
    // Writes row r of the result; false if it needs SciPy's order of comparisons.
    bool row(int64_t r, T* out) {
        if (combine_ == Combine::none) {
            chain_row(0, r, out);
        } else {
            T* const store = temporary_.get();
            const int64_t at = r * view_.width + left_;
            const T* const x = original_ + at;
            const T* const a = stages_[0].empty() ? inputs_[0] + at : store;
            const T* const b = stages_[1].empty() ? inputs_[1] + at : store + count_ + 32;
            if (!stages_[0].empty()) chain_row(0, r, store);
            if (!stages_[1].empty()) chain_row(1, r, store + count_ + 32);
            join(a, b, x, out);
        }
        if constexpr (std::is_floating_point_v<T>) return simd::all_nonzero_numbers(out, count_) || settled(r, out);
        else return true;
    }

private:
    void chain_row(size_t c, int64_t r, T* out) {
        stages_[c].front().row(r, out);
        if constexpr (std::is_integral_v<T> && sizeof(T) == 8)  // SciPy compares in double
            for (size_t i = 0; i < count_; ++i) out[i] = array::cast_double_ndimage<T>(static_cast<double>(out[i]));
    }
    void join(const T* __restrict a, const T* __restrict b, const T* __restrict x, T* __restrict out) const {
        if constexpr (std::is_floating_point_v<T>) {
            if (combine_ == Combine::laplace) for (size_t i = 0; i < count_; ++i) out[i] = ((a[i] + b[i]) - x[i]) - x[i];
            else for (size_t i = 0; i < count_; ++i) out[i] = a[i] - b[i];
        } else {
            using U = std::conditional_t<(sizeof(T) < sizeof(unsigned)), unsigned, std::make_unsigned_t<T>>;
            const auto as = [](T v) { return static_cast<U>(static_cast<std::make_unsigned_t<T>>(v)); };
            const auto back = [](U v) { return static_cast<T>(static_cast<std::make_unsigned_t<T>>(v)); };
            if (combine_ == Combine::exclusive_or) for (size_t i = 0; i < count_; ++i) out[i] = static_cast<T>((a[i] != 0) ^ (b[i] != 0));
            else if (combine_ == Combine::laplace) for (size_t i = 0; i < count_; ++i) out[i] = back(as(a[i]) + as(b[i]) - as(x[i]) - as(x[i]));
            else for (size_t i = 0; i < count_; ++i) out[i] = back(as(a[i]) - as(b[i]));
        }
    }
    // The row holds a zero or a NaN. Zeros are safe unless a -0.0 went in.
    bool settled(int64_t r, const T* out) {
        for (size_t i = 0; i < count_; ++i)
            if (std::isnan(out[i])) return false;
        if (negative_zero_) return false;
        // No boundary mode moves a row further from r than it was, except wrap,
        // which moves it around the array.
        for (int64_t t = r - reach_; t <= r + reach_; ++t) {
            const int64_t source = extend(t, view_.height, SM_NDIMAGE_WRAP);
            for (size_t c = 0; c < inputs_.size(); ++c) {
                uint8_t& seen = scanned_[c * static_cast<size_t>(view_.height) + static_cast<size_t>(source)];
                if (!seen && simd::has_negative_zero(inputs_[c] + source * view_.width + input_left_, static_cast<size_t>(input_right_ - input_left_)))
                    return false;
                seen = 1;
            }
        }
        return true;
    }

    std::vector<std::vector<Stage<T>>> stages_;  // per chain, last stage first
    Combine combine_;
    View view_;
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
                const T* original, T* output) {
    // Rows a lane holds at a time, extra columns a strip has to compute, and rough cycles per vector.
    int64_t held = 1, halo = 0, warmup = 0;
    double cycles = 2.0;
    bool wraps = false, groups = false;
    for (const Chain<T>& chain : chains) {
        int64_t chain_halo = 0, chain_warmup = 0;
        for (const StagePlan<T>& stage : chain) {
            held += 2 * stage.rows.size + 2;
            chain_halo += (stage.columns.size - 1) * view.channels;
            chain_warmup += stage.rows.size - 1;
            wraps |= stage.columns.size > 1 && stage.columns.mode == SM_NDIMAGE_WRAP;
            cycles += (stage.rows.size > 1 ? 2.5 : 0.7) + (stage.columns.size > 1 ? 3.5 : 0.0) + (stage.group_length > 1 ? 3.0 : 0.0);
            groups |= stage.group_length > 1;
        }
        halo = std::max(halo, chain_halo);
        warmup = std::max(warmup, chain_warmup);
    }
    const int64_t rows = view.planes * view.height;
    const uint64_t vectors = static_cast<uint64_t>(rows * view.width) / simd::Lanes<T>::count + 1;
    const unsigned lanes = parallel::choose_lanes(static_cast<uint64_t>(static_cast<double>(vectors) * cycles), 60000);

    // Whole rows stream best from memory. Cut them only if the held rows would
    // outgrow a lane's share of the L2 cache, or there are too few rows for the lanes.
    constexpr int64_t budget = int64_t{3} << 19;
    const int64_t smallest = std::max<int64_t>(4 * halo, 4096 / static_cast<int64_t>(sizeof(T)));
    int64_t strip = std::max(budget / (held * static_cast<int64_t>(sizeof(T))), smallest);
    if (rows < 2 * lanes) strip = std::min(strip, std::max(view.width * rows / (4 * static_cast<int64_t>(lanes)) + 1, smallest));
    const int64_t multiple = groups ? 192 : 64;  // keeps groups of 2, 3 or 4 together
    strip = (strip + multiple - 1) / multiple * multiple;
    if (strip * 5 / 4 >= view.width || (wraps && view.width <= (1 << 16) && rows >= lanes)) strip = view.width;
    const int64_t strips = (view.width + strip - 1) / strip, items = strips * rows;
    const unsigned used = static_cast<unsigned>(std::min<int64_t>(lanes, items));
    // A range that a lane takes over costs `warmup` rows to get going.
    parallel::Shares shares(static_cast<uint64_t>(items), used, static_cast<uint64_t>(4 + 2 * warmup));
    std::atomic<bool> exact{false};
    parallel::run_lanes(used, [&](unsigned lane) {
        std::unique_ptr<Pipeline<T>> pipeline;
        int64_t current = -1;
        uint64_t begin = 0, end = 0;
        bool fresh = false;
        while (shares.next(lane, 8, begin, end, fresh)) {
            for (int64_t item = static_cast<int64_t>(begin); item < static_cast<int64_t>(end); ++item) {
                const int64_t at = item / rows * strip, r = item % rows;
                if (at != current) {
                    pipeline = std::make_unique<Pipeline<T>>(chains, combine, view, at, std::min(view.width, at + strip));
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
        // Windows far longer than the line reduce to its extreme, which the exact passes detect.
        return (pass.kind == SM_NDIMAGE_MINIMUM || pass.kind == SM_NDIMAGE_MAXIMUM) &&
               pass.size <= 4096 && pass.size <= 2 * pass.length + 1 && pass.length > 1;
    });
}

template<class T>
bool run_typed(sm_context* context, const array::Shape& shape, const std::vector<std::vector<Pass>>& chains, Combine combine,
               const void* input, void* output) {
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
            if (!run_chains<T>({before[c][i]}, Combine::none, pieces[c][i].view, {inputs[c]}, source, to)) return false;
            inputs[c] = to;
        }
    }
    return run_chains(last, combine, *final_view, inputs, source, target);
}

bool run(sm_context* context, const array::Shape& shape, uint32_t dtype, const std::vector<std::vector<Pass>>& all,
         Combine combine, const void* input, void* output) {
    if (!shape.elements) return false;
    // Passes that only copy drop out. (They round 64-bit integers, which matters if nothing else does.)
    std::vector<std::vector<Pass>> chains = all;
    for (size_t c = 0; c < chains.size(); ++c) {
        std::erase_if(chains[c], minmax_identity);
        if (chains[c].empty() && !all[c].empty() && (dtype == SM_INT64 || dtype == SM_UINT64)) return false;
        if (!supported(chains[c])) return false;
    }
    switch (dtype) {
    case SM_FLOAT64: return run_typed<double>(context, shape, chains, combine, input, output);
    case SM_FLOAT32: return run_typed<float>(context, shape, chains, combine, input, output);
    case SM_BOOL:
    case SM_UINT8: return run_typed<uint8_t>(context, shape, chains, combine, input, output);
    case SM_UINT16: return run_typed<uint16_t>(context, shape, chains, combine, input, output);
    case SM_UINT32: return run_typed<uint32_t>(context, shape, chains, combine, input, output);
    case SM_UINT64: return run_typed<uint64_t>(context, shape, chains, combine, input, output);
    case SM_INT8: return run_typed<int8_t>(context, shape, chains, combine, input, output);
    case SM_INT16: return run_typed<int16_t>(context, shape, chains, combine, input, output);
    case SM_INT32: return run_typed<int32_t>(context, shape, chains, combine, input, output);
    case SM_INT64: return run_typed<int64_t>(context, shape, chains, combine, input, output);
    default: return false;
    }
}

} // namespace

bool run_cpu_minmax(sm_context* context, const Plan& plan, const void* input, void* output) {
    if ((plan.out_dtype && plan.out_dtype != plan.dtype) || plan.passes.empty()) return false;
    return run(context, plan.shape, plan.dtype, {plan.passes}, Combine::none, input, output);
}

bool run_cpu_minmax_composite(sm_context* context, const CompositePlan& plan, const void* input, void* output) {
    if (plan.out_dtype != plan.in_dtype || plan.chains.size() != 2) return false;
    Combine combine;
    switch (plan.combine_op) {
    case SM_NDIMAGE_COMBINE_SUB: combine = Combine::subtract; break;
    case SM_NDIMAGE_COMBINE_MORPH_LAPLACE: combine = Combine::laplace; break;
    case SM_NDIMAGE_COMBINE_XOR: combine = Combine::exclusive_or; break;
    default: return false;
    }
    if ((plan.in_dtype == SM_BOOL) != (combine == Combine::exclusive_or)) return false;
    return run(context, plan.shape, plan.in_dtype, plan.chains, combine, input, output);
}

} // namespace sm::detail::ndimage
