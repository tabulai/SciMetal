// Planner and encoder of the fused FFT convolution (kernels: fused_conv.metal).
//
// One axis and a short second input: overlap-save. A threadgroup transforms a
// block, multiplies it by the stored spectrum of the second input, transforms
// it back and writes the samples that are valid: one pass over memory.
// One axis and two long inputs: transforms of up to 2^22 points in two steps.
// Split both inputs into columns, convolve the rows, join the columns.
// Two axes: rows of both inputs to spectra (rows of zeros are never computed),
// one pass over the columns that transforms, multiplies and transforms back,
// and the rows that are kept back to samples. Overlap-save along either axis if
// that is cheaper; up to 8192 points per row and 16384 per column without it.
#include "fused_conv.hpp"
#include "fused_conv_kernels.h"
#include "runtime/metal_compute.hpp"
#include "sm/detail/parallel.hpp"
#include "sm/detail/trace.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <numbers>
#include <vector>

namespace sm::detail::signal::fused {
namespace {

constexpr int64_t group_points = SM_FCONV_POINTS;
constexpr uint32_t lengths = SM_FCONV_MAX_LOG_W + 1; // transforms of 4096, 2048, ... 256 points
constexpr int64_t max_long_points = int64_t{1} << (SM_FCONV_ROOT_LOG - 2);
// Smaller inputs load in less time than another command buffer takes.
constexpr uint64_t min_banded_elements = uint64_t{1} << 22;

// ---------------------------------------------------------------------------
// Costs in ns of GPU time per threadgroup, by log_w, measured on an M1 Ultra
// with 64 cores; [1] stores float64.

constexpr double line_ns[2][lengths] = {{200, 146, 140, 138, 121}, {264, 220, 209, 208, 214}};
constexpr double rows_ns[lengths] = {91, 130, 170, 169, 200};
constexpr double rows_inverse_ns[2][lengths] = {{159, 159, 207, 209, 260}, {255, 259, 266, 330, 400}};
constexpr double cols_ns[lengths] = {360, 320, 280, 330, 400};
constexpr double cols_stored_ns[lengths] = {200, 200, 200, 230, 280};
constexpr double split_ns[lengths] = {327, 250, 214, 207, 169};
constexpr double middle_ns[lengths] = {316, 287, 266, 257, 281};
constexpr double join_ns[2][lengths] = {{415, 266, 224, 186, 175}, {617, 288, 268, 256, 226}};
constexpr double pass_ns = 15e3;
constexpr double general_element_ns = 0.30; // the general engine, per real element of its transforms

// How one axis is cut into transforms.
struct Cut {
    uint32_t log_w = 0;  // of 4096 >> log_w points
    int64_t blocks = 1;
    int64_t step = 0;    // overlap-save: samples from block to block; 0 for a single block
    int64_t fold = 1;    // a single block of `fold` times 4096 points, as so many interleaved transforms
    bool overlap() const { return step != 0; }
    int64_t points() const { return group_points >> log_w; } // of a transform
    int64_t length() const { return points() * fold; }       // of a block
};
struct Plan {
    enum Kind { Line, Long, Plane } kind = Line;
    Cut x, y; // Long: x.log_w and y.log_w are the split's and the middle's, blocks and step those of x
    double cost = INFINITY;
};

// The ways to cut an axis into blocks of `scalars` samples per point.
std::vector<Cut> cuts(const Axis& axis, int64_t scalars, int64_t max_fold) {
    std::vector<Cut> found;
    for (int32_t log_w = SM_FCONV_MAX_LOG_W; log_w >= 0; --log_w) {
        Cut cut;
        cut.log_w = static_cast<uint32_t>(log_w);
        const int64_t block = cut.points() * scalars;
        if (axis.single_block() <= block) {
            found.push_back(cut);
            return found; // longer transforms only cost more
        }
        cut.step = block - axis.n2 + 1;
        if (cut.step < block / 4) continue;
        cut.blocks = ceil_div(axis.out, cut.step);
        found.push_back(cut);
    }
    for (int64_t fold = 2; fold <= max_fold; fold *= 2) {
        if (axis.single_block() > fold * group_points * scalars) continue;
        Cut cut;
        cut.fold = fold;
        found.push_back(cut);
        break;
    }
    return found;
}

Plan plan_line(const Problem& p) {
    Plan best;
    for (const Cut& cut : cuts(p.cols, p.scalars(), 1)) {
        const double groups = static_cast<double>(ceil_div(cut.blocks, int64_t{1} << cut.log_w));
        const double cost = 2 * pass_ns + groups * line_ns[p.wide][cut.log_w];
        if (cost < best.cost) best = {Plan::Line, cut, {}, cost};
    }
    for (uint32_t split = 0; split < lengths; ++split) {
        for (uint32_t middle = 0; middle < lengths; ++middle) {
            const int64_t points = (group_points >> split) * (group_points >> middle), block = points * p.scalars();
            if (points > max_long_points) continue;
            Cut x, y;
            x.log_w = split;
            y.log_w = middle;
            if (p.cols.single_block() > block) {
                x.step = block - p.cols.n2 + 1;
                if (x.step < block / 4) continue;
                x.blocks = ceil_div(p.cols.out, x.step);
            }
            const double groups = static_cast<double>(points / group_points), blocks = static_cast<double>(x.blocks);
            const double cost = pass_ns + groups * split_ns[split] +
                                blocks * (3 * pass_ns + groups * (split_ns[split] + middle_ns[middle] + join_ns[p.wide][split]));
            if (cost < best.cost) best = {Plan::Long, x, y, cost};
        }
    }
    return best;
}

// Whether the second spectrum is transformed along its columns once, for all
// blocks. Interleaved transforms are always done on the spot.
bool stores_kernel(const Cut& x, const Cut& y) { return y.fold == 1 && (y.overlap() || x.blocks > 1); }

Plan plan_plane(const Problem& p) {
    Plan best;
    // The kernels read at most 8192 rows of an input into interleaved transforms.
    const std::vector<Cut> ys = cuts(p.rows, 1, std::max(p.rows.n1, p.rows.n2) <= 2 * group_points ? 4 : 1);
    for (const Cut& x : cuts(p.cols, p.scalars(), 2)) {
        for (const Cut& y : ys) {
            const auto row_groups = [&](int64_t rows) { return static_cast<double>(ceil_div(rows, int64_t{1} << x.log_w) * x.fold); };
            const double col_groups = static_cast<double>(x.length() >> y.log_w), x_blocks = static_cast<double>(x.blocks);
            const double y_blocks = static_cast<double>(y.fold * y.blocks);
            const bool stored = stores_kernel(x, y);
            double cost = 4 * pass_ns + (x_blocks * row_groups(p.rows.n1) + row_groups(p.rows.n2)) * rows_ns[x.log_w] +
                          x_blocks * row_groups(p.rows.out) * rows_inverse_ns[p.wide][x.log_w];
            if (stored) cost += pass_ns + col_groups * (100 + x_blocks * y_blocks * cols_stored_ns[y.log_w]);
            else cost += col_groups * x_blocks * y_blocks * cols_ns[y.log_w];
            if (cost < best.cost) best = {Plan::Plane, x, y, cost};
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Constant tables (layout: fused_conv_kernels.h).

struct Tables {
    std::array<float, 2 * SM_FCONV_TABLE_VALUES> twiddles{};
    std::array<float, 2 * SM_FCONV_ROOT_VALUES> roots{};
};
const Tables& tables() {
    static const std::unique_ptr<const Tables> built = [] {
        auto t = std::make_unique<Tables>();
        const auto store = [](float* at, double turns) { // exp(-2 pi i turns)
            const double angle = -2.0 * std::numbers::pi * turns;
            at[0] = static_cast<float>(std::cos(angle));
            at[1] = static_cast<float>(std::sin(angle));
        };
        const auto fill = [&](uint32_t offset, uint32_t length, double shift) {
            for (uint32_t j = 0; j < length / 16; ++j) {
                float* row = t->twiddles.data() + 2 * (offset + 8 * j);
                for (uint32_t a = 0; a < 4; ++a) store(row + 2 * a, j * (a + shift) / length);
                for (uint32_t b = 1; b < 4; ++b) store(row + 2 * (3 + b), 4.0 * j * b / length);
            }
        };
        fill(SM_FCONV_TABLE_PLAIN, SM_FCONV_POINTS, 0.0);
        fill(SM_FCONV_TABLE_REAL, SM_FCONV_POINTS, -0.25);
        fill(SM_FCONV_TABLE_ODD, SM_FCONV_POINTS, 0.5);
        fill(SM_FCONV_TABLE_INNER, SM_FCONV_POINTS / 16, 0.0);
        fill(SM_FCONV_TABLE_QUARTER, SM_FCONV_POINTS, 0.25);
        fill(SM_FCONV_TABLE_REAL_EVEN, SM_FCONV_POINTS, -0.125);
        fill(SM_FCONV_TABLE_REAL_ODD, SM_FCONV_POINTS, 0.375);
        constexpr uint32_t half = SM_FCONV_ROOT_VALUES / 2;
        for (uint32_t e = 0; e < half; ++e) {
            store(t->roots.data() + 2 * e, e * 0x1p-24);
            store(t->roots.data() + 2 * (half + e), e * 0x1p-12);
        }
        return t;
    }();
    return *built;
}
// scale * exp(-2 pi i shift q / 16) for q < 16
void fill_edge(float (&edge)[32], double shift, double scale) {
    for (int q = 0; q < 16; ++q) {
        const double angle = -2.0 * std::numbers::pi * shift * q / 16.0;
        edge[2 * q] = static_cast<float>(scale * std::cos(angle));
        edge[2 * q + 1] = static_cast<float>(scale * std::sin(angle));
    }
}

// ---------------------------------------------------------------------------
// Encoding.

struct Variant {
    uint32_t log_w = 0;
    bool wide = false;
    uint32_t tile_rows = 0, tile_cols = 0;
    uint32_t kernel = SM_FCONV_KERNEL_TRANSFORM;
    uint32_t fold = 1; // of the columns
    bool short_in = false, inside = false, pieces = false, long_rows = false;
};
MTL::ComputePipelineState* pipeline_for(const char* kernel, const Variant& v, bool complex) {
    char key[48];
    std::snprintf(key, sizeof(key), "%u%d%d%u%u%u%u%d%d%d%d", v.log_w, complex, v.wide, v.tile_rows, v.tile_cols, v.kernel,
                  v.fold, v.short_in, v.inside, v.pieces, v.long_rows);
    using gpu::Constant;
    const gpu::Specialization specialization{
        key,
        {Constant::of(SM_FCONV_FC_LOG_W, v.log_w), Constant::of(SM_FCONV_FC_COMPLEX, complex),
         Constant::of(SM_FCONV_FC_WIDEN, v.wide), Constant::of(SM_FCONV_FC_TILE_ROWS, v.tile_rows),
         Constant::of(SM_FCONV_FC_TILE_COLS, v.tile_cols), Constant::of(SM_FCONV_FC_KERNEL, v.kernel),
         Constant::of(SM_FCONV_FC_FOLD, v.fold), Constant::of(SM_FCONV_FC_SHORT_IN, v.short_in),
         Constant::of(SM_FCONV_FC_INSIDE, v.inside), Constant::of(SM_FCONV_FC_PIECES, v.pieces),
         Constant::of(SM_FCONV_FC_LONG_ROWS, v.long_rows)}};
    return gpu::resolve_pipeline(kernel, &specialization);
}

class Run {
public:
    Run(sm_context* context, const Problem& problem, const Plan& plan) : context_(context), p_(problem), plan_(plan) {
        const bool longer = plan.kind == Plan::Plane && (plan.x.fold > 1 || plan.y.fold > 1);
        twiddles_ = table(tables().twiddles.data(), (longer ? SM_FCONV_TABLE_VALUES : SM_FCONV_TABLE_BASIC_VALUES) * 2 * sizeof(float));
    }
    // The result, or null if the values do not allow it.
    BufferPtr run() {
        switch (plan_.kind) {
        case Plan::Line: line(); break;
        case Plan::Long: long_line(); break;
        case Plan::Plane: plane(); break;
        }
        trace_mark("loaded");
        const bool fine = values_fit();
        if (!fine) batches_.clear(); // waits
        for (auto& batch : batches_) batch->wait();
        trace_mark("waited");
        return fine ? std::move(result_) : BufferPtr{};
    }

private:
    uint64_t sample_bytes() const { return (p_.complex ? 2 : 1) * (p_.wide ? 8 : 4); }
    double shift() const { return p_.complex ? 0.0 : -0.25; }
    BufferPtr table(const float* values, size_t bytes) {
        BufferPtr buffer = allocate_scratch(context_, bytes, Fill::scratch);
        std::memcpy(mutable_data(buffer.get()), values, bytes);
        return buffer;
    }
    // The largest buffers come first and the result after them, so that none
    // takes the storage which the last call of this size left for another.
    BufferPtr spectrum(int64_t values) { return allocate_scratch(context_, static_cast<uint64_t>(values) * 8, Fill::scratch); }
    void allocate_result() {
        result_ = array::allocate(context_, static_cast<uint64_t>(p_.rows.out * p_.cols.out) * sample_bytes());
    }
    gpu::Binding bind(const BufferPtr& buffer) const { return gpu::bind(buffer.get(), context_); }

    template <class Params>
    void dispatch(gpu::Batch& batch, const char* kernel, const Variant& variant, const Params& params,
                  std::initializer_list<gpu::Binding> buffers, int64_t groups_x, int64_t groups_y = 1) {
        gpu::Grid grid;
        grid.groups[0] = static_cast<uint64_t>(groups_x);
        grid.groups[1] = static_cast<uint64_t>(groups_y);
        grid.threads[0] = SM_FCONV_THREADS;
        batch.dispatch(pipeline_for(kernel, variant, p_.complex), &params, sizeof(Params), buffers.begin(),
                       buffers.size(), grid);
    }
    gpu::Batch& new_batch() {
        batches_.push_back(std::make_unique<gpu::Batch>(context_));
        return *batches_.back();
    }

    // One input in single precision. encode(batch, source, rows) runs, on this
    // thread or another, whenever the first `rows` of its `total` rows are
    // there; each batch is committed at once.
    template <class Encode>
    BufferPtr load(const sm_array& input, const array::Shape& shape, array::ConvertReport& report, int64_t total,
                   uint32_t bands, Encode&& encode) {
        if (bands > 1 && shape.elements >= min_banded_elements && total >= 512) {
            return array::load_single_banded(context_, input, shape, &report, false, static_cast<uint64_t>(total), bands,
                                             [&](const sm_buffer* source, uint64_t rows) {
                gpu::Batch& batch = new_batch();
                encode(batch, gpu::bind(source, context_), static_cast<int64_t>(rows));
                batch.commit();
            });
        }
        BufferPtr buffer = array::load_single(context_, input, shape, &report);
        gpu::Batch& batch = new_batch();
        encode(batch, bind(buffer), total);
        batch.commit();
        return buffer;
    }
    void load_second() { second_ = array::load_single(context_, *p_.in2, p_.s2, &report2_); }
    // Both inputs on all lanes; first_ready() runs as soon as in1 is complete.
    template <class Ready>
    void load_both(Ready&& first_ready) {
        constexpr uint64_t chunk = uint64_t{1} << 14, min_elements_per_lane = uint64_t{1} << 16; // convert() stays on its lane
        struct Side {
            const uint8_t* source;
            uint8_t* target;
            uint32_t dtype, single;
            uint64_t elements, chunks;
            array::ConvertReport* report;
        };
        const auto side = [&](const sm_array& input, const array::Shape& shape, BufferPtr& buffer, array::ConvertReport& report) {
            const uint32_t single = array::single_of(input.dtype);
            buffer = array::allocate(context_, shape.elements * array::dtype_size(single));
            return Side{static_cast<const uint8_t*>(input.data), mutable_data(buffer.get()), input.dtype, single,
                        shape.elements, (shape.elements + chunk - 1) / chunk, &report};
        };
        const Side sides[2] = {side(*p_.in1, p_.s1, first_, report1_), side(*p_.in2, p_.s2, second_, report2_)};
        std::atomic<uint64_t> next{0}, left{sides[0].chunks};
        std::mutex merge;
        parallel::run_lanes(parallel::choose_lanes(sides[0].elements + sides[1].elements, min_elements_per_lane), [&](unsigned) {
            array::ConvertReport seen[2];
            for (;;) {
                uint64_t index = next.fetch_add(1, std::memory_order_relaxed);
                if (index >= sides[0].chunks + sides[1].chunks) break;
                const bool second = index >= sides[0].chunks;
                const Side& from = sides[second];
                if (second) index -= sides[0].chunks;
                const uint64_t begin = index * chunk, count = std::min(chunk, from.elements - begin);
                array::ConvertReport part;
                array::convert(from.source + begin * array::dtype_size(from.dtype), from.dtype,
                               from.target + begin * array::dtype_size(from.single), from.single, count, &part);
                add(seen[second], part);
                if (!second && left.fetch_sub(1, std::memory_order_acq_rel) == 1) first_ready();
            }
            std::lock_guard lock(merge);
            add(report1_, seen[0]);
            add(report2_, seen[1]);
        });
    }
    static void add(array::ConvertReport& sum, const array::ConvertReport& part) {
        sum.overflowed |= part.overflowed;
        sum.has_nonfinite |= part.has_nonfinite;
        sum.max_finite = std::max(sum.max_finite, part.max_finite);
        sum.max_magnitude = std::max(sum.max_magnitude, part.max_magnitude);
    }

    bool values_fit() const {
        return !report1_.has_nonfinite && !report2_.has_nonfinite && in_range(p_, report1_.max_finite, report2_.max_finite);
    }

    // --- one axis, overlap-save ---------------------------------------------
    void line() {
        const Cut& cut = plan_.x;
        const Axis& axis = p_.cols;
        const int64_t lanes = int64_t{1} << cut.log_w, block = cut.points() * p_.scalars();
        const int64_t step = cut.overlap() ? cut.step : block, lead = cut.overlap() ? axis.n2 - 1 : 0;
        const int64_t first = cut.overlap() ? axis.crop - lead : 0;
        spectrum2_ = spectrum(cut.points());
        allocate_result();
        load_second();
        SMFusedLineParams params{};
        fill_edge(params.edge_in, shift(), 1.0);
        fill_edge(params.edge_out, shift(), 1.0 / static_cast<double>(cut.points()));
        params.first = static_cast<int32_t>(first);
        params.step = static_cast<int32_t>(step);
        params.lead = static_cast<int32_t>(cut.overlap() ? lead : axis.crop);
        params.in_count = static_cast<int32_t>(axis.n1);
        params.out_count = static_cast<int32_t>(axis.out);
        params.reverse = p_.reverse_out;
        // Blocks whose samples all exist, in whole threadgroups: they need no bounds checks.
        int64_t inside_begin = ceil_div(std::max<int64_t>(0, ceil_div(-first, step)), lanes) * lanes;
        int64_t inside_end = std::min((axis.n1 - block - first) / step + 1, axis.out / step) / lanes * lanes;
        if (p_.reverse_out || !cut.overlap() || axis.n1 < block + first || inside_end - inside_begin < 4 * lanes)
            inside_begin = inside_end = 0;
        int64_t done = 0;
        first_ = load(*p_.in1, p_.s1, report1_, axis.n1, 4, [&](gpu::Batch& batch, const gpu::Binding& source, int64_t loaded) {
            if (batches_.size() == 1) {
                SMFusedLineParams kernel{};
                std::memcpy(kernel.edge_in, params.edge_in, sizeof(kernel.edge_in));
                kernel.in_count = static_cast<int32_t>(axis.n2);
                kernel.reverse = p_.reverse2 ? SM_FCONV_REVERSE_COLS : 0u;
                Variant variant{.log_w = cut.log_w};
                variant.short_in = !p_.complex && axis.n2 <= cut.points();
                dispatch(batch, "sm_fconv_line_spectrum", variant, kernel, {bind(second_), bind(spectrum2_), bind(twiddles_)}, 1);
            }
            int64_t end = cut.blocks;
            if (loaded < axis.n1) end = std::clamp<int64_t>(floor_div(loaded - block - first, step) + 1, 0, cut.blocks) / lanes * lanes;
            const auto blocks = [&](int64_t begin, int64_t stop, bool inside) {
                begin = std::max(begin, done);
                stop = std::min(stop, end);
                if (begin >= stop) return;
                params.first_block = static_cast<uint32_t>(begin);
                Variant variant{.log_w = cut.log_w, .wide = p_.wide};
                variant.inside = inside;
                dispatch(batch, "sm_fconv_line", variant, params,
                         {source, bind(spectrum2_), bind(result_), bind(twiddles_)}, ceil_div(stop - begin, lanes));
            };
            blocks(0, inside_begin, false);
            blocks(inside_begin, inside_end, true);
            blocks(inside_end, cut.blocks, false);
            done = std::max(done, end);
        });
    }

    // --- one axis, two long inputs ------------------------------------------
    void long_line() {
        const Cut& cut = plan_.x;
        const Axis& axis = p_.cols;
        const int64_t rows = cut.points(), length = plan_.y.points(), points = rows * length, block = points * p_.scalars();
        roots_ = table(tables().roots.data(), sizeof(Tables::roots));
        spectrum1_ = spectrum(points);
        spectrum2_ = spectrum(points);
        allocate_result();
        SMFusedSplitParams params{};
        params.length = params.stride = static_cast<uint32_t>(length);
        params.block = static_cast<uint32_t>(points);
        params.root_scale = static_cast<uint32_t>((int64_t{1} << SM_FCONV_ROOT_LOG) / (4 * points));
        params.rows = static_cast<uint32_t>(rows);
        const auto split = [&](gpu::Batch& batch, const gpu::Binding& source, const BufferPtr& target, int64_t first,
                               int64_t count, bool reverse) {
            SMFusedSplitParams q = params;
            fill_edge(q.edge, shift(), 1.0);
            q.first = static_cast<int32_t>(first);
            q.count = static_cast<int32_t>(count);
            q.reverse = reverse;
            Variant variant{.log_w = cut.log_w};
            variant.short_in = !p_.complex && first >= 0 && count - first <= points;
            variant.inside = !reverse && first >= 0 && first + (variant.short_in ? points : block) <= count;
            dispatch(batch, "sm_fconv_split", variant, q, {source, bind(target), bind(twiddles_), bind(roots_)},
                     length >> cut.log_w);
        };
        const int64_t lead = cut.overlap() ? axis.n2 - 1 : 0, start = cut.overlap() ? axis.crop - lead : 0;
        // The first input's transform can start while the second one loads.
        const bool ahead = p_.s1.elements + p_.s2.elements >= min_banded_elements;
        load_both([&] {
            if (!ahead) return;
            gpu::Batch& batch = new_batch();
            split(batch, bind(first_), spectrum1_, start, axis.n1, false);
            batch.commit();
        });
        gpu::Batch& batch = new_batch();
        split(batch, bind(second_), spectrum2_, 0, axis.n2, p_.reverse2);
        for (int64_t b = 0; b < cut.blocks; ++b) {
            if (b || !ahead) split(batch, bind(first_), spectrum1_, start + b * cut.step, axis.n1, false);
            Variant middle{.log_w = plan_.y.log_w};
            dispatch(batch, "sm_fconv_middle", middle, params, {bind(spectrum1_), bind(spectrum2_), bind(twiddles_)},
                     rows >> plan_.y.log_w);
            // The block's samples go to a window of the result.
            const int64_t begin = b * cut.step, count = cut.overlap() ? std::min(cut.step, axis.out - begin) : axis.out;
            SMFusedSplitParams q = params;
            fill_edge(q.edge, shift(), 1.0 / static_cast<double>(points));
            q.first = static_cast<int32_t>(cut.overlap() ? -lead : -axis.crop);
            q.count = static_cast<int32_t>(count);
            q.reverse = p_.reverse_out;
            Variant variant{.log_w = cut.log_w, .wide = p_.wide};
            variant.inside = q.first == 0 && count >= block && !p_.reverse_out;
            gpu::Binding target = bind(result_);
            target.offset += static_cast<uint64_t>(p_.reverse_out ? axis.out - begin - count : begin) * sample_bytes();
            dispatch(batch, "sm_fconv_join", variant, q, {bind(spectrum1_), target, bind(twiddles_), bind(roots_)},
                     length >> cut.log_w);
        }
        batch.commit();
    }

    // --- two axes -----------------------------------------------------------
    // Values between rows of tiles. An odd number of pages keeps the pages of a
    // column from sharing a few cache sets, which power-of-two distances do.
    int64_t tile_stride(int64_t columns) const {
        constexpr int64_t page = 16384 / 8;
        const int64_t values = columns << tile_rows_;
        return values >= page ? (ceil_div(values, page) | 1) * page : values;
    }
    void rows_forward(gpu::Batch& batch, const gpu::Binding& source, const BufferPtr& target, int64_t rows, int64_t cols,
                      int64_t begin, int64_t end, int64_t blocks, int64_t first, int64_t step, int64_t stride, bool reverse) {
        if (begin >= end) return;
        const Cut& x = plan_.x;
        const int64_t lanes = int64_t{1} << x.log_w;
        Variant variant{.log_w = x.log_w};
        variant.tile_rows = tile_rows_;
        variant.tile_cols = tile_cols_;
        variant.long_rows = x.fold > 1;
        variant.short_in = !p_.complex && blocks == 1 && first == 0 && cols <= x.length();
        const int64_t reach = variant.short_in ? x.length() : x.length() * p_.scalars();
        variant.inside = !reverse && first >= 0 && first + (blocks - 1) * step + reach <= cols && end % lanes == 0;
        SMFusedRowsParams params{};
        fill_edge(params.edge, variant.long_rows ? shift() / 2 : shift(), 1.0);
        fill_edge(params.edge_odd, (1.0 + shift()) / 2, 1.0);
        params.first = static_cast<int32_t>(first);
        params.step = static_cast<int32_t>(step);
        params.rows = static_cast<int32_t>(rows);
        params.cols = static_cast<int32_t>(cols);
        params.first_group = static_cast<uint32_t>(begin / lanes);
        params.tile_stride = static_cast<uint32_t>(stride);
        params.reverse = reverse ? SM_FCONV_REVERSE_ROWS | SM_FCONV_REVERSE_COLS : 0u;
        dispatch(batch, "sm_fconv_rows", variant, params, {source, bind(target), bind(twiddles_)}, blocks * x.fold,
                 ceil_div(end - begin, lanes));
    }
    void plane() {
        const Cut &x = plan_.x, &y = plan_.y;
        const Axis &rows = p_.rows, &cols = p_.cols;
        const int64_t lanes_x = int64_t{1} << x.log_w, points_x = x.length(), points_y = y.length();
        tile_cols_ = std::min(y.log_w, 4u);
        tile_rows_ = 5 - tile_cols_;
        const bool stored = stores_kernel(x, y);
        const int64_t width = x.blocks * points_x, stride1 = tile_stride(width), stride2 = tile_stride(points_x);
        const auto plane_values = [&](int64_t count, int64_t stride) { return ceil_div(count, int64_t{1} << tile_rows_) * stride; };
        const int64_t fold_offset = plane_values(y.fold > 1 ? group_points : rows.out, stride1) + 1024;
        product_ = spectrum(y.fold * fold_offset);
        spectrum1_ = spectrum(plane_values(rows.n1, stride1));
        spectrum2_ = spectrum(plane_values(rows.n2, stride2));
        if (stored) kernel_ = spectrum(points_x * points_y);
        allocate_result();

        SMFusedColsParams columns{};
        const double shifts[3] = {0.25, 0.5, -0.25};
        for (int k = 0; k < 3; ++k) fill_edge(columns.edge_fold[k], shifts[k], 1.0);
        const int64_t lead_y = y.overlap() ? rows.n2 - 1 : rows.crop, first_y = y.overlap() ? rows.crop - lead_y : 0;
        columns.first = static_cast<int32_t>(first_y);
        columns.step = static_cast<int32_t>(y.step);
        columns.lead = static_cast<int32_t>(lead_y);
        columns.rows1 = static_cast<int32_t>(rows.n1);
        columns.rows2 = static_cast<int32_t>(rows.n2);
        columns.out_rows = static_cast<int32_t>(rows.out);
        columns.tile_stride1 = columns.tile_stride_out = static_cast<uint32_t>(stride1);
        columns.tile_stride2 = static_cast<uint32_t>(stride2);
        columns.fold_offset = static_cast<uint32_t>(fold_offset);
        columns.kernel_groups = static_cast<uint32_t>(points_x >> y.log_w);
        Variant column_variant{.log_w = y.log_w};
        column_variant.tile_rows = tile_rows_;
        column_variant.tile_cols = tile_cols_;

        const auto encode_second = [&](gpu::Batch& batch, const gpu::Binding& source, int64_t begin, int64_t end) {
            rows_forward(batch, source, spectrum2_, rows.n2, cols.n2, begin, end, 1, 0, 0, stride2, p_.reverse2);
            if (stored && end == rows.n2)
                dispatch(batch, "sm_fconv_cols_spectrum", column_variant, columns,
                         {bind(spectrum2_), bind(kernel_), bind(twiddles_)}, points_x >> y.log_w);
        };
        const auto encode_columns = [&](gpu::Batch& batch, int64_t begin, int64_t end) {
            SMFusedColsParams params = columns;
            params.first_block = static_cast<uint32_t>(begin);
            Variant variant = column_variant;
            variant.kernel = stored ? SM_FCONV_KERNEL_STORED : SM_FCONV_KERNEL_TRANSFORM;
            variant.fold = static_cast<uint32_t>(y.fold);
            variant.pieces = y.fold > 1 && std::max(rows.n1, rows.n2) > group_points;
            const int64_t reach = variant.pieces ? 2 * group_points : y.points();
            variant.inside = !y.overlap() && rows.n1 >= reach && rows.n2 >= reach;
            dispatch(batch, "sm_fconv_cols", variant, params,
                     {bind(spectrum1_), bind(stored ? kernel_ : spectrum2_), bind(product_), bind(twiddles_)},
                     width >> y.log_w, y.fold > 1 ? y.fold : end - begin);
        };
        const auto encode_inverse = [&](gpu::Batch& batch, int64_t begin, int64_t end) {
            if (begin >= end) return;
            SMFusedRowsParams params{};
            fill_edge(params.edge, shift(), 1.0 / static_cast<double>(points_x * points_y));
            for (int q = 0; q < 16; ++q) {
                const double angle = -2.0 * std::numbers::pi * (256.0 * q + shift()) / static_cast<double>(2 * group_points);
                params.edge_odd[2 * q] = static_cast<float>(std::cos(angle));
                params.edge_odd[2 * q + 1] = static_cast<float>(std::sin(angle));
            }
            const int64_t lead = x.overlap() ? cols.n2 - 1 : 0;
            params.first = static_cast<int32_t>(x.overlap() ? -lead : -cols.crop);
            params.step = static_cast<int32_t>(x.step);
            params.lead = static_cast<int32_t>(lead);
            params.rows = static_cast<int32_t>(rows.out);
            params.cols = static_cast<int32_t>(cols.out);
            params.first_row = static_cast<int32_t>(rows.crop);
            params.first_group = static_cast<uint32_t>(begin / lanes_x);
            params.tile_stride = static_cast<uint32_t>(stride1);
            params.fold_offset = static_cast<uint32_t>(fold_offset);
            params.reverse = p_.reverse_out ? SM_FCONV_REVERSE_ROWS | SM_FCONV_REVERSE_COLS : 0u;
            Variant variant{.log_w = x.log_w, .wide = p_.wide};
            variant.tile_rows = tile_rows_;
            variant.tile_cols = tile_cols_;
            variant.fold = static_cast<uint32_t>(y.fold);
            const std::initializer_list<gpu::Binding> buffers = {bind(product_), bind(result_), bind(twiddles_)};
            if (x.fold > 1) dispatch(batch, "sm_fconv_long_rows_inverse", variant, params, buffers, end - begin);
            else dispatch(batch, "sm_fconv_rows_inverse", variant, params, buffers, x.blocks, ceil_div(end - begin, lanes_x));
        };

        // Rows, blocks of columns and rows of the result follow the input as it loads.
        int64_t rows_done = 0, blocks_done = 0, out_done = 0;
        const auto advance = [&](gpu::Batch& batch, const gpu::Binding& source, int64_t loaded, bool columns_too) {
            const int64_t ready = loaded == rows.n1 ? loaded : loaded / lanes_x * lanes_x;
            const int64_t first_x = x.overlap() ? cols.crop - (cols.n2 - 1) : 0;
            rows_forward(batch, source, spectrum1_, rows.n1, cols.n1, rows_done, ready, x.blocks, first_x, x.step, stride1, false);
            rows_done = std::max(rows_done, ready);
            if (!columns_too) return;
            int64_t blocks = y.blocks;
            if (ready < rows.n1) blocks = y.overlap() ? std::clamp<int64_t>(floor_div(ready - points_y - first_y, y.step) + 1, 0, y.blocks) : 0;
            if (blocks <= blocks_done) return;
            encode_columns(batch, blocks_done, blocks);
            blocks_done = blocks;
            const int64_t kept = blocks == y.blocks ? rows.out : blocks * y.step / lanes_x * lanes_x;
            encode_inverse(batch, out_done, kept);
            out_done = std::max(out_done, kept);
        };
        if (p_.s2.elements * 4 <= p_.s1.elements) { // the second input is there at once
            load_second();
            first_ = load(*p_.in1, p_.s1, report1_, rows.n1, 2, [&](gpu::Batch& batch, const gpu::Binding& source, int64_t loaded) {
                if (batches_.size() == 1) encode_second(batch, bind(second_), 0, rows.n2);
                advance(batch, source, loaded, true);
            });
            return;
        }
        if (p_.s1.elements < min_banded_elements) {
            load_both([] {});
            gpu::Batch& batch = new_batch();
            encode_second(batch, bind(second_), 0, rows.n2);
            advance(batch, bind(first_), rows.n1, true);
            batch.commit();
            return;
        }
        first_ = load(*p_.in1, p_.s1, report1_, rows.n1, 2, [&](gpu::Batch& batch, const gpu::Binding& source, int64_t loaded) {
            advance(batch, source, loaded, false);
        });
        int64_t second_done = 0;
        second_ = load(*p_.in2, p_.s2, report2_, rows.n2, p_.reverse2 ? 1 : 2, [&](gpu::Batch& batch, const gpu::Binding& source, int64_t loaded) {
            const int64_t ready = loaded == rows.n2 ? loaded : loaded / lanes_x * lanes_x;
            encode_second(batch, source, second_done, ready);
            second_done = ready;
            if (loaded == rows.n2) advance(batch, source, rows.n1, true);
        });
    }

    sm_context* context_;
    const Problem& p_;
    const Plan& plan_;
    array::ConvertReport report1_, report2_;
    BufferPtr first_, second_, result_, twiddles_, roots_;
    BufferPtr spectrum1_, spectrum2_, product_, kernel_;
    uint32_t tile_rows_ = 0, tile_cols_ = 0;
    std::vector<std::unique_ptr<gpu::Batch>> batches_; // after the buffers they bind
};

} // namespace

namespace {
Plan make_plan(const Problem& problem) {
    Plan best = problem.plane ? plan_plane(problem) : plan_line(problem);
    if (problem.plane) { // indices into the spectra are 32-bit too
        const int64_t width = best.x.blocks * best.x.length() + 4096;
        const int64_t rows = std::max({problem.rows.n1, problem.rows.n2, problem.rows.out, best.y.length()}) + 64;
        if (width > (int64_t{1} << 31) / rows) best.cost = INFINITY;
    }
    return best;
}
} // namespace

namespace {
// Of the general engine with transforms of so many elements, without loading.
double general_cost(const Problem& problem, uint64_t elements) {
    return 60e3 + general_element_ns * static_cast<double>(elements) * (problem.complex ? 2.0 : 1.0);
}
} // namespace

double gpu_time(const Problem& problem, uint64_t general_elements) {
    const double bytes = static_cast<double>(problem.s1.elements + problem.s2.elements) * (problem.complex ? 8 : 4);
    return 450e3 + bytes * 0.012 + std::min(make_plan(problem).cost, general_cost(problem, general_elements));
}

BufferPtr run_gpu(sm_context* context, const Problem& problem, uint64_t general_elements) {
    const Plan best = make_plan(problem);
    if (!std::isfinite(best.cost) || (only_engine() != Only::gpu && best.cost > general_cost(problem, general_elements))) return {};
    gpu::doorbell();
    try {
        GpuOperationScope operation(context, true);
        Run run(context, problem, best);
        BufferPtr result = run.run();
        if (result) operation.complete();
        return result;
    } catch (const Error& error) {
        // Too little memory, or a pipeline that holds too few threads (shader validation).
        if (error.status == SM_EOOM || error.status == SM_ENOTSUP) return {};
        throw;
    }
}

} // namespace sm::detail::signal::fused
