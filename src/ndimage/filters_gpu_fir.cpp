// The linear filters in single precision: block FIR kernels on the GPU, the
// vector kernels of filters_cpu_fir.cpp on the performance cores, or both at
// once, each for a part of the rows.
//
// A call becomes a short list of stages, each one dispatch. The GPU works off
// its rows (runs of the array's first axis) in bands while the rest of them is
// still being loaded. Only the filter along the first axis looks beyond a
// band. Later stages stay within it, in temporaries that hold no more than
// that; earlier ones, if the order matters, run on whatever is loaded.
#include "filters_gpu_fir.hpp"
#include "filters_cpu_fir.hpp"
#include "filters_cpu_fused.hpp"
#include "core/device_io.hpp"
#include "runtime/metal_compute.hpp"
#include "kernels/sm_kernels.h"
#include "sm/detail/parallel.hpp"
#include "sm/detail/storage.hpp"
#include "sm/detail/trace.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace sm::detail::ndimage {
using namespace fir;
namespace {
uint32_t next_fir_ticket() noexcept {
    static std::atomic<uint32_t> seq{1};
    uint32_t t = seq.fetch_add(1, std::memory_order_relaxed);
    if (!t) t = seq.fetch_add(1, std::memory_order_relaxed);
    return t;
}
constexpr uint64_t block_rows = 8; // that a thread of the column kernel computes
constexpr uint64_t row_step = 32;  // bands start at multiples of this: whole groups of threads

// Rows a large power of two apart share a few address translation entries, and
// a window reads one sample from each: at 1 MiB apart a pass takes 5 times as
// long. So the GPU's copy of thick rows leaves a gap between them, and their
// thread groups are wide and flat.
constexpr uint64_t thick_row = uint64_t{1} << 16, row_gap = 4096; // elements

uint32_t fir_src_type_of(uint32_t dtype) noexcept {
    switch (dtype) {
    case SM_FLOAT32: return SM_FIR_TYPE_F32;
    case SM_UINT8: return SM_FIR_TYPE_U8;
    case SM_INT8: return SM_FIR_TYPE_I8;
    case SM_UINT16: return SM_FIR_TYPE_U16;
    case SM_INT16: return SM_FIR_TYPE_I16;
    default: return SM_FIR_TYPES;
    }
}

uint32_t fir_dst_type_of(uint32_t dtype, bool dense_safe) noexcept {
    switch (dtype) {
    case SM_FLOAT32: return SM_FIR_TYPE_F32;
    case SM_FLOAT64: return SM_FIR_TYPE_F64;
    case SM_INT8: return SM_FIR_TYPE_I8;
    case SM_INT16: return SM_FIR_TYPE_I16;
    case SM_INT32: return SM_FIR_TYPE_I32;
    case SM_UINT8: return dense_safe ? SM_FIR_TYPES : SM_FIR_TYPE_U8;
    case SM_UINT16: return dense_safe ? SM_FIR_TYPES : SM_FIR_TYPE_U16;
    case SM_UINT32: return dense_safe ? SM_FIR_TYPES : SM_FIR_TYPE_U32;
    default: return SM_FIR_TYPES;
    }
}

array::ConvertReport small_int_report(uint32_t dtype) noexcept {
    array::ConvertReport r;
    r.max_finite = dtype == SM_INT8 ? 128.0 : dtype == SM_INT16 ? 32768.0 : dtype == SM_UINT16 ? 65535.0 : 255.0;
    r.max_magnitude = r.max_finite;
    return r;
}

uint32_t stage_variant(const Stage& stage) noexcept {
    const bool is_rows = stage.f->inner == 1;
    const uint64_t taps = stage.f->size;
    if (is_rows) {
        if (taps <= 65 && stage.f->length >= 64) return 5u;
        if (taps <= 129 && stage.f->length >= 64) return 6u;
        const bool two_src = stage.form == SM_FIR_FORM_MERGE || stage.form == SM_FIR_FORM_NORM || stage.form == SM_FIR_FORM_SQUARES;
        return two_src ? 1u : 2u;
    }
    // TG column kernel (8 KiB TG, zero register spills) wins on 3-D Z-axis (stride >= 65536),
    // on dual-filter stages (SPLIT/MERGE/NORM/SQUARES where K=8 spills heavily: 1.37x faster on glap/ggm!),
    // and on medium 2-D columns (17..33 taps).
    if (taps <= 33 && (stage.f->inner >= thick_row ||
                       (stage.f->inner >= 32 && (stage.form == SM_FIR_FORM_SPLIT || stage.form == SM_FIR_FORM_MERGE ||
                                                 stage.form == SM_FIR_FORM_NORM || stage.form == SM_FIR_FORM_SQUARES ||
                                                 taps >= 17)))) {
        return 3u;
    }
    return 0u;
}

MTL::ComputePipelineState* pipeline(const Stage& stage, uint32_t src_type, uint32_t dst_type) {
    static std::atomic<MTL::ComputePipelineState*> known[7][SM_FIR_FORMS][3][3][SM_FIR_TYPES][SM_FIR_TYPES] = {};
    const uint32_t variant = stage_variant(stage);
    const uint32_t f = kind_of(stage.f), g = kind_of(stage.g);
    auto& slot = known[variant][stage.form][f][g][src_type][dst_type];
    if (auto* state = slot.load(std::memory_order_acquire)) return state;
    gpu::Specialization special;
    special.key = "form=" + std::to_string(stage.form) + " kinds=" + std::to_string(f) + std::to_string(g) +
                  " src=" + std::to_string(src_type) + " dst=" + std::to_string(dst_type);
    special.constants = {gpu::Constant::of(0, f), gpu::Constant::of(1, g), gpu::Constant::of(2, stage.form),
                         gpu::Constant::of(3, dst_type), gpu::Constant::of(4, src_type)};
    static constexpr const char* kNames[7] = {
        "sm_ndimage_fir_columns",
        "sm_ndimage_fir_rows",
        "sm_ndimage_fir_rows8",
        "sm_ndimage_fir_cols_tg64",
        "sm_ndimage_fir_cols_tg128",
        "sm_ndimage_fir_rows_tg192",
        "sm_ndimage_fir_rows_tg256",
    };
    auto* state = gpu::resolve_pipeline(kNames[variant], &special);
    slot.store(state, std::memory_order_release);
    return state;
}

enum class Fuse2D : uint8_t { None = 0, One = 1, Dual = 2, Add = 3, Tile9 = 4, Tile17 = 5 };

Fuse2D can_fuse_2d(const Program& program, size_t i) noexcept {
    if (i + 1 >= program.stages.size()) return Fuse2D::None;
    const Stage &s0 = program.stages[i], &s1 = program.stages[i + 1];
    if (s1.f->inner != 1 || s0.f->inner != s1.f->length) return Fuse2D::None;
    if (s1.f->outer != s0.f->outer * s0.f->length) return Fuse2D::None;
    if (s0.f->length < 8 || s1.f->length < 32) return Fuse2D::None;
    for (size_t j = i + 2; j < program.stages.size(); ++j) {
        const Stage& sj = program.stages[j];
        if (s0.d >= first_temporary && (sj.a == s0.d || sj.b == s0.d)) return Fuse2D::None;
        if (s0.e >= first_temporary && (sj.a == s0.e || sj.b == s0.e)) return Fuse2D::None;
    }
    if (s0.form == SM_FIR_FORM_ONE && s1.form == SM_FIR_FORM_ONE && s1.a == s0.d) {
        if (s0.f->length * s1.f->length < (uint64_t{1} << 16)) return Fuse2D::None;
        if (s0.f->size <= 5 && s1.f->size <= 5) return Fuse2D::One;
        if (s0.f->size <= 9 && s1.f->size <= 9) return Fuse2D::Tile9;
        if (s0.f->size <= 17 && s1.f->size <= 17) return Fuse2D::Tile17;
        return Fuse2D::None;
    }
    if (s0.form == SM_FIR_FORM_SPLIT && (s1.form == SM_FIR_FORM_MERGE || s1.form == SM_FIR_FORM_NORM) &&
        ((s1.a == s0.d && s1.b == s0.e) || (s1.a == s0.e && s1.b == s0.d)) &&
        s0.g && s1.g && s0.f->length * s1.f->length >= (uint64_t{1} << 16) &&
        kind_of(s0.f) != SM_NDIMAGE_SYMMETRY_NONE && kind_of(s0.g) != SM_NDIMAGE_SYMMETRY_NONE &&
        s0.f->size == s0.g->size && s0.f->before == s0.g->before && s0.f->mode == s0.g->mode &&
        s0.f->cval == s0.g->cval &&
        s1.f->size == s1.g->size && s1.f->before == s1.g->before && s1.f->mode == s1.g->mode) {
        return (s0.f->size <= 9 && s1.f->size <= 9) ? Fuse2D::Dual : Fuse2D::None;
    }
    if (s0.form == SM_FIR_FORM_ONE && s1.form == SM_FIR_FORM_ADD && s1.a == s0.a && s1.b == s0.d) {
        return (s0.f->size <= SM_FIR_2D_ADD_MAX_TAPS && s1.f->size <= SM_FIR_2D_ADD_MAX_TAPS) ? Fuse2D::Add : Fuse2D::None;
    }
    return Fuse2D::None;
}

MTL::ComputePipelineState* pipeline_2d(Fuse2D mode, const Stage& s0, const Stage& s1, uint32_t src_type, uint32_t dst_type) {
    if (mode == Fuse2D::One || mode == Fuse2D::Tile9 || mode == Fuse2D::Tile17) {
        static std::atomic<MTL::ComputePipelineState*> known_sep[3][3][3][SM_FIR_TYPES][SM_FIR_TYPES] = {};
        const uint32_t kind_idx = mode == Fuse2D::One ? 0u : mode == Fuse2D::Tile9 ? 1u : 2u;
        const uint32_t ky1 = kind_of(s0.f), kx1 = kind_of(s1.f);
        auto& slot = known_sep[kind_idx][ky1][kx1][src_type][dst_type];
        if (auto* state = slot.load(std::memory_order_acquire)) return state;
        gpu::Specialization special;
        static constexpr const char* kTag[3] = {"sep", "tile9", "tile17"};
        static constexpr const char* kKern[3] = {"sm_ndimage_fir_2d_sep", "sm_ndimage_fir_2d_tile9", "sm_ndimage_fir_2d_tile17"};
        special.key = std::string(kTag[kind_idx]) + " k=" + std::to_string(ky1) + std::to_string(kx1) + " s=" +
                      std::to_string(src_type) + " d=" + std::to_string(dst_type);
        special.constants = {gpu::Constant::of(0, ky1), gpu::Constant::of(3, dst_type), gpu::Constant::of(4, src_type),
                             gpu::Constant::of(5, kx1)};
        auto* state = gpu::resolve_pipeline(kKern[kind_idx], &special);
        slot.store(state, std::memory_order_release);
        return state;
    }
    if (mode == Fuse2D::Dual) {
        static std::atomic<MTL::ComputePipelineState*> known_dual[2][3][3][3][3][SM_FIR_TYPES][SM_FIR_TYPES] = {};
        const bool swapped = (s1.a == s0.e && s1.b == s0.d);
        const Pass *fy0 = swapped ? s0.g : s0.f, *fy1 = swapped ? s0.f : s0.g;
        const uint32_t ky1 = kind_of(fy0), ky2 = kind_of(fy1), kx1 = kind_of(s1.f), kx2 = kind_of(s1.g);
        const uint32_t fi = s1.form == SM_FIR_FORM_NORM ? 1u : 0u;
        auto& slot = known_dual[fi][ky1][ky2][kx1][kx2][src_type][dst_type];
        if (auto* state = slot.load(std::memory_order_acquire)) return state;
        gpu::Specialization special;
        special.key = "dual f=" + std::to_string(s1.form) + " k=" + std::to_string(ky1) + std::to_string(ky2) +
                      std::to_string(kx1) + std::to_string(kx2) + " s=" + std::to_string(src_type) + " d=" + std::to_string(dst_type);
        special.constants = {gpu::Constant::of(0, ky1), gpu::Constant::of(1, ky2), gpu::Constant::of(2, s1.form),
                             gpu::Constant::of(3, dst_type), gpu::Constant::of(4, src_type),
                             gpu::Constant::of(5, kx1), gpu::Constant::of(6, kx2)};
        auto* state = gpu::resolve_pipeline("sm_ndimage_fir_2d_dual", &special);
        slot.store(state, std::memory_order_release);
        return state;
    }
    static std::atomic<MTL::ComputePipelineState*> known_add[3][3][SM_FIR_TYPES][SM_FIR_TYPES] = {};
    const uint32_t ky1 = kind_of(s0.f), kx1 = kind_of(s1.f);
    auto& slot = known_add[ky1][kx1][src_type][dst_type];
    if (auto* state = slot.load(std::memory_order_acquire)) return state;
    gpu::Specialization special;
    special.key = "add k=" + std::to_string(ky1) + std::to_string(kx1) + " s=" + std::to_string(src_type) + " d=" + std::to_string(dst_type);
    special.constants = {gpu::Constant::of(0, ky1), gpu::Constant::of(3, dst_type), gpu::Constant::of(4, src_type),
                         gpu::Constant::of(5, kx1)};
    auto* state = gpu::resolve_pipeline("sm_ndimage_fir_2d_add", &special);
    slot.store(state, std::memory_order_release);
    return state;
}

uint32_t covering(uint64_t extent, uint32_t limit) {
    uint32_t threads = 1;
    while (threads < extent && threads < limit) threads <<= 1;
    return threads;
}
gpu::Grid grid_for(const uint64_t (&extent)[3], bool thick) {
    constexpr uint32_t threads = 256;
    gpu::Grid grid;
    grid.threads[0] = covering(extent[0], thick ? 128 : 32);
    grid.threads[1] = covering(extent[1], thick ? 2 : 8);
    grid.threads[0] = covering(extent[0], threads / grid.threads[1]);
    grid.threads[1] = covering(extent[1], threads / grid.threads[0]);
    grid.threads[2] = covering(extent[2], threads / (grid.threads[0] * grid.threads[1]));
    for (int axis = 0; axis < 3; ++axis) grid.groups[axis] = (extent[axis] + grid.threads[axis] - 1) / grid.threads[axis];
    return grid;
}

class Runner {
public:
    Runner(sm_context* context, const Rows& rows, const Program& program, uint32_t in_dtype, uint32_t out_dtype,
           bool raw_src, bool direct_dst, uint64_t limit, bool share, const sm_buffer* source = nullptr)
        : context_(context), rows_(rows), program_(program),
          src_type_(raw_src ? fir_src_type_of(in_dtype) : SM_FIR_TYPE_F32),
          dst_type_(direct_dst ? fir_dst_type_of(out_dtype, false) : SM_FIR_TYPE_F32),
          src_elem_bytes_(raw_src ? array::dtype_size(in_dtype) : sizeof(float)),
          dst_elem_bytes_(direct_dst ? array::dtype_size(out_dtype) : sizeof(float)),
          raw_src_(raw_src), limit_(limit), external_(source) {
        const Pass& along = *program.stages[program.pivot].f;
        if (rows.along(along)) {
            behind_ = along.size - 1 - along.before + SM_FIR_SAMPLE_PADDING;
            if (along.mode == SM_NDIMAGE_WRAP) before_ = along.before;
            if (along.mode == SM_NDIMAGE_REFLECT || along.mode == SM_NDIMAGE_MIRROR)
                mirrored_ = std::min(along.before + 1, rows.count);
        }
        for (size_t i = 0; i < program.stages.size();) {
            const Fuse2D f2d = i >= program.pivot ? can_fuse_2d(program, i) : Fuse2D::None;
            if (f2d != Fuse2D::None) {
                const uint32_t st = program.stages[i].a == source_slot ? src_type_ : SM_FIR_TYPE_F32;
                const uint32_t dt = program.stages[i + 1].d == result_slot ? dst_type_ : SM_FIR_TYPE_F32;
                (void)pipeline_2d(f2d, program.stages[i], program.stages[i + 1], st, dt);
                i += 2;
            } else {
                const Stage& stage = program.stages[i];
                const uint32_t st = stage.a == source_slot ? src_type_ : SM_FIR_TYPE_F32;
                const uint32_t dt = stage.d == result_slot ? dst_type_ : SM_FIR_TYPE_F32;
                (void)pipeline(stage, st, dt);
                ++i;
            }
        }
        load_weights();
        source_row_ = rows.elements;
        if (!source) {
            if (wants_gap(program, rows)) source_row_ += row_gap;
            const uint64_t src_bytes = rows.count * source_row_ * src_elem_bytes_;
            stream_source_ = src_bytes >= (uint64_t{64} << 20);
            source_ = allocate_scratch(context, src_bytes, Fill::scratch);
            source_data_ = mutable_data(source_.get());
        }
        result_ = array::allocate(context, (share ? rows.count : roomy(limit)) * rows.elements * dst_elem_bytes_);
        result_data_ = mutable_data(result_.get());
        use_flag_ = gpu::rendezvous_available() && rows.count * rows.elements >= (uint64_t{1} << 18);
        if (use_flag_) {
            ticket_ = next_fir_ticket();
            flag_buf_ = allocate_scratch(context, 128, Fill::unfilled);
            flag_ptr_ = reinterpret_cast<volatile uint32_t*>(mutable_data(flag_buf_.get()));
            *flag_ptr_ = 0;
        }
    }

    static bool wants_gap(const Program& program, const Rows& rows) {
        return rows.along(*program.stages.front().f) && rows.elements >= thick_row && rows.elements % (thick_row / 4) == 0 &&
               std::all_of(program.stages.begin() + 1, program.stages.end(),
                           [](const Stage& stage) { return stage.a != source_slot && stage.b != source_slot; });
    }

    static bool separable(const Program& program, const Rows& rows) {
        for (size_t i = 0; i < program.stages.size(); ++i) {
            const Pass& pass = *program.stages[i].f;
            if (!rows.within(pass) && !(i == program.pivot && rows.along(pass))) return false;
        }
        return true;
    }

    uint64_t loads() const noexcept { return std::min(rows_.count - wraps(), std::max(limit_ + behind_, mirrored_)); }
    uint64_t wraps() const noexcept { return before_; }
    void load(SingleReader& reader, const uint8_t* raw_input, uint64_t first, uint64_t end) const {
        if (raw_src_) {
            if (source_row_ == rows_.elements) {
                std::memcpy(source_data_ + first * src_elem_bytes_, raw_input + first * src_elem_bytes_,
                            (end - first) * src_elem_bytes_);
                return;
            }
            while (first < end) {
                const uint64_t row = first / rows_.elements, next = std::min(end, (row + 1) * rows_.elements);
                const uint64_t dst_off = row * source_row_ + (first - row * rows_.elements);
                std::memcpy(source_data_ + dst_off * src_elem_bytes_, raw_input + first * src_elem_bytes_,
                            (next - first) * src_elem_bytes_);
                first = next;
            }
            return;
        }
        float* const dst_f = reinterpret_cast<float*>(source_data_);
        const auto copy = [&](uint64_t from, float* to, uint64_t count) {
            if (stream_source_) reader.read_streamed(from, to, count);
            else reader.read(from, to, count);
        };
        if (source_row_ == rows_.elements) return copy(first, dst_f + first, end - first);
        while (first < end) {
            const uint64_t row = first / rows_.elements, next = std::min(end, (row + 1) * rows_.elements);
            copy(first, dst_f + row * source_row_ + (first - row * rows_.elements), next - first);
            first = next;
        }
    }
    uint8_t* result() const noexcept { return result_data_; }

    void allocate_temporaries(uint64_t band_rows) {
        uint64_t target_band = round_up(band_rows);
        // For 3-D volumes with thick planes (e.g. 512^3 = 1 MiB/plane), keep t0 + t1
        // inside M1 Ultra's 96 MiB SLC without over-fragmenting dispatches.
        const uint64_t plane_bytes = rows_.elements * sizeof(float);
        if (program_.stages.size() >= 3 && plane_bytes >= (uint64_t{1} << 18)) {
            const uint64_t slc_rows = std::max<uint64_t>(row_step, (uint64_t{32} << 20) / plane_bytes);
            target_band = std::min(target_band, round_up(slc_rows));
        }
        band_rows_ = std::min(limit_, target_band);
        for (size_t i = 0; i < program_.stages.size();) {
            const Fuse2D f2d = i >= program_.pivot ? can_fuse_2d(program_, i) : Fuse2D::None;
            const size_t out_idx = f2d != Fuse2D::None ? i + 1 : i;
            for (const int slot : {program_.stages[out_idx].d, program_.stages[out_idx].e}) {
                if (slot < first_temporary) continue;
                Temporary& temporary = temporaries_[static_cast<size_t>(slot - first_temporary)];
                if (temporary.buffer) continue;
                temporary.whole = out_idx < program_.pivot;
                const uint64_t count = !temporary.whole ? band_rows_ : wraps() ? rows_.count : loads();
                temporary.buffer = allocate_scratch(context_, roomy(count) * rows_.elements * sizeof(float), Fill::scratch);
            }
            i += f2d != Fuse2D::None ? 2 : 1;
        }
    }

    void advance(uint64_t loaded) {
        const uint64_t end = reach(loaded);
        if (!end) return;
        auto batch = std::make_unique<gpu::Batch>(context_);
        if (use_flag_) batch->keep_resources();
        advance(*batch, loaded);
        if (use_flag_ && end == limit_) {
            static MTL::ComputePipelineState* const sig_pso = gpu::resolve_pipeline("sm_gate_signal");
            const SMGateParams gp{ticket_, 0};
            const gpu::Binding gb = gpu::bind(flag_buf_.get(), context_);
            batch->dispatch(sig_pso, &gp, sizeof(gp), &gb, 1, gpu::Grid{{1, 1, 1}, {1, 1, 1}});
            signaled_ = true;
        }
        batch->commit();
        batches_.push_back(std::move(batch));
    }
    void advance(gpu::Batch& batch, uint64_t loaded) {
        const uint64_t end = reach(loaded);
        if (!end) return;
        const auto pivot = program_.stages.begin() + static_cast<std::ptrdiff_t>(program_.pivot);
        for (auto stage = program_.stages.begin(); stage != pivot; ++stage) {
            if (!prepared_ && wraps()) encode(batch, *stage, rows_.count - wraps(), rows_.count);
            encode(batch, *stage, prepared_, loaded);
        }
        prepared_ = loaded;
        for (uint64_t first = done_; first < end; first += band_rows_) {
            const uint64_t band_end = std::min(end, first + band_rows_);
            for (size_t i = program_.pivot; i < program_.stages.size();) {
                const Fuse2D f2d = can_fuse_2d(program_, i);
                if (f2d != Fuse2D::None) {
                    encode_2d(batch, f2d, program_.stages[i], program_.stages[i + 1], first, band_end);
                    i += 2;
                } else {
                    encode(batch, program_.stages[i], first, band_end);
                    ++i;
                }
            }
        }
        done_ = end;
    }
    uint64_t wait() {
        uint64_t busy = 0;
        if (signaled_ && !batches_.empty()) {
            gpu::Batch::Timing timing;
            batches_.back()->wait_flag(flag_ptr_, ticket_, &timing);
#if defined(__aarch64__)
            __builtin_arm_dmb(0xF);
#endif
            busy += timing.gpu_ns;
            for (size_t i = 0; i + 1 < batches_.size(); ++i) {
                gpu::Batch::Timing t2;
                batches_[i]->wait_flag(flag_ptr_, ticket_, &t2);
                busy += t2.gpu_ns;
            }
            return busy;
        }
        for (auto& batch : batches_) {
            gpu::Batch::Timing timing;
            batch->wait(&timing);
            busy += timing.gpu_ns;
        }
        return busy;
    }
    bool used_flag() const noexcept { return signaled_; }
    void drop() { batches_.clear(); }
    BufferPtr take_result() { return std::move(result_); }
    const sm_buffer* result_buffer() const noexcept { return result_.get(); }

private:
    uint64_t reach(uint64_t loaded) const noexcept {
        const uint64_t end = loaded == loads() ? limit_ : (loaded - std::min(loaded, behind_)) / row_step * row_step;
        return end <= done_ || loaded < mirrored_ ? 0 : end;
    }
    static uint64_t round_up(uint64_t rows) noexcept { return (rows + row_step - 1) / row_step * row_step; }
    uint64_t roomy(uint64_t rows) const noexcept {
        uint64_t room = rows_.count;
        while (room > row_step && (room + 1) / 2 >= rows) room = (room + 1) / 2;
        return room;
    }

    void load_weights() {
        std::vector<const Pass*> filters;
        uint64_t total = 0;
        const auto add = [&](const Pass* pass) {
            if (!pass || std::find(filters.begin(), filters.end(), pass) != filters.end()) return;
            filters.push_back(pass);
            total += pass->size + 2 * SM_FIR_WEIGHT_PADDING;
        };
        for (const Stage& stage : program_.stages) add(stage.f), add(stage.g);
        weights_ = allocate_scratch(context_, total * sizeof(float), Fill::scratch);
        float* const all = reinterpret_cast<float*>(mutable_data(weights_.get()));
        std::fill_n(all, total, 0.0f);
        uint64_t at = SM_FIR_WEIGHT_PADDING;
        for (const Pass* pass : filters) {
            for (uint64_t j = 0; j < pass->size; ++j) all[at + j] = weight(*pass, j);
            all[at + pass->size] = sum_start(*pass);
            offsets_.push_back({pass, static_cast<uint32_t>(at)});
            at += pass->size + 2 * SM_FIR_WEIGHT_PADDING;
        }
    }
    uint32_t weights_of(const Pass* pass) const {
        for (const auto& [known, offset] : offsets_)
            if (known == pass) return offset;
        return SM_FIR_WEIGHT_PADDING;
    }

    void encode(gpu::Batch& batch, const Stage& stage, uint64_t first, uint64_t end) {
        const Pass& f = *stage.f;
        SMNdimageFirParams p{};
        p.length = static_cast<uint32_t>(f.length);
        p.stride = static_cast<uint32_t>(f.inner);
        p.source_stride = stage.a == source_slot && rows_.along(f) ? static_cast<uint32_t>(source_row_) : p.stride;
        p.taps = static_cast<uint32_t>(f.size);
        p.before = static_cast<uint32_t>(f.before);
        p.weights[0] = weights_of(stage.f);
        p.weights[1] = weights_of(stage.g ? stage.g : stage.f);
        p.mode = f.mode;
        p.cval = static_cast<float>(f.cval);
        p.cval2 = static_cast<float>(stage.g ? stage.g->cval : 0.0);
        const bool whole = first == 0 && end == rows_.count;
        const uint64_t first_block = whole ? 0 : first * (f.outer / rows_.count);
        const uint64_t blocks = whole ? f.outer : (end - first) * (f.outer / rows_.count);
        const uint32_t variant = stage_variant(stage);
        gpu::Grid grid;
        if (variant == 5u || variant == 6u) {
            p.width = p.length;
            p.first = static_cast<uint32_t>(first_block);
            p.end = static_cast<uint32_t>(first_block + blocks);
            grid.threads[0] = 32;
            grid.threads[1] = 8;
            grid.threads[2] = 1;
            grid.groups[0] = (f.length + 127) / 128;
            grid.groups[1] = (blocks + 7) / 8;
            grid.groups[2] = 1;
        } else if (variant == 3u || variant == 4u) {
            const bool along = rows_.along(f);
            p.width = p.stride;
            p.first = along ? static_cast<uint32_t>(first) : 0u;
            p.end = along ? static_cast<uint32_t>(end) : p.length;
            p.first_z = along ? 0u : static_cast<uint32_t>(first_block);
            grid.threads[0] = 32;
            grid.threads[1] = 8;
            grid.threads[2] = 1;
            grid.groups[0] = (f.inner + 31) / 32;
            grid.groups[1] = (p.end - p.first + 31) / 32;
            grid.groups[2] = along ? 1 : blocks;
        } else {
            uint64_t extent[3] = {1, 1, 1};
            if (f.inner == 1) {
                const bool two_src = stage.form == SM_FIR_FORM_MERGE || stage.form == SM_FIR_FORM_NORM || stage.form == SM_FIR_FORM_SQUARES;
                const uint64_t block = two_src ? 4 : 8;
                p.width = p.length;
                p.first = static_cast<uint32_t>(first_block);
                p.end = static_cast<uint32_t>(first_block + blocks);
                extent[0] = (f.length + block - 1) / block;
                extent[1] = blocks;
            } else {
                constexpr uint64_t block = 8;
                const bool along = rows_.along(f);
                p.width = p.stride;
                p.first = along ? static_cast<uint32_t>(first) : 0u;
                p.end = along ? static_cast<uint32_t>(end) : p.length;
                p.first_z = along ? 0u : static_cast<uint32_t>(first_block);
                extent[0] = f.inner;
                extent[1] = (p.end - p.first + block - 1) / block;
                extent[2] = along ? 1 : blocks;
            }
            grid = grid_for(extent, p.source_stride != p.stride);
        }
        const int slots[4] = {stage.a, stage.b, stage.d, stage.e};
        gpu::Binding bindings[5];
        for (int i = 0; i < 4; ++i) {
            const sm_buffer* buffer = slots[i] != source_slot ? result_.get() : external_ ? external_ : source_.get();
            if (slots[i] >= first_temporary) {
                const Temporary& temporary = temporaries_[static_cast<size_t>(slots[i] - first_temporary)];
                if (!temporary.whole) p.skip[i] = static_cast<uint32_t>(first * rows_.elements);
                buffer = temporary.buffer.get();
            }
            bindings[i] = gpu::bind(buffer, context_);
        }
        bindings[4] = gpu::bind(weights_.get(), context_);
        const uint32_t st = stage.a == source_slot ? src_type_ : SM_FIR_TYPE_F32;
        const uint32_t dt = stage.d == result_slot ? dst_type_ : SM_FIR_TYPE_F32;
        batch.dispatch(pipeline(stage, st, dt), &p, sizeof(p), bindings, 5, grid);
    }

    void encode_2d(gpu::Batch& batch, Fuse2D mode, const Stage& s0, const Stage& s1, uint64_t first, uint64_t end) {
        const Pass &fy = *s0.f, &fx = *s1.f;
        const bool along = rows_.along(fy);
        const bool whole = first == 0 && end == rows_.count;
        const uint64_t first_block = whole ? 0 : first * (fy.outer / rows_.count);
        const uint64_t blocks = whole ? fy.outer : (end - first) * (fy.outer / rows_.count);

        SMNdimageFir2DParams p{};
        p.width = static_cast<uint32_t>(fx.length);
        p.height = static_cast<uint32_t>(fy.length);
        p.source_stride = s0.a == source_slot && along ? static_cast<uint32_t>(source_row_) : p.width;
        p.first_y = along ? static_cast<uint32_t>(first) : 0u;
        p.end_y = along ? static_cast<uint32_t>(end) : p.height;
        p.first_z = along ? 0u : static_cast<uint32_t>(first_block);
        p.taps_y = static_cast<uint32_t>(fy.size);
        p.before_y = static_cast<uint32_t>(fy.before);
        p.mode_y = fy.mode;
        p.taps_x = static_cast<uint32_t>(fx.size);
        p.before_x = static_cast<uint32_t>(fx.before);
        p.mode_x = fx.mode;
        const bool swapped = mode == Fuse2D::Dual && s1.a == s0.e && s1.b == s0.d;
        const Pass *fy0 = swapped ? s0.g : s0.f, *fy1 = swapped ? s0.f : (s0.g ? s0.g : s0.f);
        p.weights_y[0] = weights_of(fy0);
        p.weights_y[1] = weights_of(fy1);
        p.weights_x[0] = weights_of(s1.f);
        p.weights_x[1] = weights_of(s1.g ? s1.g : s1.f);
        p.cval_y = static_cast<float>(fy.cval);
        p.cval_x = static_cast<float>(fx.cval);
        p.cval_x2 = static_cast<float>(s1.g ? s1.g->cval : fx.cval);

        const auto resolve = [&](int slot, uint32_t& skip_out) -> const sm_buffer* {
            if (slot == source_slot) return external_ ? external_ : source_.get();
            if (slot >= first_temporary) {
                const Temporary& temporary = temporaries_[static_cast<size_t>(slot - first_temporary)];
                if (!temporary.whole) skip_out = static_cast<uint32_t>(first * rows_.elements);
                return temporary.buffer.get();
            }
            return result_.get();
        };
        const sm_buffer* buf_a = resolve(s0.a, p.skip_a);
        const sm_buffer* buf_d = resolve(s1.d, p.skip_d);
        const gpu::Binding bindings[3] = {gpu::bind(buf_a, context_), gpu::bind(buf_d, context_), gpu::bind(weights_.get(), context_)};
        const uint32_t st = s0.a == source_slot ? src_type_ : SM_FIR_TYPE_F32;
        const uint32_t dt = s1.d == result_slot ? dst_type_ : SM_FIR_TYPE_F32;
        const uint64_t tile_w = mode == Fuse2D::Add ? 32 : (mode == Fuse2D::Tile9 || mode == Fuse2D::Tile17) ? 64 : 128;
        const uint64_t tile_h = mode == Fuse2D::Add ? 64 : mode == Fuse2D::Tile17 ? 32 : (mode == Fuse2D::One || mode == Fuse2D::Tile9) ? 16 : 8;
        gpu::Grid grid;
        grid.threads[0] = 32;
        grid.threads[1] = 8;
        grid.threads[2] = 1;
        grid.groups[0] = (p.width + tile_w - 1) / tile_w;
        grid.groups[1] = (p.end_y - p.first_y + tile_h - 1) / tile_h;
        grid.groups[2] = along ? 1 : blocks;
        batch.dispatch(pipeline_2d(mode, s0, s1, st, dt), &p, sizeof(p), bindings, 3, grid);
    }

    sm_context* context_;
    const Rows& rows_;
    const Program& program_;
    const uint32_t src_type_, dst_type_;
    const uint64_t src_elem_bytes_, dst_elem_bytes_;
    const bool raw_src_;
    bool stream_source_ = false;
    const uint64_t limit_;
    const sm_buffer* const external_;
    uint64_t source_row_ = 0;
    uint64_t behind_ = 0, before_ = 0, mirrored_ = 0;
    uint64_t done_ = 0, prepared_ = 0;
    uint64_t band_rows_ = 0;
    BufferPtr weights_, source_, result_;
    uint8_t* source_data_ = nullptr;
    uint8_t* result_data_ = nullptr;
    struct Temporary {
        BufferPtr buffer;
        bool whole = false;
    };
    std::array<Temporary, max_temporaries> temporaries_;
    std::vector<std::pair<const Pass*, uint32_t>> offsets_;
    bool use_flag_ = false, signaled_ = false;
    uint32_t ticket_ = 0;
    BufferPtr flag_buf_;
    volatile uint32_t* flag_ptr_ = nullptr;
    std::vector<std::unique_ptr<gpu::Batch>> batches_;
};

class Loader {
public:
    static constexpr uint64_t chunk = uint64_t{1} << 17;

    Loader(Runner& runner, const Rows& rows, const uint8_t* raw_input, const std::vector<uint64_t>& ends)
        : runner_(runner), raw_input_(raw_input), row_(rows.elements), wrapped_((rows.count - runner.wraps()) * rows.elements),
          bands_(ends.size()), left_(ends.size()) {
        uint64_t first = 0;
        if (runner.wraps()) add(0, wrapped_, rows.count * rows.elements);
        for (size_t band = 0; band < ends.size(); ++band) {
            bands_[band] = ends[band];
            add(band, first * row_, ends[band] * row_);
            first = ends[band];
        }
    }
    void work(SingleReader& reader) {
        for (;;) {
            const uint64_t index = next_.fetch_add(1, std::memory_order_relaxed);
            if (index >= chunks_.size()) return;
            const Chunk& c = chunks_[index];
            runner_.load(reader, raw_input_, c.first, c.end);
            if (left_[c.band].fetch_sub(1, std::memory_order_acq_rel) != 1) continue;
            std::lock_guard lock(mutex_);
            size_t complete = sent_;
            while (complete < bands_.size() && left_[complete].load(std::memory_order_acquire) == 0) ++complete;
            if (complete == sent_) continue;
            sent_ = complete;
            runner_.advance(bands_[complete - 1]);
        }
    }

private:
    struct Chunk {
        size_t band;
        uint64_t first, end;
    };
    void add(size_t band, uint64_t first, uint64_t end) {
        for (; first < end; first += chunk) {
            chunks_.push_back({band, first, std::min(end, first + chunk)});
            left_[band].fetch_add(1, std::memory_order_relaxed);
        }
    }

    Runner& runner_;
    const uint8_t* raw_input_;
    const uint64_t row_, wrapped_;
    std::vector<Chunk> chunks_;
    std::vector<uint64_t> bands_;
    std::vector<std::atomic<uint64_t>> left_;
    std::atomic<uint64_t> next_{0};
    std::mutex mutex_;
    size_t sent_ = 0;
};

struct Balance {
    static constexpr double lead_ns = 340e3;
    static constexpr double lead_row1d_ns = 545e3;
    static constexpr double start_ns = 60e3;
    static constexpr double round_trip_ns = 180e3;
    static constexpr double margin_ns = 100e3;

    static std::atomic<float>& pace() {
        static std::atomic<float> value{1.0f};
        return value;
    }
    static void observe(double nominal_ns, double busy_ns) {
        if (!(nominal_ns > 0.0) || !(busy_ns > 0.0)) return;
        const float before = pace().load(std::memory_order_relaxed);
        const float now = static_cast<float>(std::clamp(busy_ns / (start_ns + nominal_ns), 0.7, 3.0));
        pace().store(before + (now - before) * 0.25f, std::memory_order_relaxed);
    }
    static double gpu_cost(const Program& program) {
        const auto of = [](const Pass* filter) { return 12.0 + 0.95 * std::max(9.0, static_cast<double>(filter->size)); };
        double cost = 0.0;
        for (const Stage& stage : program.stages) {
            cost += of(stage.f);
            if (stage.g) cost += of(stage.g);
        }
        return cost;
    }
    struct Division { double part, nanoseconds; };
    static Division divide(double elements, double load, double lanes, const Program& program, uint32_t out_dtype, bool short_pair) {
        double gpu = (program.stages.size() <= 2 && out_dtype == SM_FLOAT64) ? 22.0 : 0.0;
        for (size_t i = 0; i < program.stages.size();) {
            const Fuse2D f2d = i >= program.pivot ? can_fuse_2d(program, i) : Fuse2D::None;
            if (f2d != Fuse2D::None) {
                const double tsum = static_cast<double>(program.stages[i].f->size + program.stages[i + 1].f->size);
                gpu += f2d == Fuse2D::Add ? 24.0
                     : f2d == Fuse2D::Dual ? (28.0 + 0.55 * tsum)
                     : f2d == Fuse2D::Tile9 ? (26.0 + 0.65 * tsum)
                     : f2d == Fuse2D::Tile17 ? (30.0 + 0.75 * tsum)
                                             : (20.0 + 0.45 * tsum);
                i += 2;
                continue;
            }
            const Stage& stage = program.stages[i++];
            const uint32_t v = stage_variant(stage);
            const bool rows_tg = v == 5u || v == 6u;
            const bool cols_tg = v == 3u || v == 4u;
            const double per = program.stages.size() >= 3 ? 28.0 : (rows_tg || cols_tg) ? 14.0 : stage.g ? 18.0 : 22.0;
            const double slope = (rows_tg || cols_tg) ? 0.22 : 0.32;
            for (const Pass* filter : {stage.f, stage.g})
                if (filter) gpu += per + slope * std::max(9.0, static_cast<double>(filter->size));
        }
        gpu *= std::max(1.0, static_cast<double>(pace().load(std::memory_order_relaxed)));
        const double crowding = parallel::Crowding::factor();
        lanes *= 1.05 * crowding;
        load *= crowding;
        const double n = elements * 1e-3;
        const bool row1d = program.stages.size() == 1 && program.stages[0].f->inner == 1;
        const double lead = row1d || short_pair ? lead_row1d_ns : lead_ns;
        const double margin = short_pair ? 250e3 : margin_ns;
        const double part = std::clamp((lanes - lead / n) / (gpu + lanes - load), 0.0, 1.0);
        const double alone = n * lanes, divided = std::max(lead + n * gpu * part, n * (load * part + lanes * (1.0 - part)));
        return divided + margin < alone ? Division{part, divided} : Division{0.0, alone};
    }
    static double in_place(double elements, uint32_t dtype, double gpu, bool short_pair) {
        const double typed = dtype == SM_FLOAT32 ? 0.0 : dtype == SM_FLOAT64 ? 60.0 : 4.0;
        gpu *= (short_pair ? 1.0 : 0.35) * static_cast<double>(pace().load(std::memory_order_relaxed));
        return round_trip_ns + elements * 1e-3 * (8.0 + gpu + typed);
    }
};

unsigned lanes_for(double serial_ns) {
    const unsigned cores = parallel::hardware_lanes();
    const unsigned most = serial_ns < 6e6 && cores >= 8 ? cores - cores / 8 : cores;
    return static_cast<unsigned>(std::clamp(std::ceil(serial_ns / 40e3), 1.0, static_cast<double>(most)));
}

struct Call {
    sm_context* context;
    const array::Shape& shape;
    const sm_array& input;
    const RangeCheck& check;
    std::string& refusal;
    uint32_t out_dtype;
    bool dense_safe;
    uint32_t* engine;
};

BufferPtr run_resident(const Call& call, const Program& program, const Rows& rows, bool use_raw, bool direct_dst,
                       const BufferPtr& owned) {
    sm_context* const context = call.context;
    GpuOperationScope operation(context, true);
    gpu::doorbell();
    const uint64_t elements = call.shape.elements;
    if (use_raw) {
        Runner runner(context, rows, program, call.input.dtype, call.out_dtype, /*raw_src=*/true, direct_dst,
                      rows.count, /*share=*/true, owned.get());
        runner.allocate_temporaries(rows.count);
        BufferPtr cast;
        gpu::Batch batch(context);
        runner.advance(batch, runner.loads());
        if (!direct_dst)
            cast = gpu::encode_store(context, batch, runner.result_buffer(), call.out_dtype, elements, call.dense_safe);
        batch.commit_and_wait();
        operation.complete();
        return cast ? std::move(cast) : runner.take_result();
    }
    const gpu::Input input(context, call.input, call.shape, /*raw_bool=*/true);
    Runner runner(context, rows, program, call.input.dtype, call.out_dtype, /*raw_src=*/false, direct_dst,
                  rows.count, /*share=*/true, input.get());
    const bool banded = call.input.dtype != SM_FLOAT32 && !runner.wraps() && elements >= (uint64_t{1} << 22);
    const uint64_t bands = banded ? std::min<uint64_t>(8, rows.count / (2 * row_step) + 1) : 1;
    runner.allocate_temporaries(bands > 1 ? rows.count / bands + 2 * row_step : rows.count);
    BufferPtr cast;
    gpu::Batch batch(context);
    for (uint64_t band = 0, begin = 0; band < bands; ++band) {
        uint64_t end = rows.count * (band + 1) / bands;
        if (band + 1 < bands) end = end / gpu::Input::range_step * gpu::Input::range_step;
        if (end <= begin) continue;
        input.encode(batch, begin * rows.elements, end * rows.elements);
        runner.advance(batch, end == rows.count ? runner.loads() : end);
        begin = end;
    }
    if (!direct_dst)
        cast = gpu::encode_store(context, batch, runner.result_buffer(), call.out_dtype, elements, call.dense_safe);
    call.refusal = input.run(batch, call.check);
    if (!call.refusal.empty()) return BufferPtr{};
    operation.complete();
    return cast ? std::move(cast) : runner.take_result();
}

BufferPtr run(const Call& call, const Program& program, const Rows& rows) {
    trace_mark("enter");
    sm_context* const context = call.context;
    const uint64_t elements = call.shape.elements;
    const bool separable = Runner::separable(program, rows);
    const uint32_t raw_src_code = fir_src_type_of(call.input.dtype);
    const bool use_raw = raw_src_code != SM_FIR_TYPES && raw_src_code != SM_FIR_TYPE_F32 &&
                         call.check(small_int_report(call.input.dtype)).empty();
    const bool direct_dst = fir_dst_type_of(call.out_dtype, call.dense_safe) != SM_FIR_TYPES;

    // Co-execute CPU + GPU on both 2-D images and 3-D volumes (stages <= 3)!
    std::unique_ptr<LaneFilter> filter;
    uint64_t limit = rows.count;
    if (call.engine && program.stages.size() <= 3)
        filter = LaneFilter::make(program, call.input, call.out_dtype, call.dense_safe);
    const bool big_3d = program.stages.size() >= 3 && elements >= (uint64_t{1} << 26);
    const double load_cost = call.input.dtype == SM_FLOAT64 ? (big_3d ? 50.0 : 32.0) : use_raw ? 6.0 : (big_3d ? 24.0 : 18.0);
    const unsigned lanes = lanes_for(static_cast<double>(elements) * 16e-3 * (filter ? filter->cost() : load_cost));
    const double slower = 16.0 / static_cast<double>(lanes);
    // A two-pass lane filter already spans orthogonal axes. For three taps
    // per axis, bandwidth dominates even on resident images. Charge the full
    // GPU rate and require a larger gain before splitting the rows (M1 Ultra).
    const bool short_pair = filter && call.input.dtype == SM_FLOAT32 && call.out_dtype == SM_FLOAT32 &&
                            program.stages.size() == 2 && program.stages[0].form == SM_FIR_FORM_ONE &&
                            program.stages[0].f->size == 3 && program.stages[1].f->size == 3;
    Balance::Division division{1.0, 0.0};
    if (filter)
        division = Balance::divide(static_cast<double>(elements), load_cost * slower, filter->cost() * slower, program, call.out_dtype, short_pair);
    if (separable && !Runner::wants_gap(program, rows) &&
        (!filter || Balance::in_place(static_cast<double>(elements), call.input.dtype, Balance::gpu_cost(program), short_pair) < division.nanoseconds)) {
        if (BufferPtr owned = find_owned(context, call.input.data, elements * array::dtype_size(call.input.dtype)))
            return run_resident(call, program, rows, use_raw, direct_dst, owned);
    }
    if (filter) {
        if (division.part < 1.0) {
            const auto blocks = static_cast<uint64_t>(division.part * static_cast<double>(rows.count) / block_rows + 0.5);
            limit = separable ? std::min(rows.count, blocks * block_rows) : 0;
        }
        if (limit && limit < rows.count && !filter->skip(limit * rows.elements)) limit = 0;
        if (limit == rows.count) filter.reset();
    }

    std::vector<SingleReader> readers(lanes, SingleReader(call.input));
    const auto accept = [&] {
        if (use_raw) return true;
        array::ConvertReport report;
        for (const SingleReader& reader : readers) reader.merge_into(report);
        call.refusal = call.check(report);
        return call.refusal.empty();
    };
    if (!limit) {
        BufferPtr result = array::allocate(context, elements * array::dtype_size(call.out_dtype));
        filter->start(context, mutable_data(result.get()), lanes);
        parallel::run_sharing_lanes(lanes, [&](unsigned lane) { filter->work(lane, readers[lane]); });
        trace_mark("filtered");
        if (!accept()) return BufferPtr{};
        if (call.engine) *call.engine = SM_EXECUTION_CPU;
        return result;
    }

    GpuOperationScope operation(context, true);
    gpu::doorbell();
    Runner runner(context, rows, program, call.input.dtype, call.out_dtype, use_raw, direct_dst, limit, direct_dst);
    BufferPtr cast = direct_dst ? BufferPtr{} : array::allocate(context, elements * array::dtype_size(call.out_dtype));
    uint8_t* const result = direct_dst ? runner.result() : mutable_data(cast.get());
    const double nominal_ns = Balance::gpu_cost(program) * static_cast<double>(limit * rows.elements) * 1e-3;
    std::vector<uint64_t> ends;
    if (separable && limit * rows.elements >= (uint64_t{1} << 20)) {
        const uint64_t wanted = limit < rows.count ? std::clamp<uint64_t>(static_cast<uint64_t>(nominal_ns / 700e3), 2, 8)
                                                   : std::min<uint64_t>(1 + elements / 7'000'000, 6);
        const uint64_t bands = std::min(wanted, runner.loads() / (2 * row_step));
        const double early = limit < rows.count ? 0.25 : 0.0;
        for (uint64_t i = 1; i < bands; ++i)
            ends.push_back(static_cast<uint64_t>(static_cast<double>(runner.loads()) * (static_cast<double>(i) - early) /
                                                 (static_cast<double>(bands) - early)));
    }
    uint64_t widest = 0, previous = 0;
    ends.push_back(runner.loads());
    for (uint64_t end : ends) widest = std::max(widest, end - previous), previous = end;
    runner.allocate_temporaries(ends.size() > 1 ? widest + row_step : limit);
    Loader loader(runner, rows, static_cast<const uint8_t*>(call.input.data), ends);
    if (filter) filter->start(context, result, lanes);
    trace_mark("ready");
    parallel::run_sharing_lanes(lanes, [&](unsigned lane) {
        loader.work(readers[lane]);
        if (filter) filter->work(lane, readers[lane]);
    });
    trace_mark("loaded");
    if (!accept()) {
        runner.drop();
        return BufferPtr{};
    }
    const uint64_t busy = runner.wait();
    if (!runner.used_flag()) Balance::observe(nominal_ns, static_cast<double>(busy));
    trace_mark("waited");
    operation.complete();
    if (direct_dst) return runner.take_result();
    const BufferPtr floats = runner.take_result();
    const float* const from = reinterpret_cast<const float*>(read(floats.get(), context).data);
    const uint64_t size = array::dtype_size(call.out_dtype);
    parallel::parallel_ranges(limit * rows.elements, uint64_t{1} << 16, 64, [&](unsigned, uint64_t begin, uint64_t end) {
        cast_run(from + begin, call.out_dtype, result + begin * size, end - begin, call.dense_safe);
    });
    return cast;
}
} // namespace

BufferPtr run_gpu_fir(sm_context* context, const Plan& plan, const sm_array& input, const RangeCheck& check,
                      std::string& refusal, bool dense_safe, uint32_t* engine) {
    const Rows rows(plan.shape);
    Program program;
    refusal.clear();
    if (!build(plan, rows, program)) return BufferPtr{};
    return run({context, plan.shape, input, check, refusal, plan.out_dtype ? plan.out_dtype : plan.dtype, dense_safe,
                engine}, program, rows);
}

BufferPtr run_gpu_fir(sm_context* context, const CompositePlan& plan, const sm_array& input, const RangeCheck& check,
                      std::string& refusal, uint32_t* engine) {
    const Rows rows(plan.shape);
    Program program;
    refusal.clear();
    if (!build(plan, rows, program)) return BufferPtr{};
    return run({context, plan.shape, input, check, refusal, plan.out_dtype, /*dense_safe=*/false, engine}, program, rows);
}

namespace {
SMNdimageFirDFWeight pack_df_w(double w) noexcept {
    const float hi = static_cast<float>(w);
    const float lo = static_cast<float>(w - static_cast<double>(hi));
    return {hi, lo};
}

SMNdimageFirW64 pack_w64(double w) noexcept {
    uint64_t bits = 0;
    std::memcpy(&bits, &w, 8);
    SMNdimageFirW64 out{};
    out.sign = static_cast<uint32_t>((bits >> 32) & 0x80000000u);
    const int32_t exp = static_cast<int32_t>((bits >> 52) & 0x7FFu);
    out.exp = exp;
    if (exp != 0) {
        out.mh = static_cast<uint32_t>(((bits >> 32) & 0xFFFFFu) | 0x100000u);
        out.ml = static_cast<uint32_t>(bits & 0xFFFFFFFFu);
    }
    return out;
}

void pack_double_bits(double v, uint32_t& lo, uint32_t& hi) noexcept {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, 8);
    lo = static_cast<uint32_t>(bits & 0xFFFFFFFFu);
    hi = static_cast<uint32_t>(bits >> 32);
}

bool valid_fp64_scalar(double v) noexcept {
    if (!std::isfinite(v)) return false;
    const double a = std::fabs(v);
    return a == 0.0 || (a >= 0x1p-1020 && a <= 0x1p+1000);
}

bool pass_strict_ok(const Pass& p, bool is_f64, double& out_norm) noexcept {
    if (p.kind != SM_NDIMAGE_CORRELATE || p.size < 1 || p.size > p.length || p.length > SM_NDIMAGE_GPU_MAX_EXTENT)
        return false;
    const bool is_rows = p.inner == 1;
    const uint64_t max_taps = is_f64 ? (is_rows ? 97u : 81u) : (is_rows ? 129u : 93u);
    if (p.size > max_taps) return false;
    if (p.mode == SM_NDIMAGE_CONSTANT) {
        if (!std::isfinite(p.cval)) return false;
        if (is_f64) {
            if (!valid_fp64_scalar(p.cval)) return false;
        } else {
            if (static_cast<double>(static_cast<float>(p.cval)) != p.cval || std::fabs(p.cval) > 1e14) return false;
        }
    }
    double norm = 0.0;
    for (uint64_t j = 0; j < p.size; ++j) {
        const double w = p.weights[j];
        if (!valid_fp64_scalar(w)) return false;
        norm += std::fabs(w);
    }
    if (!std::isfinite(norm) || norm > 1e14) return false;
    out_norm = norm;
    return true;
}

uint32_t fp64_fmode_of(const Pass& p) noexcept {
    if (p.symmetry == Symmetry::none) return 1u;
    const uint64_t half_t = p.size / 2;
    const uint64_t unfused = half_t >= 10 ? (half_t & ~uint64_t{7}) : 0;
    if (unfused == 0) return 1u;
    if (unfused == half_t) return 0u;
    return 2u;
}

bool strict_same_window(const Pass& x, const Pass& y) noexcept {
    return x.size == y.size && x.before == y.before && x.mode == y.mode && x.length == y.length &&
           x.inner == y.inner && x.outer == y.outer;
}

bool build_strict_plan(const Plan& plan, const Rows& rows, Program& program) {
    if (plan.passes.empty() || plan.passes.size() > SM_FIR_STRICT_MAX_SLOTS) return false;
    for (size_t i = 0; i < plan.passes.size(); ++i) {
        const Pass& p = plan.passes[i];
        if (p.kind != SM_NDIMAGE_CORRELATE || p.size > p.length) return false;
        if (i == 0) {
            if (!rows.along(p) && !rows.within(p)) return false;
        } else {
            if (!rows.within(p)) return false;
        }
    }
    program.pivot = 0;
    for (size_t i = 0; i < plan.passes.size(); ++i) {
        Stage st;
        st.form = SM_FIR_FORM_ONE;
        st.f = &plan.passes[i];
        if (i > 0) st.a = st.b = program.stages[i - 1].d;
        if (i + 1 < plan.passes.size()) st.d = st.e = first_temporary + static_cast<int>(i % 2);
        program.stages.push_back(st);
    }
    return true;
}

bool build_strict_composite(const CompositePlan& plan, const Rows& rows, Program& program, bool is_f64) {
    (void)is_f64;
    const bool norm = plan.combine_op == SM_NDIMAGE_COMBINE_SQRT_SUM_SQ;
    if (plan.shape.ndim != 2 || plan.chains.size() != 2) return false;
    if (!norm && plan.combine_op != SM_NDIMAGE_COMBINE_SUM) return false;
    // SM_FIR_FORM_NORM (gaussian_gradient_magnitude) is implemented in Engine A only for float32 outputs.
    if (norm && plan.out_dtype != SM_FLOAT32) return false;
    if (plan.chains[0].size() != 2 || plan.chains[1].size() != 2) return false;
    const Pass& d0 = plan.chains[0][0];
    const Pass& g1 = plan.chains[0][1];
    const Pass& g0 = plan.chains[1][0];
    const Pass& d1 = plan.chains[1][1];
    if (!rows.along(d0) || !rows.along(g0) || g1.inner != 1 || d1.inner != 1) return false;
    if (!strict_same_window(d0, g0) || !strict_same_window(g1, d1)) return false;
    if (std::memcmp(&d0.cval, &g0.cval, sizeof(double)) != 0) return false;
    if (d0.symmetry == Symmetry::none || g0.symmetry == Symmetry::none ||
        g1.symmetry == Symmetry::none || d1.symmetry == Symmetry::none)
        return false;
    constexpr int t0 = first_temporary, t1 = first_temporary + 1;
    program.pivot = 0;
    program.stages.push_back({SM_FIR_FORM_SPLIT, &g0, &d0, source_slot, source_slot, t0, t1});
    program.stages.push_back({norm ? SM_FIR_FORM_NORM : SM_FIR_FORM_MERGE, &g1, &d1, t1, t0, result_slot, result_slot});
    return true;
}

MTL::ComputePipelineState* strict_df_pipeline(bool is_rows, uint32_t taps, uint32_t form, uint32_t k0, uint32_t k1,
                                              uint32_t src_type, uint32_t dst_type) {
    static std::atomic<MTL::ComputePipelineState*> known[4][SM_FIR_FORMS][3][3][SM_FIR_TYPES][SM_FIR_TYPES] = {};
    const uint32_t v = is_rows ? (taps <= 65u ? 0u : 1u) : (taps <= 33u ? 2u : 3u);
    auto& slot = known[v][form][k0][k1][src_type][dst_type];
    if (auto* st = slot.load(std::memory_order_acquire)) return st;
    static constexpr const char* kNames[4] = {
        "sm_ndimage_fir_rows_df192",
        "sm_ndimage_fir_rows_df256",
        "sm_ndimage_fir_cols_df64",
        "sm_ndimage_fir_cols_df124",
    };
    gpu::Specialization sp;
    sp.key = "sdf f=" + std::to_string(form) + " k=" + std::to_string(k0) + std::to_string(k1) +
             " s=" + std::to_string(src_type) + " d=" + std::to_string(dst_type);
    sp.constants = {gpu::Constant::of(0, k0), gpu::Constant::of(1, k1), gpu::Constant::of(2, form),
                    gpu::Constant::of(3, dst_type), gpu::Constant::of(4, src_type)};
    auto* st = gpu::resolve_pipeline(kNames[v], &sp);
    slot.store(st, std::memory_order_release);
    return st;
}

MTL::ComputePipelineState* strict_fixup_pipeline(bool is_rows, uint32_t form, uint32_t k0, uint32_t k1,
                                                 uint32_t src_type, uint32_t dst_type) {
    static std::atomic<MTL::ComputePipelineState*> known[2][SM_FIR_FORMS][3][3][SM_FIR_TYPES][SM_FIR_TYPES] = {};
    const uint32_t r = is_rows ? 1u : 0u;
    auto& slot = known[r][form][k0][k1][src_type][dst_type];
    if (auto* st = slot.load(std::memory_order_acquire)) return st;
    gpu::Specialization sp;
    sp.key = "sfix r=" + std::to_string(r) + " f=" + std::to_string(form) + " k=" + std::to_string(k0) +
             std::to_string(k1) + " s=" + std::to_string(src_type) + " d=" + std::to_string(dst_type);
    sp.constants = {gpu::Constant::of(0, k0), gpu::Constant::of(1, k1), gpu::Constant::of(2, form),
                    gpu::Constant::of(3, dst_type), gpu::Constant::of(4, src_type), gpu::Constant::of(5, r)};
    auto* st = gpu::resolve_pipeline("sm_ndimage_fir_fixup_fp64", &sp);
    slot.store(st, std::memory_order_release);
    return st;
}

MTL::ComputePipelineState* strict_fp64_pipeline(bool is_rows, uint32_t form, uint32_t k0, uint32_t k1, uint32_t fmode) {
    static std::atomic<MTL::ComputePipelineState*> known[2][SM_FIR_FORMS][3][3][3] = {};
    const uint32_t r = is_rows ? 1u : 0u;
    auto& slot = known[r][form][k0][k1][fmode];
    if (auto* st = slot.load(std::memory_order_acquire)) return st;
    gpu::Specialization sp;
    sp.key = "sf64 f=" + std::to_string(form) + " k=" + std::to_string(k0) + std::to_string(k1) +
             " m=" + std::to_string(fmode);
    sp.constants = {gpu::Constant::of(0, k0), gpu::Constant::of(1, k1), gpu::Constant::of(2, form),
                    gpu::Constant::of(5, fmode)};
    auto* st = gpu::resolve_pipeline(is_rows ? "sm_ndimage_fir_rows_fp64" : "sm_ndimage_fir_cols_fp64", &sp);
    slot.store(st, std::memory_order_release);
    return st;
}

template <class CpuRangeFn>
BufferPtr run_strict_impl(sm_context* context, const array::Shape& shape, const sm_array& input, uint32_t out_dtype,
                          const Program& program, const Rows& rows, bool can_cpu_range, CpuRangeFn&& run_cpu_range) {
    const uint64_t elements = shape.elements;
    if (elements < (uint64_t{1} << 19) || elements > INT32_MAX || program.stages.empty() ||
        program.stages.size() > SM_FIR_STRICT_MAX_SLOTS)
        return BufferPtr{};

    const bool is_f64 = input.dtype == SM_FLOAT64 && out_dtype == SM_FLOAT64;
    const uint32_t in_code = fir_src_type_of(input.dtype);
    const uint32_t out_src_code = fir_src_type_of(out_dtype);
    const uint32_t out_dst_code = fir_dst_type_of(out_dtype, false);
    const bool is_df = !is_f64 && in_code != SM_FIR_TYPES && out_src_code != SM_FIR_TYPES &&
                       out_dst_code != SM_FIR_TYPES && out_dtype != SM_FLOAT64 &&
                       out_dtype != SM_INT32 && out_dtype != SM_UINT32;
    if (!is_f64 && !is_df) return BufferPtr{};

    uint64_t max_taps = 0;
    uint64_t total_ops = 0;
    double gpu_ps_per_elem = 0.0;
    double cpu_ps_per_elem = 0.0;
    std::vector<const Pass*> unique_passes;
    std::vector<double> unique_norms;
    const auto register_pass = [&](const Pass* p) -> bool {
        if (!p) return true;
        for (const Pass* known : unique_passes)
            if (known == p) return true;
        double norm = 0.0;
        if (!pass_strict_ok(*p, is_f64, norm)) return false;
        unique_passes.push_back(p);
        unique_norms.push_back(norm);
        return true;
    };
    const auto norm_of = [&](const Pass* p) -> double {
        for (size_t i = 0; i < unique_passes.size(); ++i)
            if (unique_passes[i] == p) return unique_norms[i];
        return 1.0;
    };

    for (const Stage& st : program.stages) {
        if (!register_pass(st.f) || !register_pass(st.g)) return BufferPtr{};
        if (st.f) max_taps = std::max(max_taps, st.f->size);
        if (st.g) max_taps = std::max(max_taps, st.g->size);
        const auto ops_of = [](const Pass* p) -> uint64_t {
            if (!p) return 0;
            return p->symmetry == Symmetry::none ? p->size : p->size / 2 + 1;
        };
        const uint64_t stage_ops = ops_of(st.f) + ops_of(st.g);
        total_ops += stage_ops;
        const bool is_rows = st.f->inner == 1;
        const bool is_dual = st.form == SM_FIR_FORM_SPLIT || st.form == SM_FIR_FORM_MERGE || st.form == SM_FIR_FORM_NORM;
        if (is_f64) {
            // Calibrated M1 Ultra branchless binary64 rates vs 16P CPU NEON.
            const uint32_t fm = fp64_fmode_of(*st.f);
            // Split/merge composites carry two software-binary64 accumulators.
            // Even after counting both sets of taps, the single-filter rate
            // gives Metal too many rows and leaves the CPU waiting at the join.
            const double per_op_gpu = is_dual ? 72.0 : fm == 0u ? 40.0 : fm == 1u ? 38.0 : 45.0;
            gpu_ps_per_elem += (is_rows ? 45.0 : 65.0) + per_op_gpu * static_cast<double>(stage_ops);
            cpu_ps_per_elem += (is_rows ? 15.0 : 30.0) + (fm == 1u ? 7.2 : 9.8) * static_cast<double>(stage_ops);
        } else {
            // Calibrated M1 Ultra DF TG-shared rates vs 16P CPU NEON.
            const bool byte_int = (input.dtype == SM_UINT8 || input.dtype == SM_INT8) &&
                                  (out_dtype == SM_UINT8 || out_dtype == SM_INT8);
            const bool wide_cols = !is_rows && st.f->size > 33;
            const double stage_base = program.stages.size() >= 3 ? 38.0 : is_dual ? 65.0 : (is_rows ? 28.0 : 34.0);
            const double per_op_gpu = is_dual ? 3.2 : wide_cols ? 4.2 : 1.9;
            gpu_ps_per_elem += stage_base + per_op_gpu * static_cast<double>(stage_ops);
            cpu_ps_per_elem += byte_int ? (28.0 + 2.5 * static_cast<double>(stage_ops))
                                        : (32.0 + 6.8 * static_cast<double>(stage_ops));
        }
    }
    if (max_taps < 5) return BufferPtr{};
    if (is_f64 && program.stages.size() <= 2 && total_ops < 40) return BufferPtr{};
    if (!is_f64 && program.stages.size() == 1 && total_ops < 16) return BufferPtr{};
    uint64_t total_work = 0;
    if (sm_checked_mul(elements, total_ops, &total_work) != SM_OK) total_work = UINT64_MAX;
    if (total_work < (is_f64 ? (uint64_t{650} << 20) : (uint64_t{160} << 20))) return BufferPtr{};

    const uint64_t in_es = array::dtype_size(input.dtype);
    const uint64_t out_es = array::dtype_size(out_dtype);
    const Stage& stage0 = program.stages[0];
    const bool along0 = rows.along(*stage0.f);
    const uint64_t below0 = along0 ? (stage0.f->size - 1 - stage0.f->before) : 0;
    const uint64_t before0 = along0 ? stage0.f->before : 0;
    const bool use_gap = along0 && rows.elements >= thick_row && rows.elements % (thick_row / 4) == 0 &&
                         (stage0.form == SM_FIR_FORM_ONE || stage0.form == SM_FIR_FORM_SPLIT) &&
                         std::all_of(program.stages.begin() + 1, program.stages.end(),
                                     [](const Stage& s) { return s.a != source_slot && s.b != source_slot; });
    const uint64_t src_row_elems = rows.elements + (use_gap ? row_gap : 0);

    BufferPtr owned_src;
    if (!use_gap) owned_src = find_owned(context, input.data, elements * in_es);

    // Choose optimal hetero split [0, gpu_rows) on GPU + [gpu_rows, rows.count) on CPU.
    const double crowding = parallel::Crowding::factor();
    const double elems_k = static_cast<double>(elements) * 1e-3;
    const double copy_ps = owned_src ? 0.0 : (in_es == 8 ? 22.0 : in_es == 4 ? 12.0 : in_es == 2 ? 6.0 : 4.0) * crowding;
    const double cpu_ns = elems_k * cpu_ps_per_elem * crowding;
    const double gpu_ns = elems_k * gpu_ps_per_elem;
    const double copy_ns = elems_k * copy_ps;
    constexpr double wakeup_ns = 320e3;

    uint64_t gpu_rows = rows.count;
    if (can_cpu_range && rows.count >= 64) {
        const double raw_g = (cpu_ns - wakeup_ns) / std::max(1.0, cpu_ns + gpu_ns + copy_ns);
        const double g_max = is_f64 ? 0.28 : 0.85;
        const double g = std::clamp(raw_g, 0.0, g_max);
        if (g < (is_f64 ? 0.10 : 0.18)) return BufferPtr{};
        gpu_rows = static_cast<uint64_t>(std::llround(g * static_cast<double>(rows.count)));
        gpu_rows = (gpu_rows / row_step) * row_step;
        if (gpu_rows == 0) return BufferPtr{};
        if (gpu_rows > rows.count) gpu_rows = rows.count;
    } else if (is_f64) {
        // Pure GPU exact FP64 is slower than 16P CPU; only run Engine B heterogeneously!
        return BufferPtr{};
    }

    const bool wrap_along = along0 && stage0.f->mode == SM_NDIMAGE_WRAP;
    const uint64_t gpu_in_rows =
        (gpu_rows == rows.count || wrap_along) ? rows.count
                                               : std::min(rows.count, std::max(gpu_rows + below0, before0 + 1));

    // Resolve all needed pipelines up front.
    for (const Stage& st : program.stages) {
        const bool is_rows = st.f->inner == 1;
        const uint32_t k0 = kind_of(st.f), k1 = kind_of(st.g ? st.g : st.f);
        if (is_f64) {
            (void)strict_fp64_pipeline(is_rows, st.form, k0, k1, fp64_fmode_of(*st.f));
        } else {
            const uint32_t stype = st.a == source_slot ? in_code : out_src_code;
            (void)strict_df_pipeline(is_rows, static_cast<uint32_t>(st.f->size), st.form, k0, k1, stype, out_dst_code);
            (void)strict_fixup_pipeline(is_rows, st.form, k0, k1, stype, out_dst_code);
        }
    }

    GpuOperationScope operation(context, true);
    gpu::doorbell();

    // Allocate output + grab host pointer before committing GPU batch so CPU can run concurrently!
    BufferPtr result = array::allocate(context, elements * out_es);
    uint8_t* const result_ptr = mutable_data(result.get());

    // Prepare GPU input buffer (zero-copy if already resident without gap, else fast parallel copy of [0, gpu_in_rows)).
    BufferPtr src_scratch;
    const sm_buffer* gpu_src = owned_src.get();
    if (!gpu_src) {
        src_scratch = allocate_scratch(context, gpu_in_rows * src_row_elems * in_es, Fill::scratch);
        uint8_t* const dst_s = mutable_data(src_scratch.get());
        const uint8_t* const src_s = static_cast<const uint8_t*>(input.data);
        if (!use_gap) {
            const uint64_t copy_bytes = gpu_in_rows * rows.elements * in_es;
            parallel::parallel_ranges(copy_bytes, uint64_t{1} << 18, 64, [&](unsigned, uint64_t b, uint64_t e) {
                std::memcpy(dst_s + b, src_s + b, e - b);
            });
        } else {
            const uint64_t row_bytes = rows.elements * in_es;
            const uint64_t dst_stride_bytes = src_row_elems * in_es;
            parallel::parallel_ranges(gpu_in_rows, 1, 1, [&](unsigned, uint64_t r0, uint64_t r1) {
                for (uint64_t r = r0; r < r1; ++r)
                    std::memcpy(dst_s + r * dst_stride_bytes, src_s + r * row_bytes, row_bytes);
            });
        }
        gpu_src = src_scratch.get();
    }

    // Pack weights (DF + W64 for Engine A; W64 only for Engine B).
    uint32_t total_w = 0;
    std::vector<std::pair<const Pass*, uint32_t>> w_offsets;
    for (const Pass* p : unique_passes) {
        w_offsets.push_back({p, total_w});
        total_w += static_cast<uint32_t>(p->size);
    }
    const auto woff_of = [&](const Pass* p) -> uint32_t {
        for (const auto& [kp, off] : w_offsets)
            if (kp == p) return off;
        return 0u;
    };
    BufferPtr df_w_buf, w64_buf;
    if (is_df) {
        df_w_buf = allocate_scratch(context, std::max<uint32_t>(1, total_w) * sizeof(SMNdimageFirDFWeight), Fill::scratch);
        auto* dfw = reinterpret_cast<SMNdimageFirDFWeight*>(mutable_data(df_w_buf.get()));
        for (size_t i = 0; i < unique_passes.size(); ++i) {
            const Pass* p = unique_passes[i];
            const uint32_t off = w_offsets[i].second;
            for (uint64_t j = 0; j < p->size; ++j) dfw[off + j] = pack_df_w(p->weights[j]);
        }
    }
    w64_buf = allocate_scratch(context, std::max<uint32_t>(1, total_w) * sizeof(SMNdimageFirW64), Fill::scratch);
    {
        auto* w64 = reinterpret_cast<SMNdimageFirW64*>(mutable_data(w64_buf.get()));
        for (size_t i = 0; i < unique_passes.size(); ++i) {
            const Pass* p = unique_passes[i];
            const uint32_t off = w_offsets[i].second;
            for (uint64_t j = 0; j < p->size; ++j) w64[off + j] = pack_w64(p->weights[j]);
        }
    }

    // Fixup header (zeroed) + fixup coord buffer (Engine A only).
    const size_t num_slots = program.stages.size();
    BufferPtr fixup_hdr_buf = allocate_scratch(context, SM_FIR_STRICT_MAX_SLOTS * sizeof(SMNdimageFixupHeader), Fill::unfilled);
    auto* fixup_hdr_ptr = reinterpret_cast<SMNdimageFixupHeader*>(mutable_data(fixup_hdr_buf.get()));
    std::memset(fixup_hdr_ptr, 0, SM_FIR_STRICT_MAX_SLOTS * sizeof(SMNdimageFixupHeader));
    BufferPtr fixup_coords_buf;
    if (is_df) {
        fixup_coords_buf = allocate_scratch(context, num_slots * SM_FIR_STRICT_MAX_FIXUPS * 8u, Fill::scratch);
    }

    // Choose SLC-resident band size for multi-stage 3-D volumes (e.g. 512^3).
    uint64_t band_rows = gpu_rows;
    const uint64_t plane_bytes = rows.elements * out_es;
    if (program.stages.size() >= 2 && plane_bytes >= (uint64_t{1} << 18)) {
        const uint64_t target = std::max<uint64_t>(16, (uint64_t{32} << 20) / plane_bytes);
        band_rows = std::min(gpu_rows, (target >= 32) ? (target & ~uint64_t{31}) : uint64_t{16});
    }

    std::array<BufferPtr, max_temporaries> temps;
    for (const Stage& st : program.stages) {
        for (int slot : {st.d, st.e}) {
            if (slot < first_temporary) continue;
            BufferPtr& tb = temps[static_cast<size_t>(slot - first_temporary)];
            if (!tb) tb = allocate_scratch(context, band_rows * rows.elements * out_es, Fill::scratch);
        }
    }

    const bool use_flag = gpu::rendezvous_available();
    BufferPtr flag_buf;
    volatile uint32_t* flag_ptr = nullptr;
    uint32_t ticket = 0;
    if (use_flag) {
        ticket = next_fir_ticket();
        flag_buf = allocate_scratch(context, 128, Fill::unfilled);
        flag_ptr = reinterpret_cast<volatile uint32_t*>(mutable_data(flag_buf.get()));
        *flag_ptr = 0;
    }

    // Encode all bands into one GPU command buffer and commit immediately.
    const auto slack_terms = [](const Pass& pp) -> double {
        return static_cast<double>(pp.symmetry == Symmetry::none ? pp.size : pp.size / 2 + 1);
    };
    gpu::Batch batch(context);
    if (use_flag) batch.keep_resources();
    for (uint64_t b0 = 0; b0 < gpu_rows; b0 += band_rows) {
        const uint64_t b1 = std::min(gpu_rows, b0 + band_rows);
        if (is_df && b0 > 0) {
            static MTL::ComputePipelineState* const rst_pso = gpu::resolve_pipeline("sm_ndimage_fir_reset_counts");
            const uint32_t dummy[2] = {0, 0};
            const gpu::Binding hb = gpu::bind(fixup_hdr_buf.get(), context);
            batch.dispatch(rst_pso, dummy, sizeof(dummy), &hb, 1, gpu::Grid{{1, 1, 1}, {32, 1, 1}});
        }
        for (size_t si = 0; si < program.stages.size(); ++si) {
            const Stage& st = program.stages[si];
            const Pass& f = *st.f;
            const Pass* g = st.g;
            const bool is_rows = f.inner == 1;
            const bool along = rows.along(f);
            const uint64_t first_block = b0 * (f.outer / rows.count);
            const uint64_t blocks = (b1 - b0) * (f.outer / rows.count);

            SMNdimageFirStrictParams p{};
            p.length = static_cast<uint32_t>(f.length);
            p.stride = static_cast<uint32_t>(f.inner);
            p.source_stride = (st.a == source_slot && along) ? static_cast<uint32_t>(src_row_elems) : p.stride;
            p.taps = static_cast<uint32_t>(f.size);
            p.before = static_cast<uint32_t>(f.before);
            p.mode = f.mode;
            p.w_off[0] = woff_of(&f);
            p.w_off[1] = woff_of(g ? g : &f);
            p.pass_slot = static_cast<uint32_t>(si);
            p.cval_hi = static_cast<float>(f.cval);
            p.cval_lo = static_cast<float>(f.cval - static_cast<double>(p.cval_hi));
            p.cval2_hi = static_cast<float>(g ? g->cval : f.cval);
            p.cval2_lo = static_cast<float>((g ? g->cval : f.cval) - static_cast<double>(p.cval2_hi));
            pack_double_bits(f.cval, p.cval_bits[0], p.cval_bits[1]);
            pack_double_bits(g ? g->cval : f.cval, p.cval_bits[2], p.cval_bits[3]);
            const double n0 = norm_of(&f), n1 = norm_of(g ? g : &f);
            p.norm[0] = static_cast<float>(n0);
            p.norm[1] = static_cast<float>(n1);
            p.slack_coeff[0] = static_cast<float>((8.0 * slack_terms(f) + 16.0) * 0x1p-48 * n0);
            p.slack_coeff[1] = static_cast<float>((8.0 * slack_terms(g ? *g : f) + 16.0) * 0x1p-48 * n1);
            p.slack_floor = 0x1p-115f;
            const double cm0 = f.mode == SM_NDIMAGE_CONSTANT ? std::fabs(f.cval) : 0.0;
            const double cm1 = (g && g->mode == SM_NDIMAGE_CONSTANT) ? std::fabs(g->cval) : 0.0;
            p.cval_mag = static_cast<float>(std::max(cm0, cm1));
            p.max_fixups = SM_FIR_STRICT_MAX_FIXUPS;

            gpu::Grid grid{};
            if (is_rows) {
                p.width = p.length;
                p.first = static_cast<uint32_t>(first_block);
                p.end = static_cast<uint32_t>(first_block + blocks);
                if (is_f64) {
                    grid.threads[0] = 64; grid.threads[1] = 4; grid.threads[2] = 1;
                    grid.groups[0] = (f.length + 63) / 64;
                    grid.groups[1] = (blocks + 3) / 4;
                    grid.groups[2] = 1;
                } else {
                    grid.threads[0] = 32; grid.threads[1] = 8; grid.threads[2] = 1;
                    grid.groups[0] = (f.length + 127) / 128;
                    grid.groups[1] = (blocks + 7) / 8;
                    grid.groups[2] = 1;
                }
            } else {
                p.width = p.stride;
                p.first = along ? static_cast<uint32_t>(b0) : 0u;
                p.end = along ? static_cast<uint32_t>(b1) : p.length;
                p.first_z = along ? 0u : static_cast<uint32_t>(first_block);
                if (is_f64) {
                    grid.threads[0] = 16; grid.threads[1] = 16; grid.threads[2] = 1;
                    grid.groups[0] = (f.inner + 15) / 16;
                    grid.groups[1] = (p.end - p.first + 15) / 16;
                    grid.groups[2] = along ? 1 : blocks;
                } else {
                    grid.threads[0] = 32; grid.threads[1] = 8; grid.threads[2] = 1;
                    grid.groups[0] = (f.inner + 31) / 32;
                    grid.groups[1] = (p.end - p.first + 31) / 32;
                    grid.groups[2] = along ? 1 : blocks;
                }
            }

            const int slots[4] = {st.a, st.b, st.d, st.e};
            const sm_buffer* bufs[4] = {};
            for (int i = 0; i < 4; ++i) {
                if (slots[i] == source_slot) {
                    bufs[i] = gpu_src;
                } else if (slots[i] >= first_temporary) {
                    p.skip[i] = static_cast<uint32_t>(b0 * rows.elements);
                    bufs[i] = temps[static_cast<size_t>(slots[i] - first_temporary)].get();
                } else {
                    bufs[i] = result.get();
                }
            }
            const uint32_t k0 = kind_of(st.f), k1 = kind_of(st.g ? st.g : st.f);
            if (is_f64) {
                const gpu::Binding binds[6] = {
                    gpu::bind(bufs[0], context), gpu::bind(bufs[1], context),
                    gpu::bind(bufs[2], context), gpu::bind(bufs[3], context),
                    gpu::bind(w64_buf.get(), context), gpu::bind(fixup_hdr_buf.get(), context),
                };
                batch.dispatch(strict_fp64_pipeline(is_rows, st.form, k0, k1, fp64_fmode_of(f)),
                               &p, sizeof(p), binds, 6, grid);
            } else {
                const uint32_t stype = st.a == source_slot ? in_code : out_src_code;
                const gpu::Binding binds_df[7] = {
                    gpu::bind(bufs[0], context), gpu::bind(bufs[1], context),
                    gpu::bind(bufs[2], context), gpu::bind(bufs[3], context),
                    gpu::bind(df_w_buf.get(), context), gpu::bind(fixup_hdr_buf.get(), context),
                    gpu::bind(fixup_coords_buf.get(), context),
                };
                batch.dispatch(strict_df_pipeline(is_rows, p.taps, st.form, k0, k1, stype, out_dst_code),
                               &p, sizeof(p), binds_df, 7, grid);
                const gpu::Binding binds_fix[7] = {
                    gpu::bind(bufs[0], context), gpu::bind(bufs[1], context),
                    gpu::bind(bufs[2], context), gpu::bind(bufs[3], context),
                    gpu::bind(w64_buf.get(), context), gpu::bind(fixup_hdr_buf.get(), context),
                    gpu::bind(fixup_coords_buf.get(), context),
                };
                batch.dispatch(strict_fixup_pipeline(is_rows, st.form, k0, k1, stype, out_dst_code),
                               &p, sizeof(p), binds_fix, 7, gpu::Grid{{64, 1, 1}, {128, 1, 1}});
            }
        }
    }
    if (use_flag) {
        static MTL::ComputePipelineState* const sig_pso = gpu::resolve_pipeline("sm_gate_signal");
        const SMGateParams gp{ticket, 0};
        const gpu::Binding gb = gpu::bind(flag_buf.get(), context);
        batch.dispatch(sig_pso, &gp, sizeof(gp), &gb, 1, gpu::Grid{{1, 1, 1}, {1, 1, 1}});
    }
    batch.commit();

    // Concurrently execute CPU exact engine on [gpu_rows, rows.count)!
    bool cpu_tail_ok = true;
    if (gpu_rows < rows.count) {
        cpu_tail_ok = run_cpu_range(result_ptr, gpu_rows, rows.count);
    }

    if (use_flag) {
        batch.wait_flag(flag_ptr, ticket);
#if defined(__aarch64__)
        __builtin_arm_dmb(0xF);
#endif
    } else {
        batch.wait();
    }

    bool overflow = false;
    for (size_t s = 0; s < num_slots; ++s) {
        if (fixup_hdr_ptr[s].overflow != 0u) {
            overflow = true;
            break;
        }
    }
    if (!cpu_tail_ok) return BufferPtr{};
    if (overflow) {
        if (!can_cpu_range || !run_cpu_range(result_ptr, 0, gpu_rows)) return BufferPtr{};
    }
    operation.complete();
    return result;
}
} // namespace

BufferPtr run_strict_linear(sm_context* context, const Plan& plan, const sm_array& input) {
    const uint32_t out_dtype = plan.out_dtype ? plan.out_dtype : plan.dtype;
    const Rows rows(plan.shape);
    Program program;
    if (!build_strict_plan(plan, rows, program)) return BufferPtr{};
    const size_t stages = fused_stages(plan.shape, plan.passes);
    const bool can_range = stages > 0 && plan.shape.ndim >= 2 && plan.shape.dims[0] == rows.count;
    return run_strict_impl(context, plan.shape, input, out_dtype, program, rows, can_range,
                           [&](void* out_ptr, uint64_t r0, uint64_t r1) -> bool {
                               if (!can_range) return false;
                               BufferPtr sub_scratch;
                               if (stages > 1) {
                                   const uint64_t sub_bytes = (r1 - r0) * rows.elements * array::dtype_size(out_dtype);
                                   sub_scratch = allocate_scratch(context, sub_bytes, Fill::scratch);
                               }
                               run_fused_range(plan.shape, plan.passes, plan.dtype, out_dtype, input.data, out_ptr,
                                               sub_scratch ? mutable_data(sub_scratch.get()) : nullptr, r0, r1);
                               return true;
                           });
}

BufferPtr run_strict_linear_composite(sm_context* context, const CompositePlan& plan, const sm_array& input) {
    const bool is_f64 = input.dtype == SM_FLOAT64 && plan.out_dtype == SM_FLOAT64;
    const Rows rows(plan.shape);
    Program program;
    if (!build_strict_composite(plan, rows, program, is_f64)) return BufferPtr{};
    const bool is_norm = plan.combine_op == SM_NDIMAGE_COMBINE_SQRT_SUM_SQ;
    const std::vector<Combine> combine = is_norm ? std::vector<Combine>{Combine::square, Combine::square_add_sqrt}
                                                 : std::vector<Combine>{Combine::write, Combine::add};
    const bool can_range = plan.shape.ndim == 2 && plan.shape.dims[0] == rows.count;
    return run_strict_impl(context, plan.shape, input, plan.out_dtype, program, rows, can_range,
                           [&](void* out_ptr, uint64_t r0, uint64_t r1) -> bool {
                               if (!can_range) return false;
                               return run_fused_composite_range(plan.shape, plan.chains, combine, plan.in_dtype,
                                                                plan.out_dtype, input.data, out_ptr,
                                                                [](size_t) -> void* { return nullptr; }, r0, r1);
                           });
}
} // namespace sm::detail::ndimage
