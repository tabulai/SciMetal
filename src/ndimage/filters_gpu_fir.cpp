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
bool fir_can_wait_flag() noexcept {
    static const bool ok = []() noexcept {
        const char* val = std::getenv("MTL_SHADER_VALIDATION");
        if (val && *val && std::strcmp(val, "0") != 0) return false;
        const char* dbg = std::getenv("MTL_DEBUG_LAYER");
        if (dbg && *dbg && std::strcmp(dbg, "0") != 0) return false;
        const char* sync = std::getenv("SCIMETAL_GPU_SYNC");
        if (sync && std::strcmp(sync, "wait") == 0) return false;
        const char* tr = std::getenv("SCIMETAL_GPU_TRACE");
        if (tr && *tr && std::strcmp(tr, "0") != 0) return false;
        return true;
    }();
    return ok;
}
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
    // TG column kernel beats sm_ndimage_fir_columns on thick 3-D Z-axis (stride >= 65536),
    // while sm_ndimage_fir_columns (K=8) wins on normal 2-D/Y columns!
    if (taps <= 33 && stage.f->inner >= thick_row) return 3u;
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

enum class Fuse2D : uint8_t { None = 0, One = 1, Dual = 2, Add = 3 };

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
        // On 2-D, single-pass sep wins for tiny stencils (<= 5 taps: sobel/prewitt) on large planes, while >= 7 taps
        // already fit their single band temporary in SLC so 2-pass columns(K=8)+rows_tg wins.
        // On 3-D (stages >= 3), fusing Y+X eliminates t1 (32 MiB) from the SLC, winning up to 17 taps!
        if (s0.f->length * s1.f->length < (uint64_t{1} << 16)) return Fuse2D::None;
        const uint64_t limit = program.stages.size() >= 3 ? 17 : 5;
        return (s0.f->size <= limit && s1.f->size <= limit) ? Fuse2D::One : Fuse2D::None;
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
    if (mode == Fuse2D::One) {
        static std::atomic<MTL::ComputePipelineState*> known_sep[3][3][SM_FIR_TYPES][SM_FIR_TYPES] = {};
        const uint32_t ky1 = kind_of(s0.f), kx1 = kind_of(s1.f);
        auto& slot = known_sep[ky1][kx1][src_type][dst_type];
        if (auto* state = slot.load(std::memory_order_acquire)) return state;
        gpu::Specialization special;
        special.key = "sep k=" + std::to_string(ky1) + std::to_string(kx1) + " s=" + std::to_string(src_type) + " d=" + std::to_string(dst_type);
        special.constants = {gpu::Constant::of(0, ky1), gpu::Constant::of(3, dst_type), gpu::Constant::of(4, src_type),
                             gpu::Constant::of(5, kx1)};
        auto* state = gpu::resolve_pipeline("sm_ndimage_fir_2d_sep", &special);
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
        use_flag_ = fir_can_wait_flag() && rows.count * rows.elements >= (uint64_t{1} << 18);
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
        const uint64_t tile_w = mode == Fuse2D::Add ? 32 : 128;
        const uint64_t tile_h = mode == Fuse2D::Add ? 64 : mode == Fuse2D::One ? 16 : 8;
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
        static std::atomic<float> value{1.3f};
        return value;
    }
    static void observe(double nominal_ns, double busy_ns) {
        if (!(nominal_ns > 0.0) || !(busy_ns > 0.0)) return;
        const float before = pace().load(std::memory_order_relaxed);
        const float now = static_cast<float>(std::clamp(busy_ns / (start_ns + nominal_ns), 0.5, 8.0));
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
    static Division divide(double elements, double load, double lanes, const Program& program) {
        double gpu = 0.0;
        for (size_t i = 0; i < program.stages.size();) {
            const Fuse2D f2d = i >= program.pivot ? can_fuse_2d(program, i) : Fuse2D::None;
            if (f2d != Fuse2D::None) {
                const double tsum = static_cast<double>(program.stages[i].f->size + program.stages[i + 1].f->size);
                gpu += f2d == Fuse2D::Add ? 28.0 : f2d == Fuse2D::Dual ? (34.0 + 0.70 * tsum) : (24.0 + 0.50 * tsum);
                i += 2;
                continue;
            }
            const Stage& stage = program.stages[i++];
            const bool rows_tg = program.stages.size() >= 2 && stage.f->inner == 1 && stage.f->size <= 129 && stage.f->length >= 64;
            const double per = program.stages.size() >= 3 ? 20.0 : rows_tg ? 24.0 : stage.g ? 25.0 : 34.0;
            const double slope = rows_tg ? 0.24 : 0.36;
            for (const Pass* filter : {stage.f, stage.g})
                if (filter) gpu += per + slope * std::max(9.0, static_cast<double>(filter->size));
        }
        gpu *= std::max(1.0, static_cast<double>(pace().load(std::memory_order_relaxed)) / 1.6);
        const double crowding = parallel::Crowding::factor();
        lanes *= 1.05 * crowding;
        load *= crowding;
        const double n = elements * 1e-3;
        const double lead = (program.stages.size() == 1 && program.stages[0].f->inner == 1) ? lead_row1d_ns : lead_ns;
        const double part = std::clamp((lanes - lead / n) / (gpu + lanes - load), 0.0, 1.0);
        const double alone = n * lanes, divided = std::max(lead + n * gpu * part, n * (load * part + lanes * (1.0 - part)));
        return divided + margin_ns < alone ? Division{part, divided} : Division{0.0, alone};
    }
    static double in_place(double elements, uint32_t dtype, double gpu) {
        const double typed = dtype == SM_FLOAT32 ? 0.0 : dtype == SM_FLOAT64 ? 60.0 : 4.0;
        gpu *= 0.35 * static_cast<double>(pace().load(std::memory_order_relaxed));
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
    Balance::Division division{1.0, 0.0};
    if (filter)
        division = Balance::divide(static_cast<double>(elements), load_cost * slower, filter->cost() * slower, program);
    if (separable && !Runner::wants_gap(program, rows) &&
        (!filter || Balance::in_place(static_cast<double>(elements), call.input.dtype, Balance::gpu_cost(program)) < division.nanoseconds)) {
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
    Balance::observe(nominal_ns, static_cast<double>(busy));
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
} // namespace sm::detail::ndimage
