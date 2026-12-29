// scipy.ndimage distance_transform_edt and label on 2-D masks: argument checks, routing and the Metal engines. The CPU
// engines are in distance_cpu.cpp and label_cpu.cpp.
#include "sm_ndimage.h"
#include "core/array.hpp"
#include "segmentation_cpu.hpp"

#if defined(SM_ENABLE_METAL)
#include "core/cpu_neon.hpp"
#include "runtime/metal_compute.hpp"
#include "sm/detail/parallel.hpp"
#endif

namespace {
using namespace sm::detail;

array::Shape mask_shape(const sm_array* input, const sm_route_options* options, sm_array_result* out, sm_route_info* info) {
    if (!out) throw Error(SM_EINVAL, "null segmentation output");
    array::check_route_info(info);
    array::check_options(options);
    const auto shape = array::checked_shape(input);
    if ((input->dtype != SM_BOOL && input->dtype != SM_UINT8) || shape.ndim != 2 || !shape.elements)
        throw Error(SM_ENOTSUP, "segmentation takes a nonempty 2-D bool or uint8 mask");
    return shape;
}

// Whether to run on the CPU, given that its engine takes the shape and is likely to be the faster one. AUTO also uses it
// where there is no GPU, and the GPU for shapes that the CPU engine does not take.
bool on_cpu(sm_context* ctx, const sm_route_options* options, bool possible, bool faster) {
    const bool metal = storage_kind(ctx) == SM_BUFFER_METAL;
    if (options->execution == SM_EXECUTION_CPU || (options->execution != SM_EXECUTION_GPU && (faster || !metal))) {
        if (possible) return true;
        if (options->execution == SM_EXECUTION_CPU)
            throw Error(SM_ENOTSUP, "CPU segmentation does not take this shape on this processor");
    }
    if (!metal) throw Error(SM_ENOTSUP, "GPU segmentation requires a Metal device");
    return false;
}

#if defined(SM_ENABLE_METAL)
constexpr uint32_t block = 256;
struct Pair { uint32_t x, y; };

uint32_t groups(uint32_t count, uint32_t size) { return (count - 1) / size + 1; }

gpu::Grid line_grid(uint32_t count, uint32_t lanes) {
    return {{groups(count, lanes), 1, 1}, {lanes, 1, 1}};
}

gpu::Grid tile_grid(Pair size) {
    return {{groups(size.x, 16), groups(size.y, 16), 1}, {16, 16, 1}};
}

BufferPtr copy_mask(sm_context* ctx, const sm_array* input, uint64_t count) {
    gpu::doorbell();
    auto mask = array::allocate(ctx, count);
    array::convert(input->data, SM_UINT8, mutable_data(mask.get()), SM_UINT8, count);
    return mask;
}

BufferPtr distances(sm_context* ctx, const sm_array* input, const array::Shape& shape) {
    const Pair size{uint32_t(shape.dims[1]), uint32_t(shape.dims[0])};
    const uint64_t n = shape.elements;
    auto mask = copy_mask(ctx, input, n);
    auto squared = array::allocate(ctx, n * sizeof(int32_t));
    auto unresolved = array::allocate(ctx, sizeof(uint32_t));
    auto bind = [ctx](const BufferPtr& b) { return gpu::bind(b.get(), ctx); };

    gpu::Batch local(ctx);
    local.fill(unresolved.get(), 0, sizeof(uint32_t), 0);
    local.dispatch("sm_edt_nearby", size, {bind(mask), bind(squared), bind(unresolved)}, tile_grid(size));
    local.commit_and_wait();
    if (*reinterpret_cast<const uint32_t*>(read(unresolved.get(), ctx).data)) {
        auto vertical = array::allocate(ctx, n * sizeof(int32_t));
        auto envelope = array::allocate(ctx, n * 2 * sizeof(int32_t));
        gpu::Batch exact(ctx);
        exact.dispatch("sm_edt_vertical", size, {bind(mask), bind(vertical)}, line_grid(size.x, 32));
        exact.dispatch("sm_edt_horizontal", size, {bind(vertical), bind(squared), bind(envelope)}, line_grid(size.y, 32));
        exact.commit_and_wait();
    }
    const auto* costs = reinterpret_cast<const int32_t*>(read(squared.get(), ctx).data);
    auto result = array::allocate(ctx, n * sizeof(double));
    auto* values = reinterpret_cast<double*>(mutable_data(result.get()));
    parallel::parallel_for(n, 65536, [=](unsigned, uint64_t begin, uint64_t end) {
        uint64_t i = begin;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; i + 8 <= end; i += 8) {
            const uint32x4_t c0 = vld1q_u32(reinterpret_cast<const uint32_t*>(costs + i));
            const uint32x4_t c1 = vld1q_u32(reinterpret_cast<const uint32_t*>(costs + i + 4));
            vst1q_f64(values + i, vsqrtq_f64(vcvtq_f64_u64(vmovl_u32(vget_low_u32(c0)))));
            vst1q_f64(values + i + 2, vsqrtq_f64(vcvtq_f64_u64(vmovl_high_u32(c0))));
            vst1q_f64(values + i + 4, vsqrtq_f64(vcvtq_f64_u64(vmovl_u32(vget_low_u32(c1)))));
            vst1q_f64(values + i + 6, vsqrtq_f64(vcvtq_f64_u64(vmovl_high_u32(c1))));
        }
#endif
        for (; i < end; ++i) values[i] = std::sqrt(double(costs[i]));
    });
    return result;
}

BufferPtr labels(sm_context* ctx, const sm_array* input, const array::Shape& shape, uint32_t& count) {
    const Pair size{uint32_t(shape.dims[1]), uint32_t(shape.dims[0])};
    const uint32_t n = uint32_t(shape.elements);
    const uint32_t blocks = groups(n, block), chunks = groups(blocks, block);
    const uint64_t image_bytes = shape.elements * sizeof(uint32_t);
    auto mask = copy_mask(ctx, input, n);
    auto parents = array::allocate(ctx, image_bytes);
    auto ranks = array::allocate(ctx, image_bytes);
    auto result = array::allocate(ctx, image_bytes);
    auto counts = array::allocate(ctx, blocks * sizeof(uint32_t));
    auto sums = array::allocate(ctx, chunks * sizeof(uint32_t));
    auto total = array::allocate(ctx, sizeof(uint32_t));
    auto bind = [ctx](const BufferPtr& b) { return gpu::bind(b.get(), ctx); };

    gpu::Batch batch(ctx);
    batch.dispatch("sm_ndimage_label_tiles", size, {bind(mask), bind(parents)}, tile_grid(size));
    batch.dispatch("sm_ndimage_stitch_tiles", size, {bind(mask), bind(parents)}, tile_grid(size));
    batch.dispatch("sm_ndimage_rank_roots", Pair{n, 0}, {bind(parents), bind(ranks), bind(counts)},
                   line_grid(n, block));
    batch.dispatch("sm_ndimage_scan_counts", Pair{blocks, block}, {bind(counts), bind(sums)}, line_grid(chunks, 32));
    batch.dispatch("sm_ndimage_scan_counts", Pair{chunks, chunks}, {bind(sums), bind(total)}, line_grid(1, 1));
    batch.dispatch("sm_ndimage_write_labels", Pair{n, 0},
                   {bind(parents), bind(ranks), bind(counts), bind(sums), bind(result)}, line_grid(n, block));
    batch.commit_and_wait();
    count = *reinterpret_cast<const uint32_t*>(read(total.get(), ctx).data);
    return result;
}
#endif
} // namespace

sm_status sm_ndimage_distance_transform_edt(sm_context* ctx, const sm_array* input, const sm_route_options* options,
                                            sm_array_result* out, sm_route_info* info) {
    return sm::detail::api(ctx, [&] {
        const auto shape = mask_shape(input, options, out, info);
        if (shape.dims[0] > 32767 || shape.dims[1] > 32767)
            throw Error(SM_ENOTSUP, "the exact distance transform requires axes of at most 32767 pixels");
        if (on_cpu(ctx, options, sm::detail::ndimage::cpu_can_measure(shape.dims[0], shape.dims[1]), true)) {
            auto result = array::allocate(ctx, shape.elements * sizeof(double));
            sm::detail::ndimage::cpu_distance_transform(ctx, static_cast<const uint8_t*>(input->data), uint32_t(shape.dims[0]),
                                                        uint32_t(shape.dims[1]),
                                                        reinterpret_cast<double*>(mutable_data(result.get())));
            array::publish(out, std::move(result), SM_FLOAT64, shape);
            array::report(info, SM_EXECUTION_CPU, SM_INT32, "exact squared distances with a float64 square root");
            return;
        }
#if defined(SM_ENABLE_METAL)
        GpuOperationScope operation(ctx, true);
        array::publish(out, distances(ctx, input, shape), SM_FLOAT64, shape);
        operation.complete();
        array::report(info, SM_EXECUTION_GPU, SM_INT32, "exact squared distances with a float64 square root on CPU");
#else
        throw Error(SM_ENOTSUP, "GPU execution needs a Metal build");
#endif
    });
}

sm_status sm_ndimage_label(sm_context* ctx, const sm_array* input, const sm_route_options* options,
                           sm_array_result* out, uint32_t* count, sm_route_info* info) {
    return sm::detail::api(ctx, [&] {
        if (!count) throw Error(SM_EINVAL, "null label count");
        const auto shape = mask_shape(input, options, out, info);
        // SciPy promotes its labels to intp at 2^31 - 2 elements.
        if (shape.elements >= (uint64_t{1} << 31) - 2)
            throw Error(SM_ENOTSUP, "the mask is too large for int32 labels");
        if (on_cpu(ctx, options, sm::detail::ndimage::cpu_can_label(shape.dims[0], shape.dims[1]),
                   sm::detail::ndimage::cpu_labels_faster(shape.dims[0], shape.dims[1]))) {
            auto result = array::allocate(ctx, shape.elements * sizeof(uint32_t));
            *count = sm::detail::ndimage::cpu_label(ctx, static_cast<const uint8_t*>(input->data), uint32_t(shape.dims[0]),
                                                    uint32_t(shape.dims[1]),
                                                    reinterpret_cast<uint32_t*>(mutable_data(result.get())));
            array::publish(out, std::move(result), SM_INT32, shape);
            array::report(info, SM_EXECUTION_CPU, SM_INT32);
            return;
        }
#if defined(SM_ENABLE_METAL)
        GpuOperationScope operation(ctx, true);
        array::publish(out, labels(ctx, input, shape, *count), SM_INT32, shape);
        operation.complete();
        array::report(info, SM_EXECUTION_GPU, SM_INT32);
#else
        throw Error(SM_ENOTSUP, "GPU execution needs a Metal build");
#endif
    });
}
