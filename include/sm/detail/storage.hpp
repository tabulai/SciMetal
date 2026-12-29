#pragma once
#include "sm/detail/trace.hpp"
#include "sm/detail/backend.hpp"
#include <cstdint>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace sm::detail {
struct BufferDeleter {
    void operator()(sm_buffer* buffer) const noexcept { sm_buffer_release(buffer); }
};
using BufferPtr = std::unique_ptr<sm_buffer, BufferDeleter>;
struct ReadView { const uint8_t* data; uint64_t size; };
// What a new owned buffer's logical bytes hold; its padding is always zero.
// `unfilled` is only for producers that write every logical byte before
// publishing: the bytes are uninitialized, or 0xA5 in poisoned contexts.
// `device_zero` and `device_unfilled` defer initialization to a GPU blit
// command encoder when first consumed by a GPU batch (or materialize on CPU
// if read/mutated on the host before any GPU batch claims them).
// `scratch` is `unfilled` without zeroed padding, for storage that never leaves
// the library: reusing a larger cached buffer would otherwise clear its tail.
enum class Fill { zero, unfilled, device_zero, device_unfilled, scratch };

class Reservation {
public:
    struct Impl;
    Reservation() noexcept = default;
    explicit Reservation(Impl* value) noexcept : impl_(value) {}
    Reservation(const Reservation&) = delete;
    Reservation& operator=(const Reservation&) = delete;
    Reservation(Reservation&& other) noexcept : impl_(std::exchange(other.impl_, nullptr)) {}
    Reservation& operator=(Reservation&&) noexcept;
    ~Reservation();
private:
    Impl* impl_ = nullptr;
    friend BufferPtr allocate_reserved(sm_context*, Reservation&, uint64_t, Fill);
    friend BufferPtr wrap_immutable(sm_context*, const void*, uint64_t, const void*, uint64_t, std::shared_ptr<void>, bool);
};

uint64_t padded_capacity(uint64_t logical, sm_context* context = nullptr);
Reservation reserve(sm_context*, uint64_t bytes);
// Metal storage may reuse an idle cached buffer of the same capacity (or up to
// 1.5x capacity for allocations >= 1 MiB).
BufferPtr allocate_reserved(sm_context*, Reservation&, uint64_t logical, Fill = Fill::zero);
// Combined single-lock admission + cache checkout + allocation (no Reservation heap object).
BufferPtr allocate_owned(sm_context*, uint64_t logical, Fill = Fill::zero);
// Suballocates 256-byte-aligned scratch slices (up to 32 KiB) from persistent
// 256 KiB shared Metal arena slabs when budget/cache headroom permits; otherwise
// falls back to regular page-rounded allocation.
BufferPtr allocate_scratch(sm_context*, uint64_t logical, Fill = Fill::device_zero);
bool is_scratch_slice(const sm_buffer*);
// Scratch slices and views from find_owned: kernels see their first byte, not the allocation's.
bool binds_at_offset(const sm_buffer*);
// Only entire VM pages within the producer's witnessed immutable allocation
// may be exposed to Metal. The logical view can start at an interior byte.
BufferPtr wrap_immutable(sm_context*, const void* bytes, uint64_t length, const void* owner_base,
                         uint64_t owner_size, std::shared_ptr<void> producer, bool adopt = false);
// A caller's malloc block as a buffer that find_owned finds (see sm_buffer_adopt).
BufferPtr adopt_host(sm_context*, const void* data, uint64_t bytes);
// The live owned or adopted Metal storage of this context that holds [data, data + bytes),
// as a new reference to exactly that range, or null. A call whose input is an
// earlier result, or a part of one, can then bind it in place. The range must
// start on a 16-byte boundary.
BufferPtr find_owned(sm_context*, const void* data, uint64_t bytes);
ReadView read(const sm_buffer*, sm_context* expected = nullptr);
// Validates buffer handle and optional context membership without waiting on
// an in-flight GPU producer or materializing deferred device fills.
uint64_t buffer_size(const sm_buffer*, sm_context* expected = nullptr);
uint64_t owned_capacity(const sm_buffer*);
// True only for a complete native allocation's logical span (excluding padding).
bool whole_owned_buffer(const sm_buffer*, uint64_t logical_bytes);
// The native Metal resource behind a buffer: offset is the buffer's first byte
// within that resource. SM_ENOTSUP for storage without a Metal resource.
struct DeviceView { void* resource; uint64_t offset; uint64_t size; };
DeviceView device_view(const sm_buffer*, sm_context* expected);
uint32_t storage_kind(sm_context*);
uint64_t available_headroom_bytes(sm_context*) noexcept;
struct BufferResidency {
    bool metal_owned = false;
    bool async_in_flight = false;
    uint64_t size = 0;
};
BufferResidency buffer_residency(const sm_buffer*) noexcept;

struct BlitFill {
    void* metal_buffer = nullptr;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint8_t value = 0;
};
struct EventWait {
    void* event = nullptr;
    uint64_t value = 0;
};
struct ClaimedPrior {
    std::shared_ptr<void> alloc;
    void* event = nullptr;
    uint64_t value = 0;
};
struct PreparedGpuBatch {
    std::vector<EventWait> waits;
    std::vector<BlitFill> fills;
    std::vector<std::shared_ptr<void>> touched;
    std::vector<std::shared_ptr<void>> claimed;
    std::vector<ClaimedPrior> cleared_priors;
};
PreparedGpuBatch prepare_gpu_batch(sm_context*, const sm_buffer* const* bound_buffers, size_t bound_count,
                                   void* const* indirect_metal_buffers, size_t indirect_count,
                                   bool for_async = true);
PreparedGpuBatch prepare_gpu_batch(sm_context*, const std::vector<const sm_buffer*>& bound_buffers,
                                   const std::vector<void*>& indirect_metal_buffers,
                                   bool for_async = true);
void rollback_gpu_batch(const PreparedGpuBatch&) noexcept;
void complete_sync_gpu_batch(sm_context*, const PreparedGpuBatch&) noexcept;
std::vector<std::shared_ptr<void>> borrowed_pins_for_async(const PreparedGpuBatch&, const sm_buffer* const* outputs,
                                                           size_t output_count);
std::shared_ptr<void> context_state_handle(sm_context*);
void attach_async_gpu_batch(sm_context*, const PreparedGpuBatch&, const sm_buffer* const* outputs,
                            size_t output_count, void* event, uint64_t ticket,
                            const std::shared_ptr<AsyncSync>& sync);
void register_async_gpu_submission(sm_context*, const std::shared_ptr<AsyncSync>& sync);
void retire_async_gpu(const std::shared_ptr<void>& state_handle, sm_context* waiter,
                      uint64_t gpu_ns, uint64_t wait_ns) noexcept;
void flush_async_gpu(sm_context*);

// GPU execution counters for sm_context_execution_info.
// Host time from a command buffer's commit until its wait returned.
void record_host_wait(sm_context*, uint64_t nanoseconds) noexcept;
void record_gpu(sm_context*, uint64_t operations, uint64_t command_buffers, uint64_t dispatches,
                uint64_t gpu_ns) noexcept;
// Scopes a public C ABI call so nested GPU helpers accumulate dispatches and
// command buffers while counting as a single completed gpu_operation on success.
class GpuOperationScope {
public:
    GpuOperationScope(sm_context* context, bool active) noexcept;
    GpuOperationScope(const GpuOperationScope&) = delete;
    GpuOperationScope& operator=(const GpuOperationScope&) = delete;
    ~GpuOperationScope() noexcept;
    void complete() noexcept;
private:
    sm_context* context_ = nullptr;
    bool outermost_ = false;
};
// Only newly allocated, unpublished buffers may be mutated by native builders.
uint8_t* mutable_data(sm_buffer*);
void check_context(sm_context*);
void set_error(sm_context*, sm_status, const char*) noexcept;

template<class Function> sm_status api(sm_context* context, Function&& function) noexcept {
    try {
        check_context(context);
        std::forward<Function>(function)();
        trace_mark("abi_done");
        set_error(context, SM_OK, "");
        return SM_OK;
    } catch (const Error& error) {
        set_error(context, error.status, error.what());
        return error.status;
    } catch (const std::bad_alloc&) {
        set_error(context, SM_EOOM, "native allocation failed");
        return SM_EOOM;
    } catch (const std::exception& error) {
        set_error(context, SM_EBACKEND, error.what());
        return SM_EBACKEND;
    } catch (...) {
        set_error(context, SM_EBACKEND, "unknown native exception");
        return SM_EBACKEND;
    }
}
}
