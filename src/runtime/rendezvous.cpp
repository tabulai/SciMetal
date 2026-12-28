#include "rendezvous.hpp"
#include "../kernels/sm_kernels.h"

#include <atomic>
#include <cstdlib>
#include <cstring>

namespace sm::detail::gpu {
namespace {
// Flags are a cache line pair apart: the GPU's line is 128 bytes.
constexpr uint64_t flag_stride = 128;
constexpr uint32_t done_flag = 0, expired_flag = 1, first_gate = 2;
// One look at a gate costs the GPU about 0.1-0.2 us (measured at run time by
// nobody: the bound only has to be long against any load and short against
// the seconds after which the system resets a hung GPU).
constexpr uint32_t gate_spins = 1u << 20;

std::atomic<uint32_t> next_ticket{1};

Binding bind_flag(const sm_buffer* flags, sm_context* context, uint32_t index) {
    Binding binding = bind(flags, context);
    binding.offset = device_view(flags, context).offset + index * flag_stride;
    return binding;
}

// Full system barrier: the GPU is an observer outside the inner shareable
// domain that std::atomic_thread_fence orders for.
inline void system_barrier() noexcept { __builtin_arm_dmb(0xF); }
} // namespace

bool rendezvous_available() noexcept {
    static const bool available = []() noexcept {
        // Opt-in: coherent(system) and the system scope work on the GPUs tried,
        // but Apple documents neither.
        const char* mode = std::getenv("SCIMETAL_GPU_SYNC");
        if (!mode || std::strcmp(mode, "gate") != 0) return false;
        const char* validation = std::getenv("MTL_SHADER_VALIDATION");
        if (validation && *validation && std::strcmp(validation, "0") != 0) return false;
        try {
            return shared_device()->device->supportsFamily(MTL::GPUFamilyMetal3);
        } catch (...) {
            return false;
        }
    }();
    return available;
}

Rendezvous::Rendezvous(sm_context* context, Batch& batch, uint32_t gates)
    : context_(context), batch_(batch),
      flags_(allocate_scratch(context, (first_gate + uint64_t{gates}) * flag_stride, Fill::unfilled)), gates_(gates),
      ticket_(next_ticket.fetch_add(1, std::memory_order_relaxed)) {
    if (!ticket_) ticket_ = next_ticket.fetch_add(1, std::memory_order_relaxed);
    host_ = mutable_data(flags_.get());
    for (uint32_t i = 0; i < first_gate + gates_; ++i) *flag(i) = 0;
    batch_.keep_resources();
}

Rendezvous::~Rendezvous() {
    if (finished_ || !batch_.committed()) return;
    open_all();
    try {
        batch_.wait();
    } catch (...) { // the failure that brought us here is already on its way
    }
}

volatile uint32_t* Rendezvous::flag(uint32_t index) const noexcept {
    return reinterpret_cast<volatile uint32_t*>(host_ + index * flag_stride);
}

void Rendezvous::encode_gate(uint32_t gate) {
    static MTL::ComputePipelineState* const state = resolve_pipeline("sm_gate_wait");
    if (gate >= gates_) throw Error(SM_EBACKEND, "GPU gate index out of range");
    const SMGateParams params{ticket_, gate_spins};
    const Binding buffers[] = {bind_flag(flags_.get(), context_, first_gate + gate),
                               bind_flag(flags_.get(), context_, expired_flag)};
    static const uint32_t groups = std::getenv("GATE_GROUPS") ? static_cast<uint32_t>(std::atoi(std::getenv("GATE_GROUPS"))) : 1; // TEMPORARY
    static const uint32_t threads = std::getenv("GATE_THREADS") ? static_cast<uint32_t>(std::atoi(std::getenv("GATE_THREADS"))) : 1; // TEMPORARY
    batch_.dispatch(state, &params, sizeof(params), buffers, 2, Grid{{groups, 1, 1}, {threads, 1, 1}});
}

void Rendezvous::encode_done() {
    static MTL::ComputePipelineState* const state = resolve_pipeline("sm_gate_signal");
    const SMGateParams params{ticket_, 0};
    const Binding buffers[] = {bind_flag(flags_.get(), context_, done_flag)};
    batch_.dispatch(state, &params, sizeof(params), buffers, 1, Grid{{1, 1, 1}, {1, 1, 1}});
}

void Rendezvous::encode_mark(uint32_t index) { // TEMPORARY
    static MTL::ComputePipelineState* const state = resolve_pipeline("sm_gate_signal");
    const SMGateParams params{ticket_, 0};
    const Binding buffers[] = {bind_flag(flags_.get(), context_, first_gate + index)};
    batch_.dispatch(state, &params, sizeof(params), buffers, 1, Grid{{1, 1, 1}, {1, 1, 1}});
}

void Rendezvous::open(uint32_t gate) noexcept {
    system_barrier();
    *flag(first_gate + gate) = ticket_;
    system_barrier();
}

void Rendezvous::open_all() noexcept {
    system_barrier();
    for (uint32_t i = 0; i < gates_; ++i) *flag(first_gate + i) = ticket_;
    system_barrier();
}

bool Rendezvous::finish(Batch::Timing* timing) {
    batch_.wait_flag(flag(done_flag), ticket_, timing);
    finished_ = true;
    system_barrier();
    return *flag(expired_flag) != ticket_;
}
} // namespace sm::detail::gpu
