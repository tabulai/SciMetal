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
// One look at a gate takes the GPU about 0.7 us, so a gate gives up after 0.2
// seconds: long against the load of a band, short against the seconds after
// which the system resets a GPU that hangs.
std::atomic<uint32_t> gate_spins{1u << 18};

std::atomic<uint32_t> next_ticket{1};

Binding bind_flag(const sm_buffer* flags, sm_context* context, uint32_t index) {
    Binding binding = bind(flags, context);
    binding.offset += index * flag_stride;
    return binding;
}

// Full system barrier: the GPU is an observer outside the inner shareable
// domain that std::atomic_thread_fence orders for.
inline void system_barrier() noexcept { __builtin_arm_dmb(0xF); }
} // namespace

bool rendezvous_available() noexcept {
    static const bool available = []() noexcept {
        // Default-on on Apple Silicon Metal 3+ unless explicitly disabled via
        // SCIMETAL_GPU_SYNC=wait|off|0 or Metal validation layers are active.
        const char* mode = std::getenv("SCIMETAL_GPU_SYNC");
        if (mode && *mode &&
            (std::strcmp(mode, "wait") == 0 || std::strcmp(mode, "off") == 0 || std::strcmp(mode, "0") == 0))
            return false;
        auto env_on = [](const char* name) {
            const char* v = std::getenv(name);
            return v && *v && std::strcmp(v, "0") != 0;
        };
        if (env_on("MTL_SHADER_VALIDATION") || env_on("MTL_DEBUG_LAYER")) return false;
        try {
            return shared_device()->device->supportsFamily(MTL::GPUFamilyMetal3);
        } catch (...) {
            return false;
        }
    }();
    return available;
}

uint32_t rendezvous_patience(uint32_t spins) noexcept { return gate_spins.exchange(spins, std::memory_order_relaxed); }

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
    const SMGateParams params{ticket_, gate_spins.load(std::memory_order_relaxed)};
    const Binding buffers[] = {bind_flag(flags_.get(), context_, first_gate + gate),
                               bind_flag(flags_.get(), context_, expired_flag)};
    batch_.dispatch(state, &params, sizeof(params), buffers, 2, Grid{{1, 1, 1}, {1, 1, 1}});
}

void Rendezvous::encode_done() {
    static MTL::ComputePipelineState* const state = resolve_pipeline("sm_gate_signal");
    const SMGateParams params{ticket_, 0};
    const Binding buffers[] = {bind_flag(flags_.get(), context_, done_flag)};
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
