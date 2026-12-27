#pragma once
// Low-latency handshakes between the CPU and a running command buffer.
//
// A synchronous Metal call costs 0.2 ms beyond its work: 70-100 us from
// commit() until the GPU starts and 110-150 us from its end until
// waitUntilCompleted() returns. Worse, a GPU left idle while the CPU prepares
// input drops to a low clock within about 2 ms, and the same work then takes
// up to 2.5 times as long. A Rendezvous removes all three:
//
//   gates   the command buffer is committed before its input exists. A gate
//           holds the dispatches encoded after it until the CPU opens it, so
//           the GPU is already running, at full clock, when the data arrives,
//           and input can stream in piece by piece behind a gate each.
//   done    the last dispatch sets a flag that the CPU polls.
//
// Memory both sides touch while the command buffer runs must be reached
// through coherent(system) pointers in the kernels: input behind a gate, and
// results the CPU reads after finish(). A gate waits a bounded time. If the
// CPU does not open it by then (a stopped process, input paged in from a slow
// disk) it lets the GPU pass and finish() returns false: the results are
// garbage and the caller runs the work again without gates.
#include "metal_compute.hpp"

#include <cstdint>

namespace sm::detail::gpu {
// Whether this process may use gates: a Metal 3 GPU, no shader validation
// (whose instrumentation slows the spinning kernels down by orders of
// magnitude), and not SCIMETAL_GPU_SYNC=wait.
bool rendezvous_available() noexcept;

class Rendezvous {
public:
    // Declare it after the batch and the buffers the batch binds: whatever
    // happens between commit() and finish(), the destructor opens every gate
    // and waits until the GPU is done with them.
    Rendezvous(sm_context* context, Batch& batch, uint32_t gates);
    ~Rendezvous();
    Rendezvous(const Rendezvous&) = delete;
    Rendezvous& operator=(const Rendezvous&) = delete;

    // Encoding, before batch.commit(). The dispatches encoded after
    // encode_gate(i) run once open(i) was called; encode_done() comes last.
    void encode_gate(uint32_t gate);
    void encode_done();
    void encode_mark(uint32_t index);                       // TEMPORARY
    bool marked(uint32_t index) const noexcept { return *flag(2 + index) == ticket_; } // TEMPORARY

    // Everything this thread wrote before is visible to the GPU behind the
    // gate. Callable from any thread.
    void open(uint32_t gate) noexcept;
    void open_all() noexcept;

    // Waits for the GPU. False when a gate expired. Throws when the command
    // buffer failed.
    bool finish(Batch::Timing* timing = nullptr);

private:
    volatile uint32_t* flag(uint32_t index) const noexcept;
    sm_context* context_;
    Batch& batch_;
    BufferPtr flags_;
    uint8_t* host_ = nullptr;
    uint32_t gates_;
    uint32_t ticket_;
    bool finished_ = false;
};
} // namespace sm::detail::gpu
