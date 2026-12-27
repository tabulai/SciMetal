// Flags shared by the CPU and a running command buffer (runtime/rendezvous.hpp).
//
// coherent(system) memory and the system thread scope are what Metal 3.2 has
// for this; the scope's name is not public yet, and MLX's fences spell it the
// same way.
#pragma METAL internals : enable
#include <metal_stdlib>
#include <metal_atomic>
#include "sm_kernels.h"
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
#endif
using namespace metal;
constexpr constant thread_scope system_scope = static_cast<thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__);

// Holds the dispatches after it back until the CPU has set `gate` to the
// call's ticket. Gives up after p.spins looks, or as soon as an earlier gate
// has, and leaves the ticket in `expired`: the CPU then runs the work again.
kernel void sm_gate_wait(constant SMGateParams& p [[buffer(0)]],
                         volatile coherent(system) device uint* gate [[buffer(1)]],
                         volatile coherent(system) device uint* expired [[buffer(2)]]) {
    if (expired[0] == p.ticket) return;
    for (uint i = 0; i < p.spins; ++i) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, system_scope);
        if (gate[0] == p.ticket) return;
    }
    expired[0] = p.ticket;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, system_scope);
}

// The last dispatch: every earlier one has finished, tell the CPU.
kernel void sm_gate_signal(constant SMGateParams& p [[buffer(0)]],
                           volatile coherent(system) device uint* done [[buffer(1)]]) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, system_scope);
    done[0] = p.ticket;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, system_scope);
}
