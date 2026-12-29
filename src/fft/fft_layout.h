// What the streamed engine's pass kernels (fft_pass.metal, fft_exact.metal)
// have in common: where a pass finds its points and puts its frequencies. The
// contract is in fft_pass.h.
//
// There are two of each kernel. The usual ones read and write memory that the
// CPU leaves alone while they run. fft_*_shared.metal define SM_FFT_SHARED for
// those that run beside it (rendezvous.hpp): sources that it still writes, and
// results that it reads before the command buffer has completed, need
// coherent(system) pointers (Metal 3.2).
#ifndef SM_FFT_LAYOUT_H
#define SM_FFT_LAYOUT_H

#ifdef SM_FFT_SHARED
#pragma METAL internals : enable
#endif
#include <metal_stdlib>
#include "fft_pass.h"
using namespace metal;

#ifdef SM_FFT_SHARED
#define SM_FFT_DEVICE coherent(system) device
#define SM_FFT_NAME(name) "sm_fft_shared_" name
#define sm_fft_pass sm_fft_shared_pass
#define sm_fft_pass_0 sm_fft_shared_pass_0
#define sm_fft_simd32 sm_fft_shared_simd32
#define sm_fft_simd64 sm_fft_shared_simd64
#define sm_fft_split sm_fft_shared_split
#define sm_fft_exact sm_fft_shared_exact
#define sm_fft_exact_0 sm_fft_shared_exact_0
#else
#define SM_FFT_DEVICE device
#define SM_FFT_NAME(name) "sm_fft_" name
#endif

constant uint fc_a [[function_constant(4)]];
constant uint fc_b [[function_constant(5)]];
constant uint fc_threads [[function_constant(6)]];
constant uint fc_in [[function_constant(7)]];
constant uint fc_out [[function_constant(8)]];
constant uint fc_flags [[function_constant(9)]];

constant uint W = fc_a * fc_b; // columns per threadgroup
constant bool conj_in = (fc_flags & SM_FFT_PASS_CONJ_IN) != 0u;
constant bool conj_out = (fc_flags & SM_FFT_PASS_CONJ_OUT) != 0u;
constant bool has_limit = (fc_flags & SM_FFT_PASS_LIMIT) != 0u;
constant bool by_rows = (fc_flags & SM_FFT_PASS_ROWS) != 0u;
constant bool in_b_first = (fc_flags & SM_FFT_PASS_IN_B) != 0u;

typedef const SM_FFT_DEVICE float2* Source;
typedef SM_FFT_DEVICE float2* Target;

// The affine forms, evaluated for one threadgroup and one of its columns.
struct Group {
  uint in, out, point, mirror, prior, column; // with a = b = 0
};
struct Column {
  uint slot; // in threadgroup memory
  uint a, b;
};
static inline uint at_group(constant MSFFTForm& f, uint3 g, uint split) {
  const uint w = g.z / split;
  return f.base + g.x * f.x + g.y * f.y + (g.z - w * split) * f.z + w * f.w;
}
static inline Group group_of(uint3 g, constant MSFFTPassParams& p) {
  Group group;
  group.in = at_group(p.in, g, p.split_z);
  group.out = at_group(p.out, g, p.split_z);
  group.point = at_group(p.point, g, p.split_z);
  group.mirror = at_group(p.mirror, g, p.split_z);
  group.prior = at_group(p.prior, g, p.split_z);
  group.column = g.x * p.limit_x;
  return group;
}
static inline uint at_column(uint group, constant MSFFTForm& f, Column c) { return group + c.a * f.a + c.b * f.b; }
static inline Column column_of(uint w, bool b_first) {
  Column c;
  c.a = b_first ? w / fc_b : w % fc_a;
  c.b = b_first ? w % fc_b : w / fc_a;
  c.slot = c.b * fc_a + c.a;
  return c;
}
static inline bool live(thread const Group& g, Column c, constant MSFFTPassParams& p) {
  return !has_limit || g.column + c.a < p.limit;
}
// Threadgroup memory: neighbouring threads take neighbouring elements, with
// 16-bank (float2) XOR swizzling to eliminate power-of-two bank conflicts
// across all radix stages without extra threadgroup memory. Elements is always
// a multiple of 16 (256, 1024, 2048, 4096), so flipping bits 0..3 is a
// bijection on [0, Elements).
static inline uint place_of(uint slot, uint point, uint points) {
  const uint idx = by_rows ? slot * points + point : point * W + slot;
  return idx ^ (((idx >> 4) ^ (idx >> 8)) & 15u);
}

#endif // SM_FFT_LAYOUT_H
