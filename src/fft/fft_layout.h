// What the streamed engine's pass kernels (fft_pass.metal, fft_exact.metal)
// have in common: where a pass finds its points and puts its frequencies. The
// contract is in fft_pass.h.
//
// Sources the CPU writes while the command buffer runs, and results it reads
// before the command buffer has completed, need coherent(system) pointers
// (Metal 3.2). They cost no bandwidth (measured), so every pass uses them.
#ifndef SM_FFT_LAYOUT_H
#define SM_FFT_LAYOUT_H

#include <metal_stdlib>
#include "fft_pass.h"
using namespace metal;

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

typedef const coherent(system) device float2* Source;
typedef coherent(system) device float2* Target;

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
// Threadgroup memory: neighbouring threads take neighbouring elements.
static inline uint place_of(uint slot, uint point, uint points) { return by_rows ? slot * points + point : point * W + slot; }

#endif // SM_FFT_LAYOUT_H
