// fir_kernels.h - kernel <-> host contract for the block FIR kernels of the linear filters.
// Follows the rules in ../kernels/sm_kernels.h; change kernels and host together.
#ifndef SM_NDIMAGE_FIR_KERNELS_H
#define SM_NDIMAGE_FIR_KERNELS_H

#include "ndimage_kernels.h"

// sm_ndimage_fir_{columns,rows}*: one 1-D correlation pass of a float32 array
// (or two at once), `block` consecutive outputs along the axis per thread. A
// thread keeps the samples its outputs share in registers, so a pass costs
// little more than copying the array. Taps are summed in SciPy's order, with
// fused multiply-adds; the result does not depend on which kernel ran.
//
// columns: outputs of one thread are `stride` elements apart. Grid: x = element
//          within one step of the axis, y = block of positions, z = outer block.
// rows:    lines are contiguous. Grid: x = block of positions, y = line.
//
// A window is no longer than the line (host-checked).
//
// Function constants: 0 SM_NDIMAGE_SYMMETRY_* of the first filter, 1 of the
// second, 2 SM_FIR_FORM_*, 3 true to store IEEE double bit patterns.
// Bindings: 1 source, 2 second source, 3 destination, 4 second destination,
// 5 weights. Unused slots repeat a used one.
#define SM_FIR_FORM_ONE 0u     // d = F(a)
#define SM_FIR_FORM_ADD 1u     // d = F(a) + b
#define SM_FIR_FORM_SPLIT 2u   // d = F(a), e = G(a)
#define SM_FIR_FORM_MERGE 3u   // d = F(a) + G(b)
#define SM_FIR_FORM_NORM 4u    // d = sqrt(F(a)^2 + G(b)^2)
#define SM_FIR_FORM_SQUARES 5u // d = F(a)^2 + G(b)^2
#define SM_FIR_FORM_ROOT 6u    // d = sqrt(F(a)^2 + b)
#define SM_FIR_FORMS 7u
// Two filters have the same length and origin and are even or odd.

// Weights a kernel may load but not use, before and after each filter's own.
// The first one after them is not a weight but what the sums start from: 0.0 or -0.0.
#define SM_FIR_WEIGHT_PADDING 4u
// Samples a kernel may load but not use on either side of a window.
#define SM_FIR_SAMPLE_PADDING 3u

struct SMNdimageFirParams {
    sm_u32 length;    // positions along the axis
    sm_u32 stride;    // elements between consecutive positions (rows: 1)
    sm_u32 width;     // columns: elements within one step; rows: length
    sm_u32 first;     // columns: first position; rows: first line
    sm_u32 end;       // columns: end of the positions; rows: end of the lines
    sm_u32 first_z;   // columns: first outer block
    sm_u32 taps;
    sm_u32 before;
    sm_u32 weights[2]; // offsets into the weights buffer
    sm_u32 mode;
    float cval;       // of the first source
    float cval2;      // of the second source
    sm_u32 skip[4];   // elements of the array before the first one that a, b, d and e hold
    sm_u32 source_stride; // columns: elements between consecutive positions of a
};

#ifndef __METAL_VERSION__
static_assert(sizeof(SMNdimageFirParams) == 72, "SMNdimageFirParams layout changed: update fir_kernels.h and fir.metal together");
#endif

#endif // SM_NDIMAGE_FIR_KERNELS_H
