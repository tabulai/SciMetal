// fused_conv_kernels.h - kernel <-> host contract of the fused FFT convolution.
// Rules as in ../kernels/sm_kernels.h: fixed-width fields, every struct a
// multiple of 8 bytes; host static_asserts check sizes.
#ifndef SM_FUSED_CONV_KERNELS_H
#define SM_FUSED_CONV_KERNELS_H

#include "../kernels/sm_kernels.h"

// Every threadgroup transforms 4096 complex points with 256 threads of 16
// points: W = 1 << LOG_W interleaved transforms of 4096 >> LOG_W points.
#define SM_FCONV_POINTS 4096u
#define SM_FCONV_THREADS 256u
#define SM_FCONV_MAX_LOG_W 4u

// Function constants.
#define SM_FCONV_FC_LOG_W 0      // uint: log2 of the transforms per threadgroup
#define SM_FCONV_FC_COMPLEX 1    // bool: complex samples (else real)
#define SM_FCONV_FC_WIDEN 2      // bool: store float64 results
#define SM_FCONV_FC_TILE_ROWS 3  // uint: log2 rows per spectrum tile
#define SM_FCONV_FC_TILE_COLS 4  // uint: log2 columns per spectrum tile
#define SM_FCONV_FC_KERNEL 5     // uint: SM_FCONV_KERNEL_*, where the second factor's spectrum comes from
#define SM_FCONV_FC_FOLD 6       // uint: columns of 4096 times 1, 2 or 4 points, as so many interleaved transforms
#define SM_FCONV_FC_SHORT_IN 7   // bool: no input sample lies beyond the first half of a real block
#define SM_FCONV_FC_INSIDE 8     // bool: every point a threadgroup loads exists (no zero padding)
#define SM_FCONV_FC_PIECES 9     // bool: with FOLD, columns hold values beyond the first 4096 (at most 8192)
#define SM_FCONV_FC_LONG_ROWS 10 // bool: rows of 8192 points, as two interleaved transforms

#define SM_FCONV_KERNEL_TRANSFORM 0u // transform in2's columns in the same threadgroup
#define SM_FCONV_KERNEL_STORED 1u    // read the spectrum that a SPECTRUM pass stored
#define SM_FCONV_KERNEL_SPECTRUM 2u  // only transform in2 and store its spectrum

#define SM_FCONV_REVERSE_ROWS 1u
#define SM_FCONV_REVERSE_COLS 2u

// Layout of the twiddle buffer, in complex values. All tables but INNER hold,
// per butterfly j < 256 of a 4096-point transform, W^(j (a + shift)) for
// a = 0..3 and W^(4 j b) for b = 1..3 (W = exp(-2 pi i / 4096)), INNER the same
// for the 16 butterflies of a 256-point transform without shift. Those after it
// serve transforms of more than 4096 points only.
#define SM_FCONV_TABLE_PLAIN 0u      // shift 0: cyclic
#define SM_FCONV_TABLE_REAL 2048u    // shift -1/4: real samples, right-angle convolution
#define SM_FCONV_TABLE_ODD 4096u     // shift 1/2: odd bins of a transform twice as long
#define SM_FCONV_TABLE_INNER 6144u
#define SM_FCONV_TABLE_BASIC_VALUES 6272u
#define SM_FCONV_TABLE_QUARTER 6272u   // shift 1/4: bins 4 k + 1 of a transform four times as long
#define SM_FCONV_TABLE_REAL_EVEN 8320u // shift -1/8: real samples, even bins of a transform twice as long
#define SM_FCONV_TABLE_REAL_ODD 10368u // shift 3/8: the odd ones
#define SM_FCONV_TABLE_VALUES 12416u

// exp(-2 pi i e / 2^24) = low[e & 4095] * high[e >> 12].
#define SM_FCONV_ROOT_LOG 24u
#define SM_FCONV_ROOT_VALUES 8192u

// Overlap-save over one long axis: one threadgroup reads, filters and writes W blocks.
struct SMFusedLineParams {
    float edge_in[32];  // exp(-2 pi i shift q / 16), q = 0..15, as re, im
    float edge_out[32]; // the same times the result's scale; applied conjugated
    sm_i32 first;       // input index of block 0's first sample (may be negative)
    sm_i32 step;        // distance between blocks: the valid samples of each
    sm_i32 lead;        // invalid samples at the start of a block (kernel length - 1)
    sm_i32 in_count;
    sm_i32 out_count;
    sm_u32 first_block; // first block of this dispatch
    sm_u32 reverse;     // SPECTRUM: reverse the input; otherwise: reverse the output
    sm_u32 reserved;
};

// Rows of a plane: real or complex samples to spectrum tiles and back.
struct SMFusedRowsParams {
    float edge[32];
    float edge_odd[32]; // LONG_ROWS: forward the same for the odd bins; inverse exp(-2 pi i (256 q + shift) / 8192)
    sm_i32 first;       // column (of the samples) of block 0's first sample
    sm_i32 step;
    sm_i32 lead;
    sm_i32 rows;        // rows of samples
    sm_i32 cols;        // samples per row
    sm_i32 first_row;   // inverse: the full-length row that holds sample row 0 (FOLD only)
    sm_u32 first_group; // first group of rows of this dispatch
    sm_u32 tile_stride; // complex values between rows of tiles
    sm_u32 fold_offset; // complex values between the interleaved transforms' results
    sm_u32 reverse;
};

// Columns of a plane's spectrum: forward transform, product, inverse transform.
struct SMFusedColsParams {
    float edge_fold[3][32]; // exp(-2 pi i s q / 16) for the shifts s = 1/4, 1/2 and -1/4 of the bins
    sm_i32 first;       // row of block 0's first sample
    sm_i32 step;
    sm_i32 lead;
    sm_i32 rows1;       // rows present in the first spectrum
    sm_i32 rows2;       // rows present in the second one
    sm_i32 out_rows;
    sm_u32 tile_stride1;
    sm_u32 tile_stride2;
    sm_u32 tile_stride_out;
    sm_u32 fold_offset;
    sm_u32 kernel_groups; // threadgroups of columns in the second spectrum
    sm_u32 first_block;   // first block of this dispatch
};

// One long axis too long for a threadgroup: `slots` columns of `length` points.
struct SMFusedSplitParams {
    float edge[32];
    sm_i32 first;       // sample index of the block's first point (inverse: minus the crop)
    sm_i32 count;       // samples of the array
    sm_u32 length;      // points per row between the two transforms
    sm_u32 stride;      // complex values between rows
    sm_u32 block;       // points per block: a real block holds twice as many samples
    sm_u32 root_scale;  // exponent units per n1 (4 k2 + shift4)
    sm_u32 rows;
    sm_u32 reverse;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(SMFusedLineParams) == 288, "SMFusedLineParams layout changed: update the kernels too");
static_assert(sizeof(SMFusedRowsParams) == 296, "SMFusedRowsParams layout changed: update the kernels too");
static_assert(sizeof(SMFusedColsParams) == 432, "SMFusedColsParams layout changed: update the kernels too");
static_assert(sizeof(SMFusedSplitParams) == 160, "SMFusedSplitParams layout changed: update the kernels too");
#endif

#endif // SM_FUSED_CONV_KERNELS_H
