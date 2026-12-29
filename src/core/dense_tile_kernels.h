// dense_tile_kernels.h - kernel <-> host contract of the tiled dense
// correlation (dense_tile.metal, dense_tile_gpu.cpp).
// Follows the rules in ../kernels/sm_kernels.h; change kernels and host together.
#ifndef SM_DENSE_TILE_KERNELS_H
#define SM_DENSE_TILE_KERNELS_H

#include "../kernels/sm_kernels.h"

// Element types in device memory: function constants 0 (source) and 1
// (destination). Sources are F32 or one of the 8/16-bit integers. Function
// constant 2 says whether the taps are a list (some of the window is missing).
#define SM_TILE_F32 0u
#define SM_TILE_F64 1u
#define SM_TILE_U8 2u
#define SM_TILE_I8 3u
#define SM_TILE_U16 4u
#define SM_TILE_I16 5u
#define SM_TILE_U32 6u
#define SM_TILE_I32 7u
#define SM_TILE_TYPES 8u

// Threadgroup memory of the two kernel sizes, in float4s (8 and 16 KiB).
#define SM_TILE_SMALL 512u
#define SM_TILE_LARGE 1024u

// Function constants 3 and 4 of sm_dense_block: the rows and columns of its
// window, each at most SM_BLOCK_MAX. Threadgroups of 32 x 8 threads.
#define SM_BLOCK_MAX 15
#define SM_BLOCK_GROUP_X 32u
#define SM_BLOCK_GROUP_Y 8u

// A run of consecutive window rows within one window plane. A threadgroup
// loads the input under one chunk at a time, so windows of any size fit.
// `plane` and `row` are the input position of the run's first row at output
// (0, 0); its taps start at `begin` and end where the next chunk's begin.
struct SMDenseTileChunk {
    sm_i32 plane;
    sm_i32 row;
    sm_u32 rows;
    sm_u32 begin;
};

// One tap of a list: its place in the threadgroup tile, relative to the
// output element's own place there, in floats.
struct SMDenseTileTap {
    sm_u32 offset;
    float weight;
};

struct SMDenseTileParams {
    sm_u32 out_shape[3]; // planes, rows, columns
    sm_u32 in_shape[3];
    sm_u32 mode[3];
    sm_i32 column;       // input column under the window's first column at output column 0
    sm_u32 columns;      // window columns
    sm_u32 tile_rows;    // output rows per threadgroup
    sm_u32 tile_vectors; // output columns per threadgroup / 4
    sm_u32 pitch;        // float4s per row of the threadgroup tile
    sm_u32 chunks;
    sm_u32 first_plane;  // of this dispatch
    sm_u32 first_row;    // of this dispatch
    sm_u32 channels;     // a pixel is this many columns wide
    float cval;
    sm_u32 reserved;
};

// Strict bit-exact 2-D dense correlation kernels (Engine A DF + zero-sync FP64 fixup, Engine B exact FP64).
#define SM_DENSE_STRICT_MAX_FIXUPS 262144u

struct SMDenseStrictDFTap {
    sm_i32 dy;
    sm_i32 dx;
    float w_hi;
    float w_lo;
};

struct SMDenseStrictW64Tap {
    sm_i32 coord_y;
    sm_i32 coord_x;
    sm_u32 mh;
    sm_u32 ml;
    sm_i32 exp;
    sm_u32 sign;
    sm_u32 pad0;
    sm_u32 pad1;
};

struct SMDenseStrictFixupHeader {
    sm_u32 count;
    sm_u32 overflow;
    sm_u32 pad0;
    sm_u32 pad1;
};

struct SMDenseStrictParams {
    sm_u32 out_h;
    sm_u32 out_w;
    sm_u32 in_h;
    sm_u32 in_w;
    sm_u32 mode_y;
    sm_u32 mode_x;
    sm_u32 first_row;
    sm_u32 end_row;
    sm_u32 win_h;
    sm_u32 win_w;
    sm_i32 start_y;
    sm_i32 start_x;
    sm_u32 num_taps;
    sm_u32 max_fixups;
    float cval_hi;
    float cval_lo;
    float norm;
    float slack_coeff;
    float slack_floor;
    float cval_mag;
    sm_u32 cval_bits[2];
    sm_u32 pad0;
    sm_u32 pad1;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(SMDenseTileChunk) == 16, "SMDenseTileChunk layout changed: update dense_tile.metal with it");
static_assert(sizeof(SMDenseTileTap) == 8, "SMDenseTileTap layout changed: update dense_tile.metal with it");
static_assert(sizeof(SMDenseTileParams) == 80, "SMDenseTileParams layout changed: update dense_tile.metal with it");
static_assert(sizeof(SMDenseStrictDFTap) == 16, "SMDenseStrictDFTap size mismatch");
static_assert(sizeof(SMDenseStrictW64Tap) == 32, "SMDenseStrictW64Tap size mismatch");
static_assert(sizeof(SMDenseStrictFixupHeader) == 16, "SMDenseStrictFixupHeader size mismatch");
static_assert(sizeof(SMDenseStrictParams) == 96, "SMDenseStrictParams size mismatch");
#endif

#endif // SM_DENSE_TILE_KERNELS_H
