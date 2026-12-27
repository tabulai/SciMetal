// minmax_tiles_kernels.h - kernel <-> host contract of the tiled min/max kernels
// (rectangular minimum and maximum filters and grey morphology).
// Follows the rules in ../kernels/sm_kernels.h; change kernels and host together.
#ifndef SM_NDIMAGE_MINMAX_TILES_KERNELS_H
#define SM_NDIMAGE_MINMAX_TILES_KERNELS_H

#include "../kernels/sm_kernels.h"

// sm_ndimage_minmax_{f32,u8,i8,u16,i16,u32,i32}_{N}x{C}: sliding minimum and/or
// maximum over size_y rows by size_x columns of a slices x height x width
// view, both axes in one dispatch. The columns of a window can be `stride_x`
// elements apart: the pixels of an image with interleaved channels.
//
// Every SIMD group holds N output rows by 32 * C columns in registers, lane l
// standing for columns l, l + 32, ... It first folds the rows of each column
// (the size_y - N + 1 rows all N windows share are read and folded once), then
// widens the horizontal window by doubling: v[x] = pick(v[x], v[x + 1]), then
// + 2, + 4, ..., and one overlapping step to size_x, each a SIMD rotation. The
// first 32 * C - (size_x - 1) * stride_x columns are then complete and stored.
//
// The result is what two 1-D passes give, rows first: a window whose first
// element is NaN gives that NaN and other NaNs are ignored, and among equal
// values (-0.0 and 0.0) the first in window order is kept.
//
// Grid: x = tile column (out_columns apart), y = run of `groups_high` SIMD
// groups stacked along the rows, z = slice. A threadgroup is 32 * groups_high
// threads, and SIMD groups must have 32 lanes.
// Bindings: 1 source, 2 and 3 operands of the combine step, 4 destination.
//
// Function constants: 0 which extremum, 1 combine step, 2 store in 64 bits
// (float64 from f32, int64 and uint64 from i32 and u32), 3 whether positions
// off the array read `cval`, 4 whether stride_x is not 1.
#define SM_NDIMAGE_TILES_MIN 0u
#define SM_NDIMAGE_TILES_MAX 1u
#define SM_NDIMAGE_TILES_BOTH 2u

// What is stored at each element, from the window's extremum v (or minimum lo
// and maximum hi) and the operands a and b at that element. Integers wrap
// around in the type of the destination.
#define SM_NDIMAGE_TILES_STORE 0u          // v
#define SM_NDIMAGE_TILES_V_MINUS_A 1u      // v - a
#define SM_NDIMAGE_TILES_A_MINUS_V 2u      // a - v
#define SM_NDIMAGE_TILES_LAPLACE 3u        // ((a + v) - b) - b
#define SM_NDIMAGE_TILES_RANGE 4u          // hi - lo
#define SM_NDIMAGE_TILES_RANGE_LAPLACE 5u  // ((hi + lo) - a) - a

struct SMNdimageTilesParams {
    sm_u32 width, height;             // elements per row, rows per slice
    sm_u32 size_x, size_y;            // windows, 1 where an axis is not filtered
    sm_u32 before_x, before_y;        // window elements before the output position
    sm_u32 mode_x, mode_y;            // sm_ndimage_mode
    float cval;                       // float32 sources
    sm_i32 integer_cval;              // integer sources (the bits of a uint32)
    sm_u32 out_columns;               // columns one SIMD group completes
    sm_u32 groups_high;               // SIMD groups per threadgroup
    sm_u32 first_row, end_row;        // rows of each slice to write
    sm_u32 first_column, end_column;  // and columns
    sm_u32 first_slice;               // grid z = 0 stands for this slice
    sm_u32 stride_x;                  // elements between neighbours in a row window
    sm_u32 stride_reciprocal;         // 2^32 / stride_x rounded up: mulhi(u, .) is u / stride_x
    sm_u32 pixels;                    // width / stride_x
};

#ifndef __METAL_VERSION__
static_assert(sizeof(SMNdimageTilesParams) == 80,
              "SMNdimageTilesParams layout changed: update minmax_tiles_kernels.h and the kernels together");
#endif

#endif // SM_NDIMAGE_MINMAX_TILES_KERNELS_H
