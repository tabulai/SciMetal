#ifndef SM_VOIGT_KERNELS_H
#define SM_VOIGT_KERNELS_H
#include "../kernels/sm_kernels.h"

// Compact inputs stay compact on the GPU. direct_mask marks full-size arrays;
// strided_mask marks inputs that need multidimensional broadcasting.
struct SMVoigtParams {
    sm_u32 count;
    sm_u32 ndim;
    sm_u32 direct_mask;
    sm_u32 strided_mask;
    sm_u32 extent[8];
    sm_u32 stride[3][8];
};
#ifndef __METAL_VERSION__
static_assert(sizeof(SMVoigtParams) == 144);
#endif
#endif
