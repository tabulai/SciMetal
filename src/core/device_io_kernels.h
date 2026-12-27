// device_io_kernels.h - kernel <-> host contract for moving inputs and outputs
// between their own dtype and the float32 the numerical kernels work in.
// Follows the rules in ../kernels/sm_kernels.h; change kernels and host together.
#ifndef SM_DEVICE_IO_KERNELS_H
#define SM_DEVICE_IO_KERNELS_H

#include "../kernels/sm_kernels.h"

// One thread converts this many consecutive elements; Grid::linear groups.
#define SM_IO_ELEMENTS_PER_THREAD 16u

// What the GPU found out about an input, reduced over all its scalars.
struct SMIoPeaks {
    sm_u32 finite;  // largest |x| among finite values: float32 bits, or the high word of float64 bits
    sm_u32 classes; // SM_IO_HAS_NAN | SM_IO_HAS_INF
};
#define SM_IO_HAS_NAN 1u
#define SM_IO_HAS_INF 2u

struct SMIoParams {
    sm_u64 elements;
    sm_u32 dense_safe; // stores: SciPy's dense-filter rule for unsigned types
    sm_u32 reserved;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(SMIoParams) == 16, "SMIoParams layout changed: update device_io_kernels.h and device_io.metal together");
#endif

#endif // SM_DEVICE_IO_KERNELS_H
