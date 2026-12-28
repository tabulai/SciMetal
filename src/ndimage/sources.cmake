# scipy.ndimage: separable, dense, composite, morphology, and rank filters.
list(APPEND SM_FAMILY_SOURCES
  src/ndimage/filters.cpp src/ndimage/filters_cpu.cpp
  src/ndimage/morphology.cpp src/ndimage/morphology_cpu.cpp
  src/ndimage/rank_network.cpp src/ndimage/rank_simd.cpp src/ndimage/rank_sliding.cpp src/ndimage/minmax_simd.cpp src/ndimage/minmax_exact.cpp src/ndimage/dense_simd.cpp
  src/core/worker_team.cpp)
list(APPEND SM_FAMILY_GPU_SOURCES src/ndimage/filters_gpu.cpp src/ndimage/morphology_gpu.cpp)
list(APPEND SM_METAL_SOURCES src/ndimage/ndimage_filters.metal src/ndimage/morphology_kernels.metal)
list(APPEND SM_METAL_INCLUDE_DIRS src/ndimage)
list(APPEND SM_FAMILY_SOURCES src/ndimage/segmentation.cpp)
list(APPEND SM_METAL_SOURCES src/ndimage/segmentation.metal)
