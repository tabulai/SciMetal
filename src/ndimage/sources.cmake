# scipy.ndimage: separable, dense, composite, morphology, and rank filters.
list(APPEND SM_FAMILY_SOURCES
  src/ndimage/filters.cpp src/ndimage/filters_cpu.cpp
  src/ndimage/morphology.cpp src/ndimage/morphology_cpu.cpp
  src/ndimage/rank_network.cpp src/ndimage/rank_simd.cpp src/ndimage/rank_sliding.cpp src/ndimage/minmax_simd.cpp src/ndimage/minmax_exact.cpp src/ndimage/dense_simd.cpp)
list(APPEND SM_FAMILY_GPU_SOURCES src/ndimage/filters_gpu.cpp src/ndimage/morphology_gpu.cpp)
list(APPEND SM_FAMILY_GPU_SOURCES src/ndimage/minmax_tiles.cpp src/ndimage/order_times.cpp
  src/ndimage/linear_times.cpp)
list(APPEND SM_METAL_SOURCES src/ndimage/minmax_tiles.metal)
list(APPEND SM_METAL_SOURCES src/ndimage/ndimage_filters.metal src/ndimage/morphology_kernels.metal)
list(APPEND SM_METAL_INCLUDE_DIRS src/ndimage)
list(APPEND SM_FAMILY_SOURCES src/ndimage/segmentation.cpp src/ndimage/distance_cpu.cpp src/ndimage/label_cpu.cpp)
list(APPEND SM_METAL_SOURCES src/ndimage/segmentation.metal)
list(APPEND SM_FAMILY_SOURCES src/ndimage/extended_input.cpp src/ndimage/tile_network.cpp)
list(APPEND SM_FAMILY_GPU_SOURCES src/ndimage/tile_network_metal.cpp src/ndimage/tile_network_gpu.cpp)
list(APPEND SM_FAMILY_SOURCES src/ndimage/filters_cpu_fused.cpp src/ndimage/filters_cpu_uniform.cpp)
# The rounded operations of the filter kernels are SciPy's, in SciPy's order.
set_property(SOURCE src/ndimage/filters_cpu_fused.cpp src/ndimage/filters_cpu_uniform.cpp APPEND PROPERTY COMPILE_OPTIONS
    -fno-fast-math -ffp-contract=off)
list(APPEND SM_FAMILY_GPU_SOURCES src/ndimage/filters_gpu_fir.cpp)
list(APPEND SM_METAL_SOURCES src/ndimage/fir.metal)
list(APPEND SM_FAMILY_SOURCES src/ndimage/fir_program.cpp src/ndimage/filters_cpu_fir.cpp)
