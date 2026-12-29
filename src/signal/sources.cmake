# scipy.signal: N-D convolution and correlation (direct + GPU FFT/OA).
list(APPEND SM_FAMILY_SOURCES src/signal/convolve.cpp src/signal/fir_cpu.cpp src/signal/fused_conv.cpp src/signal/fused_conv_cpu.cpp
     src/signal/freqz_sos.cpp src/signal/sos_sweep.cpp src/signal/savgol.cpp src/signal/savgol_lines.cpp)
# Reproduce NumPy's and SciPy's sequences of rounded operations.
set_property(SOURCE src/signal/sos_sweep.cpp src/signal/savgol_lines.cpp APPEND PROPERTY COMPILE_OPTIONS -fno-fast-math -ffp-contract=off)
list(APPEND SM_FAMILY_GPU_SOURCES src/signal/fft_conv_gpu.cpp src/signal/fused_conv_gpu.cpp)
list(APPEND SM_METAL_SOURCES src/signal/signal_kernels.metal src/signal/fused_conv.metal)
list(APPEND SM_METAL_INCLUDE_DIRS src/signal)
