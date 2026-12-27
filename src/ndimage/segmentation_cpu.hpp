#pragma once
// CPU engines for 2-D byte masks (zero is background), one lane per performance core. Exactly SciPy's results.
#include "sm/detail/storage.hpp"

#include <cstdint>

namespace sm::detail::ndimage {

// Whether the engines below exist on this processor and take this shape.
bool cpu_can_measure(uint64_t height, uint64_t width);
bool cpu_can_label(uint64_t height, uint64_t width);

// Whether cpu_label is likely to finish before the GPU would. cpu_distance_transform always is.
bool cpu_labels_faster(uint64_t height, uint64_t width);

// Euclidean distance of every pixel to the nearest background pixel.
void cpu_distance_transform(sm_context*, const uint8_t* mask, uint32_t height, uint32_t width, double* out);

// Four-connected components, numbered from 1 by their first pixel in row-major order. Returns their number.
uint32_t cpu_label(sm_context*, const uint8_t* mask, uint32_t height, uint32_t width, uint32_t* out);

} // namespace sm::detail::ndimage
