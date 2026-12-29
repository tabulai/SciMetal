#pragma once
// The Metal source of a selection network: tile_network_gpu.cpp compiles and
// runs it. The kernel reads an input that already extends beyond the array's
// edges (extended_input.hpp) and is straight-line code: a few loads per output,
// then min and max. Values are compared as integers: float32 bits become keys
// whose signed order is the order of the numbers, NaNs last, so the kernel
// contains no floating-point arithmetic at all.
#include "tile_network.hpp"

#include <cstdint>
#include <string>

namespace sm::detail::ndimage::tiles {

enum class Value : uint8_t { Float32, Float64, Int8, UInt8, Int16, UInt16 };
enum class Store : uint8_t { Native, Float32, Float64, Int32, UInt32 };

struct Params { // mirrored in the kernel text; three axes, slowest first
    uint32_t dims[3];  // outputs
    uint32_t tiles[3]; // tiles to run
    int32_t first[3];  // the first tile's output
    int32_t last[3];   // the array's last tile: tiles beyond it move back onto it
    int32_t row;       // the input's strides
    int32_t plane;
    int32_t base;      // where the window of output (0, 0, 0) begins, or would begin
    uint32_t negative_zero; // whether the input may contain -0
};
static_assert(sizeof(Params) == 64);

// Kernel `filter`. Buffers: 0 Params, 1 the input, 2 the output, 3 a word set
// to 1 when -0 occurs in a tile with a zero result.
// When `native_float` is true (for Value::Float32 on finite inputs), emits a
// pure native-float kernel without key()/bits() conversion or zero-sign scan.
std::string kernel_source(const Program&, Value, Store, bool native_float = false,
                          const Window* window = nullptr, uint32_t rank = 0);

} // namespace sm::detail::ndimage::tiles
