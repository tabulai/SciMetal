// Selection networks (src/ndimage/tile_network.hpp): the programs against
// sorting, and in Metal builds the kernels made from them against the CPU engine.
#include "ndimage/tile_network.hpp"
#include "sm_ndimage.h"
#if defined(SM_TEST_METAL)
#include "ndimage/tile_network_gpu.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            std::fprintf(stderr, "tile network test failed line %d: %s\n", __LINE__, #x);                              \
            std::abort();                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {

namespace tiles = sm::detail::ndimage::tiles;
using tiles::Program;
using tiles::Step;
using tiles::Window;

struct Random {
    uint64_t state;
    explicit Random(uint64_t seed) : state(0x9E3779B97F4A7C15ull * (seed + 1)) {}
    uint32_t below(uint32_t n) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return static_cast<uint32_t>((state >> 20) % n);
    }
};

Window box(uint32_t depth, uint32_t height, uint32_t width) {
    Window window;
    window.extent = {depth, height, width};
    for (uint32_t z = 0; z < depth; ++z)
        for (uint32_t y = 0; y < height; ++y)
            for (uint32_t x = 0; x < width; ++x)
                window.taps.push_back({static_cast<uint16_t>(z), static_cast<uint16_t>(y), static_cast<uint16_t>(x)});
    return window;
}

// Random subset of a box that still spans it.
Window ragged(uint32_t depth, uint32_t height, uint32_t width, Random& random) {
    Window window = box(depth, height, width), out;
    out.extent = window.extent;
    for (size_t i = 0; i < window.taps.size(); ++i)
        if (i == 0 || i + 1 == window.taps.size() || random.below(3)) out.taps.push_back(window.taps[i]);
    return out;
}

void check_program(const Program& program, const Window& window, uint32_t rank, Random& random) {
    const uint32_t points = program.box[0] * program.box[1] * program.box[2];
    uint32_t loads = 0, operations = 0;
    for (size_t i = 0; i < program.steps.size(); ++i) {
        const Step& step = program.steps[i];
        if (step.kind == Step::Load) {
            CHECK(step.a < points);
            ++loads;
        } else {
            CHECK(step.a < i && step.b < i);
            ++operations;
        }
    }
    CHECK(loads == program.loads && operations == program.operations);
    CHECK(program.outputs.size() == program.tile[0] * program.tile[1] * program.tile[2]);
    std::vector<int> in(points), value(program.steps.size()), sorted;
    for (int round = 0; round < 60; ++round) {
        const uint32_t range = round % 3 == 0 ? 2 : round % 3 == 1 ? 8 : 1u << 20;
        for (int& v : in) v = static_cast<int>(random.below(range));
        for (size_t i = 0; i < value.size(); ++i) {
            const Step& step = program.steps[i];
            value[i] = step.kind == Step::Load  ? in[step.a]
                       : step.kind == Step::Min ? std::min(value[step.a], value[step.b])
                                                : std::max(value[step.a], value[step.b]);
        }
        size_t output = 0;
        for (uint32_t z = 0; z < program.tile[0]; ++z)
            for (uint32_t y = 0; y < program.tile[1]; ++y)
                for (uint32_t x = 0; x < program.tile[2]; ++x) {
                    sorted.clear();
                    for (const auto& tap : window.taps)
                        sorted.push_back(in[((z + tap[0]) * program.box[1] + y + tap[1]) * program.box[2] + x + tap[2]]);
                    std::nth_element(sorted.begin(), sorted.begin() + rank, sorted.end());
                    CHECK(sorted[rank] == value[program.outputs[output++]]);
                }
    }
}

void test_stored_plans() {
    Random random(1);
    for (const tiles::StoredCheck& stored : tiles::check_stored_plans()) {
        const uint32_t last = static_cast<uint32_t>(stored.window.taps.size()) - 1;
        for (const uint32_t rank : {stored.rank, last - stored.rank}) { // the mirrored rank shares the plan
            const auto program = tiles::build(stored.window, rank, stored.tile, {});
            CHECK(program && program->operations == stored.operations);
            check_program(*program, stored.window, rank, random);
        }
        // It is for the tile a kernel of 32-bit values uses.
        CHECK(tiles::build_for_gpu(stored.window, stored.rank, true)->tile == stored.tile);
    }
}

void test_programs() {
    Random random(2);
    std::vector<Window> windows = {box(1, 1, 2), box(1, 1, 7), box(1, 6, 1),  box(5, 1, 1), box(1, 2, 2), box(1, 3, 5),
                                   box(1, 8, 2), box(3, 1, 3), box(2, 3, 1), box(2, 2, 2), box(3, 3, 3), box(1, 7, 6)};
    for (int i = 0; i < 6; ++i) windows.push_back(ragged(1, 2 + random.below(6), 2 + random.below(6), random));
    for (int i = 0; i < 4; ++i)
        windows.push_back(ragged(2 + random.below(2), 1 + random.below(3), 2 + random.below(2), random));
    for (const Window& window : windows) {
        const uint32_t size = static_cast<uint32_t>(window.taps.size());
        for (const uint32_t rank : {0u, size / 2, size * 2 / 3}) {
            const auto program = tiles::build_for_gpu(window, rank, rank != size / 2);
            CHECK(program);
            check_program(*program, window, rank, random);
        }
    }
    // Equal arguments give equal programs; what cannot be built gives none.
    const auto first = tiles::build_for_gpu(windows[5], 7, true), second = tiles::build_for_gpu(windows[5], 7, true);
    CHECK(first->operations == second->operations && first->outputs == second->outputs);
    CHECK(!tiles::build(windows[5], 15, {1, 2, 4}, {}));
    CHECK(!tiles::build_for_gpu(box(1, 40, 40), 800, true));
    CHECK(!tiles::build_for_gpu(box(1, 1, 1100), 0, true));
}

#if defined(SM_TEST_METAL)

sm_context* ctx = nullptr;

struct Case {
    std::vector<uint64_t> shape;
    std::vector<uint32_t> window;
    std::vector<uint8_t> footprint; // empty: all of the window
    uint32_t rank, dtype, out_dtype, mode;
    std::vector<int64_t> origins;
    double cval;
};

std::vector<uint8_t> run(const Case& c, const void* data, uint32_t dtype, uint32_t execution) {
    sm_array array{};
    array.struct_size = sizeof(array);
    array.abi_version = SM_ARRAY_ABI_VERSION;
    array.dtype = dtype;
    array.ndim = static_cast<uint32_t>(c.shape.size());
    array.data = data;
    sm_ndimage_rank_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = SM_NDIMAGE_ABI_VERSION;
    options.rank = c.rank;
    options.mode = c.mode;
    options.out_dtype = c.out_dtype;
    options.cval = c.cval;
    options.footprint = c.footprint.empty() ? nullptr : c.footprint.data();
    uint64_t elements = 1;
    for (size_t d = 0; d < c.shape.size(); ++d) {
        array.shape[d] = c.shape[d];
        options.fshape[d] = c.window[d];
        options.origins[d] = c.origins.empty() ? 0 : c.origins[d];
        elements *= c.shape[d];
    }
    sm_route_options route{};
    route.struct_size = sizeof(route);
    route.abi_version = SM_ARRAY_ABI_VERSION;
    route.execution = execution;
    route.precision = SM_PRECISION_FAST;
    sm_array_result result{};
    CHECK(sm_ndimage_rank_filter(ctx, &array, &options, &route, &result, nullptr) == SM_OK);
    const uint32_t out = c.out_dtype ? c.out_dtype : dtype;
    const uint64_t width = out == SM_FLOAT64 ? 8 : out == SM_FLOAT32 || out == SM_INT32 ? 4 : out == SM_INT16 ? 2 : 1;
    sm_buffer_view view{};
    view.struct_size = sizeof(view);
    view.abi_version = SM_BUFFER_ABI_VERSION;
    CHECK(sm_buffer_export(result.buffer, &view) == SM_OK);
    const uint8_t* const bytes = static_cast<const uint8_t*>(view.host_base) + view.byte_offset;
    std::vector<uint8_t> copy(bytes, bytes + elements * width);
    sm_buffer_release(result.buffer);
    return copy;
}

// The kernels must give the CPU engine's bytes. `special` replaces a sample; a
// NaN makes the call go back to the general kernels.
void compare(const Case& c, bool served, double special = 0.0) {
    uint64_t elements = 1;
    for (uint64_t n : c.shape) elements *= n;
    Random random(elements + c.rank);
    std::vector<uint8_t> bytes(elements), gpu, cpu;
    std::vector<int16_t> shorts(elements);
    std::vector<float> singles(elements);
    std::vector<double> doubles(elements);
    for (uint64_t i = 0; i < elements; ++i) {
        bytes[i] = static_cast<uint8_t>(random.below(256));
        shorts[i] = static_cast<int16_t>(random.below(65536) - 32768);
        singles[i] = static_cast<float>(static_cast<int>(random.below(2001)) - 1000) * 0.125f + 0.0f;
        doubles[i] = singles[i];
    }
    if (special != 0.0) singles[elements / 2] = static_cast<float>(special);
    const void* data = c.dtype == SM_FLOAT32   ? static_cast<const void*>(singles.data())
                       : c.dtype == SM_FLOAT64 ? static_cast<const void*>(doubles.data())
                       : c.dtype == SM_INT16   ? static_cast<const void*>(shorts.data())
                                               : static_cast<const void*>(bytes.data());
    const uint64_t before = sm::detail::ndimage::network_calls_served();
    gpu = run(c, data, c.dtype, SM_EXECUTION_GPU);
    CHECK(sm::detail::ndimage::network_calls_served() - before == (served ? 1u : 0u));
    cpu = run(c, data, c.dtype, SM_EXECUTION_CPU);
    CHECK(gpu == cpu || std::isnan(special)); // the engines order NaN differently
}

void test_kernels() {
    const std::vector<uint8_t> disc5 = {0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0};
    for (const uint32_t mode : {SM_NDIMAGE_NEAREST, SM_NDIMAGE_WRAP, SM_NDIMAGE_REFLECT, SM_NDIMAGE_MIRROR, SM_NDIMAGE_CONSTANT}) {
        compare({{37, 41}, {3, 3}, {}, 4, SM_FLOAT32, 0, mode, {}, 0.375}, true);
        compare({{2, 4}, {3, 3}, {}, 3, SM_FLOAT32, 0, mode, {1, -1}, -2.5}, true); // a single tile
        compare({{2, 4}, {3, 3}, {}, 4, SM_FLOAT32, 0, mode, {1, -1}, -2.5}, false); // medians of short rows have a kernel of their own
        compare({{40, 33}, {5, 5}, disc5, 12, SM_FLOAT32, 0, mode, {-2, 2}, 0.5}, true);
        compare({{9, 10, 11}, {3, 3, 3}, {}, 13, SM_FLOAT32, 0, mode, {0, 1, 0}, 1.5}, true);
        compare({{50, 23}, {3, 3}, {}, 4, SM_UINT8, 0, mode, {}, 17}, true);
    }
    compare({{64, 65}, {5, 5}, {}, 6, SM_FLOAT64, 0, SM_NDIMAGE_REFLECT, {}, 0}, true);
    compare({{31, 70}, {3, 3}, {}, 4, SM_INT16, 0, SM_NDIMAGE_CONSTANT, {}, -300}, true);
    compare({{31, 70}, {3, 3}, {}, 4, SM_INT16, SM_FLOAT32, SM_NDIMAGE_MIRROR, {}, 0}, true);
    compare({{31, 70}, {3, 3}, {}, 4, SM_UINT8, SM_INT32, SM_NDIMAGE_MIRROR, {}, 0}, true);
    // Banded loading: the tiles of a band start before the input is complete.
    compare({{2049, 2053}, {3, 3}, {}, 4, SM_FLOAT32, 0, SM_NDIMAGE_WRAP, {}, 0}, true);
    // An array narrower than a tile, and values left to the general kernels.
    compare({{37, 3}, {3, 3}, {}, 4, SM_FLOAT32, 0, SM_NDIMAGE_REFLECT, {}, 0}, false);
    compare({{37, 41}, {3, 3}, {}, 4, SM_FLOAT32, 0, SM_NDIMAGE_REFLECT, {}, 0}, false, std::nan(""));
    compare({{37, 41}, {3, 3}, {}, 4, SM_FLOAT32, 0, SM_NDIMAGE_REFLECT, {}, 0}, true, HUGE_VAL);
}

#endif

} // namespace

int main() {
    test_stored_plans();
    test_programs();
#if defined(SM_TEST_METAL)
    setenv("SCIMETAL_RANK_NETWORKS", "2", 1); // wait for the kernels, whatever the size
    sm_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = SM_RUNTIME_ABI_VERSION;
    options.storage_kind = SM_BUFFER_METAL;
    options.flags = SM_CONTEXT_POISON_UNWRITTEN;
    options.memory_limit_bytes = uint64_t{2} << 30;
    CHECK(sm_context_create(&options, &ctx) == SM_OK);
    test_kernels();
    sm_context_release(ctx);
#endif
    std::printf("tile network tests passed\n");
    return 0;
}
