// Work sharing of the CPU stencil engines: a schedule hands out every tile of
// every row exactly once, whatever the grid and the number of lanes, and
// workspaces that are in use at the same time do not overlap.
#include "core/cpu_tiles.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

namespace {
using namespace sm::detail;

void check_cover(const cpu::Grid& grid, unsigned lanes) {
    const uint64_t rows = grid.rows * grid.sections;
    std::vector<std::atomic<uint8_t>> visits(rows * grid.tiles);
    cpu::Schedule schedule(grid, lanes);
    parallel::run_lanes(lanes, [&](unsigned) {
        for (cpu::Schedule::Block block; schedule.next(block);) {
            CHECK(block.begin < block.end && block.end <= rows);
            CHECK(block.k0 < block.k1 && block.k1 <= grid.tiles);
            for (uint64_t row = block.begin; row < block.end; ++row)
                for (size_t k = block.k0; k < block.k1; ++k)
                    visits[row * grid.tiles + k].fetch_add(1, std::memory_order_relaxed);
        }
    });
    for (const auto& count : visits) CHECK(count.load() == 1);
}

void random_grids(int count) {
    std::minstd_rand random(1);
    const auto up_to = [&](uint64_t most) {  // small numbers as often as large ones
        const uint64_t scale = uint64_t{1} << random() % 12;
        return 1 + random() % std::min(most, scale);
    };
    for (int i = 0; i < count; ++i) {
        cpu::Grid grid;
        grid.sections = up_to(40);
        grid.rows = up_to(4000 / grid.sections);
        grid.tiles = static_cast<size_t>(up_to(300));
        grid.columns = static_cast<int64_t>(grid.tiles * up_to(2048));
        grid.overlap = random() % 2 ? static_cast<int64_t>(up_to(200)) : 0;
        grid.operations = up_to(200);
        grid.neighbours = random() % 2;
        check_cover(grid, 1 + random() % 17);
    }
}

void fill_and_check(unsigned lane, int count) {
    std::minstd_rand random(lane + 1);
    for (int i = 0; i < count; ++i) {
        const size_t a = 1 + random() % 5000, b = 1 + random() % 300, c = 1 + random() % 20000;
        cpu::Workspace own(cpu::Workspace::room(a) + cpu::Workspace::room(b));
        cpu::Workspace nested(cpu::Workspace::room(b));  // while the first is in use
        cpu::Workspace shared(cpu::Workspace::room(c), cpu::Workspace::Of::call);
        double* const blocks[] = {own.carve(a), own.carve(b), nested.carve(b), shared.carve(c)};
        const size_t sizes[] = {a, b, b, c};
        for (size_t k = 0; k < 4; ++k) {
            CHECK(reinterpret_cast<uintptr_t>(blocks[k]) % 128 == 0);
            std::fill_n(blocks[k], sizes[k], lane * 10.0 + static_cast<double>(k));
        }
        for (size_t k = 0; k < 4; ++k)
            for (size_t j = 0; j < sizes[k]; ++j) CHECK(blocks[k][j] == lane * 10.0 + static_cast<double>(k));
    }
}
} // namespace

int main() {
    // One row, one column, fewer rows than lanes, many small images.
    for (unsigned lanes : {1u, 2u, 7u, 16u})
        for (cpu::Grid grid : {cpu::Grid{1, 1, 1, 8, 0, 9, true}, cpu::Grid{1, 1, 256, 1 << 20, 0, 9, false},
                               cpu::Grid{1, 1, 256, 1 << 20, 40, 9, true}, cpu::Grid{1, 5, 64, 1 << 17, 12, 50, true},
                               cpu::Grid{3000, 1, 1, 16, 0, 9, true}, cpu::Grid{1000, 7, 2, 128, 12, 9, true},
                               cpu::Grid{1, 100000, 1, 8, 0, 1, false}})
            check_cover(grid, lanes);
    random_grids(1500);
    std::vector<std::thread> threads;
    for (unsigned lane = 0; lane < 6; ++lane) threads.emplace_back(fill_and_check, lane, 150);
    for (std::thread& thread : threads) thread.join();
    std::puts("cpu tiles ok");
}
