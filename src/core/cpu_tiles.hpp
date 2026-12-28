#pragma once
// Work sharing of the CPU stencil engines: lanes take blocks of rows by tiles
// of columns, and keep their workspaces from call to call.
#include "sm/detail/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

namespace sm::detail::cpu {

inline int tune(const char* name, int fallback) {
    const char* v = std::getenv(name);
    return v ? std::atoi(v) : fallback;
}

// Rows are read tile by tile, a pattern the hardware prefetchers lose at every tile's edge.
inline void prefetch(const void* p, size_t bytes, int kind = 2) noexcept {
    const char* line = static_cast<const char*>(p);
    if (kind == 0) for (size_t offset = 0; offset < bytes; offset += 128) __builtin_prefetch(line + offset, 0, 0);
    else if (kind == 1) for (size_t offset = 0; offset < bytes; offset += 128) __asm__("prfm pldl2strm, [%0]" : : "r"(line + offset));
    else if (kind == 2) for (size_t offset = 0; offset < bytes; offset += 128) __builtin_prefetch(line + offset, 0, 2);
    else if (kind == 3) for (size_t offset = 0; offset < bytes; offset += 128) __builtin_prefetch(line + offset, 0, 3);
}

// ---- lane workspaces --------------------------------------------------------
struct Arena {
    struct Free {
        void operator()(double* p) const noexcept { std::free(p); }
    };
    std::unique_ptr<double, Free> memory;
    size_t capacity = 0;  // doubles
};
// Kept between calls, up to this size: fresh memory costs a page fault per 16 KiB.
constexpr size_t largest_kept_workspace = size_t{1} << 20;
class ArenaPool {
public:
    static ArenaPool& shared();
    Arena take(size_t doubles);
    void give(Arena arena) noexcept;

private:
    ArenaPool() { idle_.reserve(parallel::max_lanes); }
    std::mutex mutex_;
    std::vector<Arena> idle_;
};
// One lane's workspace, carved into blocks that start on cache lines.
class Workspace {
public:
    explicit Workspace(size_t doubles) : arena_(ArenaPool::shared().take(doubles)), next_(arena_.memory.get()) {}
    ~Workspace() { ArenaPool::shared().give(std::move(arena_)); }
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    // The room carve(n) takes.
    static constexpr size_t room(size_t doubles) noexcept { return (doubles + 15) & ~size_t{15}; }
    double* carve(size_t doubles) noexcept {
        double* block = next_;
        next_ += room(doubles);
        return block;
    }

private:
    Arena arena_;
    double* next_;
};

// ---- the schedule -----------------------------------------------------------
struct Grid {
    uint64_t sections = 1, rows = 0;  // images, and the rows of each
    size_t tiles = 1;                 // tiles of columns
    int64_t columns = 0;              // elements per row
    int64_t overlap = 0;              // columns a block that starts inside a row computes again
};
// Every block reads the rows around it once more, so blocks should have many
// rows. An image of very wide rows is cut between tiles only. Otherwise lanes
// take runs of whole rows that shrink with what is left, and the last few per
// cent go in pieces: few rows by some of the tiles.
class Schedule {
public:
    struct Block {
        uint64_t begin = 0, end = 0;  // rows, counted through the sections
        size_t k0 = 0, k1 = 0;        // tiles
    };
    Schedule(const Grid& grid, unsigned lanes);
    bool next(Block& block) noexcept { return run(block) || piece(block); }

private:
    bool run(Block&) noexcept;
    bool piece(Block&) noexcept;

    const Grid grid_;
    const uint64_t total_;
    const unsigned lanes_;
    const int guide_ = tune("LF_GUIDE", 105);
    uint64_t least_ = 0, piece_rows_ = 0, split_ = 1, runs_end_ = 0, pieces_ = 0;
    std::atomic<uint64_t> next_row_{0}, next_piece_{0};
};

} // namespace sm::detail::cpu
