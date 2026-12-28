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
#include <new>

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

// Output bytes from which stores go around the caches. Lanes would only push
// each other's lines out of them, and whoever reads the result next finds it
// sooner in the system cache than dirty in another cluster's.
constexpr uint64_t least_streamed = uint64_t{1} << 20;

// ---- workspaces ----------------------------------------------------------------
// Memory for one call, carved into blocks that start on cache lines, and kept
// for the next: fresh pages cost a fault each. A lane's stays with its thread,
// in the caches next to it, and no lane waits for another to get one. What the
// calling thread takes for all lanes together comes from a pool.
struct Arena {
    struct Free {
        void operator()(double* p) const noexcept { std::free(p); }
    };
    std::unique_ptr<double, Free> memory;
    size_t capacity = 0;  // doubles
};
class Workspace {
public:
    enum class Of { lane, call };
    explicit Workspace(size_t doubles, Of of = Of::lane) : of_(of), arena_(take(doubles, of)), next_(arena_.memory.get()) {}
    ~Workspace() { give(std::move(arena_), of_); }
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
    static Arena take(size_t doubles, Of of);
    static void give(Arena arena, Of of) noexcept;

    const Of of_;
    Arena arena_;
    double* next_;
};

// ---- the schedule -----------------------------------------------------------
struct Grid {
    uint64_t sections = 1, rows = 0;  // images, and the rows of each
    size_t tiles = 1;                 // tiles of columns
    int64_t columns = 0;              // elements per row
    int64_t overlap = 0;              // columns a block that starts inside a row computes again
    uint64_t operations = 1;          // per element, for blocks that are worth a lane's while
    bool neighbours = true;           // blocks read the rows around their own
};
// Every block reads the rows around it once more, so blocks should have many
// rows: lanes take runs of whole rows that shrink with what is left, and the
// last few per cent go in pieces, few rows by some of the tiles. Where rows are
// few but long everything goes in such pieces.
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
    uint64_t least_ = 0;                     // rows of a run
    uint64_t runs_end_ = 0;                  // the row at which pieces begin
    uint64_t piece_rows_ = 1, split_ = 1;    // pieces: rows, and parts of a row
    uint64_t groups_ = 0;                    // of piece_rows_ in a section, when all goes in pieces
    uint64_t pieces_ = 0;
    std::atomic<uint64_t> next_row_{0}, next_piece_{0};
};

} // namespace sm::detail::cpu
