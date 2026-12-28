#include "cpu_tiles.hpp"

#include <array>
#include <mutex>
#include <utility>

namespace sm::detail::cpu {
namespace {
constexpr size_t most_kept_by_lane = size_t{2} << 20, most_kept_by_calls = size_t{32} << 20;  // bytes
struct Pool {
    std::mutex mutex;
    std::array<Arena, 2> idle;
};
Pool& pool() {
    static Pool* shared = new Pool;  // calls may outlive static destruction
    return *shared;
}
thread_local Arena own;
}  // namespace

Arena Workspace::take(size_t doubles, Of of) {
    Arena arena;
    if (of == Of::lane) {
        arena = std::exchange(own, {});
    } else {
        std::lock_guard lock(pool().mutex);
        for (Arena& idle : pool().idle)
            if (idle.capacity >= doubles && arena.capacity == 0) arena = std::exchange(idle, {});
    }
    if (arena.capacity < doubles || !arena.memory) {
        arena = {};
        void* p = nullptr;
        const size_t bytes = (std::max<size_t>(doubles, 1) * sizeof(double) + 16383) & ~size_t{16383};
        if (posix_memalign(&p, 16384, bytes) != 0) throw std::bad_alloc();
        std::memset(p, 0, bytes);
        arena.memory.reset(static_cast<double*>(p));
        arena.capacity = bytes / sizeof(double);
    }
    return arena;
}

void Workspace::give(Arena arena, Of of) noexcept {
    const size_t bytes = arena.capacity * sizeof(double);
    if (of == Of::lane) {
        if (bytes <= most_kept_by_lane && arena.capacity > own.capacity) own = std::move(arena);
        return;
    }
    if (bytes > most_kept_by_calls) return;
    // In place of the smallest that is smaller; what it replaces is freed after the lock.
    std::lock_guard lock(pool().mutex);
    Arena& least = *std::min_element(pool().idle.begin(), pool().idle.end(),
                                     [](const Arena& a, const Arena& b) { return a.capacity < b.capacity; });
    if (least.capacity < arena.capacity) std::swap(least, arena);
}

Schedule::Schedule(const Grid& grid, unsigned lanes)
    : grid_(grid), total_(grid.rows * grid.sections), lanes_(lanes) {
    constexpr uint64_t least_elements = 16384;
    const uint64_t columns = static_cast<uint64_t>(std::max<int64_t>(grid.columns, 1));
    if (lanes > 1 && grid.overlap == 0 && grid.tiles >= 4 * size_t{lanes}) {
        // Tiles alone: no row is read twice.
        const uint64_t wanted = std::max<uint64_t>(1, (uint64_t{8} * lanes + grid.sections - 1) / grid.sections);
        piece_rows_ = grid.rows;
        split_ = std::min<uint64_t>(grid.tiles, std::max<uint64_t>(wanted, 1));
        pieces_ = grid.sections * split_;
        return;
    }
    least_ = std::max<uint64_t>(static_cast<uint64_t>(tune("LF_MIN_RUN", 32)), least_elements / columns);
    piece_rows_ = std::max<uint64_t>(static_cast<uint64_t>(tune("LF_PIECE_ROWS", 32)), least_elements / columns);
    split_ = std::min<uint64_t>(static_cast<uint64_t>(tune("LF_PIECES", 8)), grid.tiles);
    if (grid.overlap) split_ = std::min<uint64_t>(split_, static_cast<uint64_t>(grid.columns / (4 * grid.overlap) + 1));
    uint64_t rows = lanes > 1 ? total_ * static_cast<uint64_t>(tune("LF_PIECE_SHARE", 6)) / 100 : 0;
    rows -= rows % piece_rows_;
    runs_end_ = total_ - rows;
    pieces_ = rows / piece_rows_ * split_;
}

bool Schedule::run(Block& block) noexcept {
    uint64_t begin = next_row_.load(std::memory_order_relaxed), end = 0;
    do {
        if (begin >= runs_end_) return false;
        const uint64_t left = runs_end_ - begin;
        uint64_t size = lanes_ == 1 ? total_ : left * 100 / (static_cast<uint64_t>(guide_) * lanes_);
        size = std::max(least_, size + (size & 1));
        end = left < size + least_ / 2 ? runs_end_ : begin + size;
        const uint64_t section_end = begin - begin % grid_.rows + grid_.rows;
        if (end > section_end) end = std::max(section_end, end - end % grid_.rows);
    } while (!next_row_.compare_exchange_weak(begin, end, std::memory_order_relaxed));
    block = {begin, end, 0, grid_.tiles};
    return true;
}

bool Schedule::piece(Block& block) noexcept {
    if (next_piece_.load(std::memory_order_relaxed) >= pieces_) return false;
    const uint64_t i = next_piece_.fetch_add(1, std::memory_order_relaxed);
    if (i >= pieces_) return false;
    const uint64_t begin = runs_end_ + i / split_ * piece_rows_, part = i % split_;
    block = {begin, begin + piece_rows_, static_cast<size_t>(grid_.tiles * part / split_),
             static_cast<size_t>(grid_.tiles * (part + 1) / split_)};
    return true;
}

} // namespace sm::detail::cpu
