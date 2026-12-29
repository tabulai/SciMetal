#include "lane_memory.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <new>

namespace sm::detail::cpu {
namespace {
// What a thread keeps: about its share of the L2 cache, which the engines size their work for.
constexpr size_t most_blocks = 32, most_bytes = size_t{3} << 20;

struct Kept {
    std::array<LaneBlock, most_blocks> blocks;  // the one unused for longest comes first
    size_t count = 0, bytes = 0;

    ~Kept() {
        while (count) std::free(blocks[--count].memory);
    }
    LaneBlock remove(size_t i) noexcept {
        const LaneBlock block = blocks[i];
        std::move(blocks.begin() + static_cast<ptrdiff_t>(i) + 1, blocks.begin() + static_cast<ptrdiff_t>(count), blocks.begin() + static_cast<ptrdiff_t>(i));
        --count;
        bytes -= block.bytes;
        return block;
    }
};
thread_local Kept kept;
}  // namespace

LaneBlock take_lane_block(size_t bytes) {
    // The smallest that will do. Larger requests may still come for those of over four times the size.
    size_t best = most_blocks;
    for (size_t i = 0; i < kept.count; ++i) {
        const size_t have = kept.blocks[i].bytes;
        if (have >= bytes && have / 4 <= bytes && (best == most_blocks || have <= kept.blocks[best].bytes)) best = i;
    }
    if (best != most_blocks) return kept.remove(best);
    // Sizes go up in eighths, so that calls on arrays of similar shapes share blocks.
    const size_t step = std::max<size_t>(std::bit_floor(bytes) / 8, 128), room = (bytes + step - 1) / step * step;
    void* memory = nullptr;
    if (room < bytes || posix_memalign(&memory, 128, std::max<size_t>(room, 128)) != 0) throw std::bad_alloc();
    return {memory, std::max<size_t>(room, 128)};
}

void give_lane_block(LaneBlock block) noexcept {
    if (!block.memory) return;
    if (block.bytes > most_bytes) {
        std::free(block.memory);
        return;
    }
    while (kept.count == most_blocks || kept.bytes + block.bytes > most_bytes) std::free(kept.remove(0).memory);
    kept.blocks[kept.count++] = block;
    kept.bytes += block.bytes;
}
}  // namespace sm::detail::cpu
