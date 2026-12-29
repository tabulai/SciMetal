#pragma once
// Parallel loops for work whose neighbouring items share state.
//
// Core clusters raise their clocks one by one: within the first milliseconds
// of a call some lanes run at less than half the speed of others, and a fixed
// split waits for the slowest. Here each lane starts with one contiguous range
// and works through it from the front; a lane that runs out takes the back half
// of the longest range left. Ranges stay contiguous, so a lane rebuilds its
// state only when it takes one.
#include "sm/detail/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace sm::detail::parallel {

class Shares {
public:
    // Ranges shorter than `worthwhile` are not divided.
    Shares(uint64_t items, unsigned lanes, uint64_t worthwhile) noexcept : items_(items), lanes_(std::max(lanes, 1u)) {
        while (items >> shift_ >= UINT32_MAX) ++shift_;
        worthwhile_ = std::max<uint64_t>(worthwhile >> shift_, 2);
        const uint64_t groups = (items + (uint64_t{1} << shift_) - 1) >> shift_;
        for (unsigned i = 0; i < lanes_; ++i)
            ranges_[i].span.store(pack(groups * i / lanes_, groups * (i + 1) / lanes_), std::memory_order_relaxed);
    }
    // The next items for a lane, up to `most` or one group; `fresh` tells that they
    // do not follow the previous ones. False once nothing is left to take.
    bool next(unsigned lane, uint64_t most, uint64_t& begin, uint64_t& end, bool& fresh) noexcept {
        fresh = !std::exchange(ranges_[lane].started, true);
        const uint64_t step = std::max<uint64_t>(most >> shift_, 1);
        for (;;) {
            std::atomic<uint64_t>& own = ranges_[lane].span;
            uint64_t span = own.load(std::memory_order_relaxed);
            while (first(span) < last(span)) {
                const uint64_t from = first(span), to = std::min(from + step, last(span));
                begin = from << shift_;
                end = std::min(to << shift_, items_);
                if (own.compare_exchange_weak(span, pack(to, last(span)), std::memory_order_relaxed)) return true;
            }
            if (!take(lane)) return false;
            fresh = true;
        }
    }

private:
    static uint64_t pack(uint64_t a, uint64_t b) noexcept { return a << 32 | b; }
    static uint64_t first(uint64_t span) noexcept { return span >> 32; }
    static uint64_t last(uint64_t span) noexcept { return span & 0xffffffffu; }

    bool take(unsigned lane) noexcept {
        for (;;) {
            unsigned victim = lanes_;
            uint64_t longest = worthwhile_ - 1, span = 0;
            for (unsigned i = 0; i < lanes_; ++i) {
                const uint64_t s = ranges_[i].span.load(std::memory_order_relaxed);
                if (first(s) < last(s) && last(s) - first(s) > longest) longest = last(s) - first(s), victim = i, span = s;
            }
            if (victim == lanes_) return false;
            const uint64_t middle = last(span) - longest / 2;
            if (!ranges_[victim].span.compare_exchange_strong(span, pack(first(span), middle), std::memory_order_relaxed)) continue;
            ranges_[lane].span.store(pack(middle, last(span)), std::memory_order_relaxed);
            return true;
        }
    }

    struct alignas(128) Range {
        std::atomic<uint64_t> span{0};
        bool started = false;  // read and written by its lane only
    };
    Range ranges_[max_lanes];
    uint64_t items_;
    unsigned lanes_, shift_ = 0;  // ranges count groups of 2^shift_ items, since each end has 32 bits
    uint64_t worthwhile_;
};

} // namespace sm::detail::parallel
