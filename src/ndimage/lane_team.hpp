#pragma once
// Several parallel phases under one wake-up of the performance cores, which costs about as much as a whole phase.
#include "sm/detail/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <sched.h>
#include <vector>

namespace sm::detail::parallel {

// run() starts the lanes, and each calls work() for the same sequence of phases. The tasks of a phase are split evenly: a
// lane starts with its own share, so that it finds in its caches what it wrote in earlier phases, then helps the others.
// Lanes that start late are no problem, since whoever is there does the work.
class LaneTeam {
public:
    static constexpr unsigned max_phases = 6;

    explicit LaneTeam(unsigned lanes) : lanes_(lanes) {}

    // A lane must not throw: the others would wait for its tasks.
    template<class F> void run(F&& lane) { run_lanes(lanes_, lane); }

    // Runs task(i) for tasks of this phase until none is left to claim. Others may still be running.
    template<class F> void work(unsigned lane, unsigned phase, uint32_t tasks, F&& task) {
        uint32_t finished = 0;
        for (unsigned k = 0; k < lanes_; ++k) {
            const unsigned share = lane + k < lanes_ ? lane + k : lane + k - lanes_;
            const uint32_t begin = first(tasks, share), count = first(tasks, share + 1) - begin;
            std::atomic<uint32_t>& next = claimed_[phase][share].value;
            while (next.load(std::memory_order_relaxed) < count) {
                const uint32_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                task(begin + i);
                ++finished;
            }
        }
        if (finished) finished_[phase].value.fetch_add(finished, std::memory_order_release);
    }

    // Returns once every task of the phase has run, with its writes visible. Only after work(), when all are claimed.
    void wait(unsigned phase, uint32_t tasks) const {
        for (unsigned spins = 0; finished_[phase].value.load(std::memory_order_acquire) < tasks; ++spins) {
            if (spins < 20000) pause();
            else sched_yield();
        }
    }

    template<class F> void work_and_wait(unsigned lane, unsigned phase, uint32_t tasks, F&& task) {
        work(lane, phase, tasks, task);
        wait(phase, tasks);
    }

private:
    struct alignas(128) Counter { std::atomic<uint32_t> value{0}; };

    uint32_t first(uint32_t tasks, unsigned share) const { return uint32_t(uint64_t(tasks) * share / lanes_); }
    static void pause() {
#if defined(__aarch64__)
        __asm__ volatile("isb");
#endif
    }

    unsigned lanes_;
    Counter claimed_[max_phases][max_lanes];
    Counter finished_[max_phases];
};

// Cuts `rows` rows into strips, the same number for every lane: returns the first row of each strip, then `rows`. The
// strips get shorter towards the end of each lane's share, from `tallest` down to about `shortest`. Lanes start one after
// the other, and the short strips let the early ones take work off the late ones until all finish together.
inline std::vector<uint32_t> cut_strips(uint32_t rows, unsigned lanes, uint32_t tallest, uint32_t shortest) {
    const uint32_t share = (rows + lanes - 1) / lanes;
    std::vector<uint32_t> cuts;
    for (uint32_t row = 0; row < share;) {
        cuts.push_back(row);
        const uint32_t left = share - row;
        row += left >= 2 * tallest ? tallest : std::max(std::min(left, shortest), (left + 1) / 2);
    }
    std::vector<uint32_t> strips;
    strips.reserve(lanes * cuts.size() + 1);
    for (unsigned lane = 0; lane < lanes; ++lane) {
        const uint64_t begin = uint64_t(rows) * lane / lanes, own = uint64_t(rows) * (lane + 1) / lanes - begin;
        for (const uint32_t cut : cuts) strips.push_back(uint32_t(begin + std::min<uint64_t>(cut, own)));
    }
    strips.push_back(rows);
    return strips;
}

} // namespace sm::detail::parallel
