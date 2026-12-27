// Lanes that share the tasks of several phases, on threads that stay parked between calls.
#include "ndimage/lane_team.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define CHECK(x)                                                                                                      \
    do {                                                                                                              \
        if (!(x)) {                                                                                                   \
            std::fprintf(stderr, "lane team test failed line %d: %s\n", __LINE__, #x);                                \
            std::abort();                                                                                             \
        }                                                                                                             \
    } while (0)

using namespace sm::detail::parallel;

namespace {

// Every phase reads what all tasks of the phase before wrote, through plain memory.
void run_phases(unsigned lanes, uint32_t tasks, uint32_t work) {
    std::vector<uint64_t> values[LaneTeam::max_phases];
    std::vector<std::atomic<uint32_t>> runs(uint64_t(tasks) * LaneTeam::max_phases);
    for (auto& v : values) v.assign(tasks, 0);
    LaneTeam team(lanes);
    team.run([&](unsigned lane) {
        CHECK(lane < lanes);
        for (unsigned phase = 0; phase < LaneTeam::max_phases; ++phase)
            team.work_and_wait(lane, phase, tasks, [&](uint32_t task) {
                CHECK(task < tasks);
                runs[uint64_t(phase) * tasks + task].fetch_add(1, std::memory_order_relaxed);
                uint64_t sum = 1;
                if (phase)
                    for (uint64_t v : values[phase - 1]) sum += v;
                for (uint32_t i = 0; i < work; ++i) __asm__ volatile("" ::: "memory");
                values[phase][task] = sum;
            });
    });
    uint64_t want = 1;
    for (unsigned phase = 0; phase < LaneTeam::max_phases; ++phase, want = 1 + tasks * want)
        for (uint32_t task = 0; task < tasks; ++task) {
            CHECK(runs[uint64_t(phase) * tasks + task] == 1);
            CHECK(values[phase][task] == want);
        }
}

void run_many(unsigned seed, int calls) {
    std::mt19937 rng(seed);
    for (int i = 0; i < calls; ++i) {
        run_phases(1 + rng() % max_lanes, rng() % 70, rng() % 4 ? 0 : rng() % 20000);
        if (rng() % 8 == 0) usleep(rng() % 300); // long enough for some or all threads to park
    }
}

void test_strips() {
    std::mt19937 rng(5);
    for (int i = 0; i < 20000; ++i) {
        const uint32_t rows = 1 + rng() % (i % 2 ? 300 : 40000), tallest = 1 + rng() % 128, shortest = 1 + rng() % tallest;
        const unsigned lanes = 1 + rng() % std::min(rows, max_lanes);
        const auto cuts = cut_strips(rows, lanes, tallest, shortest);
        CHECK(cuts.front() == 0 && cuts.back() == rows && (cuts.size() - 1) % lanes == 0);
        for (size_t strip = 1; strip < cuts.size(); ++strip) CHECK(cuts[strip - 1] <= cuts[strip] && cuts[strip] - cuts[strip - 1] <= tallest);
    }
}

} // namespace

int main() {
    test_strips();
    run_many(1, 3000);

    std::vector<std::thread> callers; // one gets the parked threads, the others must do without
    for (unsigned seed = 2; seed < 8; ++seed) callers.emplace_back(run_many, seed, 400);
    for (auto& caller : callers) caller.join();

    LaneTeam outer(8); // teams within a team
    outer.run([&](unsigned lane) { outer.work_and_wait(lane, 0, 16, [](uint32_t task) { run_phases(4, 5 + task, 0); }); });

    for (int i = 0; i < 20; ++i) { // a forked child has none of the threads
        const pid_t child = fork();
        CHECK(child >= 0);
        if (!child) {
            alarm(20);
            run_many(100 + unsigned(i), 20);
            _exit(0);
        }
        int status = 0;
        CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
        run_phases(max_lanes, 40, 0);
    }
    std::puts("lane team tests passed");
}
