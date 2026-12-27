// Parallel regions: every lane runs exactly once and has finished on return,
// whatever the timing, nesting, number of callers, failures and forks.
#include "sm/detail/parallel.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

namespace {
using sm::detail::parallel::run_lanes;

void spin(unsigned nanoseconds) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::nanoseconds(nanoseconds);
    while (std::chrono::steady_clock::now() < end) {}
}

// Plain counters: a lane that ran twice, not at all or after the return shows.
void check_region(unsigned lanes, unsigned work_ns) {
    std::array<int, 40> runs{};
    run_lanes(lanes, [&](unsigned lane) {
        if (work_ns) spin(work_ns * (1 + lane % 3));
        ++runs[lane];
    });
    for (unsigned lane = 0; lane < runs.size(); ++lane) CHECK(runs[lane] == (lane < lanes ? 1 : 0));
}

void random_regions(unsigned seed, int count) {
    std::minstd_rand random(seed);
    for (int i = 0; i < count; ++i) {
        const unsigned lanes = random() % 4 ? random() % 18 : random() % 33;
        check_region(lanes, random() % 3 ? 0 : unsigned(random() % 4000));
        // Between regions: straight on, within the watch, around its end, or long after it.
        switch (random() % 40) {
            case 0: spin(random() % 90'000); break;
            case 1: spin(95'000 + random() % 10'000); break;
            case 2: std::this_thread::sleep_for(std::chrono::microseconds(150 + random() % 200)); break;
            default: break;
        }
    }
}

void nested_regions() {
    std::array<std::atomic<int>, 8 * 8> runs{};
    run_lanes(8, [&](unsigned outer) {
        run_lanes(8, [&](unsigned inner) { ++runs[outer * 8 + inner]; });
    });
    for (auto& run : runs) CHECK(run.load() == 1);
}

void failures() {
    // The lowest failing lane is reported, after every lane has run.
    std::atomic<int> runs{0};
    try {
        run_lanes(12, [&](unsigned lane) {
            ++runs;
            if (lane == 5 || lane == 9) throw std::runtime_error("lane " + std::to_string(lane));
        });
        CHECK(false);
    } catch (const sm::detail::Error& error) {
        CHECK(std::string_view(error.what()) == "lane 5");
    }
    CHECK(runs.load() == 12);
}

#ifndef _WIN32
void after_fork() {
    // The child has none of the threads.
    const pid_t child = fork();
    CHECK(child >= 0);
    if (child == 0) {
        alarm(20);
        for (int i = 0; i < 20; ++i) check_region(16, 500);
        _exit(0);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}
#endif
} // namespace

int main(int argc, char** argv) {
    const int count = argc > 1 ? std::atoi(argv[1]) : 20'000;
#ifndef _WIN32
    alarm(300); // a lost wake-up must fail, not hang
#endif
    random_regions(1, count);
    for (int i = 0; i < 200; ++i) nested_regions();
    failures();
#ifndef _WIN32
    after_fork();
#endif
    std::vector<std::thread> callers;
    for (unsigned i = 0; i < 4; ++i) callers.emplace_back([=] {
        random_regions(100 + i, count / 4);
        for (int k = 0; k < 50; ++k) nested_regions();
    });
    for (auto& caller : callers) caller.join();
    random_regions(2, count / 4);
    std::puts("lane pool ok");
}
