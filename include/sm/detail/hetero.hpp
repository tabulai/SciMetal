#pragma once
// Reusable heterogeneous CPU + GPU co-execution primitive over Apple Silicon
// unified memory. Splits an independent-slice workload [0, total_units) so the
// 64 GPU cores run [0, split) while the 16 P-cores concurrently run
// [split, total_units), with adaptive EWMA load balancing.
#include "sm/detail/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <utility>

namespace sm::detail::hetero {

struct SplitStats {
    uint64_t gpu_units = 0;
    uint64_t cpu_units = 0;
    uint64_t cpu_ns = 0;
    uint64_t gpu_wait_ns = 0;
    uint64_t total_ns = 0;
};

// Adaptive EWMA GPU-share estimator for a given workload class. Lock-free and
// cache-line aligned so multiple callers can share a static SplitBalance.
class alignas(128) SplitBalance {
public:
    explicit constexpr SplitBalance(float initial_gpu_share = 0.65f,
                                    float min_share = 0.15f,
                                    float max_share = 0.90f) noexcept
        : share_(initial_gpu_share), min_share_(min_share), max_share_(max_share) {}

    // Effective GPU share, nudged upward when the CPU P-cores are crowded.
    double gpu_share() const noexcept {
        const double base = static_cast<double>(share_.load(std::memory_order_relaxed));
        const double crowd = parallel::Crowding::factor();
        if (crowd <= 1.05) return base;
        // Scale CPU capacity by 1/crowd: new_g = g / (g + (1 - g) / crowd).
        const double denom = base + (1.0 - base) / crowd;
        return std::clamp(base / denom, static_cast<double>(min_share_), static_cast<double>(max_share_));
    }

    // Updates the GPU share from one balanced split where gpu_units ran in
    // `gpu_ns` and cpu_units ran in `cpu_ns` (wall nanoseconds).
    void observe(uint64_t gpu_units, uint64_t cpu_units, uint64_t gpu_ns, uint64_t cpu_ns) noexcept {
        if (!gpu_units || !cpu_units || gpu_ns < 50'000 || cpu_ns < 50'000) return;
        const double gpu_rate = static_cast<double>(gpu_units) / static_cast<double>(gpu_ns);
        const double cpu_rate = static_cast<double>(cpu_units) / static_cast<double>(cpu_ns);
        const double ideal = gpu_rate / (gpu_rate + cpu_rate);
        if (!std::isfinite(ideal)) return;
        const float target = static_cast<float>(std::clamp(ideal, static_cast<double>(min_share_),
                                                           static_cast<double>(max_share_)));
        const float cur = share_.load(std::memory_order_relaxed);
        share_.store(cur + (target - cur) * 0.25f, std::memory_order_relaxed);
    }

private:
    std::atomic<float> share_;
    float min_share_;
    float max_share_;
};

// Computes the split point in [0, total_units] for a given GPU share, enforcing
// minimum slice sizes and optional alignment (e.g., tile height or row multiple).
inline uint64_t choose_split(uint64_t total_units, uint64_t min_gpu_units, uint64_t min_cpu_units,
                             double gpu_share, uint64_t unit_align = 1) noexcept {
    if (total_units == 0) return 0;
#if !defined(SM_ENABLE_METAL)
    (void)min_gpu_units;
    (void)min_cpu_units;
    (void)gpu_share;
    (void)unit_align;
    return 0;
#else
    if (gpu_share <= 0.0 || total_units < min_gpu_units) return 0;
    if (gpu_share >= 1.0 || total_units < min_gpu_units + min_cpu_units) return total_units;
    const uint64_t align = std::max<uint64_t>(1, unit_align);
    uint64_t split = static_cast<uint64_t>(std::llround(static_cast<double>(total_units) * gpu_share));
    split = (split + align / 2) / align * align;
    if (split < min_gpu_units) return 0;
    if (total_units - split < min_cpu_units) return total_units;
    return split;
#endif
}

// Executes [0, split) on GPU and [split, total_units) on CPU concurrently:
//   - `gpu_launch(uint64_t begin, uint64_t end)` encodes and commits the GPU batch
//     (must be non-blocking after commit).
//   - `cpu_run(uint64_t begin, uint64_t end)` runs the CPU portion on P-cores.
//   - `gpu_wait()` waits for GPU completion and returns GPU execution nanoseconds
//     (0 if unknown); guaranteed to run even if `cpu_run` throws!
template<class GpuLaunch, class CpuRun, class GpuWait>
inline SplitStats run_split(uint64_t total_units, uint64_t min_gpu_units, uint64_t min_cpu_units,
                            double gpu_share, GpuLaunch&& gpu_launch, CpuRun&& cpu_run, GpuWait&& gpu_wait,
                            uint64_t unit_align = 1, SplitBalance* balance = nullptr) {
    SplitStats stats{};
    if (!total_units) return stats;
    const uint64_t t0 = parallel::nanoseconds_of(false);
    const uint64_t split = choose_split(total_units, min_gpu_units, min_cpu_units, gpu_share, unit_align);
    stats.gpu_units = split;
    stats.cpu_units = total_units - split;

    if (split == 0) {
        cpu_run(uint64_t{0}, total_units);
        const uint64_t t1 = parallel::nanoseconds_of(false);
        stats.cpu_ns = t1 - t0;
        stats.total_ns = stats.cpu_ns;
        return stats;
    }

    gpu_launch(uint64_t{0}, split);
    bool waited = false;
    struct WaitGuard {
        GpuWait& wait_fn;
        bool& waited_flag;
        ~WaitGuard() noexcept {
            if (!waited_flag) {
                try { (void)wait_fn(); } catch (...) {}
            }
        }
    } guard{gpu_wait, waited};

    uint64_t cpu_start = 0, cpu_end = 0;
    if (split < total_units) {
        cpu_start = parallel::nanoseconds_of(false);
        cpu_run(split, total_units);
        cpu_end = parallel::nanoseconds_of(false);
        stats.cpu_ns = cpu_end - cpu_start;
    }

    const uint64_t w0 = parallel::nanoseconds_of(false);
    const uint64_t gpu_ns = static_cast<uint64_t>(gpu_wait());
    waited = true;
    const uint64_t w1 = parallel::nanoseconds_of(false);
    stats.gpu_wait_ns = w1 - w0;
    stats.total_ns = w1 - t0;

    if (balance && stats.gpu_units && stats.cpu_units && stats.cpu_ns) {
        const uint64_t effective_gpu = gpu_ns ? gpu_ns : (w1 - t0);
        balance->observe(stats.gpu_units, stats.cpu_units, effective_gpu, stats.cpu_ns);
    }
    return stats;
}

} // namespace sm::detail::hetero
