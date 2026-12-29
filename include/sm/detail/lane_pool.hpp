#pragma once
// Threads that stay between parallel regions.
//
// dispatch_apply draws on the kernel's workqueue, which counts a worker as
// busy until 200 us after it has blocked and admits no more workers than there
// are cores. On a 20-core machine a region of 16 lanes that follows another one
// therefore gets about five workers, and the rest up to 700 us later: longer
// than most regions take. Threads of our own are not subject to that limit, and
// they can watch for the next region briefly before going to sleep.
#ifdef __APPLE__
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <new>
#include <os/os_sync_wait_on_address.h>
#include <pthread.h>
#include <signal.h>
#include <unistd.h>

namespace sm::detail::parallel {

class LanePool {
public:
    using Step = void (*)(void*, size_t) noexcept;

    // Calls step(context, i) once for every i in [0, lanes) on the calling
    // thread and up to `workers` others, and returns when all have finished.
    // Returns false, having called nothing, when the pool already serves
    // another region (of another thread, or an enclosing one), when it has no
    // threads, and for a caller of a lower quality of service than theirs.
    static bool run(unsigned lanes, unsigned workers, void* context, Step step) noexcept {
        if (lanes == 0) return true;
        if (lanes == 1) {
            step(context, 0);
            return true;
        }
        if (const qos_class_t own = qos_class_self(); own == QOS_CLASS_UTILITY || own == QOS_CLASS_BACKGROUND) return false;
        LanePool* const pool = instance(workers);
        if (!pool || pool->occupied_.exchange(true, std::memory_order_acquire)) return false;
        const bool able = pool->workers_ != 0;
        if (able) pool->work(lanes, context, step);
        pool->occupied_.store(false, std::memory_order_release);
        return able;
    }

private:
    using Clock = std::chrono::steady_clock;

    // How long an idle thread watches for more work in low-power WFE before
    // entering kernel sleep. Spans gaps between passes/calls while still
    // letting the thread sleep promptly when idle.
    static constexpr uint64_t patience_us = 250;

    static uint64_t ticks_now() noexcept {
#if defined(__aarch64__)
        uint64_t v;
        __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
        return v;
#else
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch()).count());
#endif
    }

    static uint64_t patience_ticks() noexcept {
#if defined(__aarch64__)
        static const uint64_t cached = []() noexcept {
            uint64_t freq = 0;
            __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
            const uint64_t per_us = freq / 1'000'000u;
            return (per_us ? per_us : uint64_t{24}) * patience_us;
        }();
        return cached;
#else
        return patience_us * 1000u;
#endif
    }

    static constexpr unsigned max_workers = 31;

    struct alignas(128) WorkerSlot {
        // Nonzero generation while this worker is inside a region; 0 when idle.
        std::atomic<uint64_t> active{0};
    };

    struct LaunchArg {
        LanePool* pool = nullptr;
        unsigned id = 0;
    };

    // Zero-contention dispatch using a Dekker handshake on per-worker 128-byte
    // aligned slots:
    //   - Caller publishes region `next_gen` in `gate_` (one store, read-only
    //     for workers — no CAS storm) and immediately starts lane 0.
    //   - Worker `id` announces `next_gen` in its private `slots_[id].active`
    //     (seq_cst), re-checks that `gate_` still holds `next_gen` with open
    //     seats (seq_cst), takes lanes, then clears `slots_[id].active` to 0.
    //   - Caller closes `gate_` (seats = 0, seq_cst) and waits only on workers
    //     whose `slots_[w].active == next_gen`. Sleeping or preempted workers
    //     never hold up a short region.
    void work(unsigned lanes, void* context, Step step) noexcept {
        context_ = context;
        step_ = step;
        lanes_ = lanes;
        next_.store(1, std::memory_order_relaxed);
        const uint64_t next_gen = (gate_.load(std::memory_order_relaxed) >> 8) + 1;
        const uint64_t region = next_gen << 8;
        const unsigned seats = lanes - 1 < workers_ ? lanes - 1 : workers_;
        gate_.store(region | seats, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst)) {
            if (seats == workers_) {
                os_sync_wake_by_address_all(&gate_, sizeof(gate_), OS_SYNC_WAKE_BY_ADDRESS_NONE);
            } else {
                for (unsigned i = 0; i < seats; ++i)
                    if (os_sync_wake_by_address_any(&gate_, sizeof(gate_), OS_SYNC_WAKE_BY_ADDRESS_NONE)) break;
            }
        }
        step_(context_, 0);
        take_lanes();
        gate_.store(region, std::memory_order_seq_cst);
        const uint64_t limit = patience_ticks();
        const uint64_t since = ticks_now();
        for (unsigned w = 0; w < workers_; ++w) {
            uint64_t a = slots_[w].active.load(std::memory_order_seq_cst);
            while (a == next_gen) {
                if (ticks_now() - since < limit) {
                    a = watch(slots_[w].active, next_gen);
                    continue;
                }
                waiting_.store(true, std::memory_order_seq_cst);
                a = slots_[w].active.load(std::memory_order_seq_cst);
                if (a == next_gen) {
                    os_sync_wait_on_address(&slots_[w].active, next_gen, sizeof(slots_[w].active),
                                            OS_SYNC_WAIT_ON_ADDRESS_NONE);
                    a = slots_[w].active.load(std::memory_order_acquire);
                }
                waiting_.store(false, std::memory_order_relaxed);
            }
        }
    }

    void take_lanes() noexcept {
        if (next_.load(std::memory_order_relaxed) >= lanes_) return;
        for (uint32_t i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < lanes_;) step_(context_, i);
    }

    [[noreturn]] void serve(unsigned id) noexcept {
        for (uint64_t seen = 0;;) {
            uint64_t gate = gate_.load(std::memory_order_acquire);
            uint64_t gen = gate >> 8;
            uint32_t seats = static_cast<uint32_t>(gate & 255u);
            if (gen == seen || !seats) {
                await(gate, seen);
                continue;
            }
            seen = gen;
            if (id >= seats && sleeping_.load(std::memory_order_relaxed) == 0) continue;
            slots_[id].active.store(gen, std::memory_order_seq_cst);
            const uint64_t check = gate_.load(std::memory_order_seq_cst);
            if ((check & 255u) != 0 && (check >> 8) == gen) {
                take_lanes();
            }
            slots_[id].active.store(0, std::memory_order_seq_cst);
            if (waiting_.load(std::memory_order_seq_cst))
                os_sync_wake_by_address_all(&slots_[id].active, sizeof(slots_[id].active),
                                            OS_SYNC_WAKE_BY_ADDRESS_NONE);
        }
    }

    // Watches the gate in low-power WFE for a while, then sleeps until it changes.
    void await(uint64_t gate, uint64_t seen) noexcept {
        const uint64_t limit = patience_ticks();
        for (const uint64_t since = ticks_now(); ticks_now() - since < limit;) {
            gate = watch(gate_, gate);
            if (gate >> 8 != seen && (gate & 255u)) return;
        }
        sleeping_.fetch_add(1, std::memory_order_seq_cst);
        if (gate_.load(std::memory_order_seq_cst) == gate)
            os_sync_wait_on_address(&gate_, gate, sizeof(gate_), OS_SYNC_WAIT_ON_ADDRESS_NONE);
        sleeping_.fetch_sub(1, std::memory_order_relaxed);
    }

    // Waits a little for `word` to change from `value` and returns what it holds.
    // The processor idles meanwhile: another core's write to the watched line
    // ends WFE at once, and the kernel's timer events end it after about 1 us.
    template<class T>
    static T watch(std::atomic<T>& word, T value) noexcept {
#if defined(__aarch64__)
        if (__builtin_arm_ldaex(reinterpret_cast<volatile T*>(&word)) == value) __builtin_arm_wfe();
        else __builtin_arm_clrex();
#endif
        return word.load(std::memory_order_acquire);
    }

    // The pool of this process. It is never destroyed: its threads live as long
    // as the process. They do not survive a fork, so a child starts its own.
    static LanePool* instance(unsigned workers) noexcept {
        static std::atomic<LanePool*> current{nullptr};
        LanePool* pool = current.load(std::memory_order_acquire);
        if (pool && pool->process_ == getpid()) return pool;
        auto* const fresh = new (std::nothrow) LanePool;
        if (!fresh) return nullptr;
        if (!current.compare_exchange_strong(pool, fresh)) {
            delete fresh;
            return pool;
        }
        fresh->start(workers);
        fresh->occupied_.store(false, std::memory_order_release);
        return fresh;
    }

    // The threads block every signal, like libdispatch's, so that handlers keep
    // running on the threads of the host program. USER_INTERACTIVE QoS keeps
    // all lanes pinned to Apple Silicon performance cores without E-core stragglers.
    void start(unsigned workers) noexcept {
        sigset_t all, before;
        pthread_attr_t attributes;
        if (pthread_attr_init(&attributes)) return;
        pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED);
        pthread_attr_set_qos_class_np(&attributes, QOS_CLASS_USER_INTERACTIVE, 0);
        sigfillset(&all);
        pthread_sigmask(SIG_SETMASK, &all, &before);
        const auto serve_entry = [](void* raw) -> void* {
            const auto* arg = static_cast<const LaunchArg*>(raw);
            pthread_setname_np("scimetal lane");
            arg->pool->serve(arg->id);
        };
        const unsigned limit = workers < max_workers ? workers : max_workers;
        for (pthread_t thread; workers_ < limit; ++workers_) {
            launch_args_[workers_] = {this, workers_};
            if (pthread_create(&thread, &attributes, serve_entry, &launch_args_[workers_])) break;
        }
        pthread_sigmask(SIG_SETMASK, &before, nullptr);
        pthread_attr_destroy(&attributes);
    }

    alignas(128) std::atomic<uint64_t> gate_{0};
    alignas(128) std::atomic<uint32_t> sleeping_{0};
    alignas(128) std::atomic<uint32_t> next_{0};
    alignas(128) std::atomic<bool> waiting_{false};
    alignas(128) std::atomic<bool> occupied_{true}; // until its threads have started
    WorkerSlot slots_[max_workers]{};
    LaunchArg launch_args_[max_workers]{};
    void* context_ = nullptr;
    Step step_ = nullptr;
    uint32_t lanes_ = 0;
    unsigned workers_ = 0;
    const pid_t process_ = getpid();
};

} // namespace sm::detail::parallel
#endif
