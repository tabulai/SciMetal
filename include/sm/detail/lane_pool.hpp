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

    // How long an idle thread watches for more work before it goes to sleep.
    // This spans the gaps between the passes of one call and between the calls
    // of a loop, and waking a sleeping thread takes some 45 us.
    static constexpr auto patience = std::chrono::microseconds(100);

    // The gate holds the number of the region and, in its low byte, the seats
    // left for workers. A worker first announces itself in `present_` and then
    // takes a seat; the caller first withdraws the seats and then waits until
    // nobody is present. So no worker can enter a region that is over.
    void work(unsigned lanes, void* context, Step step) noexcept {
        context_ = context;
        step_ = step;
        lanes_ = lanes;
        next_.store(0, std::memory_order_relaxed);
        const uint64_t region = ((gate_.load(std::memory_order_relaxed) >> 8) + 1) << 8;
        const unsigned seats = lanes - 1 < workers_ ? lanes - 1 : workers_;
        gate_.store(region | seats);
        if (sleeping_.load()) {
            if (seats == workers_) {
                os_sync_wake_by_address_all(&gate_, sizeof(gate_), OS_SYNC_WAKE_BY_ADDRESS_NONE);
            } else {
                for (unsigned i = 0; i < seats; ++i)
                    if (os_sync_wake_by_address_any(&gate_, sizeof(gate_), OS_SYNC_WAKE_BY_ADDRESS_NONE)) break;
            }
        }
        take_lanes();
        gate_.store(region);
        const auto since = Clock::now();
        for (uint32_t present; (present = present_.load()) != 0;) {
            if (Clock::now() - since < patience) {
                watch(present_, present);
                continue;
            }
            waiting_.store(true);
            if ((present = present_.load()) != 0)
                os_sync_wait_on_address(&present_, present, sizeof(present_), OS_SYNC_WAIT_ON_ADDRESS_NONE);
            waiting_.store(false);
        }
    }

    void take_lanes() noexcept {
        for (uint32_t i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < lanes_;) step_(context_, i);
    }

    [[noreturn]] void serve() noexcept {
        for (uint64_t seen = 0;;) {
            uint64_t gate = gate_.load();
            if (gate >> 8 == seen || !(gate & 255)) {
                await(gate, seen);
                continue;
            }
            present_.fetch_add(1);
            if (gate_.compare_exchange_strong(gate, gate - 1)) {
                seen = gate >> 8;
                take_lanes();
            }
            if (present_.fetch_sub(1) == 1 && waiting_.load())
                os_sync_wake_by_address_any(&present_, sizeof(present_), OS_SYNC_WAKE_BY_ADDRESS_NONE);
        }
    }

    // Watches the gate for a while, then sleeps until it changes.
    void await(uint64_t gate, uint64_t seen) noexcept {
        for (const auto since = Clock::now(); Clock::now() - since < patience;) {
            gate = watch(gate_, gate);
            if (gate >> 8 != seen && (gate & 255)) return;
        }
        sleeping_.fetch_add(1);
        os_sync_wait_on_address(&gate_, gate, sizeof(gate_), OS_SYNC_WAIT_ON_ADDRESS_NONE);
        sleeping_.fetch_sub(1);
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
        return word.load();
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
    // running on the threads of the host program.
    void start(unsigned workers) noexcept {
        sigset_t all, before;
        pthread_attr_t attributes;
        if (pthread_attr_init(&attributes)) return;
        pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED);
        pthread_attr_set_qos_class_np(&attributes, QOS_CLASS_DEFAULT, 0);
        sigfillset(&all);
        pthread_sigmask(SIG_SETMASK, &all, &before);
        const auto serve = [](void* pool) -> void* {
            pthread_setname_np("scimetal lane");
            static_cast<LanePool*>(pool)->serve();
        };
        for (pthread_t thread; workers_ < workers && workers_ < 255; ++workers_)
            if (pthread_create(&thread, &attributes, serve, this)) break;
        pthread_sigmask(SIG_SETMASK, &before, nullptr);
        pthread_attr_destroy(&attributes);
    }

    alignas(128) std::atomic<uint64_t> gate_{0};
    std::atomic<uint32_t> sleeping_{0};
    alignas(128) std::atomic<uint32_t> next_{0};
    alignas(128) std::atomic<uint32_t> present_{0};
    std::atomic<bool> waiting_{false};
    alignas(128) std::atomic<bool> occupied_{true}; // until its threads have started
    void* context_ = nullptr;
    Step step_ = nullptr;
    uint32_t lanes_ = 0;
    unsigned workers_ = 0;
    const pid_t process_ = getpid();
};

} // namespace sm::detail::parallel
#endif
