#include "lane_pool.hpp"

#include "sm/detail/parallel.hpp"

#ifdef __APPLE__
#include <atomic>
#include <os/os_sync_wait_on_address.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <sched.h>
#include <signal.h>
#include <time.h>
#include <unistd.h>

namespace sm::detail::parallel {
namespace {

uint64_t nanoseconds() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

void pause() {
#if defined(__aarch64__)
    __asm__ volatile("isb");
#endif
}

// How long threads look out for the next call before they park, once calls follow each other within this time.
constexpr uint64_t lookout = 150'000;

class Pool {
public:
    void start(unsigned threads) {
        pthread_attr_t attributes;
        if (!pthread_attr_init(&attributes)) {
            pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED);
            pthread_attr_set_qos_class_np(&attributes, QOS_CLASS_USER_INITIATED, 0);
            // New threads inherit the mask. Signals must reach the program's own threads, to interrupt what those wait for.
            sigset_t all, before;
            sigfillset(&all);
            pthread_sigmask(SIG_SETMASK, &all, &before);
            const auto body = [](void* pool) -> void* { static_cast<Pool*>(pool)->serve(); };
            for (pthread_t thread; threads; --threads)
                if (pthread_create(&thread, &attributes, body, this)) break;
            pthread_sigmask(SIG_SETMASK, &before, nullptr);
            pthread_attr_destroy(&attributes);
        }
        busy_.store(false, std::memory_order_release);
    }

    bool usable() const { return process_ == getpid(); } // a forked child has none of the threads

    // False if the pool is serving another call, or one that this call is part of.
    bool run(unsigned lanes, void (*step)(void*, unsigned), void* context) {
        if (busy_.exchange(true, std::memory_order_acquire)) return false;
        step_ = step;
        context_ = context;
        lanes_ = lanes;
        next_lane_.store(1, std::memory_order_relaxed);
        look_out_ = nanoseconds() - last_end_ < lookout;
        members_.store(0, std::memory_order_release); // open
        call_.fetch_add(1);
        const unsigned asleep = parked_.load();
        if (asleep > 2 * lanes) {
            for (unsigned lane = 1; lane < lanes; ++lane) os_sync_wake_by_address_any(&call_, sizeof call_, OS_SYNC_WAKE_BY_ADDRESS_NONE);
        } else if (asleep) {
            os_sync_wake_by_address_all(&call_, sizeof call_, OS_SYNC_WAKE_BY_ADDRESS_NONE);
        }
        step(context, 0);
        members_.fetch_or(closed, std::memory_order_acq_rel);
        for (unsigned spins = 0; members_.load(std::memory_order_acquire) != closed; ++spins) {
            if (spins < 20000) pause();
            else sched_yield();
        }
        last_end_ = nanoseconds();
        busy_.store(false, std::memory_order_release);
        return true;
    }

private:
    static constexpr uint32_t closed = 1u << 31;

    [[noreturn]] void serve() {
        uint32_t seen = 0;
        for (uint64_t until = 0;;) {
            while (call_.load(std::memory_order_acquire) == seen && nanoseconds() < until) pause();
            if (call_.load(std::memory_order_acquire) == seen) {
                // Either run() sees this thread counted as parked, or the kernel sees the new call number and returns.
                parked_.fetch_add(1);
                while (call_.load() == seen) os_sync_wait_on_address(&call_, seen, sizeof call_, OS_SYNC_WAIT_ON_ADDRESS_NONE);
                parked_.fetch_sub(1);
            }
            seen = call_.load(std::memory_order_acquire);
            until = join() ? nanoseconds() + lookout : 0;
        }
    }

    // Runs one lane of the current call, unless it is over already. Returns whether to look out for the next call.
    bool join() {
        uint32_t members = members_.load(std::memory_order_relaxed);
        do {
            if (members & closed) return false;
        } while (!members_.compare_exchange_weak(members, members + 1, std::memory_order_acquire, std::memory_order_relaxed));
        // The call's data stays put while this thread is a member.
        const uint32_t lane = next_lane_.fetch_add(1, std::memory_order_relaxed);
        if (lane < lanes_) step_(context_, lane);
        const bool look_out = look_out_;
        members_.fetch_sub(1, std::memory_order_release);
        return look_out;
    }

    const pid_t process_ = getpid();
    std::atomic<bool> busy_{true}; // until start() is done, then while a call runs
    void (*step_)(void*, unsigned) = nullptr;
    void* context_ = nullptr;
    unsigned lanes_ = 0;
    bool look_out_ = false;
    uint64_t last_end_ = 0;
    alignas(128) std::atomic<uint32_t> call_{0};            // number of the latest call; parked threads wait for it to change
    alignas(128) std::atomic<uint32_t> members_{closed};    // threads running a lane of the call, and whether it is over
    alignas(128) std::atomic<uint32_t> next_lane_{0};
    alignas(128) std::atomic<uint32_t> parked_{0};
};

Pool* pool() {
    // Never destroyed: its threads may outlive static destructors.
    static std::atomic<Pool*> current{nullptr};
    Pool* found = current.load(std::memory_order_acquire);
    if (found && found->usable()) return found;
    Pool* const fresh = new Pool;
    if (!current.compare_exchange_strong(found, fresh, std::memory_order_acq_rel)) {
        delete fresh;
        return found;
    }
    fresh->start(hardware_lanes() - 1);
    return fresh;
}

} // namespace

void run_parked(unsigned lanes, void (*step)(void*, unsigned), void* context) {
    if (lanes <= 1) {
        if (lanes) step(context, 0);
        return;
    }
    // Threads of lower priority get lanes of their own priority from dispatch, as do calls made at the same time.
    const qos_class_t priority = qos_class_self();
    if (priority == QOS_CLASS_UNSPECIFIED || priority >= QOS_CLASS_DEFAULT) {
        if (pool()->run(lanes, step, context)) return;
    }
    run_lanes(lanes, [&](unsigned lane) { step(context, lane); });
}

} // namespace sm::detail::parallel

#else

namespace sm::detail::parallel {
void run_parked(unsigned lanes, void (*step)(void*, unsigned), void* context) {
    run_lanes(lanes, [&](unsigned lane) { step(context, lane); });
}
} // namespace sm::detail::parallel

#endif
