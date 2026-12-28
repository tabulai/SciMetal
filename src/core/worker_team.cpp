#include "worker_team.hpp"

#include <chrono>
#include <pthread.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

namespace sm::detail::parallel {
namespace {

class Team {
public:
    Team() noexcept {
        pthread_attr_t attributes;
        if (pthread_attr_init(&attributes)) return;
        pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED);
#ifdef __APPLE__
        pthread_attr_set_qos_class_np(&attributes, QOS_CLASS_USER_INITIATED, 0);
#endif
        for (unsigned i = 1; i < hardware_lanes(); ++i) {
            pthread_t thread;
            // Without a thread its lanes fall to the others.
            pthread_create(&thread, &attributes, [](void* team) -> void* { static_cast<Team*>(team)->work(); }, this);
        }
        pthread_attr_destroy(&attributes);
    }

    bool run(unsigned lanes, void (*step)(void*, unsigned) noexcept, void* context) noexcept {
        if (busy_.exchange(true, std::memory_order_acquire)) return false;
        step_ = step;
        context_ = context;
        finished_.store(0, std::memory_order_relaxed);
        // Lane 0 is the caller's.
        const int64_t call = ((ticket_.load(std::memory_order_relaxed) >> 32) + 1) & 0x7fffffff;
        ticket_.store(call << 32 | int64_t{lanes} << 16 | 1, std::memory_order_release);
        if (lanes > 6) ticket_.notify_all();
        else for (unsigned i = 1; i < lanes; ++i) ticket_.notify_one();

        int64_t own = 0, seen;
        unsigned lane = 0;
        do {
            step(context, lane);
            ++own;
        } while (claim(seen, lane));
        await(int64_t{lanes} - own);
        busy_.store(false, std::memory_order_release);
        return true;
    }

private:
    // Takes the next lane of the present call. A call lasts until all its lanes
    // are finished, so whoever has taken one may read step_ and context_.
    bool claim(int64_t& seen, unsigned& lane) noexcept {
        seen = ticket_.load(std::memory_order_acquire);
        while ((seen & 0xffff) < (seen >> 16 & 0xffff)) {
            if (!ticket_.compare_exchange_weak(seen, seen + 1, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
            lane = static_cast<unsigned>(seen & 0xffff);
            return true;
        }
        return false;
    }
    [[noreturn]] void work() noexcept {
#ifdef __APPLE__
        pthread_setname_np("scimetal.worker");
#endif
        for (;;) {
            int64_t seen;
            unsigned lane;
            while (claim(seen, lane)) {
                step_(context_, lane);
                finished_.fetch_add(1, std::memory_order_release);
                finished_.notify_one();
            }
            ticket_.wait(seen, std::memory_order_relaxed);
        }
    }
    void await(int64_t others) noexcept {
        for (;;) {
            const int64_t now = finished_.load(std::memory_order_acquire);
            if (now == others) return;
            finished_.wait(now, std::memory_order_relaxed);
        }
    }

    // Signed 64-bit integers are what the system can wait for directly.
    alignas(128) std::atomic<int64_t> ticket_{0};    // number of the call, its lanes, and how many of them are taken
    alignas(128) std::atomic<int64_t> finished_{0};  // lanes the threads have done
    alignas(128) std::atomic<bool> busy_{false};
    void (*step_)(void*, unsigned) noexcept = nullptr;
    void* context_ = nullptr;
};

} // namespace

bool run_on_team(unsigned lanes, void (*step)(void*, unsigned) noexcept, void* context) noexcept {
#ifdef __APPLE__
    const qos_class_t priority = qos_class_self();
    if (priority == QOS_CLASS_UTILITY || priority == QOS_CLASS_BACKGROUND) return false;
#endif
    // Never destroyed: its threads outlive static destructors.
    static Team& team = *new Team;
    return team.run(lanes, step, context);
}

} // namespace sm::detail::parallel
