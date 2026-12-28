#pragma once
// Parallel loops on threads of our own, for calls of less than a few milliseconds.
//
// GCD holds back the threads of one dispatch_apply when another has just ended:
// in a loop of short calls every second one waits for 0.5 ms, while its caller
// works alone. The threads here wait for a counter to change and start within
// microseconds. The caller works too, and waits only for lanes that a thread has
// begun: one that wakes up late, or does not exist in a forked child, delays nothing.
#include "sm/detail/parallel.hpp"

#include <type_traits>

namespace sm::detail::parallel {

// Runs step(context, lane) for each lane below `lanes`. False, without having
// run any, if the team is busy with the call of another thread or this thread
// has a low priority, which the team's would not honour.
bool run_on_team(unsigned lanes, void (*step)(void*, unsigned) noexcept, void* context) noexcept;

// As run_lanes, which it falls back on.
template<class F> void run_team(unsigned lanes, F&& fn) {
    lanes = std::min(lanes, max_lanes);
    if (lanes <= 1) {
        if (lanes) fn(0u);
        return;
    }
    struct Job {
        std::remove_reference_t<F>& fn;
        EarliestError error;
    } job{fn, {}};
    const auto step = [](void* context, unsigned lane) noexcept {
        Job& job = *static_cast<Job*>(context);
        try {
            job.fn(lane);
        } catch (const Error& error) {
            job.error.record(lane, error.status, error.what());
        } catch (const std::bad_alloc&) {
            job.error.record(lane, SM_EOOM, "native allocation failed");
        } catch (const std::exception& error) {
            job.error.record(lane, SM_EBACKEND, error.what());
        } catch (...) {
            job.error.record(lane, SM_EBACKEND, "unknown native exception");
        }
    };
    if (!run_on_team(lanes, step, &job)) {
        run_lanes(lanes, fn);
        return;
    }
    job.error.rethrow();
}

} // namespace sm::detail::parallel
