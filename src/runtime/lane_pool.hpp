#pragma once
// Threads that stay parked between parallel calls, for work that a few lanes share by claiming tasks (see lane_team.hpp).
//
// run_lanes() goes through dispatch_apply. When all its lanes finish at the same moment, as well-balanced ones do, the next
// call's workers were measured to start only about 640 us after that moment on an M1 Ultra. Parked threads start 30-70 us
// after a wake-up whatever came before, and within 6 us if the last call ended a moment ago and they are still spinning.
#include <memory>
#include <type_traits>

namespace sm::detail::parallel {

// Calls step(context, lane) on the calling thread with lane 0, and on parked threads with lanes 1, 2, ... below `lanes` as
// they wake up. Returns when the calling thread's step and all others that began have returned: a lane whose thread comes
// too late never runs, so the lanes that do run must finish the work among themselves. Steps must not throw.
void run_parked(unsigned lanes, void (*step)(void*, unsigned), void* context);

template<class F> void run_parked(unsigned lanes, F&& step) {
    using Step = std::remove_reference_t<F>;
    run_parked(lanes, [](void* context, unsigned lane) noexcept { (*static_cast<Step*>(context))(lane); },
               const_cast<std::remove_const_t<Step>*>(std::addressof(step)));
}

} // namespace sm::detail::parallel
