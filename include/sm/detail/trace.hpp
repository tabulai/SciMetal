#pragma once
#include <cstdio>
#include <cstdlib>
#include <time.h>
namespace sm::detail {
// SCIMETAL_GPU_TRACE=1: time-stamped marks on stderr, on the clock of GPUStartTime.
inline bool trace_enabled() noexcept { static const bool on = std::getenv("SCIMETAL_GPU_TRACE") != nullptr; return on; }
inline void trace_mark(const char* what) noexcept {
    if (trace_enabled()) std::fprintf(stderr, "T %s %llu\n", what, static_cast<unsigned long long>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)));
}
}
