#pragma once
// Runs the streamed FFT plans (stream_plan.hpp): commits the whole transform
// first, then loads the input band by band into the staging buffer while the
// GPU works its way through the bands (runtime/rendezvous.hpp).
#include "engine.hpp"
#include "stream_plan.hpp"

#include <functional>
#include <memory>

namespace sm::detail::fft::stream {
struct Program; // a plan with its pipelines

// The caller's rows, in scalars of its precision.
struct Source {
    const void* data = nullptr;
    bool wide = false;           // double precision
    bool complex_points = true;  // two scalars make one staged point (complex or packed real input), or one does
    uint64_t have = 0;           // scalars per row
    uint64_t used = 0;           // ... of which the leading ones are read; the staged row is zero beyond
};

// The program for a request, from the cache when it was built before. Null
// when the planner does not cover the request (the older engine may). Tuned
// programs, for tests, are built anew every time. `passes` finds the older
// engine's for an exact request that is new; none if it cannot be exact.
std::shared_ptr<const Program> program(const Request& request, const Limits& limits, const Tuning* tuning = nullptr,
                                       const std::function<Exact()>& passes = {});
const std::shared_ptr<const Plan>& plan_of(const Program& program);

// Transforms the source's rows. `scale` multiplies the result. The magnitudes
// of a wide source must lie in [floor, ceiling] (or all be zero); otherwise
// SM_ENOTSUP. The result holds plan_of(program)->result_points points in the
// request's precision.
BufferPtr run(sm_context* context, const Program& program, const Source& source, double scale, double floor,
              double ceiling, Profile* profile = nullptr);

// Bit-exact GPU 16x16 tiled transpose of (batch, rows, cols) complex128 buffers
// owned by `context`. Used by strict double-precision 2D/ND FFTs to convert
// strided axis passes into contiguous axis-last passes without altering any bit.
void transpose_c128(sm_context* context, const sm_buffer* src, const sm_buffer* dst,
                    uint64_t batch, uint64_t rows, uint64_t cols);
} // namespace sm::detail::fft::stream
