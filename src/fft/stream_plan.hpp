#pragma once
// Planner of the streamed FFT engine (stream_engine.cpp). Metal-free, like
// plan.hpp: the engine only encodes what a plan says.
//
// The older engine loads a whole input, transforms it axis by axis between
// buffers and lets the host convert the result. This one plans a call as a
// whole, so that almost all of the arithmetic hides behind the load:
//
//   digits   every transformed length is split into factors ("digits") of at
//            most 256 points, or 4096 along the last axis, one pass each. A
//            pass transforms its digit in place in the staging buffer; the
//            last pass of the call puts every digit where the result has it,
//            in the result's precision, scaled.
//   bands    the input is loaded in bands of one digit (or batch axis). Every
//            pass that does not transform that digit works on complete data
//            as soon as a band is loaded, so it runs band by band while the
//            CPU still loads the next ones. Which digit, and the order of the
//            passes, come from a small cost model.
//   strides  a pass over more than 32 points a large power of two apart can
//            take twenty times as long as the memory allows, because the
//            points' pages compete for the same few entries of the address
//            translation. The staging buffer pads such strides. The result
//            cannot be padded, so the last pass prefers a short digit.
//   real     transforms of 2 H samples run on H complex points; the split of
//            the spectrum is fused with the pass that has whole rows.
//
// Covered: lengths with factors in {2, 3, 5, 7, 11, 13}, for real transforms
// even ones from 4. Everything else is left to the older engine (plan.hpp).
#include "plan.hpp"
#include "fft_pass.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sm::detail::fft::stream {
// One call. The input's points per row are n, n / 2 + 1 for c2r.
struct Request {
    Transform transform = Transform::c2c;
    bool inverse = false;
    bool wide = false;             // double-precision input and result
    bool packed = true;            // the source has complex points (or packed real ones); false: real points to widen
    std::vector<uint64_t> outer;   // every extent but the last, outermost first
    uint32_t axes = 0;             // bit i: outer[i] is transformed
    bool last = false;             // the last axis is transformed ...
    uint64_t n = 0;                // ... to this length (the real side's); otherwise its extent
    bool operator==(const Request&) const = default;
};

enum class Slot : uint8_t { staging, scratch, result };

// One dispatch of sm_fft_pass or sm_fft_split (fft_pass.h).
struct Pass {
    bool split = false;
    uint32_t radix[4] = {1, 1, 1, 1};
    uint32_t a = 1, b = 1;         // columns per threadgroup
    uint32_t threads = 1;
    uint32_t in_kind = SM_FFT_IN_COMPLEX, out_kind = SM_FFT_OUT_C64, flags = 0;
    uint32_t elements = 0;         // float2 of threadgroup memory: which instance of the kernel
    Slot source = Slot::staging, target = Slot::staging;
    uint32_t groups[3] = {1, 1, 1};
    MSFFTPassParams params{};
    bool last = false;             // stores the result: takes the call's scale
};

// Where the host puts the input. Point i of the staged rows, counted row by
// row, lies at offset i % run + sum over the levels of (digit of i / run) *
// stride. `overlap` more points of the next run follow each run's own.
struct Level {
    uint64_t count = 1, stride = 0;
};
struct Load {
    uint64_t rows = 0;             // staged rows
    uint64_t row = 0;              // points per staged row that `run` and the bands count
    uint64_t run = 0;
    uint64_t overlap = 0;
    std::vector<Level> levels;     // outermost first
    // Band [begin, end) of `extent` holds the points i with i / inner % extent
    // in that range: `outer` pieces of (end - begin) * inner points.
    uint64_t outer = 1, extent = 1, inner = 1;
};
struct Band {
    uint64_t begin = 0, end = 1;
    std::vector<Pass> passes;      // may run as soon as the band is loaded
};
struct Plan {
    Load load;
    std::vector<Band> bands;
    std::vector<Pass> rest;        // after all bands
    uint64_t staging_points = 0, scratch_points = 0, result_points = 0; // float2 or double2
    uint32_t passes = 0;           // over the data, a banded pass counting once
    std::string description;
    double predicted_ns = 0;
};

// Overrides of the planner's choices, for tests and tuning: every choice must
// compute the same transform.
struct Tuning {
    std::vector<std::vector<uint32_t>> digits; // per outer axis, then the last one; empty: the planner's
    int32_t band_digit = -2;                   // index into the plan's digits, -1 for none, -2: the planner's
    uint32_t bands = 0;                        // 0: the planner's
    uint32_t pad = UINT32_MAX;                 // elements added to every stride that can be padded; UINT32_MAX: the planner's
};

// Whether there are plans for the call. Cheap.
bool covers(const Request& request);
// Null when the call is not covered.
std::shared_ptr<const Plan> build(const Request& request, const Limits& limits, const Tuning* tuning = nullptr);

// The radices (at most `stages`, each at most 16) one pass splits a digit into; empty if there are none.
std::vector<uint32_t> radices(uint32_t digit, uint32_t stages);
} // namespace sm::detail::fft::stream
