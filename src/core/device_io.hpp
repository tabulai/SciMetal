#pragma once
// Inputs and outputs of a GPU call with as little CPU work as possible.
#include "array.hpp"
#include "runtime/metal_compute.hpp"

#include <string>
#include <vector>

namespace sm::detail::gpu {
// An input as the float32 (or complex64) buffer kernels read. What happens to
// it depends on what it is and where it lies:
//   - inside live storage of this context, such as an earlier result: bound in
//     place, and narrowed by the GPU when it is double precision;
//   - 8- and 16-bit integers: copied as they are and expanded by the GPU;
//   - anything else: converted into a new buffer by the CPU lanes.
class Input {
public:
    // raw_bool as in array::load_single.
    Input(sm_context*, const sm_array&, const array::Shape&, bool raw_bool);
    // True when the constructor left the CPU with nothing to convert, so the
    // whole input can be used at once instead of band by band.
    bool direct() const noexcept { return direct_; }
    // Encodes the GPU's share of the conversion. Call once, before the first
    // dispatch that reads get(), in the same batch or an earlier one.
    void encode(Batch& batch) const { encode(batch, 0, elements_); }
    // The same for elements [begin, end) only, so that what reads them can come
    // right after, while they are still in the GPU's caches. Take ranges in
    // order; `begin` is a multiple of range_step, and so is `end` but for the last.
    static constexpr uint64_t range_step = 16;
    void encode(Batch& batch, uint64_t begin, uint64_t end) const;
    // Runs check(report), which returns why single precision cannot carry the
    // input's values, or "". Before the GPU has run, it knows only what the CPU
    // converted and what a small integer type can hold, and passes everything
    // else; call it again when the batches are done.
    template <class Check> std::string refusal(Check&& check, bool finished) const {
        std::string why;
        for (const array::ConvertReport& report : reports(finished))
            if (why.empty()) why = check(report);
        // Bounds are quick to get and nearly always enough. The values decide.
        return why.empty() || !direct_ ? why : check(exact_report());
    }
    // Commits the batch and waits, unless the values rule the call out first.
    template <class Check> std::string run(Batch& batch, Check&& check) const {
        std::string why = refusal(check, false);
        if (!why.empty()) return why;
        batch.commit_and_wait();
        return refusal(check, true);
    }
    const sm_buffer* get() const noexcept { return single_.get(); }

private:
    std::vector<array::ConvertReport> reports(bool finished) const;
    array::ConvertReport exact_report() const;

    sm_context* context_;
    const sm_array& array_;
    uint64_t elements_;
    BufferPtr raw_, single_, peaks_;
    const char* kernel_ = nullptr;
    bool direct_ = false;
    array::ConvertReport report_;
};

// Allocates the integer or bool array a float32 result becomes, and encodes
// the cast (array::ndimage_cast_from_float's rules) into the batch.
BufferPtr encode_store(sm_context*, Batch&, const sm_buffer* single, uint32_t dtype, uint64_t elements, bool dense_safe);
} // namespace sm::detail::gpu
