#pragma once
// The linear filters in single precision on the performance cores.
//
// Copying a large array into the GPU's memory costs the cores almost as much
// as filtering it on the way, because they wait for memory most of the time.
// So the lanes filter in tiles that stay in their caches, read the caller's
// array and write the result in its final dtype: memory is passed once each way.
#include "fir_program.hpp"
#include "single_reader.hpp"

#include <atomic>
#include <memory>
#include <vector>

namespace sm::detail::ndimage::fir {
// Whether LaneFilter can run the whole plan.
bool lanes_cover(const Plan&);
bool lanes_cover(const CompositePlan&);

class LaneFilter {
public:
    // Null when these kernels do not cover the program: composites along three
    // axes, or lines too short for the vector loops.
    static std::unique_ptr<LaneFilter> make(const Program&, const sm_array& input, uint32_t out_dtype, bool dense_safe);
    ~LaneFilter();

    // Picoseconds per element of the result, for 16 lanes of an M1 Ultra.
    double cost() const;
    // Leaves out the first `elements` elements of the result, which must be
    // whole rows (or stacks of them). False if they are not.
    bool skip(uint64_t elements);
    // Before the lanes start: divides the tiles among them.
    void start(sm_context*, void* result, unsigned lanes);
    // Filters tiles until none are left; one call per lane. The reader's
    // statistics then cover the input of these tiles.
    void work(unsigned lane, SingleReader& reader);

private:
    struct Tiles;
    struct Worker;
    LaneFilter();
    bool next(unsigned lane, uint64_t& tile);

    struct alignas(64) Share {
        std::atomic<uint64_t> span{0}; // first tile << 32 | end
    };
    std::unique_ptr<Tiles> tiles_;
    std::vector<Share> shares_;
};
} // namespace sm::detail::ndimage::fir
