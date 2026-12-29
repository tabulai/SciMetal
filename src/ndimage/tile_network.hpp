#pragma once
// Selection networks that compute a whole tile of rank-filter outputs at once.
//
// The windows of neighbouring outputs overlap almost completely. A network for
// a tile of, say, 2 x 4 outputs sorts the points that all eight windows share
// once, then halves the tile again and again; each half merges in the further
// points its own windows share and drops every value that can no longer be the
// wanted rank in any of them. All of it is min and max on values held in
// registers: no branches and no indexed scratch memory. A 5 x 5 median takes
// about 63 of them per output instead of 262, an extreme (rank 0 or the last
// one) of a disk little more than one per row of the disk.
//
// The construction follows A. Adams, "Fast median filters using separable
// sorting networks", ACM Transactions on Graphics 40(4), 2021, generalized to
// any footprint, any rank, and up to three axes. Several ways to cut and merge
// the point sets are open at every step; a short local search picks among them.
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace sm::detail::ndimage::tiles {

struct Step {
    enum Kind : uint8_t { Load, Min, Max };
    Kind kind = Load;
    uint16_t a = 0; // Load: the input point, row-major in Program::box; otherwise an earlier step
    uint16_t b = 0;
};

struct Program {
    std::array<uint32_t, 3> tile{1, 1, 1}; // outputs per run, slowest axis first
    std::array<uint32_t, 3> box{1, 1, 1};  // the input points their windows span
    std::vector<Step> steps;               // in an order that keeps few values alive
    std::vector<uint16_t> outputs;         // the step holding each output of the tile, row-major
    uint32_t loads = 0;
    uint32_t operations = 0; // min and max steps
    uint32_t live = 0;       // the most values alive at once
};

struct Window {
    std::vector<std::array<uint16_t, 3>> taps; // distinct offsets from the window's low corner
    std::array<uint32_t, 3> extent{1, 1, 1};
};

// The input points a program can take: larger windows have no network.
constexpr uint32_t max_points = 1024;

// How hard to look for a good program. `effort` bounds the search by the work it
// does, never by time, so equal arguments always give the same program. Its
// cost is one per min or max and `live_weight` per value alive beyond `registers`.
struct Search {
    uint64_t effort = 1'000'000;
    double registers = 60;
    double live_weight = 6;
};

// The program for one tile shape, replayed from a stored search if there is one;
// null when the window is too large or the program would be.
std::unique_ptr<Program> build(const Window&, uint32_t rank, std::array<uint32_t, 3> tile, const Search&);

// The same for the tile shape that runs fastest on the GPU, where a thread's
// registers hold about 80 wide (32-bit) or twice as many narrow values. A tile is
// no longer than `room` along any axis: the outputs there are, of which 8 are enough.
constexpr uint32_t longest_tile = 8;
std::unique_ptr<Program> build_for_gpu(const Window&, uint32_t rank, bool wide,
                                       std::array<uint32_t, 3> room = {longest_tile, longest_tile, longest_tile},
                                       bool wide64 = false);

// The windows with a stored search, and the operations each program must have.
struct StoredCheck {
    Window window;
    uint32_t rank = 0;
    std::array<uint32_t, 3> tile{1, 1, 1};
    uint32_t operations = 0;
};
std::vector<StoredCheck> check_stored_plans();

} // namespace sm::detail::ndimage::tiles
