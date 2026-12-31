#pragma once
// Selection networks for rank filters, planned at run time for any footprint and rank.
//
// A rank filter that does not depend on branches can evaluate many pixels at
// once: SIMD lanes hold neighbouring pixels and every step is a min or a max.
// The planner writes such a program for one footprint and rank. It keeps the
// step count per pixel low in three ways:
//   sharing   the samples of one column are sorted once and used by every
//             window that contains the column, in this output row and the next;
//             merged pairs of columns are shared the same way;
//   tiles     the windows of `phases` adjacent pixels have most samples in
//             common: those are merged once, the few others are added per pixel;
//   pruning   once enough samples are known to lie on either side of an entry
//             of a sorted list, it cannot be the wanted rank and is dropped.
//
// A program works on arrays of samples indexed by the tile number t. Sample
// column c of a source row is entry c / phases of the row's phase c % phases,
// so a neighbouring tile is the same array read one entry further on.
#include <cstdint>
#include <vector>

namespace sm::detail::ndimage::network {

enum class Kind : uint8_t {
    sort,     // a values -> a sorted values
    merge,    // sorted lists of a and b values -> a + b sorted values
    partial,  // partial_merges[a]: some ranks of the merged list only
    pair,     // 2 values -> their minimum, their maximum
    low,      // 2 values -> their minimum
    high,     // 2 values -> their maximum
    select,   // a pairs, b single values -> the least of the pairs' maxima and the singles
};

// The sorted merge of lists of a and b entries, ranks first .. first + count - 1.
// These are compiled as units because they carry the common medians.
struct PartialMerge {
    uint8_t a, b, first, count;
    bool lists;  // too many operands to address one by one: both inputs must be in consecutive registers
};
inline constexpr PartialMerge partial_merges[] = {
    {3, 3, 1, 4, false},     // 3x3 median: a pair of columns
    {10, 10, 7, 6, true},    // 5x5 median: two pairs of columns (consecutive registers -> 2 GP ptrs)
    {10, 10, 7, 6, false},
    // For a 5x5 quartile, each pair of columns needs only its lowest or
    // highest seven values. Merge those shorter lists to the six candidates
    // that can still win after the fifth column is added.
    {5, 5, 0, 7, true},
    {5, 5, 3, 7, true},
    {7, 7, 1, 6, true},
    {7, 7, 7, 6, true},
    {10, 10, 1, 6, true},
    {10, 10, 1, 6, false},
    {10, 10, 13, 6, true},
    {10, 10, 13, 6, false},
    {14, 14, 3, 22, true},   // 7x7 median: two pairs of columns, then a third
    {22, 14, 14, 8, true},
    {9, 9, 4, 10, true},     // 3x3x3 median: a pair of columns (consecutive registers -> 2 GP ptrs)
    {9, 9, 4, 10, false},
};
inline constexpr int max_sort = 9, max_merge = 8, max_select = 10;

// Entry t of an operand is entry t + shift of a register, or of a source array if value < 0:
// ~value = source row * phases + phase.
struct Operand {
    int32_t value = 0;
    int32_t shift = 0;
};

struct Instruction {
    Kind kind;
    uint8_t a = 0, b = 0;
    uint8_t inputs = 0, outputs = 0;
    uint32_t first = 0;  // operands[first ..]: the inputs, then the outputs, which are consecutive registers
                         // except for a pair
    int32_t reach = 0;   // tiles computed beyond the requested ones
};

struct Program {
    int phases = 1;     // adjacent pixels per tile: 1, 2 or 4
    int rows = 1;       // output rows computed together
    int sources = 0;    // source rows read
    int lead = 0;       // sample column of the leftmost tap of pixel 0
    int reach = 0;      // tiles read beyond the requested ones
    int registers = 0;  // arrays needed
    std::vector<Instruction> code;
    std::vector<Operand> operands;
    std::vector<Operand> results;  // rows x phases
    double cycles = 0;             // estimated cost of one vector of tiles
};

struct Tap {
    int row = 0;     // source row
    int column = 0;  // sample column relative to the leftmost tap
};

// taps[k] are the taps of output row k (one or two rows, of the same footprint).
Program plan(const std::vector<std::vector<Tap>>& taps, int sources, int rank);

} // namespace sm::detail::ndimage::network
