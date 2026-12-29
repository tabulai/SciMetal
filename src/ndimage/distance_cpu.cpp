// Exact Euclidean distance transform of a 2-D byte mask on CPU lanes.
//
// The squared distance of a pixel is the least of (x - c)^2 + v(c)^2 over all columns c, where v(c) is the vertical distance
// from the pixel's row to the nearest zero of column c. A strip of rows gets its vertical distances from a sweep up and a
// sweep down; then each row is solved by itself, in two steps:
//   near_row   finds all squares under 255, in bytes, by trying columns further and further away
//   far_row    finds the others from the lower envelope of the parabolas (x - c)^2 + v(c)^2
// The vertical distances must be right only where they matter. A strip is first tried with nothing but the 15 rows on either
// side in view, which settles every square under 255. Only if one is left do all strips exchange their columns' zeros.
#include "segmentation_cpu.hpp"

#include "core/array.hpp"
#include "lane_team.hpp"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>

#include <cmath>
#include <cstring>

namespace sm::detail::ndimage {
namespace {

constexpr uint8_t open = 255; // in bytes: not known, or 255 and more

struct Roots {
    alignas(64) double one[256];    // sqrt(i)
    alignas(64) double two[256][2]; // sqrt(i % 16), sqrt(i / 16)
    Roots() {
        for (int i = 0; i < 256; ++i) one[i] = std::sqrt(double(i));
        for (int i = 0; i < 256; ++i) {
            two[i][0] = one[i & 15];
            two[i][1] = one[i >> 4];
        }
    }
};

const Roots& roots() {
    static const Roots table;
    return table;
}

uint64_t pack(uint8x16_t (*test)(uint8x16_t), const uint8_t* bytes) {
    return simd::pack_mask64_u8(test(vld1q_u8(bytes)), test(vld1q_u8(bytes + 16)), test(vld1q_u8(bytes + 32)), test(vld1q_u8(bytes + 48)));
}

// The first set bit at or after `from`, or `limit`.
uint32_t next_bit(const uint64_t* bits, uint32_t from, uint32_t limit) {
    if (from >= limit) return limit;
    uint32_t word = from / 64;
    uint64_t left = bits[word] >> (from & 63) << (from & 63);
    while (!left) {
        if (++word >= (limit + 63) / 64) return limit;
        left = bits[word];
    }
    return std::min(limit, word * 64 + uint32_t(__builtin_ctzll(left)));
}

// The last set bit at or before `from`, or `none`.
uint32_t last_bit(const uint64_t* bits, uint32_t from, uint32_t none) {
    uint32_t word = from / 64;
    uint64_t left = bits[word] << (63 - (from & 63)) >> (63 - (from & 63));
    while (!left) {
        if (!word) return none;
        left = bits[--word];
    }
    return word * 64 + 63 - uint32_t(__builtin_clzll(left));
}

class DistanceTransform {
public:
    DistanceTransform(const uint8_t* mask, uint32_t height, uint32_t width, double* out, unsigned lanes)
        : mask_(mask), out_(out), height_(height), width_(width), blocks_((width + 63) / 64), wide_(blocks_ * 64), lanes_(lanes),
          strips_(parallel::cut_strips(height, lanes, 64, 16)), count_(uint32_t(strips_.size() - 1)), done_(count_) {
        for (uint32_t strip = 0; strip < count_; ++strip) tallest_ = std::max(tallest_, strips_[strip + 1] - strips_[strip]);
    }

    uint64_t scratch_bytes() { return lay_out(nullptr); }

    void run(uint8_t* scratch) {
        lay_out(scratch);
        constexpr uint32_t columns = 256;
        const uint32_t groups = (wide_ + columns - 1) / columns;
        std::atomic<bool> hard{false}, any_zero{false};
        parallel::LaneTeam team(lanes_);
        team.run([&](unsigned lane) {
            Lane work = lane_memory(lane);
            team.work(lane, 0, count_, [&](uint32_t strip) {
                if (hard.load(std::memory_order_relaxed)) return;
                if (solve<false>(strip, work)) done_[strip] = 1;
                else hard.store(true, std::memory_order_relaxed);
            });
            if (!hard.load(std::memory_order_relaxed)) return; // whoever makes it hard goes on, alone if need be
            team.wait(0, count_);
            team.work_and_wait(lane, 1, count_, [&](uint32_t strip) { find_zeros(strip); });
            team.work_and_wait(lane, 2, groups, [&](uint32_t group) {
                if (link_strips(group * columns, std::min(wide_, (group + 1) * columns))) any_zero.store(true, std::memory_order_relaxed);
            });
            team.work(lane, 3, count_, [&](uint32_t strip) {
                if (done_[strip]) return;
                if (any_zero.load(std::memory_order_relaxed)) solve<true>(strip, work);
                else measure_from_corner(strip);
            });
        });
    }

private:
    static constexpr uint32_t view = 15;  // rows in view next to a strip that is tried alone
    static constexpr uint32_t margin = 64;

    struct Lane {
        // Vertical distances, per column: to the zero below (all rows of the strip) and above (the current row).
        uint8_t *below, *above, *outside;
        uint8_t* cost;              // squares of the vertical distances up to 15, else `open`; with a margin on both sides
        uint8_t* near;              // squares found by near_row
        uint8_t* most_near;         // largest one in each block of 64
        uint32_t* far;              // squares found by far_row
        uint64_t *open_bits, *zero_bits;
        // For one stretch: vertical distances, their squares, and the sites on the envelope with their heights.
        uint16_t* vertical;
        uint32_t *square, *site;
        int64_t* height;
        uint32_t most_far;          // at least the largest square in the current row
        uint16_t limit;             // no distance in the current row is larger
    };

    template<class T> static void take(T*& array, uint8_t* base, uint64_t& used, uint64_t count) {
        array = reinterpret_cast<T*>(reinterpret_cast<uintptr_t>(base) + used);
        used += (count * sizeof(T) + 127) & ~uint64_t{127};
    }

    uint64_t lay_out(uint8_t* scratch) {
        uint64_t used = 0;
        const uint64_t cells = uint64_t(count_) * wide_;
        take(first_zero_, scratch, used, cells);
        take(after_last_zero_, scratch, used, cells);
        take(up_, scratch, used, cells);
        take(down_, scratch, used, cells);
        lanes_at_ = scratch ? scratch + used : nullptr;
        uint64_t each = 0;
        lay_out_lane(nullptr, each);
        lane_bytes_ = each + 128; // keeps lanes off each other's prefetched lines
        return used + lanes_ * lane_bytes_;
    }

    Lane lay_out_lane(uint8_t* base, uint64_t& used) const {
        Lane lane{};
        take(lane.below, base, used, uint64_t(tallest_) * wide_);
        take(lane.above, base, used, wide_);
        take(lane.outside, base, used, wide_);
        take(lane.cost, base, used, wide_ + 2 * margin);
        lane.cost = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(lane.cost) + margin);
        take(lane.near, base, used, wide_);
        take(lane.most_near, base, used, blocks_);
        take(lane.far, base, used, wide_ + 16);
        take(lane.open_bits, base, used, blocks_);
        take(lane.zero_bits, base, used, blocks_);
        take(lane.vertical, base, used, wide_ + 64);
        lane.vertical = reinterpret_cast<uint16_t*>(reinterpret_cast<uintptr_t>(lane.vertical) + 32);
        take(lane.square, base, used, wide_ + 32);
        take(lane.site, base, used, wide_ + 1);
        take(lane.height, base, used, wide_ + 1);
        return lane;
    }

    Lane lane_memory(unsigned lane) const {
        uint64_t used = 0;
        return lay_out_lane(lanes_at_ + lane * lane_bytes_, used);
    }

    // Calls use(x, foreground) for every 16 columns of row y, with 0xff bytes for nonzero pixels and past the right edge.
    template<class F> void for_row(uint32_t y, F&& use) const {
        const uint8_t* const row = mask_ + uint64_t(y) * width_;
        uint32_t x = 0;
        for (; x + 16 <= width_; x += 16) {
            const uint8x16_t pixels = vld1q_u8(row + x);
            use(x, vtstq_u8(pixels, pixels));
        }
        if (x < width_) {
            uint8_t tail[16];
            std::memset(tail, 1, sizeof tail);
            std::memcpy(tail, row + x, width_ - x);
            const uint8x16_t pixels = vld1q_u8(tail);
            use(x, vtstq_u8(pixels, pixels));
        }
    }

    // From row y, which is next to a strip, and up to 14 rows further away from it: rows between y and the first zero.
    void look_outside(uint8_t* rows, int64_t y, int step) const {
        std::memset(rows, open, wide_);
        for (uint32_t r = 0; r < view && y >= 0 && y < int64_t(height_); ++r, y += step) {
            const uint8x16_t row = vdupq_n_u8(uint8_t(r));
            uint8x16_t most = vdupq_n_u8(0);
            for_row(uint32_t(y), [&](uint32_t x, uint8x16_t foreground) {
                const uint8x16_t least = vminq_u8(vld1q_u8(rows + x), vorrq_u8(row, foreground));
                vst1q_u8(rows + x, least);
                most = vmaxq_u8(most, least);
            });
            if (vmaxvq_u8(most) != open) return;
        }
    }

    // For every column of a strip: its first row with a zero (or 255), and the row after the last one (or 0).
    void find_zeros(uint32_t strip) const {
        uint8_t* const first = first_zero_ + uint64_t(strip) * wide_;
        uint8_t* const after = after_last_zero_ + uint64_t(strip) * wide_;
        std::memset(first, 255, wide_);
        std::memset(after, 0, wide_);
        const uint32_t begin = strips_[strip], rows = strips_[strip + 1] - begin;
        uint32_t seen = 0;
        for (bool all = false; seen < rows && !all; ++seen) { // down, until all columns had one
            const uint8x16_t row = vdupq_n_u8(uint8_t(seen)), next = vdupq_n_u8(uint8_t(seen + 1));
            uint8x16_t most = vdupq_n_u8(0);
            for_row(begin + seen, [&](uint32_t x, uint8x16_t foreground) {
                const uint8x16_t least = vminq_u8(vld1q_u8(first + x), vorrq_u8(row, foreground));
                vst1q_u8(first + x, least);
                vst1q_u8(after + x, vbslq_u8(foreground, vld1q_u8(after + x), next));
                most = vmaxq_u8(most, least);
            });
            all = vmaxvq_u8(most) != 255;
        }
        const uint8x16_t half = vdupq_n_u8(uint8_t(seen));
        for (uint32_t next = rows; next > seen; --next) { // up, until all columns had one again
            uint8x16_t all = vdupq_n_u8(255);
            for_row(begin + next - 1, [&](uint32_t x, uint8x16_t foreground) {
                const uint8x16_t most = vmaxq_u8(vld1q_u8(after + x), vbicq_u8(vdupq_n_u8(uint8_t(next)), foreground));
                vst1q_u8(after + x, most);
                all = vandq_u8(all, vcgtq_u8(most, half));
            });
            if (vminvq_u8(all)) return;
        }
    }

    // For columns [begin, end), whole vectors: how far the nearest zeros outside every strip are, up from its first row and
    // down from its last one, or 65535. Returns whether these columns hold any zero.
    bool link_strips(uint32_t begin, uint32_t end) const {
        const uint16x8_t none = vdupq_n_u16(65535), one = vdupq_n_u16(1), missing = vdupq_n_u16(255);
        uint8x16_t least = vdupq_n_u8(255);
        const auto at = [&](auto* array, uint32_t strip) { return array + uint64_t(strip) * wide_; };
        for (uint32_t x = begin; x < end; x += 8) {
            vst1q_u16(up_ + x, none);
            vst1q_u16(at(down_, count_ - 1) + x, none);
        }
        for (uint32_t strip = 0; strip + 1 < count_; ++strip) {
            const uint16x8_t rows = vdupq_n_u16(uint16_t(strips_[strip + 1] - strips_[strip]));
            for (uint32_t x = begin; x < end; x += 8) {
                const uint16x8_t after = vmovl_u8(vld1_u8(at(after_last_zero_, strip) + x));
                const uint16x8_t further = vqaddq_u16(vld1q_u16(at(up_, strip) + x), rows);
                const uint16x8_t here = vaddq_u16(vsubq_u16(rows, after), one);
                vst1q_u16(at(up_, strip + 1) + x, vbslq_u16(vceqzq_u16(after), further, here));
            }
        }
        for (uint32_t strip = count_; strip-- > 0;) {
            const uint16x8_t rows = vdupq_n_u16(uint16_t(strips_[strip + 1] - strips_[strip]));
            for (uint32_t x = begin; x < end; x += 16) least = vminq_u8(least, vld1q_u8(at(first_zero_, strip) + x));
            if (!strip) break;
            for (uint32_t x = begin; x < end; x += 8) {
                const uint16x8_t first = vmovl_u8(vld1_u8(at(first_zero_, strip) + x));
                const uint16x8_t further = vqaddq_u16(vld1q_u16(at(down_, strip) + x), rows);
                vst1q_u16(at(down_, strip - 1) + x, vbslq_u16(vceqq_u16(first, missing), further, vaddq_u16(first, one)));
            }
        }
        return vminvq_u8(least) != 255;
    }

    // Solves the rows of a strip. Linked: up_ and down_ hold the zeros outside it. Otherwise only `view` rows on either side
    // are looked at. Squares under 255 are still exact, because whatever is out of view is at least 16 rows away. Returns
    // false at the first pixel that needs more.
    template<bool Linked> bool solve(uint32_t strip, Lane& lane) const {
        const uint32_t begin = strips_[strip], rows = strips_[strip + 1] - begin;
        if (!rows) return true;
        const uint16_t *const up = up_ + uint64_t(strip) * wide_, *const down = down_ + uint64_t(strip) * wide_;
        const uint8x16_t one = vdupq_n_u8(1), none = vdupq_n_u8(open);
        const uint8x16_t squares = {0, 1, 4, 9, 16, 25, 36, 49, 64, 81, 100, 121, 144, 169, 196, 225};
        if constexpr (Linked) {
            const auto narrow = [](uint8_t* to, const uint16_t* from) { // 255 for 255 and more; one less, as from the row outside
                const uint16x8_t less = vdupq_n_u16(1);
                vst1q_u8(to, vqmovn_high_u16(vqmovn_u16(vsubq_u16(vld1q_u16(from), less)), vsubq_u16(vld1q_u16(from + 8), less)));
            };
            for (uint32_t x = 0; x < wide_; x += 16) {
                narrow(lane.above + x, up + x);
                narrow(lane.outside + x, down + x);
            }
        } else {
            look_outside(lane.above, int64_t(begin) - 1, -1);
            look_outside(lane.outside, int64_t(begin) + rows, 1);
        }
        for (uint32_t r = rows; r-- > 0;) {
            uint8_t* const below = lane.below + uint64_t(r) * wide_;
            const uint8_t* const next = r + 1 == rows ? lane.outside : below + wide_;
            for_row(begin + r, [&](uint32_t x, uint8x16_t foreground) {
                vst1q_u8(below + x, vandq_u8(vqaddq_u8(vld1q_u8(next + x), one), foreground));
            });
        }
        std::memset(lane.cost - margin, open, wide_ + 2 * margin); // there are no sites past the edges
        lane.limit = 65535;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t* const below = lane.below + uint64_t(r) * wide_;
            for_row(begin + r, [&](uint32_t x, uint8x16_t foreground) {
                const uint8x16_t above = vandq_u8(vqaddq_u8(vld1q_u8(lane.above + x), one), foreground);
                vst1q_u8(lane.above + x, above);
                vst1q_u8(lane.cost + x, vqtbx1q_u8(none, squares, vminq_u8(above, vld1q_u8(below + x))));
            });
            lane.most_far = 254;
            if (near_row(lane)) {
                if constexpr (!Linked) return false;
                far_row(lane, below, up, down, uint16_t(r), uint16_t(rows - 1 - r));
            }
            // One row further down, no distance can have grown by more than 1.
            lane.limit = uint16_t(std::min(65535.0, std::sqrt(double(lane.most_far)) + 1));
            write_row(lane, out_ + uint64_t(begin + r) * width_);
        }
        return true;
    }

    // Finds the squares under 255 in a row and marks the others `open`. Returns whether there are any.
    bool near_row(Lane& lane) const {
        const auto least_cost = [&](uint32_t block) -> unsigned {
            if (block >= blocks_) return open;
            const uint8_t* const cost = lane.cost + uint64_t(block) * 64;
            return vminvq_u8(vminq_u8(vminq_u8(vld1q_u8(cost), vld1q_u8(cost + 16)), vminq_u8(vld1q_u8(cost + 32), vld1q_u8(cost + 48))));
        };
        bool any_open = false;
        unsigned before = open, here = least_cost(0);
        for (uint32_t block = 0; block < blocks_; ++block) {
            const uint8_t* const cost = lane.cost + uint64_t(block) * 64;
            const unsigned after = least_cost(block + 1), least = std::min({before, here, after});
            uint8x16_t best[4];
            for (int i = 0; i < 4; ++i) best[i] = vld1q_u8(cost + 16 * i);
            if (const uint32_t pixels = width_ - block * 64; pixels < 64) { // zero past the edge, not to look open
                uint8_t inside[64] = {};
                std::memset(inside, 255, pixels);
                for (int i = 0; i < 4; ++i) best[i] = vandq_u8(best[i], vld1q_u8(inside + 16 * i));
            }
            unsigned most = open;
            if (least != open) {
                // Once dx^2 plus the least cost around reaches the largest square, no column further away can help.
                for (int dx = 1; dx <= 15 && unsigned(dx * dx) + least < most; ++dx) {
                    const uint8x16_t square = vdupq_n_u8(uint8_t(dx * dx));
                    for (int i = 0; i < 4; ++i) {
                        const uint8_t* const at = cost + 16 * i;
                        best[i] = vminq_u8(best[i], vqaddq_u8(vminq_u8(vld1q_u8(at - dx), vld1q_u8(at + dx)), square));
                    }
                    most = vmaxvq_u8(vmaxq_u8(vmaxq_u8(best[0], best[1]), vmaxq_u8(best[2], best[3])));
                }
            }
            for (int i = 0; i < 4; ++i) vst1q_u8(lane.near + uint64_t(block) * 64 + 16 * i, best[i]);
            lane.most_near[block] = uint8_t(most);
            any_open |= most == open;
            before = here;
            here = after;
        }
        return any_open;
    }

    // Finds the squares that near_row left open. Zeros split the row into stretches that do not affect each other.
    void far_row(Lane& lane, const uint8_t* below, const uint16_t* up, const uint16_t* down, uint16_t rows_up, uint16_t rows_down) const {
        for (uint32_t block = 0; block < blocks_; ++block) {
            const uint64_t x = uint64_t(block) * 64;
            lane.zero_bits[block] = pack([](uint8x16_t v) { return vceqzq_u8(v); }, lane.above + x);
            lane.open_bits[block] = lane.most_near[block] == open ? pack([](uint8x16_t v) { return vceqq_u8(v, vdupq_n_u8(open)); }, lane.near + x) : 0;
        }
        for (uint32_t x = 0; (x = next_bit(lane.open_bits, x, width_)) < width_;) {
            const uint32_t begin = last_bit(lane.zero_bits, x, 0), after = next_bit(lane.zero_bits, x, width_);
            const uint32_t end = std::min(after, width_ - 1); // the zeros at both ends belong to the stretch
            const uint32_t count = end - begin + 1;
            const uint16x8_t add_up = vdupq_n_u16(rows_up), add_down = vdupq_n_u16(rows_down), mark = vdupq_n_u16(open);
            for (uint32_t i = 0; i < count; i += 8) {
                const uint16x8_t a = vmovl_u8(vld1_u8(lane.above + begin + i)), b = vmovl_u8(vld1_u8(below + begin + i));
                // At 255, there is no zero on this side within the strip.
                const uint16x8_t to_above = vbslq_u16(vceqq_u16(a, mark), vqaddq_u16(vld1q_u16(up + begin + i), add_up), a);
                const uint16x8_t to_below = vbslq_u16(vceqq_u16(b, mark), vqaddq_u16(vld1q_u16(down + begin + i), add_down), b);
                const uint16x8_t least = vminq_u16(to_above, to_below);
                vst1q_u16(lane.vertical + i, least);
                vst1q_u32(lane.square + i, vmull_u16(vget_low_u16(least), vget_low_u16(least)));
                vst1q_u32(lane.square + i + 4, vmull_high_u16(least, least));
            }
            envelope(lane, count, x - begin, last_bit(lane.open_bits, end, x) - begin, lane.far + begin);
            x = after;
        }
    }

    // Solves pixels from..to of a stretch of columns with the vertical distances in `lane`, by their offset in it.
    void envelope(Lane& lane, uint32_t count, uint32_t from, uint32_t to, uint32_t* far) const {
        uint16_t* const vertical = lane.vertical;
        const uint32_t* const square = lane.square;
        uint32_t* const site = lane.site;
        int64_t* const height = lane.height;
        // A site c is the best one of pixel x if the point (c, c^2 + v(c)^2) is on the lower convex hull of all such points
        // and x is between the half slopes on either side of it. Most sites are never the best one but in their own column:
        // to pixels on its right, c is no better than c + 1 unless v(c) < v(c + 1), and likewise on the left. Nor are
        // sites that are further away than any distance in this row can be.
        vertical[-1] = vertical[count] = 0;
        const uint16x8_t limit = vdupq_n_u16(lane.limit);
        int64_t sites = 0;
        for (uint32_t i = 0; i < count; i += 16) {
            const auto useful = [&](const uint16_t* at) {
                const uint16x8_t own = vld1q_u16(at);
                return vandq_u16(vcleq_u16(own, limit), vorrq_u16(vcgtq_u16(vld1q_u16(at - 1), own), vcgtq_u16(vld1q_u16(at + 1), own)));
            };
            const uint16x8_t low = useful(vertical + i), high = useful(vertical + i + 8);
            const uint8x16_t both = vuzp1q_u8(vreinterpretq_u8_u16(low), vreinterpretq_u8_u16(high));
            uint64_t keep = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(both), 4)), 0) & 0x1111111111111111ull;
            if (count - i < 16) keep &= (uint64_t{1} << 4 * (count - i)) - 1;
            for (; keep; keep &= keep - 1) {
                const uint32_t next = i + uint32_t(__builtin_ctzll(keep)) / 4;
                const int64_t top = int64_t(square[next]) + int64_t(next) * next;
                // Drop the last site while it lies on or above the line from the one before it to the next.
                while (sites >= 2 && (height[sites - 1] - height[sites - 2]) * int64_t(next - site[sites - 1]) >=
                                         (top - height[sites - 1]) * int64_t(site[sites - 1] - site[sites - 2]))
                    --sites;
                site[sites] = next;
                height[sites++] = top;
            }
        }
        const uint32_t stop = to + 1;
        uint32x4_t most = vdupq_n_u32(0);
        uint32_t x = from;
        for (int64_t i = 0; i < sites && x < stop; ++i) {
            uint32_t end = stop; // the first pixel that the next site serves as well or better
            if (i + 1 < sites) {
                const int64_t rise = height[i + 1] - height[i], run = 2 * int64_t(site[i + 1] - site[i]);
                end = rise <= 0 ? 0 : uint32_t(std::min<int64_t>(stop, (rise + run - 1) / run));
            }
            if (end <= x) continue;
            const uint32x4_t center = vdupq_n_u32(site[i]), base = vdupq_n_u32(square[site[i]]);
            for (uint32_t at = x; at < end; at += 4) { // may run over; the next site's pixels are written later
                const uint32x4_t dx = vsubq_u32(vaddq_u32(vdupq_n_u32(at), uint32x4_t{0, 1, 2, 3}), center);
                const uint32x4_t best = vminq_u32(vld1q_u32(square + at), vmlaq_u32(base, dx, dx));
                vst1q_u32(far + at, best);
                most = vmaxq_u32(most, best);
            }
            x = end;
        }
        for (; x < stop; x += 4) { // no useful site: all columns are equally far from their zeros
            const uint32x4_t own = vld1q_u32(square + x);
            vst1q_u32(far + x, own);
            most = vmaxq_u32(most, own);
        }
        lane.most_far = std::max(lane.most_far, vmaxvq_u32(most));
    }

    void write_row(const Lane& lane, double* row) const {
        const Roots& root = roots();
        for (uint32_t block = 0; block < blocks_; ++block) {
            const uint32_t pixels = std::min(64u, width_ - block * 64);
            double tail[64], *const out = pixels < 64 ? tail : row + uint64_t(block) * 64;
            const uint8_t* const near = lane.near + uint64_t(block) * 64;
            const unsigned most = lane.most_near[block];
            if (!most) {
                for (int i = 0; i < 64; i += 4) {
                    vst1q_f64(out + i, vdupq_n_f64(0));
                    vst1q_f64(out + i + 2, vdupq_n_f64(0));
                }
            } else if (most < 16) { // two pixels per lookup
                for (int i = 0; i < 64; i += 16) {
                    const uint16x8_t squares = vreinterpretq_u16_u8(vld1q_u8(near + i));
                    const uint64_t pairs = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(vsraq_n_u16(squares, squares, 4))), 0);
                    for (int j = 0; j < 8; j += 2) {
                        const float64x2_t a = vld1q_f64(root.two[pairs >> (8 * j) & 255]), b = vld1q_f64(root.two[pairs >> (8 * j + 8) & 255]);
                        vst1q_f64(out + i + 2 * j, a);
                        vst1q_f64(out + i + 2 * j + 2, b);
                    }
                }
            } else if (most < open) {
                for (int i = 0; i < 64; i += 8) {
                    uint64_t squares;
                    std::memcpy(&squares, near + i, 8);
                    for (int j = 0; j < 8; ++j) out[i + j] = root.one[squares >> (8 * j) & 255];
                }
            } else {
                const uint32_t* const far = lane.far + uint64_t(block) * 64;
                const uint32x4_t mark = vdupq_n_u32(open);
                for (int i = 0; i < 64; i += 8) {
                    const uint16x8_t squares = vmovl_u8(vld1_u8(near + i));
                    const auto four = [&](int j, uint32x4_t square) {
                        square = vbslq_u32(vceqq_u32(square, mark), vld1q_u32(far + i + j), square);
                        vst1q_f64(out + i + j, vsqrtq_f64(vcvtq_f64_u64(vmovl_u32(vget_low_u32(square)))));
                        vst1q_f64(out + i + j + 2, vsqrtq_f64(vcvtq_f64_u64(vmovl_high_u32(square))));
                    };
                    four(0, vmovl_u16(vget_low_u16(squares)));
                    four(4, vmovl_high_u16(squares));
                }
            }
            if (pixels < 64) std::memcpy(row + uint64_t(block) * 64, tail, pixels * sizeof(double));
        }
    }

    // Without any zero, SciPy measures from row -1, column 0.
    void measure_from_corner(uint32_t strip) const {
        for (uint32_t y = strips_[strip]; y < strips_[strip + 1]; ++y) {
            double* const row = out_ + uint64_t(y) * width_;
            const uint64_t height = uint64_t(y + 1) * (y + 1);
            for (uint64_t x = 0; x < width_; ++x) row[x] = std::sqrt(double(height + x * x));
        }
    }

    const uint8_t* mask_;
    double* out_;
    uint32_t height_, width_, blocks_, wide_; // blocks of 64 columns; wide_: their total width
    unsigned lanes_;
    std::vector<uint32_t> strips_;            // first row of each strip, then height_
    uint32_t count_, tallest_ = 0;            // strips; rows of the tallest one
    std::vector<uint8_t> done_;               // strips solved in the first attempt
    // Per strip and column, see find_zeros() and link_strips().
    uint8_t *first_zero_ = nullptr, *after_last_zero_ = nullptr;
    uint16_t *up_ = nullptr, *down_ = nullptr;
    uint8_t* lanes_at_ = nullptr;
    uint64_t lane_bytes_ = 0;
};

} // namespace

bool cpu_can_measure(uint64_t height, uint64_t width) { return height <= 32767 && width <= 32767; }

void cpu_distance_transform(sm_context* context, const uint8_t* mask, uint32_t height, uint32_t width, double* out) {
    const unsigned lanes = std::min(height, parallel::choose_lanes(uint64_t(height) * std::max(width, 64u), 16384)); // rows of blocks
    DistanceTransform transform(mask, height, width, out, lanes);
    const BufferPtr scratch = array::allocate(context, transform.scratch_bytes());
    transform.run(mutable_data(scratch.get()));
}

} // namespace sm::detail::ndimage

#else

namespace sm::detail::ndimage {
bool cpu_can_measure(uint64_t, uint64_t) { return false; }
void cpu_distance_transform(sm_context*, const uint8_t*, uint32_t, uint32_t, double*) {
    throw Error(SM_ENOTSUP, "the CPU distance transform needs an arm64 processor");
}
} // namespace sm::detail::ndimage

#endif
