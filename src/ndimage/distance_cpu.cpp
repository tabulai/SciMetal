// Exact Euclidean distance transform of a 2-D byte mask on CPU lanes.
//
// The squared distance of a pixel is the least of (x - c)^2 + v(c)^2 over all columns c, where v(c) is the vertical distance
// from the pixel's row to the nearest zero of column c. A strip of rows gets its vertical distances from a sweep up and a
// sweep down; then each row is solved in a single fused pass:
//   - cost[] is computed on-the-fly one 64-pixel block ahead in registers (no lane.cost buffer)
//   - near_row settles squares < 255 in registers via vextq_u8 (fusing dx=1,2 to eliminate branch mispredicts)
//     and writes settled blocks directly to `out` with streaming stores (stnp)
//   - far_row + envelope writes remaining open pixels directly to `out` (no lane.near, lane.square, or lane.far),
//     emitting exact integer distances without vsqrtq_f64 whenever a same-row zero wins.
#include "segmentation_cpu.hpp"

#include "core/array.hpp"
#include "core/cpu_neon.hpp"
#include "lane_team.hpp"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>

#include <cmath>
#include <cstring>

namespace sm::detail::ndimage {
namespace {

constexpr uint8_t open = 255; // in bytes: not known, or 255 and more
constexpr uint64_t stream_threshold_bytes = uint64_t{12} << 20;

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

template <bool Stream>
inline __attribute__((always_inline)) void store_f64_pair(double* dst, float64x2_t a, float64x2_t b) noexcept {
    if constexpr (Stream) {
        asm volatile("stnp %q1, %q2, [%3]"
                     : "=m"(*reinterpret_cast<char (*)[32]>(dst))
                     : "w"(a), "w"(b), "r"(dst));
    } else {
        vst1q_f64(dst, a);
        vst1q_f64(dst + 2, b);
    }
}

// The first set bit at or after `from`, or `limit`.
inline uint32_t next_bit(const uint64_t* bits, uint32_t from, uint32_t limit) noexcept {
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
inline uint32_t last_bit(const uint64_t* bits, uint32_t from, uint32_t none) noexcept {
    uint32_t word = from / 64;
    uint64_t left = bits[word] << (63 - (from & 63)) >> (63 - (from & 63));
    while (!left) {
        if (!word) return none;
        left = bits[--word];
    }
    return word * 64 + 63 - uint32_t(__builtin_clzll(left));
}

inline __attribute__((always_inline)) uint64_t pack_nibbles16(uint8x16_t v) noexcept {
    const uint16x8_t sq = vreinterpretq_u16_u8(v);
    return vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(vsraq_n_u16(sq, sq, 4))), 0);
}

class DistanceTransform {
public:
    DistanceTransform(const uint8_t* mask, uint32_t height, uint32_t width, double* out, unsigned lanes)
        : mask_(mask), out_(out), height_(height), width_(width), blocks_((width + 63) / 64), wide_(blocks_ * 64),
          lanes_(lanes), stream_(uint64_t(height) * width * sizeof(double) >= stream_threshold_bytes),
          strips_(parallel::cut_strips(height, lanes, width >= 1024 ? 32 : 64, 16)),
          count_(uint32_t(strips_.size() - 1)), done_(count_), kind_(count_) {
        for (uint32_t strip = 0; strip < count_; ++strip)
            tallest_ = std::max(tallest_, strips_[strip + 1] - strips_[strip]);
    }

    uint64_t scratch_bytes() { return lay_out(nullptr); }

    void run(uint8_t* scratch) {
        lay_out(scratch);
        constexpr uint32_t columns = 128;
        const uint32_t groups = (wide_ + columns - 1) / columns;
        std::atomic<bool> hard{false}, any_zero{false};
        parallel::LaneTeam team(lanes_);
        team.run([&](unsigned lane) {
            Lane work = lane_memory(lane);
            team.work(lane, 0, count_, [&](uint32_t strip) {
                if (hard.load(std::memory_order_relaxed)) return;
                if (solve<false>(strip, work, hard)) done_[strip] = 1;
                else hard.store(true, std::memory_order_relaxed);
            });
            if (!hard.load(std::memory_order_relaxed)) return;
            team.wait(0, count_);
            team.work_and_wait(lane, 1, count_, [&](uint32_t strip) { find_zeros(strip); });
            team.work_and_wait(lane, 2, groups, [&](uint32_t group) {
                if (link_strips_reg(group * columns, std::min(wide_, (group + 1) * columns)))
                    any_zero.store(true, std::memory_order_relaxed);
            });
            const bool use_stream = stream_ && (reinterpret_cast<uintptr_t>(out_) & 15u) == 0 && (width_ & 1u) == 0;
            team.work(lane, 3, count_, [&](uint32_t strip) {
                if (done_[strip]) return;
                if (kind_[strip] == 2) {
                    const uint32_t begin = strips_[strip], rows = strips_[strip + 1] - begin;
                    write_strip_zeros(begin, rows, use_stream);
                    return;
                }
                if (any_zero.load(std::memory_order_relaxed)) solve<true>(strip, work, hard);
                else measure_from_corner(strip);
            });
        });
    }

private:
    static constexpr uint32_t view = 15; // rows in view next to a strip that is tried alone

    struct Lane {
        // Vertical distances, per column: to the zero below (all rows of the strip) and above (the current row).
        uint8_t *below, *above, *outside;
        uint64_t *open_bits, *zero_bits;
        // For one stretch: vertical distances, and the sites on the envelope with their heights.
        uint16_t* vertical;
        uint32_t* site;
        int64_t* height;
        uint32_t most_far; // at least the largest square in the current row
        uint16_t limit;    // no distance in the current row is larger
    };

    template <class T> static void take(T*& array, uint8_t* base, uint64_t& used, uint64_t count) {
        array = reinterpret_cast<T*>(reinterpret_cast<uintptr_t>(base) + used);
        used += (count * sizeof(T) + 127) & ~uint64_t{127};
    }

    uint64_t lay_out(uint8_t* scratch) {
        uint64_t used = 0;
        const uint64_t cells = uint64_t(count_) * wide_;
        take(first_zero_, scratch, used, cells + 32);
        take(after_last_zero_, scratch, used, cells + 32);
        take(up_, scratch, used, cells + 32);
        take(down_, scratch, used, cells + 32);
        lanes_at_ = scratch ? scratch + used : nullptr;
        uint64_t each = 0;
        lay_out_lane(nullptr, each);
        lane_bytes_ = each + 128; // keeps lanes off each other's prefetched lines
        return used + lanes_ * lane_bytes_;
    }

    Lane lay_out_lane(uint8_t* base, uint64_t& used) const {
        Lane lane{};
        take(lane.below, base, used, uint64_t(tallest_) * wide_ + 32);
        take(lane.above, base, used, wide_ + 32);
        take(lane.outside, base, used, wide_ + 32);
        take(lane.open_bits, base, used, blocks_ + 1);
        take(lane.zero_bits, base, used, blocks_ + 1);
        take(lane.vertical, base, used, wide_ + 64);
        lane.vertical = reinterpret_cast<uint16_t*>(reinterpret_cast<uintptr_t>(lane.vertical) + 32);
        take(lane.site, base, used, wide_ + 1);
        take(lane.height, base, used, wide_ + 1);
        return lane;
    }

    Lane lane_memory(unsigned lane) const {
        uint64_t used = 0;
        return lay_out_lane(lanes_at_ + lane * lane_bytes_, used);
    }

    // Calls use(x, foreground) for every 16 columns of row y, with 0xff bytes for nonzero pixels and past the right edge.
    template <class F> void for_row(uint32_t y, F&& use) const {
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
        for (x = (width_ + 15) & ~15u; x < wide_; x += 16) use(x, vdupq_n_u8(255));
    }

    // Quick test whether a strip is 100% background zeros. Exits on the first nonzero 64-byte chunk.
    bool strip_all_zero(uint32_t begin, uint32_t rows) const noexcept {
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t* const src = mask_ + uint64_t(begin + r) * width_;
            uint32_t x = 0;
            for (; x + 64 <= width_; x += 64) {
                const uint8x16_t a = vorrq_u8(vld1q_u8(src + x), vld1q_u8(src + x + 16));
                const uint8x16_t b = vorrq_u8(vld1q_u8(src + x + 32), vld1q_u8(src + x + 48));
                if (vmaxvq_u8(vorrq_u8(a, b))) return false;
            }
            for (; x + 16 <= width_; x += 16)
                if (vmaxvq_u8(vld1q_u8(src + x))) return false;
            for (; x < width_; ++x)
                if (src[x]) return false;
        }
        return true;
    }

    // From row y, which is next to a strip, and up to 14 rows further away from it: rows between y and the first zero.
    // Returns 1 if all columns settled within view, 0 if some column remained open, -1 if aborted via `hard`.
    int look_outside(uint8_t* rows, int64_t y, int step, const std::atomic<bool>& hard) const {
        std::memset(rows, open, wide_);
        for (uint32_t r = 0; r < view && y >= 0 && y < int64_t(height_); ++r, y += step) {
            if ((r & 3u) == 3u && hard.load(std::memory_order_relaxed)) return -1;
            const uint8x16_t row = vdupq_n_u8(uint8_t(r));
            uint8x16_t most = vdupq_n_u8(0);
            const uint8_t* const src = mask_ + uint64_t(y) * width_;
            uint32_t x = 0;
            for (; x + 16 <= width_; x += 16) {
                const uint8x16_t pixels = vld1q_u8(src + x);
                const uint8x16_t fg = vtstq_u8(pixels, pixels);
                const uint8x16_t least = vminq_u8(vld1q_u8(rows + x), vorrq_u8(row, fg));
                vst1q_u8(rows + x, least);
                most = vmaxq_u8(most, least);
            }
            if (x < width_) {
                uint8_t tail[16];
                std::memset(tail, 1, sizeof tail);
                std::memcpy(tail, src + x, width_ - x);
                const uint8x16_t fg = vtstq_u8(vld1q_u8(tail), vld1q_u8(tail));
                const uint8x16_t least = vminq_u8(vld1q_u8(rows + x), vorrq_u8(row, fg));
                vst1q_u8(rows + x, least);
                most = vmaxq_u8(most, least);
            }
            if (vmaxvq_u8(most) != open) return 1;
        }
        return 0;
    }

    // Proves row `begin` has an open pixel (d >= 16 from any zero) in O(16 rows) when look_outside(above) left open cols.
    bool top_row_provably_open(const uint8_t* above, uint32_t begin, uint32_t rows) const noexcept {
        if (width_ < 32 || begin + 16 > height_) return false;
        const uint32_t check_rows = std::min(16u, height_ - begin);
        if (check_rows < 16) return false;
        (void)rows;
        // Scan 32-column aligned chunks: if all 32 columns have above == open AND mask[begin..begin+15] all nonzero,
        // then pixel (begin, x + 15) has no zero within radius 15 in any direction -> d^2 >= 256!
        const uint8x16_t none = vdupq_n_u8(open);
        for (uint32_t x = 0; x + 32 <= width_; x += 32) {
            const uint8x16_t a0 = vceqq_u8(vld1q_u8(above + x), none);
            const uint8x16_t a1 = vceqq_u8(vld1q_u8(above + x + 16), none);
            if (!vminvq_u8(vandq_u8(a0, a1))) continue;
            uint8x16_t ok0 = vdupq_n_u8(255), ok1 = vdupq_n_u8(255);
            for (uint32_t r = 0; r < 16; ++r) {
                const uint8_t* const src = mask_ + uint64_t(begin + r) * width_ + x;
                const uint8x16_t p0 = vld1q_u8(src), p1 = vld1q_u8(src + 16);
                ok0 = vandq_u8(ok0, vtstq_u8(p0, p0));
                ok1 = vandq_u8(ok1, vtstq_u8(p1, p1));
                if (!vminvq_u8(vandq_u8(ok0, ok1))) break;
            }
            if (vminvq_u8(vandq_u8(ok0, ok1))) return true;
        }
        return false;
    }

    void write_strip_zeros(uint32_t begin, uint32_t rows, bool use_stream) const noexcept {
        double* const base = out_ + uint64_t(begin) * width_;
        const uint64_t total = uint64_t(rows) * width_;
        if (use_stream) {
            const float64x2_t z = vdupq_n_f64(0.0);
            uint64_t i = 0;
            for (; i + 8 <= total; i += 8) {
                store_f64_pair<true>(base + i, z, z);
                store_f64_pair<true>(base + i + 4, z, z);
            }
            for (; i + 4 <= total; i += 4) store_f64_pair<true>(base + i, z, z);
            for (; i < total; ++i) base[i] = 0.0;
        } else {
            std::memset(base, 0, total * sizeof(double));
        }
    }

    // For every column of a strip: its first row with a zero (or 255), and the row after the last one (or 0).
    // Classifies uniform strips (all-zero: kind_=2, all-foreground: kind_=3, identical mixed rows: kind_=1)
    // via read-only 64-byte SIMD scans so find_zeros avoids writing first/after and link_strips_reg avoids
    // dirty cross-core snoops completely.
    void find_zeros(uint32_t strip) {
        if (kind_[strip] == 2) return; // already proven all-zero in pass 0
        const uint32_t begin = strips_[strip], rows = strips_[strip + 1] - begin;
        if (!rows) {
            kind_[strip] = 3; // empty strip: no zeros, rows=0 identity in link_strips_reg
            return;
        }
        uint8_t* const first = first_zero_ + uint64_t(strip) * wide_;
        uint8_t* const after = after_last_zero_ + uint64_t(strip) * wide_;
        const uint8_t* const ref = mask_ + uint64_t(begin) * width_;
        uint32_t same_rows = 1;
        for (; same_rows < rows; ++same_rows) {
            const uint8_t* const cur = mask_ + uint64_t(begin + same_rows) * width_;
            uint32_t x = 0;
            bool eq = true;
            for (; x + 64 <= width_; x += 64) {
                const uint8x16_t d0 = veorq_u8(vtstq_u8(vld1q_u8(ref + x), vld1q_u8(ref + x)),
                                               vtstq_u8(vld1q_u8(cur + x), vld1q_u8(cur + x)));
                const uint8x16_t d1 = veorq_u8(vtstq_u8(vld1q_u8(ref + x + 16), vld1q_u8(ref + x + 16)),
                                               vtstq_u8(vld1q_u8(cur + x + 16), vld1q_u8(cur + x + 16)));
                const uint8x16_t d2 = veorq_u8(vtstq_u8(vld1q_u8(ref + x + 32), vld1q_u8(ref + x + 32)),
                                               vtstq_u8(vld1q_u8(cur + x + 32), vld1q_u8(cur + x + 32)));
                const uint8x16_t d3 = veorq_u8(vtstq_u8(vld1q_u8(ref + x + 48), vld1q_u8(ref + x + 48)),
                                               vtstq_u8(vld1q_u8(cur + x + 48), vld1q_u8(cur + x + 48)));
                if (vmaxvq_u8(vorrq_u8(vorrq_u8(d0, d1), vorrq_u8(d2, d3)))) {
                    eq = false;
                    break;
                }
            }
            if (eq) {
                for (; x < width_; ++x) {
                    if ((ref[x] != 0) != (cur[x] != 0)) {
                        eq = false;
                        break;
                    }
                }
            }
            if (!eq) break;
        }
        const uint8x16_t vsame = vdupq_n_u8(uint8_t(same_rows)), none = vdupq_n_u8(255), zero_v = vdupq_n_u8(0);
        uint8x16_t most0 = zero_v, least0 = none;
        uint32_t x = 0;
        for (; x + 16 <= width_; x += 16) {
            const uint8x16_t fg = vtstq_u8(vld1q_u8(ref + x), vld1q_u8(ref + x));
            most0 = vmaxq_u8(most0, fg);
            least0 = vminq_u8(least0, fg);
        }
        for (; x < width_; ++x) {
            if (ref[x]) most0 = none;
            else least0 = zero_v;
        }
        const bool ref_all_zero = vmaxvq_u8(most0) == 0;
        const bool ref_all_fg = vminvq_u8(least0) == 255;
        if (same_rows == rows) {
            if (ref_all_zero) {
                kind_[strip] = 2;
                return;
            }
            if (ref_all_fg) {
                kind_[strip] = 3;
                return;
            }
            kind_[strip] = 1;
            return;
        }
        x = 0;
        for (; x + 16 <= width_; x += 16) {
            const uint8x16_t fg = vtstq_u8(vld1q_u8(ref + x), vld1q_u8(ref + x));
            vst1q_u8(first + x, fg);
            vst1q_u8(after + x, vbicq_u8(vsame, fg));
        }
        if (x < width_) {
            uint8_t tail[16];
            std::memset(tail, 1, sizeof tail);
            std::memcpy(tail, ref + x, width_ - x);
            const uint8x16_t fg = vtstq_u8(vld1q_u8(tail), vld1q_u8(tail));
            vst1q_u8(first + x, fg);
            vst1q_u8(after + x, vbicq_u8(vsame, fg));
        }
        for (x = (width_ + 15) & ~15u; x < wide_; x += 16) {
            vst1q_u8(first + x, none);
            vst1q_u8(after + x, zero_v);
        }
        uint32_t seen = same_rows;
        if (!ref_all_zero) {
            for (bool all = false; seen < rows && !all; ++seen) { // down, until all columns had one
                const uint8x16_t row = vdupq_n_u8(uint8_t(seen)), next = vdupq_n_u8(uint8_t(seen + 1));
                uint8x16_t most = zero_v;
                const uint8_t* const src = mask_ + uint64_t(begin + seen) * width_;
                uint32_t cx = 0;
                for (; cx + 16 <= width_; cx += 16) {
                    const uint8x16_t pixels = vld1q_u8(src + cx);
                    const uint8x16_t fg = vtstq_u8(pixels, pixels);
                    const uint8x16_t least = vminq_u8(vld1q_u8(first + cx), vorrq_u8(row, fg));
                    vst1q_u8(first + cx, least);
                    vst1q_u8(after + cx, vbslq_u8(fg, vld1q_u8(after + cx), next));
                    most = vmaxq_u8(most, least);
                }
                if (cx < width_) {
                    uint8_t tail[16];
                    std::memset(tail, 1, sizeof tail);
                    std::memcpy(tail, src + cx, width_ - cx);
                    const uint8x16_t fg = vtstq_u8(vld1q_u8(tail), vld1q_u8(tail));
                    const uint8x16_t least = vminq_u8(vld1q_u8(first + cx), vorrq_u8(row, fg));
                    vst1q_u8(first + cx, least);
                    vst1q_u8(after + cx, vbslq_u8(fg, vld1q_u8(after + cx), next));
                    most = vmaxq_u8(most, least);
                }
                all = vmaxvq_u8(most) != 255;
            }
        }
        const uint8x16_t half = vdupq_n_u8(uint8_t(seen));
        for (uint32_t next = rows; next > seen; --next) { // up, until all columns had one again
            uint8x16_t all = none;
            const uint8_t* const src = mask_ + uint64_t(begin + next - 1) * width_;
            uint32_t cx = 0;
            for (; cx + 16 <= width_; cx += 16) {
                const uint8x16_t pixels = vld1q_u8(src + cx);
                const uint8x16_t fg = vtstq_u8(pixels, pixels);
                const uint8x16_t most = vmaxq_u8(vld1q_u8(after + cx), vbicq_u8(vdupq_n_u8(uint8_t(next)), fg));
                vst1q_u8(after + cx, most);
                all = vandq_u8(all, vcgtq_u8(most, half));
            }
            if (cx < width_) {
                uint8_t tail[16];
                std::memset(tail, 1, sizeof tail);
                std::memcpy(tail, src + cx, width_ - cx);
                const uint8x16_t fg = vtstq_u8(vld1q_u8(tail), vld1q_u8(tail));
                const uint8x16_t most = vmaxq_u8(vld1q_u8(after + cx), vbicq_u8(vdupq_n_u8(uint8_t(next)), fg));
                vst1q_u8(after + cx, most);
                all = vandq_u8(all, vcgtq_u8(most, half));
            }
            if (vminvq_u8(all)) return;
        }
    }

    // Register-resident strip linking in 64-column chunks (8 NEON uint16x8_t registers).
    // Eliminates up_/down_ reloads across strips and reads uniform strips directly from read-only mask_.
    bool link_strips_reg(uint32_t begin, uint32_t end) const {
        const uint16x8_t none = vdupq_n_u16(65535), one = vdupq_n_u16(1), missing = vdupq_n_u16(255);
        uint8x16_t least = vdupq_n_u8(255);
        bool saw_zero = false;
        const auto at = [&](auto* array, uint32_t strip) { return array + uint64_t(strip) * wide_; };
        for (uint32_t bx = begin; bx < end; bx += 64) {
            const bool tail_chunk = bx + 64 > width_;
            uint16x8_t u0 = none, u1 = none, u2 = none, u3 = none, u4 = none, u5 = none, u6 = none, u7 = none;
            for (uint32_t s = 0; s < count_; ++s) {
                const uint8_t k = kind_[s];
                if (k != 2 && !done_[s]) {
                    uint16_t* const up = at(up_, s) + bx;
                    vst1q_u16(up + 0, u0); vst1q_u16(up + 8, u1);
                    vst1q_u16(up + 16, u2); vst1q_u16(up + 24, u3);
                    vst1q_u16(up + 32, u4); vst1q_u16(up + 40, u5);
                    vst1q_u16(up + 48, u6); vst1q_u16(up + 56, u7);
                }
                if (s + 1 == count_) break;
                const uint16x8_t rows = vdupq_n_u16(uint16_t(strips_[s + 1] - strips_[s]));
                if (k == 2) {
                    if (!tail_chunk) {
                        u0 = u1 = u2 = u3 = u4 = u5 = u6 = u7 = one;
                    } else {
                        alignas(16) uint16_t tmp[64];
                        vst1q_u16(tmp + 0, vqaddq_u16(u0, rows)); vst1q_u16(tmp + 8, vqaddq_u16(u1, rows));
                        vst1q_u16(tmp + 16, vqaddq_u16(u2, rows)); vst1q_u16(tmp + 24, vqaddq_u16(u3, rows));
                        vst1q_u16(tmp + 32, vqaddq_u16(u4, rows)); vst1q_u16(tmp + 40, vqaddq_u16(u5, rows));
                        vst1q_u16(tmp + 48, vqaddq_u16(u6, rows)); vst1q_u16(tmp + 56, vqaddq_u16(u7, rows));
                        const uint32_t valid = width_ > bx ? std::min(64u, width_ - bx) : 0u;
                        for (uint32_t i = 0; i < valid; ++i) tmp[i] = 1;
                        u0 = vld1q_u16(tmp + 0); u1 = vld1q_u16(tmp + 8);
                        u2 = vld1q_u16(tmp + 16); u3 = vld1q_u16(tmp + 24);
                        u4 = vld1q_u16(tmp + 32); u5 = vld1q_u16(tmp + 40);
                        u6 = vld1q_u16(tmp + 48); u7 = vld1q_u16(tmp + 56);
                    }
                } else if (k == 3) {
                    u0 = vqaddq_u16(u0, rows); u1 = vqaddq_u16(u1, rows);
                    u2 = vqaddq_u16(u2, rows); u3 = vqaddq_u16(u3, rows);
                    u4 = vqaddq_u16(u4, rows); u5 = vqaddq_u16(u5, rows);
                    u6 = vqaddq_u16(u6, rows); u7 = vqaddq_u16(u7, rows);
                } else if (k == 1) {
                    alignas(16) uint8_t buf[64];
                    const uint8_t* rp = mask_ + uint64_t(strips_[s]) * width_ + bx;
                    if (tail_chunk) {
                        std::memset(buf, 1, 64);
                        if (width_ > bx) std::memcpy(buf, rp, std::min(64u, width_ - bx));
                        rp = buf;
                    }
                    auto step_u1 = [&](uint16x8_t& u, int16x8_t zmask) __attribute__((always_inline)) {
                        u = vbslq_u16(vreinterpretq_u16_s16(zmask), one, vqaddq_u16(u, rows));
                    };
                    const int8x16_t z01 = vreinterpretq_s8_u8(vceqzq_u8(vld1q_u8(rp + 0)));
                    const int8x16_t z23 = vreinterpretq_s8_u8(vceqzq_u8(vld1q_u8(rp + 16)));
                    const int8x16_t z45 = vreinterpretq_s8_u8(vceqzq_u8(vld1q_u8(rp + 32)));
                    const int8x16_t z67 = vreinterpretq_s8_u8(vceqzq_u8(vld1q_u8(rp + 48)));
                    step_u1(u0, vmovl_s8(vget_low_s8(z01))); step_u1(u1, vmovl_high_s8(z01));
                    step_u1(u2, vmovl_s8(vget_low_s8(z23))); step_u1(u3, vmovl_high_s8(z23));
                    step_u1(u4, vmovl_s8(vget_low_s8(z45))); step_u1(u5, vmovl_high_s8(z45));
                    step_u1(u6, vmovl_s8(vget_low_s8(z67))); step_u1(u7, vmovl_high_s8(z67));
                } else {
                    const uint8_t* const ap = at(after_last_zero_, s) + bx;
                    auto step_u = [&](uint16x8_t& u, uint16x8_t a) __attribute__((always_inline)) {
                        u = vbslq_u16(vceqzq_u16(a), vqaddq_u16(u, rows), vaddq_u16(vsubq_u16(rows, a), one));
                    };
                    const uint8x16_t a01 = vld1q_u8(ap + 0), a23 = vld1q_u8(ap + 16);
                    const uint8x16_t a45 = vld1q_u8(ap + 32), a67 = vld1q_u8(ap + 48);
                    step_u(u0, vmovl_u8(vget_low_u8(a01))); step_u(u1, vmovl_high_u8(a01));
                    step_u(u2, vmovl_u8(vget_low_u8(a23))); step_u(u3, vmovl_high_u8(a23));
                    step_u(u4, vmovl_u8(vget_low_u8(a45))); step_u(u5, vmovl_high_u8(a45));
                    step_u(u6, vmovl_u8(vget_low_u8(a67))); step_u(u7, vmovl_high_u8(a67));
                }
            }
            uint16x8_t d0 = none, d1 = none, d2 = none, d3 = none, d4 = none, d5 = none, d6 = none, d7 = none;
            for (uint32_t s = count_; s-- > 0;) {
                const uint8_t k = kind_[s];
                if (k != 2 && !done_[s]) {
                    uint16_t* const dn = at(down_, s) + bx;
                    vst1q_u16(dn + 0, d0); vst1q_u16(dn + 8, d1);
                    vst1q_u16(dn + 16, d2); vst1q_u16(dn + 24, d3);
                    vst1q_u16(dn + 32, d4); vst1q_u16(dn + 40, d5);
                    vst1q_u16(dn + 48, d6); vst1q_u16(dn + 56, d7);
                }
                if (k == 2) {
                    saw_zero = true;
                    if (!s) break;
                    const uint16x8_t rows = vdupq_n_u16(uint16_t(strips_[s + 1] - strips_[s]));
                    if (!tail_chunk) {
                        d0 = d1 = d2 = d3 = d4 = d5 = d6 = d7 = one;
                    } else {
                        alignas(16) uint16_t tmp[64];
                        vst1q_u16(tmp + 0, vqaddq_u16(d0, rows)); vst1q_u16(tmp + 8, vqaddq_u16(d1, rows));
                        vst1q_u16(tmp + 16, vqaddq_u16(d2, rows)); vst1q_u16(tmp + 24, vqaddq_u16(d3, rows));
                        vst1q_u16(tmp + 32, vqaddq_u16(d4, rows)); vst1q_u16(tmp + 40, vqaddq_u16(d5, rows));
                        vst1q_u16(tmp + 48, vqaddq_u16(d6, rows)); vst1q_u16(tmp + 56, vqaddq_u16(d7, rows));
                        const uint32_t valid = width_ > bx ? std::min(64u, width_ - bx) : 0u;
                        for (uint32_t i = 0; i < valid; ++i) tmp[i] = 1;
                        d0 = vld1q_u16(tmp + 0); d1 = vld1q_u16(tmp + 8);
                        d2 = vld1q_u16(tmp + 16); d3 = vld1q_u16(tmp + 24);
                        d4 = vld1q_u16(tmp + 32); d5 = vld1q_u16(tmp + 40);
                        d6 = vld1q_u16(tmp + 48); d7 = vld1q_u16(tmp + 56);
                    }
                } else if (k == 3) {
                    if (!s) break;
                    const uint16x8_t rows = vdupq_n_u16(uint16_t(strips_[s + 1] - strips_[s]));
                    d0 = vqaddq_u16(d0, rows); d1 = vqaddq_u16(d1, rows);
                    d2 = vqaddq_u16(d2, rows); d3 = vqaddq_u16(d3, rows);
                    d4 = vqaddq_u16(d4, rows); d5 = vqaddq_u16(d5, rows);
                    d6 = vqaddq_u16(d6, rows); d7 = vqaddq_u16(d7, rows);
                } else if (k == 1) {
                    saw_zero = true;
                    if (!s) break;
                    const uint16x8_t rows = vdupq_n_u16(uint16_t(strips_[s + 1] - strips_[s]));
                    alignas(16) uint8_t buf[64];
                    const uint8_t* rp = mask_ + uint64_t(strips_[s]) * width_ + bx;
                    if (tail_chunk) {
                        std::memset(buf, 1, 64);
                        if (width_ > bx) std::memcpy(buf, rp, std::min(64u, width_ - bx));
                        rp = buf;
                    }
                    auto step_d1 = [&](uint16x8_t& d, int16x8_t zmask) __attribute__((always_inline)) {
                        d = vbslq_u16(vreinterpretq_u16_s16(zmask), one, vqaddq_u16(d, rows));
                    };
                    const int8x16_t z01 = vreinterpretq_s8_u8(vceqzq_u8(vld1q_u8(rp + 0)));
                    const int8x16_t z23 = vreinterpretq_s8_u8(vceqzq_u8(vld1q_u8(rp + 16)));
                    const int8x16_t z45 = vreinterpretq_s8_u8(vceqzq_u8(vld1q_u8(rp + 32)));
                    const int8x16_t z67 = vreinterpretq_s8_u8(vceqzq_u8(vld1q_u8(rp + 48)));
                    step_d1(d0, vmovl_s8(vget_low_s8(z01))); step_d1(d1, vmovl_high_s8(z01));
                    step_d1(d2, vmovl_s8(vget_low_s8(z23))); step_d1(d3, vmovl_high_s8(z23));
                    step_d1(d4, vmovl_s8(vget_low_s8(z45))); step_d1(d5, vmovl_high_s8(z45));
                    step_d1(d6, vmovl_s8(vget_low_s8(z67))); step_d1(d7, vmovl_high_s8(z67));
                } else {
                    const uint8_t* const fp = at(first_zero_, s) + bx;
                    const uint8x16_t f01 = vld1q_u8(fp + 0), f23 = vld1q_u8(fp + 16);
                    const uint8x16_t f45 = vld1q_u8(fp + 32), f67 = vld1q_u8(fp + 48);
                    least = vminq_u8(least, vminq_u8(vminq_u8(f01, f23), vminq_u8(f45, f67)));
                    if (!s) break;
                    const uint16x8_t rows = vdupq_n_u16(uint16_t(strips_[s + 1] - strips_[s]));
                    auto step_d = [&](uint16x8_t& d, uint16x8_t f) __attribute__((always_inline)) {
                        d = vbslq_u16(vceqq_u16(f, missing), vqaddq_u16(d, rows), vaddq_u16(f, one));
                    };
                    step_d(d0, vmovl_u8(vget_low_u8(f01))); step_d(d1, vmovl_high_u8(f01));
                    step_d(d2, vmovl_u8(vget_low_u8(f23))); step_d(d3, vmovl_high_u8(f23));
                    step_d(d4, vmovl_u8(vget_low_u8(f45))); step_d(d5, vmovl_high_u8(f45));
                    step_d(d6, vmovl_u8(vget_low_u8(f67))); step_d(d7, vmovl_high_u8(f67));
                }
            }
        }
        return saw_zero || vminvq_u8(least) != 255;
    }

    template <bool Stream>
    static inline __attribute__((always_inline)) void write_zero_block(double* out) noexcept {
        const float64x2_t z = vdupq_n_f64(0.0);
        for (int i = 0; i < 64; i += 8) {
            store_f64_pair<Stream>(out + i, z, z);
            store_f64_pair<Stream>(out + i + 4, z, z);
        }
    }

    template <bool Stream>
    static inline __attribute__((always_inline)) void write_near16_block(double* out, const Roots& root,
                                                                         uint8x16_t b0, uint8x16_t b1,
                                                                         uint8x16_t b2, uint8x16_t b3) noexcept {
        // Extract all 4 nibble-packed 64-bit words up front to hide NEON->GPR latency.
        const uint64_t p0 = pack_nibbles16(b0), p1 = pack_nibbles16(b1);
        const uint64_t p2 = pack_nibbles16(b2), p3 = pack_nibbles16(b3);
        const auto emit16 = [&](double* dst, uint64_t pairs) __attribute__((always_inline)) {
            store_f64_pair<Stream>(dst + 0, vld1q_f64(root.two[pairs & 255]), vld1q_f64(root.two[(pairs >> 8) & 255]));
            store_f64_pair<Stream>(dst + 4, vld1q_f64(root.two[(pairs >> 16) & 255]), vld1q_f64(root.two[(pairs >> 24) & 255]));
            store_f64_pair<Stream>(dst + 8, vld1q_f64(root.two[(pairs >> 32) & 255]), vld1q_f64(root.two[(pairs >> 40) & 255]));
            store_f64_pair<Stream>(dst + 12, vld1q_f64(root.two[(pairs >> 48) & 255]), vld1q_f64(root.two[pairs >> 56]));
        };
        emit16(out + 0, p0);
        emit16(out + 16, p1);
        emit16(out + 32, p2);
        emit16(out + 48, p3);
    }

    template <bool Stream>
    [[gnu::noinline]] static void write_near255_block(double* out, const Roots& root,
                                                      uint8x16_t b0, uint8x16_t b1,
                                                      uint8x16_t b2, uint8x16_t b3) noexcept {
        const auto emit16 = [&](double* dst, uint8x16_t v) __attribute__((always_inline)) {
            const uint64_t lo = vgetq_lane_u64(vreinterpretq_u64_u8(v), 0);
            const uint64_t hi = vgetq_lane_u64(vreinterpretq_u64_u8(v), 1);
            const auto emit8 = [&](double* d, uint64_t s) __attribute__((always_inline)) {
                const float64x2_t p0 = vcombine_f64(vld1_f64(&root.one[s & 255]), vld1_f64(&root.one[(s >> 8) & 255]));
                const float64x2_t p1 = vcombine_f64(vld1_f64(&root.one[(s >> 16) & 255]), vld1_f64(&root.one[(s >> 24) & 255]));
                const float64x2_t p2 = vcombine_f64(vld1_f64(&root.one[(s >> 32) & 255]), vld1_f64(&root.one[(s >> 40) & 255]));
                const float64x2_t p3 = vcombine_f64(vld1_f64(&root.one[(s >> 48) & 255]), vld1_f64(&root.one[s >> 56]));
                store_f64_pair<Stream>(d + 0, p0, p1);
                store_f64_pair<Stream>(d + 4, p2, p3);
            };
            emit8(dst, lo);
            emit8(dst + 8, hi);
        };
        emit16(out + 0, b0);
        emit16(out + 16, b1);
        emit16(out + 32, b2);
        emit16(out + 48, b3);
    }

    [[gnu::noinline]] static void relax_far(uint8x16_t c_prev, uint8x16_t c0, uint8x16_t c1, uint8x16_t c2,
                                            uint8x16_t c3, uint8x16_t n0, uint8x16_t& b0, uint8x16_t& b1,
                                            uint8x16_t& b2, uint8x16_t& b3, unsigned least, unsigned& most) noexcept {
        auto step = [&]<int Dx>() __attribute__((always_inline)) -> bool {
            if (unsigned(Dx * Dx) + least >= most) return false;
            const uint8x16_t sq = vdupq_n_u8(uint8_t(Dx * Dx));
            b0 = vminq_u8(b0, vqaddq_u8(vminq_u8(vextq_u8(c_prev, c0, 16 - Dx), vextq_u8(c0, c1, Dx)), sq));
            b1 = vminq_u8(b1, vqaddq_u8(vminq_u8(vextq_u8(c0, c1, 16 - Dx), vextq_u8(c1, c2, Dx)), sq));
            b2 = vminq_u8(b2, vqaddq_u8(vminq_u8(vextq_u8(c1, c2, 16 - Dx), vextq_u8(c2, c3, Dx)), sq));
            b3 = vminq_u8(b3, vqaddq_u8(vminq_u8(vextq_u8(c2, c3, 16 - Dx), vextq_u8(c3, n0, Dx)), sq));
            most = vmaxvq_u8(vmaxq_u8(vmaxq_u8(b0, b1), vmaxq_u8(b2, b3)));
            return true;
        };
        (void)(step.template operator()<3>() && step.template operator()<4>() &&
               step.template operator()<5>() && step.template operator()<6>() &&
               step.template operator()<7>() && step.template operator()<8>() &&
               step.template operator()<9>() && step.template operator()<10>() &&
               step.template operator()<11>() && step.template operator()<12>() &&
               step.template operator()<13>() && step.template operator()<14>() &&
               step.template operator()<15>());
    }

    // Single-pass fused above/cost + near_row + direct output write for row r.
    // Eliminates lane.cost, lane.block_min, lane.block_max, and lane.near completely!
    // Returns: -1 if !Linked and an open pixel was encountered; 0 if all blocks settled; 1 if open blocks remain.
    template <bool Linked, bool Stream>
    [[gnu::noinline]] int solve_row_fused(Lane& lane, const uint8_t* below, double* out_row) const {
        const Roots& root = roots();
        const uint8x16_t one = vdupq_n_u8(1), none = vdupq_n_u8(open);
        const uint8x16_t squares = {0, 1, 4, 9, 16, 25, 36, 49, 64, 81, 100, 121, 144, 169, 196, 225};
        uint8_t* const above = lane.above;

        const auto load_cost_block = [&](uint32_t blk, uint8x16_t& c0, uint8x16_t& c1, uint8x16_t& c2, uint8x16_t& c3,
                                         unsigned& bmin, unsigned& bmax) __attribute__((always_inline)) {
            const uint64_t bx = uint64_t(blk) * 64;
            const auto step16 = [&](uint64_t off) __attribute__((always_inline)) -> uint8x16_t {
                const uint8x16_t b = vld1q_u8(below + off);
                const uint8x16_t fg = vtstq_u8(b, b);
                const uint8x16_t a = vandq_u8(vqaddq_u8(vld1q_u8(above + off), one), fg);
                vst1q_u8(above + off, a);
                return vqtbx1q_u8(none, squares, vminq_u8(a, b));
            };
            c0 = step16(bx + 0);
            c1 = step16(bx + 16);
            c2 = step16(bx + 32);
            c3 = step16(bx + 48);
            const uint8x16_t lo = vminq_u8(vminq_u8(c0, c1), vminq_u8(c2, c3));
            const uint8x16_t hi = vmaxq_u8(vmaxq_u8(c0, c1), vmaxq_u8(c2, c3));
            bmin = vminvq_u8(lo);
            bmax = vmaxvq_u8(hi);
        };

        const auto relax_block = [&](uint8x16_t c_prev, uint8x16_t c0, uint8x16_t c1, uint8x16_t c2, uint8x16_t c3,
                                     uint8x16_t n0, uint8x16_t& b0, uint8x16_t& b1, uint8x16_t& b2, uint8x16_t& b3,
                                     unsigned least, unsigned& most) __attribute__((always_inline)) {
            auto relax = [&]<int Dx>() __attribute__((always_inline)) {
                const uint8x16_t sq = vdupq_n_u8(uint8_t(Dx * Dx));
                b0 = vminq_u8(b0, vqaddq_u8(vminq_u8(vextq_u8(c_prev, c0, 16 - Dx), vextq_u8(c0, c1, Dx)), sq));
                b1 = vminq_u8(b1, vqaddq_u8(vminq_u8(vextq_u8(c0, c1, 16 - Dx), vextq_u8(c1, c2, Dx)), sq));
                b2 = vminq_u8(b2, vqaddq_u8(vminq_u8(vextq_u8(c1, c2, 16 - Dx), vextq_u8(c2, c3, Dx)), sq));
                b3 = vminq_u8(b3, vqaddq_u8(vminq_u8(vextq_u8(c2, c3, 16 - Dx), vextq_u8(c3, n0, Dx)), sq));
            };
            relax.template operator()<1>();
            if (4u + least < most) relax.template operator()<2>();
            most = vmaxvq_u8(vmaxq_u8(vmaxq_u8(b0, b1), vmaxq_u8(b2, b3)));
            if (9u + least < most) [[unlikely]]
                relax_far(c_prev, c0, c1, c2, c3, n0, b0, b1, b2, b3, least, most);
        };

        bool any_open = false;
        unsigned before = open, here = open, most = 0;
        uint8x16_t c_prev = none, c0, c1, c2, c3;
        load_cost_block(0, c0, c1, c2, c3, here, most);

        const uint32_t full_blocks = width_ / 64;
        for (uint32_t block = 0; block < full_blocks; ++block) {
            unsigned after = open, next_most = 0;
            uint8x16_t n0 = none, n1 = none, n2 = none, n3 = none;
            if (block + 1 < blocks_) load_cost_block(block + 1, n0, n1, n2, n3, after, next_most);

            if constexpr (Linked) {
                if (!most) lane.zero_bits[block] = ~uint64_t{0};
                else if (here > 0) lane.zero_bits[block] = 0;
                else
                    lane.zero_bits[block] =
                        simd::pack_mask64_u8(vceqzq_u8(c0), vceqzq_u8(c1), vceqzq_u8(c2), vceqzq_u8(c3));
            }

            if (!most) {
                if constexpr (Linked) lane.open_bits[block] = 0;
                write_zero_block<Stream>(out_row + uint64_t(block) * 64);
            } else {
                const unsigned least = std::min({before, here, after});
                if (least == open) {
                    if constexpr (!Linked) return -1;
                    lane.open_bits[block] = ~uint64_t{0};
                    any_open = true;
                } else {
                    uint8x16_t b0 = c0, b1 = c1, b2 = c2, b3 = c3;
                    if (1u + least < most)
                        relax_block(c_prev, c0, c1, c2, c3, n0, b0, b1, b2, b3, least, most);
                    if (most == open) {
                        if constexpr (!Linked) return -1;
                        lane.open_bits[block] =
                            simd::pack_mask64_u8(vceqq_u8(b0, none), vceqq_u8(b1, none), vceqq_u8(b2, none), vceqq_u8(b3, none));
                        any_open = true;
                        if (lane.open_bits[block] != ~uint64_t{0})
                            write_near255_block<false>(out_row + uint64_t(block) * 64, root, b0, b1, b2, b3);
                    } else {
                        if constexpr (Linked) lane.open_bits[block] = 0;
                        double* const dst = out_row + uint64_t(block) * 64;
                        if (!most) write_zero_block<Stream>(dst);
                        else if (most < 16) write_near16_block<Stream>(dst, root, b0, b1, b2, b3);
                        else write_near255_block<Stream>(dst, root, b0, b1, b2, b3);
                    }
                }
            }

            before = here;
            c_prev = c3;
            c0 = n0; c1 = n1; c2 = n2; c3 = n3;
            here = after;
            most = next_most;
        }
        if (full_blocks < blocks_) {
            const uint32_t block = full_blocks;
            const uint32_t pixels = width_ - block * 64;
            if constexpr (Linked) {
                if (!most) lane.zero_bits[block] = ~uint64_t{0};
                else if (here > 0) lane.zero_bits[block] = 0;
                else
                    lane.zero_bits[block] =
                        simd::pack_mask64_u8(vceqzq_u8(c0), vceqzq_u8(c1), vceqzq_u8(c2), vceqzq_u8(c3));
            }
            if (!most) {
                if constexpr (Linked) lane.open_bits[block] = 0;
                std::memset(out_row + uint64_t(block) * 64, 0, pixels * sizeof(double));
            } else {
                const unsigned least = std::min(before, here);
                uint8x16_t b0 = c0, b1 = c1, b2 = c2, b3 = c3;
                uint8_t inside[64] = {};
                std::memset(inside, 255, pixels);
                b0 = vandq_u8(b0, vld1q_u8(inside));
                b1 = vandq_u8(b1, vld1q_u8(inside + 16));
                b2 = vandq_u8(b2, vld1q_u8(inside + 32));
                b3 = vandq_u8(b3, vld1q_u8(inside + 48));
                most = vmaxvq_u8(vmaxq_u8(vmaxq_u8(b0, b1), vmaxq_u8(b2, b3)));
                if (least != open && 1u + least < most)
                    relax_block(c_prev, c0, c1, c2, c3, none, b0, b1, b2, b3, least, most);
                if (most == open) {
                    if constexpr (!Linked) return -1;
                    lane.open_bits[block] =
                        simd::pack_mask64_u8(vceqq_u8(b0, none), vceqq_u8(b1, none), vceqq_u8(b2, none), vceqq_u8(b3, none));
                    any_open = true;
                    if (lane.open_bits[block] != ~uint64_t{0}) {
                        alignas(64) double tail[64];
                        write_near255_block<false>(tail, root, b0, b1, b2, b3);
                        std::memcpy(out_row + uint64_t(block) * 64, tail, pixels * sizeof(double));
                    }
                } else {
                    if constexpr (Linked) lane.open_bits[block] = 0;
                    alignas(64) double tail[64];
                    if (!most) write_zero_block<false>(tail);
                    else if (most < 16) write_near16_block<false>(tail, root, b0, b1, b2, b3);
                    else write_near255_block<false>(tail, root, b0, b1, b2, b3);
                    std::memcpy(out_row + uint64_t(block) * 64, tail, pixels * sizeof(double));
                }
            }
        }
        return any_open ? 1 : 0;
    }

    // True iff every row in [begin + 1, begin + rows) has the exact same foreground mask as row `begin`.
    // Exits on the very first differing 64-byte chunk (~2 ns on random masks).
    bool strip_rows_identical(uint32_t begin, uint32_t rows) const noexcept {
        if (rows <= 1) return false;
        const uint8_t* const ref = mask_ + uint64_t(begin) * width_;
        for (uint32_t r = 1; r < rows; ++r) {
            const uint8_t* const cur = mask_ + uint64_t(begin + r) * width_;
            uint32_t x = 0;
            for (; x + 64 <= width_; x += 64) {
                const uint8x16_t a0 = vld1q_u8(ref + x), b0 = vld1q_u8(cur + x);
                const uint8x16_t a1 = vld1q_u8(ref + x + 16), b1 = vld1q_u8(cur + x + 16);
                const uint8x16_t a2 = vld1q_u8(ref + x + 32), b2 = vld1q_u8(cur + x + 32);
                const uint8x16_t a3 = vld1q_u8(ref + x + 48), b3 = vld1q_u8(cur + x + 48);
                const uint8x16_t d0 = veorq_u8(vtstq_u8(a0, a0), vtstq_u8(b0, b0));
                const uint8x16_t d1 = veorq_u8(vtstq_u8(a1, a1), vtstq_u8(b1, b1));
                const uint8x16_t d2 = veorq_u8(vtstq_u8(a2, a2), vtstq_u8(b2, b2));
                const uint8x16_t d3 = veorq_u8(vtstq_u8(a3, a3), vtstq_u8(b3, b3));
                if (vmaxvq_u8(vorrq_u8(vorrq_u8(d0, d1), vorrq_u8(d2, d3)))) return false;
            }
            for (; x < width_; ++x)
                if ((ref[x] != 0) != (cur[x] != 0)) return false;
        }
        return true;
    }

    template <bool Stream>
    static inline void fill_zeros_range(double* dst, uint32_t from, uint32_t to) noexcept {
        uint32_t c = from;
        while (c < to && (c & 3u) != 0) dst[c++] = 0.0;
        const float64x2_t z = vdupq_n_f64(0.0);
        for (; c + 8 <= to; c += 8) {
            store_f64_pair<Stream>(dst + c, z, z);
            store_f64_pair<Stream>(dst + c + 4, z, z);
        }
        for (; c + 4 <= to; c += 4) store_f64_pair<Stream>(dst + c, z, z);
        while (c < to) dst[c++] = 0.0;
    }

    // Ultra-fast exact solver for a strip whose rows all share an identical foreground mask and
    // whose interior foreground runs have uniform up/down distances. Writes directly to out_ with stnp!
    template <bool Stream>
    bool solve_identical_strip(uint32_t strip) const noexcept {
        const uint32_t begin = strips_[strip], rows = strips_[strip + 1] - begin;
        if (kind_[strip] != 1 && !strip_rows_identical(begin, rows)) return false;
        const uint8_t* const ref = mask_ + uint64_t(begin) * width_;
        const uint16_t* const up = up_ + uint64_t(strip) * wide_;
        const uint16_t* const down = down_ + uint64_t(strip) * wide_;

        struct Run {
            uint32_t a, b; // inclusive foreground range [a, b], with zeros at a-1 and b+1
            uint16_t U, D;
        };
        Run runs[16];
        uint32_t nruns = 0;
        uint32_t x = 0;
        while (x < width_) {
            while (x < width_ && !ref[x]) ++x;
            if (x >= width_) break;
            if (x == 0 || nruns >= 16) return false; // border-touching or many runs -> general path
            const uint32_t a = x;
            while (x < width_ && ref[x]) ++x;
            if (x >= width_) return false; // touches right border -> general path
            const uint32_t b = x - 1;
            const uint16_t U = up[a], D = down[a];
            // Verify up[a..b] == U and down[a..b] == D via NEON.
            const uint16x8_t vU = vdupq_n_u16(U), vD = vdupq_n_u16(D);
            uint32_t c = a;
            for (; c + 8 <= b + 1; c += 8) {
                const uint16x8_t du = veorq_u16(vld1q_u16(up + c), vU);
                const uint16x8_t dd = veorq_u16(vld1q_u16(down + c), vD);
                if (vmaxvq_u16(vorrq_u16(du, dd))) return false;
            }
            for (; c <= b; ++c)
                if (up[c] != U || down[c] != D) return false;
            runs[nruns++] = {a, b, U, D};
        }

        // Exact closed-form write for every row r = 0..rows-1: d(col) = min(V, col - (a-1), (b+1) - col).
        for (uint32_t r = 0; r < rows; ++r) {
            double* const out_row = out_ + uint64_t(begin + r) * width_;
            uint32_t prev = 0;
            for (uint32_t k = 0; k < nruns; ++k) {
                const uint32_t a = runs[k].a, b = runs[k].b;
                fill_zeros_range<Stream>(out_row, prev, a);
                const uint32_t col_begin = a - 1;
                const uint32_t count = (b + 1) - col_begin + 1; // includes both boundary zeros
                const uint32_t last_idx = count - 1;
                const uint32_t mid = count / 2;
                const uint32_t V = std::min(uint32_t(runs[k].U) + r, uint32_t(runs[k].D) + (rows - 1 - r));
                const uint32_t stop = last_idx; // exclude right boundary zero at last_idx
                const uint32_t ramp_up_end = std::min({stop, mid, V});
                const uint32_t flat_end = last_idx > V ? std::min(stop, last_idx - V) : ramp_up_end;
                uint32_t at = 1;
                // Segment 1: rising ramp d(at) = at
                if (at < ramp_up_end) {
                    while (at < ramp_up_end && ((col_begin + at) & 3u) != 0) {
                        out_row[col_begin + at] = double(at);
                        ++at;
                    }
                    const float64x2_t four = vdupq_n_f64(4.0);
                    float64x2_t v0 = {double(at), double(at + 1)}, v1 = {double(at + 2), double(at + 3)};
                    for (; at + 4 <= ramp_up_end; at += 4, v0 = vaddq_f64(v0, four), v1 = vaddq_f64(v1, four))
                        store_f64_pair<Stream>(out_row + col_begin + at, v0, v1);
                    while (at < ramp_up_end) {
                        out_row[col_begin + at] = double(at);
                        ++at;
                    }
                }
                // Segment 2: constant plateau d(at) = V (pure stnp at 335 GB/s!)
                if (at < flat_end) {
                    const double vd = double(V);
                    const float64x2_t vvec = vdupq_n_f64(vd);
                    while (at < flat_end && ((col_begin + at) & 3u) != 0) {
                        out_row[col_begin + at] = vd;
                        ++at;
                    }
                    for (; at + 8 <= flat_end; at += 8) {
                        store_f64_pair<Stream>(out_row + col_begin + at, vvec, vvec);
                        store_f64_pair<Stream>(out_row + col_begin + at + 4, vvec, vvec);
                    }
                    for (; at + 4 <= flat_end; at += 4) store_f64_pair<Stream>(out_row + col_begin + at, vvec, vvec);
                    while (at < flat_end) {
                        out_row[col_begin + at] = vd;
                        ++at;
                    }
                }
                // Segment 3: falling ramp d(at) = last_idx - at
                if (at < stop) {
                    while (at < stop && ((col_begin + at) & 3u) != 0) {
                        out_row[col_begin + at] = double(last_idx - at);
                        ++at;
                    }
                    const float64x2_t four = vdupq_n_f64(4.0);
                    float64x2_t v0 = {double(last_idx - at), double(last_idx - at - 1)};
                    float64x2_t v1 = {double(last_idx - at - 2), double(last_idx - at - 3)};
                    for (; at + 4 <= stop; at += 4, v0 = vsubq_f64(v0, four), v1 = vsubq_f64(v1, four))
                        store_f64_pair<Stream>(out_row + col_begin + at, v0, v1);
                    while (at < stop) {
                        out_row[col_begin + at] = double(last_idx - at);
                        ++at;
                    }
                }
                prev = b + 1;
            }
            fill_zeros_range<Stream>(out_row, prev, width_);
        }
        return true;
    }

    // Solves the rows of a strip.
    template <bool Linked>
    bool solve(uint32_t strip, Lane& lane, const std::atomic<bool>& hard) {
        const uint32_t begin = strips_[strip], rows = strips_[strip + 1] - begin;
        if (!rows) return true;
        const bool use_stream = stream_ && (reinterpret_cast<uintptr_t>(out_) & 15u) == 0 && (width_ & 1u) == 0;
        // Fast whole-strip background zero exit (skips look_outside + below + cost on all-zero strips!).
        if (strip_all_zero(begin, rows)) {
            if constexpr (!Linked) {
                kind_[strip] = 2;
                if (hard.load(std::memory_order_relaxed)) return false;
                if (use_stream) {
                    double* const base = out_ + uint64_t(begin) * width_;
                    const float64x2_t z = vdupq_n_f64(0.0);
                    for (uint32_t r = 0; r < rows; ++r) {
                        if ((r & 3u) == 0 && hard.load(std::memory_order_relaxed)) return false;
                        double* const dst = base + uint64_t(r) * width_;
                        uint32_t i = 0;
                        for (; i + 8 <= width_; i += 8) {
                            store_f64_pair<true>(dst + i, z, z);
                            store_f64_pair<true>(dst + i + 4, z, z);
                        }
                        for (; i + 4 <= width_; i += 4) store_f64_pair<true>(dst + i, z, z);
                        for (; i < width_; ++i) dst[i] = 0.0;
                    }
                    return true;
                }
            }
            write_strip_zeros(begin, rows, use_stream);
            return true;
        }
        if constexpr (Linked) {
            if (use_stream ? solve_identical_strip<true>(strip) : solve_identical_strip<false>(strip)) return true;
        }
        const uint16_t *const up = up_ + uint64_t(strip) * wide_, *const down = down_ + uint64_t(strip) * wide_;
        const uint8x16_t one = vdupq_n_u8(1);
        if constexpr (Linked) {
            const auto narrow = [](uint8_t* to, const uint16_t* from) {
                const uint16x8_t less = vdupq_n_u16(1);
                vst1q_u8(to, vqmovn_high_u16(vqmovn_u16(vsubq_u16(vld1q_u16(from), less)),
                                             vsubq_u16(vld1q_u16(from + 8), less)));
            };
            for (uint32_t x = 0; x < wide_; x += 16) {
                narrow(lane.above + x, up + x);
                narrow(lane.outside + x, down + x);
            }
        } else {
            const int above_status = look_outside(lane.above, int64_t(begin) - 1, -1, hard);
            if (above_status < 0) return false;
            if (above_status == 0 && top_row_provably_open(lane.above, begin, rows)) return false;
            if (look_outside(lane.outside, int64_t(begin) + rows, 1, hard) < 0) return false;
        }
        for (uint32_t r = rows; r-- > 0;) {
            if constexpr (!Linked) {
                if ((r & 7u) == 0 && hard.load(std::memory_order_relaxed)) return false;
            }
            uint8_t* const below = lane.below + uint64_t(r) * wide_;
            const uint8_t* const next = r + 1 == rows ? lane.outside : below + wide_;
            const uint8_t* const row = mask_ + uint64_t(begin + r) * width_;
            uint32_t x = 0;
            for (; x + 64 <= width_; x += 64) {
                const uint8x16_t p0 = vld1q_u8(row + x), p1 = vld1q_u8(row + x + 16);
                const uint8x16_t p2 = vld1q_u8(row + x + 32), p3 = vld1q_u8(row + x + 48);
                vst1q_u8(below + x, vandq_u8(vqaddq_u8(vld1q_u8(next + x), one), vtstq_u8(p0, p0)));
                vst1q_u8(below + x + 16, vandq_u8(vqaddq_u8(vld1q_u8(next + x + 16), one), vtstq_u8(p1, p1)));
                vst1q_u8(below + x + 32, vandq_u8(vqaddq_u8(vld1q_u8(next + x + 32), one), vtstq_u8(p2, p2)));
                vst1q_u8(below + x + 48, vandq_u8(vqaddq_u8(vld1q_u8(next + x + 48), one), vtstq_u8(p3, p3)));
            }
            for (; x + 16 <= width_; x += 16) {
                const uint8x16_t p = vld1q_u8(row + x);
                vst1q_u8(below + x, vandq_u8(vqaddq_u8(vld1q_u8(next + x), one), vtstq_u8(p, p)));
            }
            if (x < width_) {
                uint8_t tail[16];
                std::memset(tail, 1, sizeof tail);
                std::memcpy(tail, row + x, width_ - x);
                const uint8x16_t p = vld1q_u8(tail);
                vst1q_u8(below + x, vandq_u8(vqaddq_u8(vld1q_u8(next + x), one), vtstq_u8(p, p)));
            }
            for (x = (width_ + 15) & ~15u; x < wide_; x += 16)
                vst1q_u8(below + x, vqaddq_u8(vld1q_u8(next + x), one));
        }
        lane.limit = 65535;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t* const below = lane.below + uint64_t(r) * wide_;
            double* const out_row = out_ + uint64_t(begin + r) * width_;
            lane.most_far = 254;
            const int status = use_stream ? solve_row_fused<Linked, true>(lane, below, out_row)
                                          : solve_row_fused<Linked, false>(lane, below, out_row);
            if (status < 0) return false;
            if (status > 0) {
                if (use_stream) far_row_and_write<true>(lane, below, up, down, uint16_t(r), uint16_t(rows - 1 - r), out_row);
                else far_row_and_write<false>(lane, below, up, down, uint16_t(r), uint16_t(rows - 1 - r), out_row);
            }
            lane.limit = uint16_t(std::min(65535.0, std::sqrt(double(lane.most_far)) + 1));
        }
        return true;
    }

    // Finds the squares that solve_row_fused left open and writes them directly to out_row!
    template <bool Stream>
    [[gnu::noinline]] void far_row_and_write(Lane& lane, const uint8_t* below, const uint16_t* up, const uint16_t* down,
                                             uint16_t rows_up, uint16_t rows_down, double* out_row) const {
        for (uint32_t x = 0; (x = next_bit(lane.open_bits, x, width_)) < width_;) {
            const uint32_t begin = last_bit(lane.zero_bits, x, 0), after = next_bit(lane.zero_bits, x, width_);
            const uint32_t end = std::min(after, width_ - 1); // the zeros at both ends belong to the stretch
            const uint32_t count = end - begin + 1;
            const uint16x8_t add_up = vdupq_n_u16(rows_up), add_down = vdupq_n_u16(rows_down), mark = vdupq_n_u16(open);
            uint16x8_t inner_min = vdupq_n_u16(65535), inner_max = vdupq_n_u16(0);
            for (uint32_t i = 0; i < count; i += 16) {
                const uint8x16_t a8 = vld1q_u8(lane.above + begin + i), b8 = vld1q_u8(below + begin + i);
                const auto half_step = [&](uint32_t off, uint16x8_t a, uint16x8_t b) __attribute__((always_inline)) {
                    const uint16x8_t to_above = vbslq_u16(vceqq_u16(a, mark), vqaddq_u16(vld1q_u16(up + begin + off), add_up), a);
                    const uint16x8_t to_below = vbslq_u16(vceqq_u16(b, mark), vqaddq_u16(vld1q_u16(down + begin + off), add_down), b);
                    const uint16x8_t least = vminq_u16(to_above, to_below);
                    vst1q_u16(lane.vertical + off, least);
                    if (off >= 8 && off + 8 < count) {
                        inner_min = vminq_u16(inner_min, least);
                        inner_max = vmaxq_u16(inner_max, least);
                    }
                };
                half_step(i, vmovl_u8(vget_low_u8(a8)), vmovl_u8(vget_low_u8(b8)));
                if (i + 8 < count) half_step(i + 8, vmovl_high_u8(a8), vmovl_high_u8(b8));
            }
            const uint32_t from = x - begin, to = last_bit(lane.open_bits, end, x) - begin;
            // Fast path: when vertical[0] == 0, vertical[count-1] == 0, and vertical[1..count-2] is constant V,
            // exact distance is min(V, at, count - 1 - at) — zero hull scan, zero vertical reload, zero vcvt!
            if (count > 24 && lane.vertical[0] == 0 && lane.vertical[count - 1] == 0) {
                const uint16_t lo = vminvq_u16(inner_min), hi = vmaxvq_u16(inner_max);
                if (lo == hi) {
                    bool uniform = true;
                    for (uint32_t i = 1; i < 8; ++i) uniform &= (lane.vertical[i] == lo);
                    const uint32_t tail_start = ((count - 1) & ~7u);
                    for (uint32_t i = std::max(8u, tail_start); i + 1 < count; ++i) uniform &= (lane.vertical[i] == lo);
                    if (uniform) {
                        write_uniform_stretch<Stream>(lane, count, from, to, begin, lo, out_row);
                        x = after;
                        continue;
                    }
                }
            }
            envelope_and_write<Stream>(lane, count, from, to, begin, out_row);
            x = after;
        }
    }

    // Exact distance d(at) = min(V, at, count - 1 - at) for a stretch with vertical[0] == vertical[count-1] == 0
    // and uniform interior vertical distance V. Streams directly to out_row at peak stnp memory bandwidth!
    template <bool Stream>
    void write_uniform_stretch(Lane& lane, uint32_t count, uint32_t from, uint32_t to, uint32_t col_begin,
                               uint32_t V, double* out_row) const noexcept {
        const uint64_t* const open_bits = lane.open_bits;
        const uint32_t stop = to + 1;
        const uint32_t last_idx = count - 1;
        const uint32_t mid = count / 2; // for at < mid: at <= last_idx - at
        const uint32_t ramp_up_end = std::min({stop, mid, V});
        const uint32_t flat_end = last_idx > V ? std::min(stop, last_idx - V) : ramp_up_end;
        const auto is_open = [&](uint32_t col) __attribute__((always_inline)) -> bool {
            return (open_bits[col >> 6] >> (col & 63)) & 1u;
        };
        const auto open_mask4 = [&](uint32_t col) __attribute__((always_inline)) -> uint32_t {
            return uint32_t((open_bits[col >> 6] >> (col & 63)) & 0xfu);
        };

        uint32_t at = from;
        // Segment 1: rising ramp d(at) = at (for at < min(V, mid))
        if (at < ramp_up_end) {
            while (at < ramp_up_end && ((col_begin + at) & 3u) != 0) {
                if (is_open(col_begin + at)) out_row[col_begin + at] = double(at);
                ++at;
            }
            const float64x2_t four = vdupq_n_f64(4.0);
            float64x2_t v0 = {double(at), double(at + 1)}, v1 = {double(at + 2), double(at + 3)};
            for (; at + 4 <= ramp_up_end; at += 4, v0 = vaddq_f64(v0, four), v1 = vaddq_f64(v1, four)) {
                const uint32_t col = col_begin + at;
                const uint32_t m4 = open_mask4(col);
                if (m4 == 0xfu) store_f64_pair<Stream>(out_row + col, v0, v1);
                else if (m4) {
                    for (uint32_t l = 0; l < 4; ++l)
                        if (m4 & (1u << l)) out_row[col + l] = double(at + l);
                }
            }
            for (; at < ramp_up_end; ++at)
                if (is_open(col_begin + at)) out_row[col_begin + at] = double(at);
        }
        // Segment 2: constant plateau d(at) = V (pure stnp at full memory bandwidth!)
        if (at < flat_end) {
            const double vd = double(V);
            const float64x2_t vvec = vdupq_n_f64(vd);
            while (at < flat_end && ((col_begin + at) & 3u) != 0) {
                if (is_open(col_begin + at)) out_row[col_begin + at] = vd;
                ++at;
            }
            for (; at + 8 <= flat_end; at += 8) {
                const uint32_t col = col_begin + at;
                if (((col & 63u) <= 56u) && ((open_bits[col >> 6] >> (col & 63u)) & 0xffu) == 0xffu) {
                    store_f64_pair<Stream>(out_row + col, vvec, vvec);
                    store_f64_pair<Stream>(out_row + col + 4, vvec, vvec);
                } else {
                    for (uint32_t l = 0; l < 8; ++l)
                        if (is_open(col + l)) out_row[col + l] = vd;
                }
            }
            for (; at + 4 <= flat_end; at += 4) {
                const uint32_t col = col_begin + at;
                const uint32_t m4 = open_mask4(col);
                if (m4 == 0xfu) store_f64_pair<Stream>(out_row + col, vvec, vvec);
                else if (m4) {
                    for (uint32_t l = 0; l < 4; ++l)
                        if (m4 & (1u << l)) out_row[col + l] = vd;
                }
            }
            for (; at < flat_end; ++at)
                if (is_open(col_begin + at)) out_row[col_begin + at] = vd;
        }
        // Segment 3: falling ramp d(at) = last_idx - at
        if (at < stop) {
            while (at < stop && ((col_begin + at) & 3u) != 0) {
                if (is_open(col_begin + at)) out_row[col_begin + at] = double(last_idx - at);
                ++at;
            }
            const float64x2_t four = vdupq_n_f64(4.0);
            float64x2_t v0 = {double(last_idx - at), double(last_idx - at - 1)};
            float64x2_t v1 = {double(last_idx - at - 2), double(last_idx - at - 3)};
            for (; at + 4 <= stop; at += 4, v0 = vsubq_f64(v0, four), v1 = vsubq_f64(v1, four)) {
                const uint32_t col = col_begin + at;
                const uint32_t m4 = open_mask4(col);
                if (m4 == 0xfu) store_f64_pair<Stream>(out_row + col, v0, v1);
                else if (m4) {
                    for (uint32_t l = 0; l < 4; ++l)
                        if (m4 & (1u << l)) out_row[col + l] = double(last_idx - (at + l));
                }
            }
            for (; at < stop; ++at)
                if (is_open(col_begin + at)) out_row[col_begin + at] = double(last_idx - at);
        }
        const uint32_t max_d = std::min(V, mid);
        const uint32_t max_d_sq = uint32_t(std::min<uint64_t>(UINT32_MAX, uint64_t(max_d) * max_d));
        lane.most_far = std::max(lane.most_far, max_d_sq);
    }

    // Fused lower-envelope + direct output write (no lane.square, no lane.far!).
    // Skips vsqrtq_f64 completely when base_sq == 0 (exact integer distance min(vertical, |dx|))
    // or when no useful site exists.
    template <bool Stream>
    void envelope_and_write(Lane& lane, uint32_t count, uint32_t from, uint32_t to, uint32_t col_begin,
                            double* out_row) const {
        uint16_t* const vertical = lane.vertical;
        uint32_t* const site = lane.site;
        int64_t* const height = lane.height;
        const uint64_t* const open_bits = lane.open_bits;
        vertical[-1] = 0;
        vertical[count] = vertical[count + 1] = vertical[count + 2] = vertical[count + 3] = 0;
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
                const int64_t v = vertical[next];
                const int64_t top = v * v + int64_t(next) * next;
                while (sites >= 2 && (height[sites - 1] - height[sites - 2]) * int64_t(next - site[sites - 1]) >=
                                         (top - height[sites - 1]) * int64_t(site[sites - 1] - site[sites - 2]))
                    --sites;
                site[sites] = next;
                height[sites++] = top;
            }
        }
        const uint32_t stop = to + 1;
        uint32x4_t most_sq = vdupq_n_u32(0), most_d = vdupq_n_u32(0);
        uint32_t max_sq_scalar = 0, max_d_scalar = 0;

        const auto is_open = [&](uint32_t col) __attribute__((always_inline)) -> bool {
            return (open_bits[col >> 6] >> (col & 63)) & 1u;
        };
        const auto open_mask4 = [&](uint32_t col) __attribute__((always_inline)) -> uint32_t {
            return uint32_t((open_bits[col >> 6] >> (col & 63)) & 0xfu);
        };

        uint32_t x = from;
        for (int64_t i = 0; i < sites && x < stop; ++i) {
            uint32_t end = stop;
            if (i + 1 < sites) {
                const int64_t rise = height[i + 1] - height[i], run = 2 * int64_t(site[i + 1] - site[i]);
                end = rise <= 0 ? 0 : uint32_t(std::min<int64_t>(stop, (rise + run - 1) / run));
            }
            if (end <= x) continue;
            const uint32_t s_pos = site[i];
            const uint32_t sv = vertical[s_pos];
            const uint32_t base_sq = sv * sv;
            uint32_t at = x;
            if (base_sq == 0) {
                // Exact integer distance: min(vertical[at], |at - s_pos|) — ZERO vsqrtq_f64!
                // Align (col_begin + at) to a multiple of 4 for clean 32-byte stnp pairs.
                while (at < end && ((col_begin + at) & 3u) != 0) {
                    const uint32_t col = col_begin + at;
                    if (is_open(col)) {
                        const uint32_t dx = at >= s_pos ? at - s_pos : s_pos - at;
                        const uint32_t d = std::min<uint32_t>(vertical[at], dx);
                        out_row[col] = double(d);
                        max_d_scalar = std::max(max_d_scalar, d);
                    }
                    ++at;
                }
                const int32x4_t center = vdupq_n_s32(int32_t(s_pos));
                const int32x4_t ramp = {0, 1, 2, 3};
                for (; at + 4 <= end; at += 4) {
                    const uint32_t col = col_begin + at;
                    const uint32_t m4 = open_mask4(col);
                    if (!m4) continue;
                    const uint32x4_t dx = vreinterpretq_u32_s32(vabsq_s32(vsubq_s32(vaddq_s32(vdupq_n_s32(int32_t(at)), ramp), center)));
                    const uint32x4_t d = vminq_u32(vmovl_u16(vld1_u16(vertical + at)), dx);
                    most_d = vmaxq_u32(most_d, d);
                    if (m4 == 0xfu) {
                        const float64x2_t d0 = vcvtq_f64_u64(vmovl_u32(vget_low_u32(d)));
                        const float64x2_t d1 = vcvtq_f64_u64(vmovl_high_u32(d));
                        store_f64_pair<Stream>(out_row + col, d0, d1);
                    } else {
                        uint32_t vals[4];
                        vst1q_u32(vals, d);
                        for (uint32_t l = 0; l < 4; ++l)
                            if (m4 & (1u << l)) out_row[col + l] = double(vals[l]);
                    }
                }
                for (; at < end; ++at) {
                    const uint32_t col = col_begin + at;
                    if (is_open(col)) {
                        const uint32_t dx = at >= s_pos ? at - s_pos : s_pos - at;
                        const uint32_t d = std::min<uint32_t>(vertical[at], dx);
                        out_row[col] = double(d);
                        max_d_scalar = std::max(max_d_scalar, d);
                    }
                }
            } else {
                while (at < end && ((col_begin + at) & 3u) != 0) {
                    const uint32_t col = col_begin + at;
                    if (is_open(col)) {
                        const int32_t dx = int32_t(at) - int32_t(s_pos);
                        const uint32_t vv = vertical[at];
                        const uint32_t best = std::min(vv * vv, base_sq + uint32_t(dx * dx));
                        out_row[col] = std::sqrt(double(best));
                        max_sq_scalar = std::max(max_sq_scalar, best);
                    }
                    ++at;
                }
                const uint32x4_t center = vdupq_n_u32(s_pos), base = vdupq_n_u32(base_sq);
                const uint32x4_t ramp = {0, 1, 2, 3};
                for (; at + 4 <= end; at += 4) {
                    const uint32_t col = col_begin + at;
                    const uint32_t m4 = open_mask4(col);
                    if (!m4) continue;
                    const uint32x4_t dx = vsubq_u32(vaddq_u32(vdupq_n_u32(at), ramp), center);
                    const uint16x4_t v16 = vld1_u16(vertical + at);
                    const uint32x4_t best = vminq_u32(vmull_u16(v16, v16), vmlaq_u32(base, dx, dx));
                    most_sq = vmaxq_u32(most_sq, best);
                    if (m4 == 0xfu) {
                        const float64x2_t d0 = vsqrtq_f64(vcvtq_f64_u64(vmovl_u32(vget_low_u32(best))));
                        const float64x2_t d1 = vsqrtq_f64(vcvtq_f64_u64(vmovl_high_u32(best)));
                        store_f64_pair<Stream>(out_row + col, d0, d1);
                    } else {
                        uint32_t vals[4];
                        vst1q_u32(vals, best);
                        for (uint32_t l = 0; l < 4; ++l)
                            if (m4 & (1u << l)) out_row[col + l] = std::sqrt(double(vals[l]));
                    }
                }
                for (; at < end; ++at) {
                    const uint32_t col = col_begin + at;
                    if (is_open(col)) {
                        const int32_t dx = int32_t(at) - int32_t(s_pos);
                        const uint32_t vv = vertical[at];
                        const uint32_t best = std::min(vv * vv, base_sq + uint32_t(dx * dx));
                        out_row[col] = std::sqrt(double(best));
                        max_sq_scalar = std::max(max_sq_scalar, best);
                    }
                }
            }
            x = end;
        }
        // No useful site: exact integer distance is vertical[at] — ZERO vsqrtq_f64!
        while (x < stop && ((col_begin + x) & 3u) != 0) {
            const uint32_t col = col_begin + x;
            if (is_open(col)) {
                const uint32_t d = vertical[x];
                out_row[col] = double(d);
                max_d_scalar = std::max(max_d_scalar, d);
            }
            ++x;
        }
        for (; x + 4 <= stop; x += 4) {
            const uint32_t col = col_begin + x;
            const uint32_t m4 = open_mask4(col);
            if (!m4) continue;
            const uint32x4_t d = vmovl_u16(vld1_u16(vertical + x));
            most_d = vmaxq_u32(most_d, d);
            if (m4 == 0xfu) {
                const float64x2_t d0 = vcvtq_f64_u64(vmovl_u32(vget_low_u32(d)));
                const float64x2_t d1 = vcvtq_f64_u64(vmovl_high_u32(d));
                store_f64_pair<Stream>(out_row + col, d0, d1);
            } else {
                uint32_t vals[4];
                vst1q_u32(vals, d);
                for (uint32_t l = 0; l < 4; ++l)
                    if (m4 & (1u << l)) out_row[col + l] = double(vals[l]);
            }
        }
        for (; x < stop; ++x) {
            const uint32_t col = col_begin + x;
            if (is_open(col)) {
                const uint32_t d = vertical[x];
                out_row[col] = double(d);
                max_d_scalar = std::max(max_d_scalar, d);
            }
        }
        const uint64_t max_d = std::max(max_d_scalar, vmaxvq_u32(most_d));
        const uint32_t max_d_sq = uint32_t(std::min<uint64_t>(UINT32_MAX, max_d * max_d));
        lane.most_far = std::max({lane.most_far, max_sq_scalar, vmaxvq_u32(most_sq), max_d_sq});
    }

    // Without any zero, SciPy measures from row -1, column 0.
    void measure_from_corner(uint32_t strip) const {
        for (uint32_t y = strips_[strip]; y < strips_[strip + 1]; ++y) {
            double* const row = out_ + uint64_t(y) * width_;
            const double h2 = double(uint64_t(y + 1) * (y + 1));
            const float64x2_t vh2 = vdupq_n_f64(h2);
            uint64_t x = 0;
            for (; x + 4 <= width_; x += 4) {
                const float64x2_t x0 = {double(x), double(x + 1)};
                const float64x2_t x1 = {double(x + 2), double(x + 3)};
                vst1q_f64(row + x, vsqrtq_f64(vfmaq_f64(vh2, x0, x0)));
                vst1q_f64(row + x + 2, vsqrtq_f64(vfmaq_f64(vh2, x1, x1)));
            }
            for (; x < width_; ++x) row[x] = std::sqrt(h2 + double(x * x));
        }
    }

    const uint8_t* mask_;
    double* out_;
    uint32_t height_, width_, blocks_, wide_; // blocks of 64 columns; wide_: their total width
    unsigned lanes_;
    bool stream_ = false;
    std::vector<uint32_t> strips_;            // first row of each strip, then height_
    uint32_t count_, tallest_ = 0;            // strips; rows of the tallest one
    std::vector<uint8_t> done_, kind_;        // solved in pass 0; strip kind (0=general, 1=identical, 2=all_zero, 3=all_fg)
    // Per strip and column, see find_zeros() and link_strips().
    uint8_t *first_zero_ = nullptr, *after_last_zero_ = nullptr;
    uint16_t *up_ = nullptr, *down_ = nullptr;
    uint8_t* lanes_at_ = nullptr;
    uint64_t lane_bytes_ = 0;
};

} // namespace

bool cpu_can_measure(uint64_t height, uint64_t width) { return height <= 32767 && width <= 32767; }

void cpu_distance_transform(sm_context* context, const uint8_t* mask, uint32_t height, uint32_t width, double* out) {
    const unsigned lanes = std::min(height, parallel::choose_lanes(uint64_t(height) * std::max(width, 64u), 16384));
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
