// Four-connected component labeling on CPU lanes, with SciPy's numbering.
//
// Rows are packed to bits, and their runs of foreground, cut at 64-pixel words, are the "pieces" that get joined. Pieces are
// numbered in row-major order, so the lowest number in a component belongs to the piece with its first pixel. parent[]
// links a piece to an earlier piece of its component, or to itself if it is a root. The lanes share the image in tiles:
// strips of rows or, if it has too few rows for that, blocks of columns. The phases:
//   scan     links and joins the pieces inside each tile, and marks tile-local roots in root_bits_ while parent_ is hot in L1
//   stitch   joins the tiles across their seams without locks, clearing lost roots' bits in root_bits_
//   tally    prefix-sums the compact root_bits_ bitmap (32x smaller than parent_) into roots_before_ and roots_in_
//   sum      accumulates segment root counts into labels_before_
//   name     finds the labels of lost roots
//   fill     turns parents into labels in order and streams pixels to out_ via stnp
#include "segmentation_cpu.hpp"

#include "core/array.hpp"
#include "core/cpu_neon.hpp"
#include "lane_team.hpp"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>

#include <bit>
#include <cstring>
#include <memory>

namespace sm::detail::ndimage {
namespace {

constexpr uint64_t stream_threshold_bytes = uint64_t{12} << 20;

struct ByteTables {
    // Spreads the labels of a byte's runs over its 8 pixels, two shuffles of 4 labels; background becomes zero.
    alignas(64) uint8_t spread[256][2][16];
    // rank[b][i]: how many bits of b are set up to and including bit i.
    alignas(64) uint8_t rank[256][8];
    // For each set bit i of a byte without adjacent set bits, takes bytes i and 8 + i of a register into the two halves of
    // a 32-bit element.
    alignas(64) uint8_t pick[256][16];
    uint8_t bits[256];

    constexpr ByteTables() : spread(), rank(), pick(), bits() {
        for (unsigned b = 0; b < 256; ++b) {
            for (unsigned j = 0; j < 16; ++j) pick[b][j] = 255;
            unsigned run = 0, set = 0;
            for (unsigned i = 0; i < 8; ++i) {
                const bool on = b >> i & 1;
                if (on && set < 4) {
                    pick[b][4 * set] = uint8_t(i);
                    pick[b][4 * set + 2] = uint8_t(8 + i);
                }
                set += on;
                rank[b][i] = uint8_t(set);
                for (unsigned j = 0; j < 4; ++j) spread[b][i / 4][4 * (i % 4) + j] = on ? uint8_t(4 * run + j) : uint8_t(255);
                run += on && !(b >> (i + 1) & 1);
            }
            bits[b] = uint8_t(set);
        }
    }
};
constexpr ByteTables tables;

inline uint64_t run_starts(uint64_t bits) noexcept { return bits & ~(bits << 1); }

inline uint32_t count_bits(uint64_t bits) noexcept { return vaddv_u8(vcnt_u8(vcreate_u8(bits))); }

// The first `count` pixels, up to 64, of which at least that many can be read.
inline uint64_t pack_pixels(const uint8_t* mask, uint32_t count, uint64_t readable) noexcept {
    uint8_t tail[64] = {};
    if (readable < 64) {
        std::memcpy(tail, mask, count);
        mask = tail;
    }
    const uint8x16_t a = vld1q_u8(mask), b = vld1q_u8(mask + 16), c = vld1q_u8(mask + 32), d = vld1q_u8(mask + 48);
    const uint64_t bits = simd::pack_mask64_u8(vtstq_u8(a, a), vtstq_u8(b, b), vtstq_u8(c, c), vtstq_u8(d, d));
    return bits & ~uint64_t{0} >> (64 - count);
}

inline __attribute__((always_inline)) void stnp_u32_pair(uint32_t* dst, uint8x16_t a, uint8x16_t b) noexcept {
    asm volatile("stnp %q1, %q2, [%3]"
                 : "=m"(*reinterpret_cast<char (*)[32]>(dst))
                 : "w"(a), "w"(b), "r"(dst));
}

inline uint64x2_t pair_of(uint64_t a, uint64_t b) noexcept { return vsetq_lane_u64(b, vdupq_n_u64(a), 1); }

class Labeling {
public:
    // blocks: the tiles are blocks of columns, at least two of them. Otherwise strips of rows.
    Labeling(const uint8_t* mask, uint32_t height, uint32_t width, uint32_t* out, unsigned lanes, bool blocks)
        : mask_(mask), out_(out), height_(height), width_(width), words_((width + 63) / 64), lanes_(lanes),
          stream_(uint64_t(height) * width * sizeof(uint32_t) >= stream_threshold_bytes &&
                  (reinterpret_cast<uintptr_t>(out) & 15u) == 0) {
        if (blocks) { // cut where the cache lines of first_ and bits_ end
            cuts_ = parallel::cut_strips((words_ + 31) / 32, lanes, std::max(1u, 64 / height), std::max(1u, 16 / height));
            for (uint32_t& cut : cuts_) cut = std::min(words_, cut * 32);
        } else {
            const uint32_t strip_h = height >= 1024 ? 64 : 32;
            cuts_ = lanes > 1 ? parallel::cut_strips(height, lanes, 64, strip_h) : std::vector<uint32_t>{0, height};
        }
        count_ = uint32_t(cuts_.size() - 1);
        across_ = blocks ? count_ : 1;
        bands_ = blocks ? height : count_;
        // Every segment gets whole words of root_bits_, and spare numbers at its end because vectors run past the last piece.
        const uint64_t per_row = width / 64 * 32 + (width % 64 + 1) / 2;
        uint64_t next = 0;
        first_piece_.reserve(uint64_t(bands_) * across_ + 1);
        for (uint32_t band = 0; band < bands_; ++band)
            for (uint32_t column = 0; column < across_; ++column) {
                first_piece_.push_back(uint32_t(next));
                const uint64_t most = blocks ? (cuts_[column + 1] - cuts_[column]) * uint64_t{32}
                                             : (cuts_[band + 1] - cuts_[band]) * per_row;
                next = (next + most + 16 + 63) & ~uint64_t{63};
            }
        first_slot_ = uint32_t(next);
        first_piece_.push_back(first_slot_);
        lost_.resize(count_);
        lost_room_ = blocks ? height : width / 2 + 2;
        pieces_ = next + uint64_t(count_) * lost_room_;
    }

    static uint64_t most_pieces(uint64_t height, uint64_t width, bool blocks) { // an upper bound for pieces_
        const uint64_t words = (width + 63) / 64, tiles = (blocks ? words / 32 : height / 32) + 10 * parallel::max_lanes;
        if (blocks) return height * (words * 32 + tiles * 80) + tiles * height;
        return height * (width / 64 * 32 + (width % 64 + 1) / 2) + tiles * (width / 2 + 2 + 80);
    }

    uint64_t scratch_bytes() { return lay_out(nullptr); }

    uint32_t run(uint8_t* scratch) {
        lay_out(scratch);
        uint32_t labels = 0;
        std::atomic<uint32_t> tallied{0};
        parallel::LaneTeam team(lanes_);
        team.run([&](unsigned lane) {
            team.work_and_wait(lane, 0, count_, [&](uint32_t i) { scan(tile(i)); });
            team.work_and_wait(lane, 1, count_, [&](uint32_t i) { lost_[i] = stitch(tile(i), slots(i)); });
            // Fuse sum() into the last completing tally() task to eliminate a 16-core barrier.
            team.work_and_wait(lane, 2, count_, [&](uint32_t i) {
                tally(tile(i));
                if (tallied.fetch_add(1, std::memory_order_acq_rel) + 1 == count_) labels = sum();
            });
            team.work_and_wait(lane, 3, count_, [&](uint32_t i) { name(tile(i), slots(i), lost_[i]); });
            team.work(lane, 4, count_, [&](uint32_t i) { fill(tile(i)); });
        });
        return labels;
    }

private:
    struct Tile {
        uint32_t top, bottom, left, right; // rows, and columns in words
        uint32_t column;                   // of the grid
        uint32_t segment, step;            // the first row's segment, and from there to the next row's
        bool empty() const { return top == bottom || left == right; }
        bool starts_segment(uint32_t y) const { return y == top || step; }
        uint32_t segment_of(uint32_t y) const { return segment + (y - top) * step; }
    };
    Tile tile(uint32_t i) const {
        if (across_ > 1) return {0, height_, cuts_[i], cuts_[i + 1], i, i, across_};
        return {cuts_[i], cuts_[i + 1], 0, words_, 0, i, 0};
    }
    uint32_t slots(uint32_t i) const { return first_slot_ + i * lost_room_; }

    struct Edge {
        uint32_t a, b;
    };
    static constexpr uint32_t round = 32; // words per round of link_row(); its pairs of 16-bit offsets need a small one
    struct Edges {
        static constexpr uint32_t full = 1024;
        uint32_t count = 0;
        Edge list[full + round * 32 + 1];
        alignas(64) uint32_t links[round * 32 + 8];
    };

    uint64_t lay_out(uint8_t* const scratch) {
        uint64_t used = 0;
        const auto take = [&](auto*& array, uint64_t count) {
            using Element = std::remove_reference_t<decltype(*array)>;
            array = reinterpret_cast<Element*>(reinterpret_cast<uintptr_t>(scratch) + used);
            used += (count * sizeof(Element) + 127) & ~uint64_t{127};
        };
        const uint64_t cells = uint64_t(height_) * words_, segments = uint64_t(bands_) * across_;
        take(bits_, cells);
        take(first_, cells);
        take(stop_, uint64_t(height_) * across_);
        take(roots_in_, segments);
        take(labels_before_, segments);
        take(parent_, pieces_ + 64);
        take(root_bits_, first_slot_ / 64 + 1);
        take(roots_before_, first_slot_ / 64 + 1);
        return used;
    }

    inline uint32_t find(uint32_t piece) const noexcept {
        while (parent_[piece] != piece) piece = parent_[piece] = parent_[parent_[piece]];
        return piece;
    }

    static inline Edge locate(uint64x2_t starts, uint64x2_t before, uint64_t upto) noexcept {
        const uint8x16_t set = vcntq_u8(vreinterpretq_u8_u64(vandq_u64(starts, vdupq_n_u64(upto))));
        const uint64x2_t pieces = vaddq_u64(before, vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(set))));
        return {uint32_t(vgetq_lane_u64(pieces, 0)), uint32_t(vgetq_lane_u64(pieces, 1))};
    }

    uint32_t& stop(uint32_t column, uint32_t y) const { return stop_[uint64_t(column) * height_ + y]; }

    // Packs row y of a tile and numbers its pieces from `next`, each its own parent. Returns the next free number.
    [[gnu::noinline]] uint32_t pack_row(uint32_t y, const Tile& tile, uint32_t next) const {
        const uint8_t* const mask = mask_ + uint64_t(y) * width_;
        const uint64_t readable = uint64_t(height_ - y) * width_;
        uint64_t* const bits = bits_ + uint64_t(y) * words_;
        uint32_t* const first = first_ + uint64_t(y) * words_;
        uint32_t* const parent = parent_;
        const uint32_t begin = next;
        uint32_t k = tile.left;
        // Pack 128 pixels (2 words) 100% in NEON (pack + store + run_starts + popcount, zero GPR round-trip).
        static constexpr uint8_t kWeights[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
        const uint8x16_t vw = vld1q_u8(kWeights);
        for (; k + 2 <= tile.right && uint64_t(k + 2) * 64 <= width_; k += 2) {
            const uint8_t* const m0 = mask + uint64_t(k) * 64;
            const uint8x16_t p01 = vpaddq_u8(vandq_u8(vtstq_u8(vld1q_u8(m0), vld1q_u8(m0)), vw),
                                             vandq_u8(vtstq_u8(vld1q_u8(m0 + 16), vld1q_u8(m0 + 16)), vw));
            const uint8x16_t p23 = vpaddq_u8(vandq_u8(vtstq_u8(vld1q_u8(m0 + 32), vld1q_u8(m0 + 32)), vw),
                                             vandq_u8(vtstq_u8(vld1q_u8(m0 + 48), vld1q_u8(m0 + 48)), vw));
            const uint8x16_t p45 = vpaddq_u8(vandq_u8(vtstq_u8(vld1q_u8(m0 + 64), vld1q_u8(m0 + 64)), vw),
                                             vandq_u8(vtstq_u8(vld1q_u8(m0 + 80), vld1q_u8(m0 + 80)), vw));
            const uint8x16_t p67 = vpaddq_u8(vandq_u8(vtstq_u8(vld1q_u8(m0 + 96), vld1q_u8(m0 + 96)), vw),
                                             vandq_u8(vtstq_u8(vld1q_u8(m0 + 112), vld1q_u8(m0 + 112)), vw));
            const uint64x2_t w01 = vreinterpretq_u64_u8(vpaddq_u8(vpaddq_u8(p01, p23), vpaddq_u8(p45, p67)));
            vst1q_u64(bits + k, w01);
            const uint64x2_t rs = vbicq_u64(w01, vshlq_n_u64(w01, 1));
            const uint64x2_t cnt = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u64(rs)))));
            first[k] = next;
            next += uint32_t(vgetq_lane_u64(cnt, 0));
            first[k + 1] = next;
            next += uint32_t(vgetq_lane_u64(cnt, 1));
        }
        for (; k < tile.right; ++k) {
            bits[k] = pack_pixels(mask + uint64_t(k) * 64, std::min(64u, width_ - k * 64), readable - uint64_t(k) * 64);
            first[k] = next;
            next += count_bits(run_starts(bits[k]));
        }
        const uint32x4_t four = vdupq_n_u32(4), eight = vdupq_n_u32(8);
        uint32x4_t n0 = vaddq_u32(vdupq_n_u32(begin), uint32x4_t{0, 1, 2, 3});
        uint32x4_t n1 = vaddq_u32(n0, four);
        uint32_t piece = begin;
        for (; piece + 8 <= next + 1; piece += 8, n0 = vaddq_u32(n0, eight), n1 = vaddq_u32(n1, eight)) {
            vst1q_u32(parent + piece, n0);
            vst1q_u32(parent + piece + 4, n1);
        }
        for (; piece <= next; piece += 4, n0 = vaddq_u32(n0, four)) vst1q_u32(parent + piece, n0);
        return next;
    }

    void link_words(uint32_t y, uint32_t from, uint32_t to) const {
        const uint64_t* const bits = bits_ + uint64_t(y) * words_;
        const uint32_t* const first = first_ + uint64_t(y) * words_;
        for (uint32_t k = from; k < to; ++k)
            parent_[first[k]] = parent_[first[k] - uint32_t(bits[k] & bits[k - 1] >> 63)];
    }

    // Links every piece of row y to the piece above its first contact, and adds an edge for every further contact.
    [[gnu::noinline]] void link_row(uint32_t y, const Tile& tile, Edges& edges) const {
        const uint32_t words = words_, width = width_, full_words = width / 64;
        const uint64_t *const bits = bits_ + uint64_t(y) * words, *const above = bits - words;
        const uint64_t* const bridge = y - tile.top >= 2 ? above - words : nullptr;
        const uint32_t *const first = first_ + uint64_t(y) * words, *const first_above = first - words;
        uint32_t* const parent = parent_;
        uint32_t* const links = edges.links;
        const uint8_t* const rank_tbl = &tables.rank[0][0];
        const uint8_t* const pick_tbl = &tables.pick[0][0];
        uint64_t last = 0, last_contact = 0;
        uint32_t jk[round + 2];
        uint64_t jmask[round + 2];
        for (uint32_t from = tile.left; from < tile.right; from += round) {
            const uint32_t to = std::min(tile.right, from + round);
            uint32_t link_count = 0, jn = 0;
            uint32_t cross_mask = 0;
            const uint32_t base_cur = first[from], base_up = first_above[from];
            uint32_t* const own = parent + base_cur;
            const uint32_t* const other = parent + base_up;
            const uint32_t base_cur_m1 = base_cur + 1, base_up_m1 = base_up + 1;
            for (uint32_t k = from; k < to; ++k) {
                const uint64_t cur = bits[k], up = above[k], contact = cur & up;
                const uint64_t cross = cur & (last >> 63);
                cross_mask |= uint32_t(cross) << (k - from);
                uint64_t link = contact & ~(cur + contact);        // the first contact of every piece
                uint64_t join = contact & ~(contact << 1) & ~link; // the start of every later one
                const uint64_t continued = link & ~(cur + 1) & (0 - cross);
                link ^= continued;
                join |= continued & ~(last_contact >> 63);
                last = cur;
                last_contact = contact;
                if (bridge) {
                    const uint64_t gap = cur & ~up, enter = run_starts(gap) & (contact & bridge[k]) << 1;
                    join &= ~(((gap & bridge[k]) + enter) & bridge[k]);
                }
                if (!(link | join)) [[unlikely]] continue;
                if (cur == up && !join) [[unlikely]] { // the same pieces as above, one for one
                    uint32_t* const to_link = parent + first[k];
                    const uint32_t* const from_above = parent + first_above[k];
                    const uint32_t count = count_bits(run_starts(cur));
                    uint32_t i = 0;
                    for (; i + 4 <= count; i += 4) vst1q_u32(to_link + i, vld1q_u32(from_above + i));
                    for (; i < count; ++i) to_link[i] = from_above[i];
                    continue;
                }
                // Branchlessly defer words with join contacts to a compact post-loop (eliminates
                // random join mispredicts and intermediate joins[] buffer completely).
                jk[jn] = k;
                jmask[jn] = join;
                jn += (join != 0);
                if (!link) [[unlikely]] continue;
                const uint64_t cur_starts = run_starts(cur), up_starts = run_starts(up);
                const uint64x2_t starts = pair_of(cur_starts, up_starts);
                const uint32_t before = first[k] - base_cur_m1, before_above = first_above[k] - base_up_m1;
                if ((link & (link - 1)) == 0) [[unlikely]] { // exactly 1 link contact
                    const Edge found = locate(starts, pair_of(before, before_above), link ^ (link - 1));
                    links[link_count++] = (found.a & 0xffff) | (found.b << 16);
                    continue;
                }
                // Branch-free 8-byte parallel emit: 100% NEON Kogge-Stone prefix sum + byte-scaled lpref.
                uint64x2_t pref = vreinterpretq_u64_u8(vcntq_u8(vreinterpretq_u8_u64(starts)));
                pref = vreinterpretq_u64_u8(vaddq_u8(vreinterpretq_u8_u64(pref), vreinterpretq_u8_u64(vshlq_n_u64(pref, 8))));
                pref = vreinterpretq_u64_u8(vaddq_u8(vreinterpretq_u8_u64(pref), vreinterpretq_u8_u64(vshlq_n_u64(pref, 16))));
                pref = vreinterpretq_u64_u8(vaddq_u8(vreinterpretq_u8_u64(pref), vreinterpretq_u8_u64(vshlq_n_u64(pref, 32))));
                pref = vshlq_n_u64(pref, 8);
                const uint8x16_t bytes = vzip1q_u8(vreinterpretq_u8_u64(pref), vreinterpretq_u8_u64(vextq_u64(pref, pref, 1)));
                const uint16x8_t base = vreinterpretq_u16_u32(vdupq_n_u32((before & 0xffff) | before_above << 16));
                const uint32x4_t off_lo = vreinterpretq_u32_u16(vaddw_u8(base, vget_low_u8(bytes)));
                const uint32x4_t off_hi = vreinterpretq_u32_u16(vaddw_high_u8(base, bytes));
                // Max 32 link bits/word * 4 = 128 <= 255: multiply by 0x0404... to get direct byte offsets!
                const uint64_t lpref = vget_lane_u64(vreinterpret_u64_u8(vcnt_u8(vcreate_u8(link))), 0) * 0x0404040404040404ull;
                uint8_t* const dst_bytes = reinterpret_cast<uint8_t*>(links + link_count);
                const auto emit_byte_at = [&](uint32_t i, uint32x4_t off_dup, uint32_t byte_off) __attribute__((always_inline)) {
                    const uint64_t lc = (link >> (8 * i)) & 255;
                    const uint8x16_t ranks = vcombine_u8(vld1_u8(rank_tbl + ((cur_starts >> (8 * i)) & 255) * 8),
                                                         vld1_u8(rank_tbl + ((up_starts >> (8 * i)) & 255) * 8));
                    const uint8x16_t found = vqtbl1q_u8(ranks, vld1q_u8(pick_tbl + lc * 16));
                    vst1q_u32(reinterpret_cast<uint32_t*>(dst_bytes + byte_off),
                              vreinterpretq_u32_u16(vaddq_u16(vreinterpretq_u16_u8(found), vreinterpretq_u16_u32(off_dup))));
                };
                if (k < full_words) [[likely]] {
                    emit_byte_at(0, vdupq_laneq_u32(off_lo, 0), 0);
                    emit_byte_at(1, vdupq_laneq_u32(off_lo, 1), uint32_t(lpref & 255));
                    emit_byte_at(2, vdupq_laneq_u32(off_lo, 2), uint32_t((lpref >> 8) & 255));
                    emit_byte_at(3, vdupq_laneq_u32(off_lo, 3), uint32_t((lpref >> 16) & 255));
                    emit_byte_at(4, vdupq_laneq_u32(off_hi, 0), uint32_t((lpref >> 24) & 255));
                    emit_byte_at(5, vdupq_laneq_u32(off_hi, 1), uint32_t((lpref >> 32) & 255));
                    emit_byte_at(6, vdupq_laneq_u32(off_hi, 2), uint32_t((lpref >> 40) & 255));
                    emit_byte_at(7, vdupq_laneq_u32(off_hi, 3), uint32_t((lpref >> 48) & 255));
                    link_count += uint32_t(lpref >> 58);
                } else {
                    const uint32_t used = (width - k * 64 + 7) / 8;
                    uint32_t off_arr[8];
                    vst1q_u32(off_arr, off_lo);
                    vst1q_u32(off_arr + 4, off_hi);
                    for (uint32_t i = 0; i < used; ++i) {
                        const uint32_t byte_off = i == 0 ? 0 : uint32_t((lpref >> (8 * (i - 1))) & 255);
                        emit_byte_at(i, vld1q_dup_u32(off_arr + i), byte_off);
                    }
                    link_count += uint32_t((lpref >> (8 * (used - 1))) & 255) >> 2;
                }
            }
            uint32_t li = 0;
            for (; li + 8 <= link_count; li += 8) {
                uint64_t p0, p1, p2, p3;
                std::memcpy(&p0, links + li, 8);
                std::memcpy(&p1, links + li + 2, 8);
                std::memcpy(&p2, links + li + 4, 8);
                std::memcpy(&p3, links + li + 6, 8);
                const uint32_t e0 = uint32_t(p0), e1 = uint32_t(p0 >> 32);
                const uint32_t e2 = uint32_t(p1), e3 = uint32_t(p1 >> 32);
                const uint32_t e4 = uint32_t(p2), e5 = uint32_t(p2 >> 32);
                const uint32_t e6 = uint32_t(p3), e7 = uint32_t(p3 >> 32);
                const uint32_t v0 = other[e0 >> 16], v1 = other[e1 >> 16], v2 = other[e2 >> 16], v3 = other[e3 >> 16];
                const uint32_t v4 = other[e4 >> 16], v5 = other[e5 >> 16], v6 = other[e6 >> 16], v7 = other[e7 >> 16];
                own[e0 & 0xffff] = v0;
                own[e1 & 0xffff] = v1;
                own[e2 & 0xffff] = v2;
                own[e3 & 0xffff] = v3;
                own[e4 & 0xffff] = v4;
                own[e5 & 0xffff] = v5;
                own[e6 & 0xffff] = v6;
                own[e7 & 0xffff] = v7;
            }
            for (; li < link_count; ++li) own[links[li] & 0xffff] = other[links[li] >> 16];
            for (uint32_t cm = cross_mask; cm; cm &= cm - 1) {
                const uint32_t k = from + uint32_t(__builtin_ctz(cm));
                const uint32_t fk = first[k];
                parent[fk] = parent[fk - 1];
            }
            if (jn) {
                Edge* end = edges.list + edges.count;
                for (uint32_t j = 0; j < jn; ++j) {
                    const uint32_t k = jk[j];
                    uint64_t join = jmask[j];
                    const uint64x2_t starts = pair_of(run_starts(bits[k]), run_starts(above[k]));
                    const uint64x2_t offs = pair_of(first[k] - 1, first_above[k] - 1);
                    do {
                        const Edge found = locate(starts, offs, join ^ (join - 1));
                        const uint32_t a = parent[found.a], b = parent[found.b];
                        *end = {a, b};
                        end += a != b;
                        join &= join - 1;
                    } while (join);
                }
                edges.count = uint32_t(end - edges.list);
                if (edges.count > Edges::full) join_edges(edges);
            }
        }
    }

    [[gnu::noinline]] void join_edges(Edges& edges) const {
        uint32_t* const parent = parent_;
        const auto find_local = [parent](uint32_t p) __attribute__((always_inline)) {
            while (parent[p] != p) p = parent[p] = parent[parent[p]];
            return p;
        };
        constexpr uint32_t batch = 256;
        for (uint32_t from = 0; from < edges.count; from += batch) {
            Edge kept[batch + 1];
            uint32_t count = 0;
            const uint32_t lim = std::min(edges.count, from + batch);
            for (uint32_t i = from; i < lim; ++i) {
                const Edge e = edges.list[i];
                kept[count] = e;
                count += parent[e.a] != parent[e.b];
            }
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t ka = kept[i].a, kb = kept[i].b;
                const uint32_t a = find_local(parent[ka]), b = find_local(parent[kb]), low = std::min(a, b);
                parent[std::max(a, b)] = low;
                parent[ka] = parent[kb] = low;
            }
        }
        edges.count = 0;
    }

    // Marks tile-local roots in root_bits_ using narrow_mask_u32 + pack_mask64_u8 while parent_ is hot in L1.
    void mark_local_roots(uint32_t begin, uint32_t end) const {
        const uint32x4_t four = vdupq_n_u32(4);
        uint32x4_t num = vaddq_u32(vdupq_n_u32(begin), uint32x4_t{0, 1, 2, 3});
        for (uint32_t piece = begin; piece < end; piece += 64) {
            uint8x16_t m[4];
            for (uint32_t g = 0; g < 4; ++g) {
                const uint32_t off = piece + 16 * g;
                const uint32x4_t c0 = vceqq_u32(vld1q_u32(parent_ + off), num);
                num = vaddq_u32(num, four);
                const uint32x4_t c1 = vceqq_u32(vld1q_u32(parent_ + off + 4), num);
                num = vaddq_u32(num, four);
                const uint32x4_t c2 = vceqq_u32(vld1q_u32(parent_ + off + 8), num);
                num = vaddq_u32(num, four);
                const uint32x4_t c3 = vceqq_u32(vld1q_u32(parent_ + off + 12), num);
                num = vaddq_u32(num, four);
                m[g] = simd::narrow_mask_u32(c0, c1, c2, c3);
            }
            uint64_t bits = simd::pack_mask64_u8(m[0], m[1], m[2], m[3]);
            if (end - piece < 64) bits &= (uint64_t{1} << (end - piece)) - 1;
            root_bits_[piece / 64] = bits;
        }
    }

    [[gnu::noinline]] void scan(const Tile& tile) const {
        if (tile.empty()) return;
        Edges edges;
        uint32_t next = 0;
        for (uint32_t y = tile.top; y < tile.bottom; ++y) {
            if (tile.starts_segment(y)) next = first_piece_[tile.segment_of(y)];
            next = stop(tile.column, y) = pack_row(y, tile, next);
            if (y == tile.top) link_words(y, tile.left + 1, tile.right);
            else link_row(y, tile, edges);
        }
        join_edges(edges);
        const auto flatten = [&](uint32_t y, bool ends_only) {
            const uint32_t begin = first_[uint64_t(y) * words_ + tile.left], end = stop(tile.column, y);
            if (begin == end) return;
            for (uint32_t piece = begin; piece < end; piece += ends_only ? std::max(1u, end - 1 - piece) : 1)
                parent_[piece] = find(piece);
        };
        if (tile.step) {
            for (uint32_t y = tile.top; y < tile.bottom; ++y) flatten(y, true);
            for (uint32_t y = tile.top; y < tile.bottom; ++y)
                mark_local_roots(first_piece_[tile.segment_of(y)], stop(tile.column, y));
        } else {
            if (tile.top) flatten(tile.top, false);
            if (tile.bottom < height_) flatten(tile.bottom - 1, false);
            mark_local_roots(first_piece_[tile.segment], stop(0, tile.bottom - 1));
        }
    }

    std::atomic_ref<uint32_t> shared(uint32_t piece) const { return std::atomic_ref<uint32_t>(parent_[piece]); }

    uint32_t find_shared(uint32_t piece) const {
        for (;;) {
            const uint32_t next = shared(piece).load(std::memory_order_relaxed);
            if (next == piece) return piece;
            const uint32_t after = shared(next).load(std::memory_order_relaxed);
            if (after == next) return next;
            shared(piece).store(after, std::memory_order_relaxed);
            piece = after;
        }
    }

    // Joins a strip to the row above it, or a block to the column before it.
    // Clears each lost root's bit in root_bits_ atomically so tally() only scans the compact bitmap.
    [[gnu::noinline]] uint32_t stitch(const Tile& tile, uint32_t slots) const {
        uint32_t lost = 0;
        const auto join = [&](uint32_t a, uint32_t b) {
            a = shared(a).load(std::memory_order_relaxed);
            b = shared(b).load(std::memory_order_relaxed);
            for (;;) {
                a = find_shared(a);
                b = find_shared(b);
                if (a == b) return;
                const uint32_t high = std::max(a, b);
                uint32_t expected = high;
                if (shared(high).compare_exchange_strong(expected, std::min(a, b), std::memory_order_relaxed)) {
                    std::atomic_ref<uint64_t>(root_bits_[high / 64])
                        .fetch_and(~(uint64_t{1} << (high & 63)), std::memory_order_relaxed);
                    parent_[slots + lost++] = high;
                    return;
                }
            }
        };
        if (tile.empty()) return 0;
        if (tile.left) {
            for (uint32_t y = 0; y < height_; ++y) {
                const uint64_t* const bits = bits_ + uint64_t(y) * words_ + tile.left;
                const uint32_t* const first = first_ + uint64_t(y) * words_ + tile.left;
                if (bits[0] & bits[-1] >> 63) join(first[0], first[-1] + count_bits(run_starts(bits[-1])) - 1);
            }
        } else if (const uint32_t y = tile.top) {
            const uint64_t *const bits = bits_ + uint64_t(y) * words_, *const above = bits - words_;
            const uint32_t *const first = first_ + uint64_t(y) * words_, *const first_above = first - words_;
            uint64_t last_contact = 0;
            for (uint32_t k = 0; k < words_; ++k) {
                const uint64_t contact = bits[k] & above[k];
                uint64_t joins = contact & ~(contact << 1 | last_contact >> 63);
                last_contact = contact;
                if (!joins) continue;
                const uint64_t cur_starts = run_starts(bits[k]), up_starts = run_starts(above[k]);
                const uint64x2_t cnts = vreinterpretq_u64_u8(vcntq_u8(vreinterpretq_u8_u64(pair_of(cur_starts, up_starts))));
                const uint64_t cur_pref = vgetq_lane_u64(cnts, 0) * 0x0101010101010101ull << 8;
                const uint64_t up_pref = vgetq_lane_u64(cnts, 1) * 0x0101010101010101ull << 8;
                const uint32_t base_cur = first[k] - 1, base_up = first_above[k] - 1;
                for (; joins; joins &= joins - 1) {
                    const uint32_t p = uint32_t(__builtin_ctzll(joins));
                    const uint32_t sh = p & ~7u, bit = p & 7u;
                    const uint32_t a = base_cur + uint32_t((cur_pref >> sh) & 255) + tables.rank[(cur_starts >> sh) & 255][bit];
                    const uint32_t b = base_up + uint32_t((up_pref >> sh) & 255) + tables.rank[(up_starts >> sh) & 255][bit];
                    join(a, b);
                }
            }
        }
        return lost;
    }

    // Prefix-sums surviving root bits for a segment (scans only 1 bit/piece instead of 32 bits/piece!).
    uint32_t prefix_roots(uint32_t begin, uint32_t end) const {
        uint32_t roots = 0;
        const uint32_t first_word = begin / 64, last_word = (end + 63) / 64;
        uint32_t w = first_word;
        for (; w + 2 <= last_word; w += 2) {
            const uint64x2_t pair = vld1q_u64(root_bits_ + w);
            const uint64x2_t cnt = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(vcntq_u8(vreinterpretq_u8_u64(pair)))));
            roots_before_[w] = roots;
            roots += uint32_t(vgetq_lane_u64(cnt, 0));
            roots_before_[w + 1] = roots;
            roots += uint32_t(vgetq_lane_u64(cnt, 1));
        }
        for (; w < last_word; ++w) {
            roots_before_[w] = roots;
            roots += count_bits(root_bits_[w]);
        }
        return roots;
    }

    [[gnu::noinline]] void tally(const Tile& tile) const {
        if (!tile.step) {
            roots_in_[tile.segment] = tile.empty() ? 0 : prefix_roots(first_piece_[tile.segment], stop(0, tile.bottom - 1));
            return;
        }
        for (uint32_t y = tile.top; y < tile.bottom; ++y)
            roots_in_[uint64_t(tile.column) * bands_ + y] =
                tile.empty() ? 0 : prefix_roots(first_piece_[tile.segment_of(y)], stop(tile.column, y));
    }

    uint32_t sum() const {
        uint32_t labels = 0;
        for (uint64_t band = 0; band < bands_; ++band)
            for (uint64_t column = 0; column < across_; ++column) {
                labels_before_[band * across_ + column] = labels;
                labels += roots_in_[column * bands_ + band];
            }
        return labels;
    }

    uint32_t label_of_root(uint32_t piece, uint32_t& segment) const {
        if (piece < first_piece_[segment] || piece >= first_piece_[segment + 1])
            segment = uint32_t(std::upper_bound(first_piece_.begin(), first_piece_.end(), piece) - first_piece_.begin()) - 1;
        const uint64_t earlier = root_bits_[piece / 64] & ((uint64_t{1} << piece % 64) - 1);
        return labels_before_[segment] + roots_before_[piece / 64] + count_bits(earlier) + 1;
    }

    [[gnu::noinline]] void name(const Tile& tile, uint32_t slots, uint32_t lost) const {
        uint32_t found = tile.segment;
        for (uint32_t slot = slots; slot < slots + lost; ++slot) {
            const uint32_t root = parent_[slot];
            uint32_t piece = root, next;
            while ((next = shared(piece).load(std::memory_order_acquire)) != piece && next < first_slot_) piece = next;
            const uint32_t label = next == piece ? label_of_root(piece, found) : shared(next).load(std::memory_order_relaxed);
            shared(slot).store(label, std::memory_order_relaxed);
            shared(root).store(slot, std::memory_order_release);
        }
    }

    [[gnu::noinline]] void fill(const Tile& tile) const {
        if (tile.empty()) return;
        const bool use_stream = stream_ && (width_ & 3u) == 0;
        uint32_t label = 0;
        uint32_t* const parent = parent_;
        for (uint32_t y = tile.top; y < tile.bottom; ++y) {
            if (tile.starts_segment(y)) label = labels_before_[tile.segment_of(y)];
            const uint64_t* const bits = bits_ + uint64_t(y) * words_;
            const uint32_t* const first = first_ + uint64_t(y) * words_;
            const auto resolve = [&](uint32_t piece) __attribute__((always_inline)) {
                const uint32_t link = parent[piece], known = parent[link];
                label += link == piece;
                parent[piece] = link == piece ? label : known;
            };
            uint32_t piece = first[tile.left];
            const uint32_t end = stop(tile.column, y);
            // Pure-GPR 8-wide speculative resolution: issues 8 parent[p_j] loads concurrently
            // before any store (~96% hit rate), hiding L2 latency with zero store-forwarding stall.
            for (; end - piece >= 8; piece += 8) {
                const uint32_t p0 = parent[piece],     p1 = parent[piece + 1];
                const uint32_t p2 = parent[piece + 2], p3 = parent[piece + 3];
                const uint32_t p4 = parent[piece + 4], p5 = parent[piece + 5];
                const uint32_t p6 = parent[piece + 6], p7 = parent[piece + 7];
                if (((p1 - piece) < 1u) | ((p2 - piece) < 2u) | ((p3 - piece) < 3u) |
                    ((p4 - piece) < 4u) | ((p5 - piece) < 5u) | ((p6 - piece) < 6u) | ((p7 - piece) < 7u)) [[unlikely]] {
                    for (uint32_t j = 0; j < 8; ++j) resolve(piece + j);
                    continue;
                }
                const uint32_t k0 = parent[p0], k1 = parent[p1], k2 = parent[p2], k3 = parent[p3];
                const uint32_t k4 = parent[p4], k5 = parent[p5], k6 = parent[p6], k7 = parent[p7];
                const uint32_t r0 = (p0 == piece),     r1 = (p1 == piece + 1);
                const uint32_t r2 = (p2 == piece + 2), r3 = (p3 == piece + 3);
                const uint32_t r4 = (p4 == piece + 4), r5 = (p5 == piece + 5);
                const uint32_t r6 = (p6 == piece + 6), r7 = (p7 == piece + 7);
                const uint32_t l0 = label + r0, l1 = l0 + r1, l2 = l1 + r2, l3 = l2 + r3;
                const uint32_t l4 = l3 + r4,    l5 = l4 + r5, l6 = l5 + r6;
                label = l6 + r7;
                parent[piece]     = r0 ? l0 : k0;
                parent[piece + 1] = r1 ? l1 : k1;
                parent[piece + 2] = r2 ? l2 : k2;
                parent[piece + 3] = r3 ? l3 : k3;
                parent[piece + 4] = r4 ? l4 : k4;
                parent[piece + 5] = r5 ? l5 : k5;
                parent[piece + 6] = r6 ? l6 : k6;
                parent[piece + 7] = r7 ? label : k7;
            }
            for (; piece < end; ++piece) resolve(piece);

            uint32_t* const row = out_ + uint64_t(y) * width_;
            const uint64_t writable = uint64_t(tile.step ? 1 : tile.bottom - y) * width_;
            const uint32_t full_right = std::min(tile.right, uint32_t(std::min<uint64_t>(width_, writable) / 64));
            uint32_t k = tile.left;
            if (use_stream) {
                for (; k + 2 <= full_right; k += 2) {
                    const uint64x2_t b01 = vld1q_u64(bits + k);
                    const uint64x2_t ends = vbicq_u64(b01, vshrq_n_u64(b01, 1));
                    const uint64x2_t cnt = vreinterpretq_u64_u8(vcntq_u8(vreinterpretq_u8_u64(ends)));
                    spread_labels_full<true>(vgetq_lane_u64(b01, 0), vgetq_lane_u64(cnt, 0) * 0x0101010101010100ull,
                                             parent + first[k], row + uint64_t(k) * 64);
                    spread_labels_full<true>(vgetq_lane_u64(b01, 1), vgetq_lane_u64(cnt, 1) * 0x0101010101010100ull,
                                             parent + first[k + 1], row + uint64_t(k + 1) * 64);
                }
                for (; k < full_right; ++k) {
                    const uint64_t b0 = bits[k];
                    const uint64_t before = vget_lane_u64(vreinterpret_u64_u8(vcnt_u8(vcreate_u8(b0 & ~(b0 >> 1)))), 0) *
                                                0x0101010101010100ull;
                    spread_labels_full<true>(b0, before, parent + first[k], row + uint64_t(k) * 64);
                }
            } else {
                for (; k + 2 <= full_right; k += 2) {
                    const uint64x2_t b01 = vld1q_u64(bits + k);
                    const uint64x2_t ends = vbicq_u64(b01, vshrq_n_u64(b01, 1));
                    const uint64x2_t cnt = vreinterpretq_u64_u8(vcntq_u8(vreinterpretq_u8_u64(ends)));
                    spread_labels_full<false>(vgetq_lane_u64(b01, 0), vgetq_lane_u64(cnt, 0) * 0x0101010101010100ull,
                                              parent + first[k], row + uint64_t(k) * 64);
                    spread_labels_full<false>(vgetq_lane_u64(b01, 1), vgetq_lane_u64(cnt, 1) * 0x0101010101010100ull,
                                              parent + first[k + 1], row + uint64_t(k + 1) * 64);
                }
                for (; k < full_right; ++k) {
                    const uint64_t b0 = bits[k];
                    const uint64_t before = vget_lane_u64(vreinterpret_u64_u8(vcnt_u8(vcreate_u8(b0 & ~(b0 >> 1)))), 0) *
                                                0x0101010101010100ull;
                    spread_labels_full<false>(b0, before, parent + first[k], row + uint64_t(k) * 64);
                }
            }
            for (; k < tile.right; ++k) {
                const uint64_t x = uint64_t(k) * 64;
                const uint32_t pixels = uint32_t(std::min<uint64_t>(64, width_ - x));
                alignas(64) uint32_t tail[64];
                const bool direct = writable - x >= 64;
                uint32_t* const to = direct ? row + x : tail;
                if (direct && use_stream) spread_labels<true>(bits[k], parent + first[k], (pixels + 7) / 8, to);
                else spread_labels<false>(bits[k], parent + first[k], (pixels + 7) / 8, to);
                if (!direct) std::memcpy(row + x, tail, pixels * sizeof(uint32_t));
            }
        }
    }

    template <bool Stream>
    static inline __attribute__((always_inline)) void spread_labels_full(uint64_t bits, uint64_t before,
                                                                         const uint32_t* labels, uint32_t* out) noexcept {
        if (bits + 1 <= 1) { // all background, or a single run
            const uint32x4_t all = vandq_u32(vld1q_dup_u32(labels), vreinterpretq_u32_u64(vdupq_n_u64(bits)));
            const uint8x16_t vb = vreinterpretq_u8_u32(all);
            for (uint32_t i = 0; i < 64; i += 8) {
                if constexpr (Stream) stnp_u32_pair(out + i, vb, vb);
                else {
                    vst1q_u32(out + i, all);
                    vst1q_u32(out + i + 4, all);
                }
            }
            return;
        }
        const auto emit = [&](uint32_t i) __attribute__((always_inline)) {
            const uint8x16_t next = vreinterpretq_u8_u32(vld1q_u32(labels + ((before >> (8 * i)) & 255)));
            const auto& shuffles = tables.spread[(bits >> (8 * i)) & 255];
            const uint8x16_t lo = vqtbl1q_u8(next, vld1q_u8(shuffles[0]));
            const uint8x16_t hi = vqtbl1q_u8(next, vld1q_u8(shuffles[1]));
            if constexpr (Stream) {
                stnp_u32_pair(out + 8 * i, lo, hi);
            } else {
                vst1q_u32(out + 8 * i, vreinterpretq_u32_u8(lo));
                vst1q_u32(out + 8 * i + 4, vreinterpretq_u32_u8(hi));
            }
        };
        emit(0); emit(1); emit(2); emit(3);
        emit(4); emit(5); emit(6); emit(7);
    }

    template <bool Stream>
    static inline void spread_labels(uint64_t bits, const uint32_t* labels, uint32_t bytes, uint32_t* out) {
        if (bits + 1 <= 1) { // all background, or a single run
            const uint32x4_t all = vandq_u32(vld1q_dup_u32(labels), vreinterpretq_u32_u64(vdupq_n_u64(bits)));
            const uint8x16_t vb = vreinterpretq_u8_u32(all);
            for (uint32_t i = 0; i < 8 * bytes; i += 8) {
                if constexpr (Stream) stnp_u32_pair(out + i, vb, vb);
                else {
                    vst1q_u32(out + i, all);
                    vst1q_u32(out + i + 4, all);
                }
            }
            return;
        }
        const uint64_t ends = bits & ~(bits >> 1);
        const uint64_t before = vget_lane_u64(vreinterpret_u64_u8(vcnt_u8(vcreate_u8(ends))), 0) * 0x0101010101010101ull << 8;
        for (uint32_t i = 0; i < bytes; ++i) {
            const uint8x16_t next = vreinterpretq_u8_u32(vld1q_u32(labels + (before >> (8 * i) & 255)));
            const auto& shuffles = tables.spread[bits >> (8 * i) & 255];
            const uint8x16_t lo = vqtbl1q_u8(next, vld1q_u8(shuffles[0]));
            const uint8x16_t hi = vqtbl1q_u8(next, vld1q_u8(shuffles[1]));
            if constexpr (Stream) {
                stnp_u32_pair(out + 8 * i, lo, hi);
            } else {
                vst1q_u32(out + 8 * i, vreinterpretq_u32_u8(lo));
                vst1q_u32(out + 8 * i + 4, vreinterpretq_u32_u8(hi));
            }
        }
    }

    const uint8_t* mask_;
    uint32_t* out_;
    uint32_t height_, width_, words_;
    unsigned lanes_;
    bool stream_ = false;
    std::vector<uint32_t> cuts_;        // first row of each strip or first word of each block, then the end
    uint32_t count_ = 0;                // tiles
    uint32_t bands_ = 0, across_ = 0;   // the grid of segments
    std::vector<uint32_t> first_piece_; // per segment: number of its first piece; then first_slot_
    mutable std::vector<uint32_t> lost_;
    uint32_t lost_room_ = 0;
    uint32_t first_slot_ = 0;
    uint64_t pieces_ = 0;
    uint64_t* bits_ = nullptr;
    uint32_t* first_ = nullptr;
    uint32_t* stop_ = nullptr;
    uint32_t* parent_ = nullptr;
    uint64_t* root_bits_ = nullptr;
    uint32_t* roots_before_ = nullptr;
    uint32_t* roots_in_ = nullptr;
    uint32_t* labels_before_ = nullptr;
};

struct Plan {
    unsigned lanes;
    bool blocks;
};

Plan plan_for(uint64_t height, uint64_t width) {
    const uint64_t lanes = parallel::choose_lanes(height * std::max<uint64_t>(width, 64), 16384);
    const uint64_t with_strips = std::min(lanes, std::max<uint64_t>(1, height / 16)),
                   with_blocks = std::min(lanes, width / 2048);
    return with_blocks > with_strips ? Plan{unsigned(with_blocks), true} : Plan{unsigned(with_strips), false};
}

void lay_down(auto& height, auto& width) {
    if (width == 1) std::swap(height, width);
}

} // namespace

bool cpu_can_label(uint64_t height, uint64_t width) {
    lay_down(height, width);
    return Labeling::most_pieces(height, width, plan_for(height, width).blocks) < UINT32_MAX;
}

bool cpu_labels_faster(uint64_t height, uint64_t width) {
    lay_down(height, width);
    const double rows = double(height), pixels = rows * double(width);
    return width >= 64 || (33 * rows + 1.1 * pixels) / plan_for(height, width).lanes < 400e3 + 0.5 * rows + 0.1 * pixels;
}

uint32_t cpu_label(sm_context* context, const uint8_t* mask, uint32_t height, uint32_t width, uint32_t* out) {
    lay_down(height, width);
    const Plan plan = plan_for(height, width);
    Labeling labeling(mask, height, width, out, plan.lanes, plan.blocks);
    const BufferPtr scratch = array::allocate(context, labeling.scratch_bytes());
    return labeling.run(mutable_data(scratch.get()));
}

} // namespace sm::detail::ndimage

#else

namespace sm::detail::ndimage {
bool cpu_can_label(uint64_t, uint64_t) { return false; }
bool cpu_labels_faster(uint64_t, uint64_t) { return false; }
uint32_t cpu_label(sm_context*, const uint8_t*, uint32_t, uint32_t, uint32_t*) {
    throw Error(SM_ENOTSUP, "CPU labeling needs an arm64 processor");
}
} // namespace sm::detail::ndimage

#endif
