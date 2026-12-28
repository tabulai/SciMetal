// Four-connected component labeling on CPU lanes, with SciPy's numbering.
//
// Rows are packed to bits, and their runs of foreground, cut at 64-pixel words, are the "pieces" that get joined. Pieces are
// numbered in row-major order, so the lowest number in a component belongs to the piece with its first pixel. parent[]
// links a piece to an earlier piece of its component, or to itself if it is a root. The lanes share the image in tiles:
// strips of rows or, if it has too few rows for that, blocks of columns. The phases:
//   scan     links and joins the pieces inside each tile
//   stitch   joins the tiles across their seams, without locks
//   tally    marks and counts the roots; a running sum then tells how many labels come earlier in the image
//   name     finds the labels of roots that a stitch attached to another tile ("lost" roots)
//   fill     turns parents into labels, in order, and writes the pixels
#include "segmentation_cpu.hpp"

#include "core/array.hpp"
#include "lane_team.hpp"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>

#include <bit>
#include <cstring>
#include <memory>

namespace sm::detail::ndimage {
namespace {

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

uint64_t run_starts(uint64_t bits) { return bits & ~(bits << 1); }

uint32_t count_bits(uint64_t bits) { return vaddv_u8(vcnt_u8(vcreate_u8(bits))); }

// The first `count` pixels, up to 64, of which at least that many can be read.
uint64_t pack_pixels(const uint8_t* mask, uint32_t count, uint64_t readable) {
    uint8_t tail[64] = {};
    if (readable < 64) {
        std::memcpy(tail, mask, count);
        mask = tail;
    }
    const uint8x16_t a = vld1q_u8(mask), b = vld1q_u8(mask + 16), c = vld1q_u8(mask + 32), d = vld1q_u8(mask + 48);
    const uint64_t bits = simd::pack_mask64_u8(vtstq_u8(a, a), vtstq_u8(b, b), vtstq_u8(c, c), vtstq_u8(d, d));
    return bits & ~uint64_t{0} >> (64 - count);
}

uint64x2_t pair_of(uint64_t a, uint64_t b) { return vsetq_lane_u64(b, vdupq_n_u64(a), 1); }

class Labeling {
public:
    // blocks: the tiles are blocks of columns, at least two of them. Otherwise strips of rows.
    Labeling(const uint8_t* mask, uint32_t height, uint32_t width, uint32_t* out, unsigned lanes, bool blocks)
        : mask_(mask), out_(out), height_(height), width_(width), words_((width + 63) / 64), lanes_(lanes) {
        if (blocks) { // cut where the cache lines of first_ and bits_ end
            cuts_ = parallel::cut_strips((words_ + 31) / 32, lanes, std::max(1u, 64 / height), std::max(1u, 16 / height));
            for (uint32_t& cut : cuts_) cut = std::min(words_, cut * 32);
        } else {
            cuts_ = lanes > 1 ? parallel::cut_strips(height, lanes, 64, 32) : std::vector<uint32_t>{0, height};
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
                const uint64_t most = blocks ? (cuts_[column + 1] - cuts_[column]) * uint64_t{32} : (cuts_[band + 1] - cuts_[band]) * per_row;
                next = (next + most + 16 + 63) & ~uint64_t{63};
            }
        first_slot_ = uint32_t(next);
        first_piece_.push_back(first_slot_);
        lost_.resize(count_);
        lost_room_ = blocks ? height : width / 2 + 2;
        pieces_ = next + uint64_t(count_) * lost_room_;
    }

    static uint64_t most_pieces(uint64_t height, uint64_t width, bool blocks) { // an upper bound for pieces_
        const uint64_t words = (width + 63) / 64, tiles = (blocks ? words / 32 : height / 64) + 10 * parallel::max_lanes;
        if (blocks) return height * (words * 32 + tiles * 80) + tiles * height;
        return height * (width / 64 * 32 + (width % 64 + 1) / 2) + tiles * (width / 2 + 2 + 80);
    }

    uint64_t scratch_bytes() { return lay_out(nullptr); }

    uint32_t run(uint8_t* scratch) {
        lay_out(scratch);
        uint32_t labels = 0;
        parallel::LaneTeam team(lanes_);
        team.run([&](unsigned lane) {
            team.work_and_wait(lane, 0, count_, [&](uint32_t i) { scan(tile(i)); });
            team.work_and_wait(lane, 1, count_, [&](uint32_t i) { lost_[i] = stitch(tile(i), slots(i)); });
            team.work_and_wait(lane, 2, count_, [&](uint32_t i) { tally(tile(i)); });
            team.work_and_wait(lane, 3, 1, [&](uint32_t) { labels = sum(); });
            team.work_and_wait(lane, 4, count_, [&](uint32_t i) { name(tile(i), slots(i), lost_[i]); });
            team.work(lane, 5, count_, [&](uint32_t i) { fill(tile(i)); });
        });
        return labels;
    }

private:
    // The pieces of a segment have consecutive numbers. It is a whole strip, or a single row of a block: segments are the
    // cells of a grid of bands_ by across_, and their numbers follow the image row by row.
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

    struct Edge { uint32_t a, b; };
    static constexpr uint32_t round = 32; // words per round of link_row(); its pairs of 16-bit offsets need a small one
    struct Edges {
        static constexpr uint32_t full = 4096;
        uint32_t count = 0;
        Edge list[full + round * 32 + 1];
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
        take(parent_, pieces_ + 16);
        take(root_bits_, first_slot_ / 64 + 1);
        take(roots_before_, first_slot_ / 64 + 1);
        return used;
    }

    uint32_t find(uint32_t piece) const {
        while (parent_[piece] != piece) piece = parent_[piece] = parent_[parent_[piece]];
        return piece;
    }

    // The pieces that hold the highest bit of `upto`, in two rows at once: `starts` marks where pieces start in the two
    // words, `before` holds the numbers of the pieces just before them.
    static Edge locate(uint64x2_t starts, uint64x2_t before, uint64_t upto) {
        const uint8x16_t set = vcntq_u8(vreinterpretq_u8_u64(vandq_u64(starts, vdupq_n_u64(upto))));
        const uint64x2_t pieces = vaddq_u64(before, vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(set))));
        return {uint32_t(vgetq_lane_u64(pieces, 0)), uint32_t(vgetq_lane_u64(pieces, 1))};
    }

    // Number after the last piece of row y in a column of tiles. Different lanes write different columns.
    uint32_t& stop(uint32_t column, uint32_t y) const { return stop_[uint64_t(column) * height_ + y]; }

    // Packs row y of a tile and numbers its pieces from `next`, each its own parent. Returns the next free number.
    uint32_t pack_row(uint32_t y, const Tile& tile, uint32_t next) const {
        const uint8_t* const mask = mask_ + uint64_t(y) * width_;
        const uint64_t readable = uint64_t(height_ - y) * width_;
        uint64_t* const bits = bits_ + uint64_t(y) * words_;
        uint32_t* const first = first_ + uint64_t(y) * words_;
        const uint32_t begin = next;
        for (uint32_t k = tile.left; k < tile.right; ++k) {
            bits[k] = pack_pixels(mask + uint64_t(k) * 64, std::min(64u, width_ - k * 64), readable - uint64_t(k) * 64);
            first[k] = next;
            next += count_bits(run_starts(bits[k]));
        }
        const uint32x4_t four = vdupq_n_u32(4);
        uint32x4_t number = vaddq_u32(vdupq_n_u32(begin), uint32x4_t{0, 1, 2, 3});
        for (uint32_t piece = begin; piece <= next; piece += 4, number = vaddq_u32(number, four))
            vst1q_u32(parent_ + piece, number);
        return next;
    }

    // Links the first piece of a word to the last piece of the word before where a run crosses the cut between them.
    void link_words(uint32_t y, uint32_t from, uint32_t to) const {
        const uint64_t* const bits = bits_ + uint64_t(y) * words_;
        const uint32_t* const first = first_ + uint64_t(y) * words_;
        for (uint32_t k = from; k < to; ++k)
            parent_[first[k]] = parent_[first[k] - uint32_t(bits[k] & bits[k - 1] >> 63)];
    }

    // Links every piece of row y to the piece above its first contact, and adds an edge for every further contact.
    void link_row(uint32_t y, const Tile& tile, Edges& edges) const {
        const uint64_t *const bits = bits_ + uint64_t(y) * words_, *const above = bits - words_;
        const uint64_t* const bridge = y - tile.top >= 2 ? above - words_ : nullptr;
        const uint32_t *const first = first_ + uint64_t(y) * words_, *const first_above = first - words_;
        uint64_t last = 0, last_contact = 0;
        for (uint32_t from = tile.left; from < tile.right; from += round) {
            const uint32_t to = std::min(tile.right, from + round);
            // Pieces as offsets from the round's first one, this row's in the low half and the one above in the high half.
            uint32_t links[round * 32 + 4], joins[round * 32 + 4], link_count = 0, join_count = 0;
            uint32_t* const own = parent_ + first[from];
            const uint32_t* const other = parent_ + first_above[from];
            for (uint32_t k = from; k < to; ++k) {
                const uint64_t cur = bits[k], up = above[k], contact = cur & up;
                uint64_t link = contact & ~(cur + contact);              // the first contact of every piece
                uint64_t join = contact & ~(contact << 1) & ~link;       // the start of every later one
                // A piece that continues the last word's run is linked to that one instead (link_words). Its own first
                // contact becomes a join, unless there is contact on both sides of the cut, which says nothing new.
                const uint64_t continued = link & ~(cur + 1) & (0 - (cur & last >> 63));
                link ^= continued;
                join |= continued & ~(last_contact >> 63);
                last = cur;
                last_contact = contact;
                if (bridge) {
                    // Two contacts on either side of a gap in the row above are joined already if the row above that one
                    // is set all along the gap and next to it: a carry then runs from one end of the gap to the other.
                    const uint64_t gap = cur & ~up, enter = run_starts(gap) & (contact & bridge[k]) << 1;
                    join &= ~(((gap & bridge[k]) + enter) & bridge[k]);
                }
                uint64_t many = link | join;
                if (!many) continue;
                if (cur == up && !join) { // the same pieces as above, one for one
                    uint32_t* const to_link = parent_ + first[k];
                    const uint32_t* const from_above = parent_ + first_above[k];
                    const uint32_t count = count_bits(run_starts(cur));
                    uint32_t i = 0;
                    for (; i + 4 <= count; i += 4) vst1q_u32(to_link + i, vld1q_u32(from_above + i));
                    for (; i < count; ++i) to_link[i] = from_above[i];
                    continue;
                }
                const uint64x2_t starts = pair_of(run_starts(cur), run_starts(up));
                const uint32_t before = first[k] - first[from] - 1, before_above = first_above[k] - first_above[from] - 1;
                many &= many - 1;
                many &= many - 1;
                if (!many) { // one or two contacts, as in smooth shapes
                    const uint64x2_t offsets = pair_of(before, before_above);
                    const auto pair = [&](uint64_t contacts) {
                        const Edge found = locate(starts, offsets, contacts ^ (contacts - 1));
                        return (found.a & 0xffff) | found.b << 16;
                    };
                    for (; link; link &= link - 1) links[link_count++] = pair(link);
                    for (; join; join &= join - 1) joins[join_count++] = pair(join);
                    continue;
                }
                // Many contacts: 8 pixels at a time, without branches. First the number of pieces before each byte.
                uint64x2_t sum = vreinterpretq_u64_u8(vcntq_u8(vreinterpretq_u8_u64(starts)));
                sum = vaddq_u64(sum, vshlq_n_u64(sum, 8));
                sum = vaddq_u64(sum, vshlq_n_u64(sum, 16));
                sum = vshlq_n_u64(vaddq_u64(sum, vshlq_n_u64(sum, 32)), 8);
                const uint8x16_t bytes = vzip1q_u8(vreinterpretq_u8_u64(sum), vreinterpretq_u8_u64(vextq_u64(sum, sum, 1)));
                const uint16x8_t base = vreinterpretq_u16_u32(vdupq_n_u32((before & 0xffff) | before_above << 16));
                uint32_t offsets[8];
                vst1q_u32(offsets, vreinterpretq_u32_u16(vaddw_u8(base, vget_low_u8(bytes))));
                vst1q_u32(offsets + 4, vreinterpretq_u32_u16(vaddw_high_u8(base, bytes)));
                const uint64_t cur_starts = run_starts(cur), up_starts = run_starts(up);
                const uint32_t used = std::min(8u, (width_ - k * 64 + 7) / 8);
                for (uint32_t i = 0; i < used; ++i) {
                    const auto byte = [i](uint64_t v) { return v >> (8 * i) & 255; };
                    const uint8x16_t ranks = vcombine_u8(vld1_u8(tables.rank[byte(cur_starts)]), vld1_u8(tables.rank[byte(up_starts)]));
                    const uint16x8_t offset = vreinterpretq_u16_u32(vld1q_dup_u32(offsets + i));
                    const auto store = [&](uint32_t* to_list, uint64_t contacts) {
                        const uint8x16_t found = vqtbl1q_u8(ranks, vld1q_u8(tables.pick[contacts]));
                        vst1q_u32(to_list, vreinterpretq_u32_u16(vaddq_u16(vreinterpretq_u16_u8(found), offset)));
                        return tables.bits[contacts];
                    };
                    link_count += store(links + link_count, byte(link));
                    join_count += store(joins + join_count, byte(join));
                }
            }
            for (uint32_t i = 0; i < link_count; ++i) own[links[i] & 0xffff] = other[links[i] >> 16];
            link_words(y, std::max(from, tile.left + 1), to);
            Edge* end = edges.list + edges.count;
            for (uint32_t i = 0; i < join_count; ++i) {
                *end = {own[joins[i] & 0xffff], other[joins[i] >> 16]};
                end += end->a != end->b;
            }
            edges.count = uint32_t(end - edges.list);
            if (edges.count > Edges::full) join_edges(edges);
        }
    }

    void join_edges(Edges& edges) const {
        constexpr uint32_t batch = 256;
        for (uint32_t from = 0; from < edges.count; from += batch) {
            // Many joins are repeats. Dropping those with equal parents first, in a loop that only loads, is cheap.
            Edge kept[batch + 1];
            uint32_t count = 0;
            for (uint32_t i = from; i < std::min(edges.count, from + batch); ++i) {
                kept[count] = edges.list[i];
                count += parent_[edges.list[i].a] != parent_[edges.list[i].b];
            }
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t a = find(parent_[kept[i].a]), b = find(parent_[kept[i].b]), low = std::min(a, b);
                parent_[std::max(a, b)] = low;
                parent_[kept[i].a] = parent_[kept[i].b] = low;
            }
        }
        edges.count = 0;
    }

    void scan(const Tile& tile) const {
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
        // stitch() starts from the parents of the pieces along the seams, which have to be roots of the tile.
        const auto flatten = [&](uint32_t y, bool ends_only) {
            const uint32_t begin = first_[uint64_t(y) * words_ + tile.left], end = stop(tile.column, y);
            if (begin == end) return;
            for (uint32_t piece = begin; piece < end; piece += ends_only ? std::max(1u, end - 1 - piece) : 1) parent_[piece] = find(piece);
        };
        if (tile.step) {
            for (uint32_t y = tile.top; y < tile.bottom; ++y) flatten(y, true);
        } else {
            if (tile.top) flatten(tile.top, false);
            if (tile.bottom < height_) flatten(tile.bottom - 1, false);
        }
    }

    std::atomic_ref<uint32_t> shared(uint32_t piece) const { return std::atomic_ref<uint32_t>(parent_[piece]); }

    // As find(), while other lanes join tiles. From the root of a tile onwards, all links lead to roots of tiles, and each
    // only ever moves to one closer to the root of the component.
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

    // Joins a strip to the row above it, or a block to the column before it. Lists the roots that lose this status in the
    // slots and returns their number.
    uint32_t stitch(const Tile& tile, uint32_t slots) const {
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
                const uint64x2_t starts = pair_of(run_starts(bits[k]), run_starts(above[k]));
                const uint64x2_t before = vsubq_u64(pair_of(first[k], first_above[k]), vdupq_n_u64(1));
                for (; joins; joins &= joins - 1) {
                    const Edge found = locate(starts, before, joins ^ (joins - 1));
                    join(found.a, found.b);
                }
            }
        }
        return lost;
    }

    void tally(const Tile& tile) const {
        if (!tile.step) {
            roots_in_[tile.segment] = tile.empty() ? 0 : mark_roots(first_piece_[tile.segment], stop(0, tile.bottom - 1));
            return;
        }
        for (uint32_t y = tile.top; y < tile.bottom; ++y)
            roots_in_[uint64_t(tile.column) * bands_ + y] = tile.empty() ? 0 : mark_roots(first_piece_[tile.segment_of(y)], stop(tile.column, y));
    }

    // Marks the roots among pieces begin..end of a segment and returns their number.
    uint32_t mark_roots(uint32_t begin, uint32_t end) const {
        uint32_t roots = 0;
        const uint16x8_t weight = {1, 2, 4, 8, 16, 32, 64, 128};
        const uint32x4_t four = vdupq_n_u32(4);
        uint32x4_t number = vaddq_u32(vdupq_n_u32(begin), uint32x4_t{0, 1, 2, 3});
        for (uint32_t piece = begin; piece < end; piece += 64) {
            uint8_t bytes[8];
            for (uint32_t i = 0; i < 8; ++i) {
                const uint32x4_t low = vceqq_u32(vld1q_u32(parent_ + piece + 8 * i), number);
                number = vaddq_u32(number, four);
                const uint32x4_t high = vceqq_u32(vld1q_u32(parent_ + piece + 8 * i + 4), number);
                number = vaddq_u32(number, four);
                const uint16x8_t both = vuzp1q_u16(vreinterpretq_u16_u32(low), vreinterpretq_u16_u32(high));
                bytes[i] = uint8_t(vaddvq_u16(vandq_u16(both, weight)));
            }
            uint64_t bits;
            std::memcpy(&bits, bytes, 8);
            if (end - piece < 64) bits &= (uint64_t{1} << (end - piece)) - 1;
            root_bits_[piece / 64] = bits;
            roots_before_[piece / 64] = roots;
            roots += count_bits(bits);
        }
        return roots;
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

    // segment: where to look for the root first; becomes the one that holds it.
    uint32_t label_of_root(uint32_t piece, uint32_t& segment) const {
        if (piece < first_piece_[segment] || piece >= first_piece_[segment + 1])
            segment = uint32_t(std::upper_bound(first_piece_.begin(), first_piece_.end(), piece) - first_piece_.begin()) - 1;
        const uint64_t earlier = root_bits_[piece / 64] & ((uint64_t{1} << piece % 64) - 1);
        return labels_before_[segment] + roots_before_[piece / 64] + count_bits(earlier) + 1;
    }

    // Puts the final label of every lost root into its slot, then makes the slot its parent. Other lanes may walk past such
    // a root meanwhile, before or after the change.
    void name(const Tile& tile, uint32_t slots, uint32_t lost) const {
        uint32_t found = tile.segment; // neighbouring components tend to start in the same one
        for (uint32_t slot = slots; slot < slots + lost; ++slot) {
            const uint32_t root = parent_[slot];
            uint32_t piece = root, next;
            while ((next = shared(piece).load(std::memory_order_acquire)) != piece && next < first_slot_) piece = next;
            const uint32_t label = next == piece ? label_of_root(piece, found) : shared(next).load(std::memory_order_relaxed);
            shared(slot).store(label, std::memory_order_relaxed);
            shared(root).store(slot, std::memory_order_release);
        }
    }

    void fill(const Tile& tile) const {
        if (tile.empty()) return;
        uint32_t label = 0;
        uint32_t* const parent = parent_;
        for (uint32_t y = tile.top; y < tile.bottom; ++y) {
            if (tile.starts_segment(y)) label = labels_before_[tile.segment_of(y)];
            const uint64_t* const bits = bits_ + uint64_t(y) * words_;
            const uint32_t* const first = first_ + uint64_t(y) * words_;
            // Parents come earlier, so they hold their label by now, and so do slots.
            const auto resolve = [&](uint32_t piece) {
                const uint32_t link = parent[piece], known = parent[link];
                label += link == piece;
                parent[piece] = link == piece ? label : known;
            };
            uint32_t piece = first[tile.left];
            const uint32_t end = stop(tile.column, y);
            for (; end - piece >= 4; piece += 4) {
                resolve(piece);
                resolve(piece + 1);
                resolve(piece + 2);
                resolve(piece + 3);
            }
            for (; piece < end; ++piece) resolve(piece);

            uint32_t* const row = out_ + uint64_t(y) * width_;
            // The rows of a strip are written in order, so a row may run over into the next.
            const uint64_t writable = uint64_t(tile.step ? 1 : tile.bottom - y) * width_;
            for (uint32_t k = tile.left; k < tile.right; ++k) {
                const uint64_t x = uint64_t(k) * 64;
                const uint32_t pixels = uint32_t(std::min<uint64_t>(64, width_ - x));
                uint32_t tail[64], *const to = writable - x < 64 ? tail : row + x;
                spread_labels(bits[k], parent + first[k], (pixels + 7) / 8, to);
                if (to == tail) std::memcpy(row + x, tail, pixels * sizeof(uint32_t));
            }
        }
    }

    // Writes 8 pixels for each of the first `bytes` bytes of `bits`, given the labels of the runs in them.
    static void spread_labels(uint64_t bits, const uint32_t* labels, uint32_t bytes, uint32_t* out) {
        if (bits + 1 <= 1) { // all background, or a single run
            const uint32x4_t all = vandq_u32(vld1q_dup_u32(labels), vreinterpretq_u32_u64(vdupq_n_u64(bits)));
            for (uint32_t i = 0; i < 8 * bytes; i += 4) vst1q_u32(out + i, all);
            return;
        }
        const uint64_t ends = bits & ~(bits >> 1);
        // Byte i of `before`: how many runs end before pixel 8 i.
        const uint64_t before = vget_lane_u64(vreinterpret_u64_u8(vcnt_u8(vcreate_u8(ends))), 0) * 0x0101010101010101ull << 8;
        for (uint32_t i = 0; i < bytes; ++i) {
            const uint8x16_t next = vreinterpretq_u8_u32(vld1q_u32(labels + (before >> (8 * i) & 255)));
            const auto& shuffles = tables.spread[bits >> (8 * i) & 255];
            vst1q_u32(out + 8 * i, vreinterpretq_u32_u8(vqtbl1q_u8(next, vld1q_u8(shuffles[0]))));
            vst1q_u32(out + 8 * i + 4, vreinterpretq_u32_u8(vqtbl1q_u8(next, vld1q_u8(shuffles[1]))));
        }
    }

    const uint8_t* mask_;
    uint32_t* out_;
    uint32_t height_, width_, words_;
    unsigned lanes_;
    std::vector<uint32_t> cuts_;          // first row of each strip or first word of each block, then the end
    uint32_t count_ = 0;                  // tiles
    uint32_t bands_ = 0, across_ = 0;     // the grid of segments
    std::vector<uint32_t> first_piece_;   // per segment: number of its first piece; then first_slot_
    mutable std::vector<uint32_t> lost_;  // per tile: slots in use
    uint32_t lost_room_ = 0;              // slots a tile may need
    uint32_t first_slot_ = 0;             // slots are numbered after all pieces
    uint64_t pieces_ = 0;                 // pieces and slots
    uint64_t* bits_ = nullptr;            // per word: its foreground
    uint32_t* first_ = nullptr;           // per word: number of its first piece
    uint32_t* stop_ = nullptr;            // see stop()
    uint32_t* parent_ = nullptr;          // per piece, then per slot
    uint64_t* root_bits_ = nullptr;       // per 64 pieces: which are roots
    uint32_t* roots_before_ = nullptr;    // per 64 pieces: roots before them in the segment
    uint32_t* roots_in_ = nullptr;        // per segment, but column by column: different lanes write different columns
    uint32_t* labels_before_ = nullptr;   // per segment: roots in all earlier ones
};

struct Plan {
    unsigned lanes;
    bool blocks;
};

Plan plan_for(uint64_t height, uint64_t width) {
    // A short row takes as long as a whole word. Joining two strips takes as long as scanning several rows, so a lane should
    // have some more.
    const uint64_t lanes = parallel::choose_lanes(height * std::max<uint64_t>(width, 64), 16384);
    const uint64_t with_strips = std::min(lanes, std::max<uint64_t>(1, height / 16)), with_blocks = std::min(lanes, width / 2048);
    return with_blocks > with_strips ? Plan{unsigned(with_blocks), true} : Plan{unsigned(with_strips), false};
}

// A single column has the same pixels in the same order as a single row.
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
    // Rows are mostly overhead if they are short. Nanoseconds, fitted to random masks on an M1 Ultra.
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
