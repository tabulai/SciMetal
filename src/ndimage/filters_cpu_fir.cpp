#include "filters_cpu_fir.hpp"
#include "sm/detail/parallel.hpp"

#include <algorithm>
#include <arm_neon.h>
#include <bit>
#include <cmath>
#include <cstring>

namespace sm::detail::ndimage::fir {
namespace {
using F4 = float32x4_t;

inline void put(float* p, F4 v) { vst1q_f32(p, v); }
inline void put(double* p, F4 v) {
    vst1q_f64(p, vcvt_f64_f32(vget_low_f32(v)));
    vst1q_f64(p + 2, vcvt_high_f64_f32(v));
}
template <uint32_t KIND> inline F4 fold(F4 below, F4 above) {
    return KIND == SM_NDIMAGE_SYMMETRY_ODD ? vsubq_f32(below, above) : vaddq_f32(below, above);
}
#define SM_UNROLL _Pragma("clang loop unroll(full)")

// Two rows of outputs, 16 columns, from the rows in[0 .. taps]. Neighbouring
// outputs share all samples but one, so each step loads one row for either end.
constexpr size_t down_block = 16;
template <uint32_t KIND, class Out>
inline void down_two(const float* const* in, const float* w, size_t taps, size_t x, Out* out0, Out* out1) {
    F4 s0[4], s1[4], below[2][4], above[2][4];
    const F4 start = vdupq_n_f32(w[taps]);
    if constexpr (KIND == SM_NDIMAGE_SYMMETRY_NONE) {
        SM_UNROLL for (size_t i = 0; i < 4; ++i) {
            s0[i] = vfmaq_n_f32(start, vld1q_f32(in[taps - 1] + x + 4 * i), w[taps - 1]);
            s1[i] = vfmaq_n_f32(start, vld1q_f32(in[taps] + x + 4 * i), w[taps - 1]);
            below[0][i] = vld1q_f32(in[0] + x + 4 * i);
        }
        const auto step = [&](size_t j, F4* b0, F4* b1) __attribute__((always_inline)) {
            const float* const next = in[j + 1] + x;
            const F4 wj = vdupq_n_f32(w[j]);
            SM_UNROLL for (size_t i = 0; i < 4; ++i) {
                b1[i] = vld1q_f32(next + 4 * i);
                s0[i] = vfmaq_f32(s0[i], b0[i], wj);
                s1[i] = vfmaq_f32(s1[i], b1[i], wj);
            }
        };
        size_t j = 0;
        for (; j + 2 < taps; j += 2) step(j, below[0], below[1]), step(j + 1, below[1], below[0]);
        if (j + 1 < taps) step(j, below[0], below[1]);
    } else {
        const size_t radius = taps / 2, last = taps - 1;
        SM_UNROLL for (size_t i = 0; i < 4; ++i) {
            s0[i] = vfmaq_n_f32(start, vld1q_f32(in[radius] + x + 4 * i), w[radius]);
            s1[i] = vfmaq_n_f32(start, vld1q_f32(in[radius + 1] + x + 4 * i), w[radius]);
            below[0][i] = vld1q_f32(in[0] + x + 4 * i);
            above[0][i] = vld1q_f32(in[taps] + x + 4 * i);
        }
        const auto step = [&](size_t j, F4* b0, F4* b1, F4* a0, F4* a1) __attribute__((always_inline)) {
            const float *const lower = in[j + 1] + x, *const upper = in[last - j] + x;
            const F4 wj = vdupq_n_f32(w[j]);
            SM_UNROLL for (size_t i = 0; i < 4; ++i) {
                b1[i] = vld1q_f32(lower + 4 * i);
                a0[i] = vld1q_f32(upper + 4 * i);
                s0[i] = vfmaq_f32(s0[i], fold<KIND>(b0[i], a0[i]), wj);
                s1[i] = vfmaq_f32(s1[i], fold<KIND>(b1[i], a1[i]), wj);
            }
        };
        size_t j = 0;
        for (; j + 2 <= radius; j += 2)
            step(j, below[0], below[1], above[1], above[0]), step(j + 1, below[1], below[0], above[0], above[1]);
        if (j < radius) step(j, below[0], below[1], above[1], above[0]);
    }
    SM_UNROLL for (size_t i = 0; i < 4; ++i) put(out0 + 4 * i, s0[i]);
    SM_UNROLL for (size_t i = 0; i < 4; ++i) put(out1 + 4 * i, s1[i]);
}
// `width` outputs of two rows, from column `first` of the samples on. Reads up
// to down_block - 1 samples past the last column, writes nothing there.
template <uint32_t KIND, class Out>
void down(const float* const* in, const float* w, size_t taps, size_t first, size_t width, Out* out0, Out* out1) {
    size_t x = 0;
    for (; x + down_block <= width; x += down_block) down_two<KIND>(in, w, taps, first + x, out0 + x, out1 + x);
    if (x == width) return;
    Out tail0[down_block], tail1[down_block];
    down_two<KIND>(in, w, taps, first + x, tail0, tail1);
    std::memcpy(out0 + x, tail0, (width - x) * sizeof(Out));
    std::memcpy(out1 + x, tail1, (width - x) * sizeof(Out));
}

// 32 outputs along a line; `in` is the first sample of the first one's window.
constexpr size_t across_block = 32;
template <uint32_t KIND, class Out> inline void across_one(const float* in, const float* w, size_t taps, Out* out) {
    F4 s[8];
    const F4 start = vdupq_n_f32(w[taps]);
    if constexpr (KIND == SM_NDIMAGE_SYMMETRY_NONE) {
        SM_UNROLL for (size_t i = 0; i < 8; ++i) s[i] = vfmaq_n_f32(start, vld1q_f32(in + taps - 1 + 4 * i), w[taps - 1]);
        for (size_t j = 0; j + 1 < taps; ++j) {
            const F4 wj = vdupq_n_f32(w[j]);
            SM_UNROLL for (size_t i = 0; i < 8; ++i) s[i] = vfmaq_f32(s[i], vld1q_f32(in + j + 4 * i), wj);
        }
    } else {
        const size_t radius = taps / 2;
        SM_UNROLL for (size_t i = 0; i < 8; ++i) s[i] = vfmaq_n_f32(start, vld1q_f32(in + radius + 4 * i), w[radius]);
        for (size_t j = 0; j < radius; ++j) {
            const float *const below = in + j, *const above = in + taps - 1 - j;
            const F4 wj = vdupq_n_f32(w[j]);
            SM_UNROLL for (size_t i = 0; i < 8; ++i)
                s[i] = vfmaq_f32(s[i], fold<KIND>(vld1q_f32(below + 4 * i), vld1q_f32(above + 4 * i)), wj);
        }
    }
    SM_UNROLL for (size_t i = 0; i < 8; ++i) put(out + 4 * i, s[i]);
}
// Reads up to across_block - 1 samples past the last window, writes none past `width`.
template <uint32_t KIND, class Out> void across(const float* in, const float* w, size_t taps, size_t width, Out* out) {
    size_t x = 0;
    for (; x + across_block <= width; x += across_block) across_one<KIND>(in + x, w, taps, out + x);
    if (x == width) return;
    Out tail[across_block];
    across_one<KIND>(in + x, w, taps, tail);
    std::memcpy(out + x, tail, (width - x) * sizeof(Out));
}

template <class Out> using Down = void (*)(const float* const*, const float*, size_t, size_t, size_t, Out*, Out*);
template <class Out> using Across = void (*)(const float*, const float*, size_t, size_t, Out*);
template <class Out> Down<Out> down_kernel(uint32_t kind) {
    return kind == SM_NDIMAGE_SYMMETRY_NONE ? &down<SM_NDIMAGE_SYMMETRY_NONE, Out>
         : kind == SM_NDIMAGE_SYMMETRY_EVEN ? &down<SM_NDIMAGE_SYMMETRY_EVEN, Out> : &down<SM_NDIMAGE_SYMMETRY_ODD, Out>;
}
template <class Out> Across<Out> across_kernel(uint32_t kind) {
    return kind == SM_NDIMAGE_SYMMETRY_NONE ? &across<SM_NDIMAGE_SYMMETRY_NONE, Out>
         : kind == SM_NDIMAGE_SYMMETRY_EVEN ? &across<SM_NDIMAGE_SYMMETRY_EVEN, Out>
                                            : &across<SM_NDIMAGE_SYMMETRY_ODD, Out>;
}

// What the form makes of two filtered rows.
template <class Out> void combine(uint32_t form, const float* x, const float* y, size_t width, Out* out) {
    const auto run = [&](auto&& op) {
        size_t i = 0;
        for (; i + 4 <= width; i += 4) put(out + i, op(vld1q_f32(x + i), vld1q_f32(y + i)));
        if (i == width) return;
        float a[4] = {}, b[4] = {};
        Out tail[4];
        std::copy_n(x + i, width - i, a), std::copy_n(y + i, width - i, b);
        put(tail, op(vld1q_f32(a), vld1q_f32(b)));
        std::copy_n(tail, width - i, out + i);
    };
    if (form == SM_FIR_FORM_NORM)
        run([](F4 a, F4 b) { return vsqrtq_f32(vaddq_f32(vmulq_f32(a, a), vmulq_f32(b, b))); });
    else run([](F4 a, F4 b) { return vaddq_f32(a, b); });
}

// While one lives, this thread's arithmetic takes subnormals for zeros, as the
// GPU does: which engine filters a row must not show in its result. (Reading
// does without: the range checks look at subnormals.)
class FlushToZero {
public:
    FlushToZero() : before_(__builtin_arm_rsr64("FPCR")) { __builtin_arm_wsr64("FPCR", before_ | uint64_t{1} << 24); }
    ~FlushToZero() { __builtin_arm_wsr64("FPCR", before_); }
    FlushToZero(const FlushToZero&) = delete;
    FlushToZero& operator=(const FlushToZero&) = delete;

private:
    uint64_t before_;
};

struct Filter {
    const Pass* pass = nullptr;
    uint32_t kind = SM_NDIMAGE_SYMMETRY_NONE;
    std::vector<float> weights; // and what the sums start from
    Filter() = default;
    explicit Filter(const Pass* p) : pass(p), kind(kind_of(p)), weights(p->size + 1, sum_start(*p)) {
        for (uint64_t j = 0; j < p->size; ++j) weights[j] = weight(*p, j);
    }
    explicit operator bool() const noexcept { return pass; }
};
constexpr uint64_t round_up(uint64_t n, uint64_t step) { return (n + step - 1) / step * step; }

// The distance between rows of `floats` elements that are read together in
// strips of `strip`. Rows a multiple of 16 KiB apart all map to the same 8 lines
// of the L1 cache, and those half of that apart to 16. Long rows are spaced so
// that their strips follow one another through the cache.
constexpr uint64_t spaced(uint64_t floats, uint64_t strip) {
    constexpr uint64_t way = 4096, line = 32;
    const uint64_t row = round_up(floats, line);
    if (row > way) return strip + round_up(row - strip, way);
    const uint64_t offset = row % (way / 2);
    return row > way / 4 && offset < way / 8 ? row + way / 8 - offset : row;
}
} // namespace

// Tiles that keep a window's worth of rows in the L2 cache of a lane.
constexpr uint64_t tile_rows = 16;     // a multiple of row_batch
constexpr uint64_t row_batch = 8;      // rows filtered down together
constexpr uint64_t longest_piece = 8192;
constexpr uint64_t strip_floats = 16384; // of all the rows a strip of columns reads: half an L1 cache
constexpr uint64_t slab_floats = uint64_t{1} << 19; // for the ring of a filter along three axes

// The array as stacks x rows x width, a row as planes x depth x line. `down`
// filters along the rows' axis, `mid` along the lines of a plane, `across`
// along the elements of a line. Without `mid`, depth is 1.
struct LaneFilter::Tiles {
    uint64_t stacks = 1, rows = 1, width = 1, depth = 1, line = 1;
    uint64_t first_stack = 0, first_row = 0; // those before belong to somebody else
    uint32_t form = SM_FIR_FORM_ONE;
    Filter down, down2, mid, across, across2;
    bool across_first = false; // filter the rows along their lines before filtering down

    uint64_t pieces = 1;          // per line
    uint64_t group = 1;           // lines per strip, and those that `mid` needs for them:
    uint64_t lines = 1;
    uint64_t left = 0, right = 0; // samples beside a piece that its outputs need
    uint64_t batch = 0;           // rows filtered down together
    uint64_t strip = 0;           // columns filtered down at a time: their window stays in the L1 cache
    // Scratch: the ring's rows, `slab` elements apart, as many more for what
    // `mid` reads, and spare rows, `stride` elements apart. A slab is `lines`
    // rows of `stride` elements.
    uint64_t ring = 0, slab = 0, stride = 0, spares = 0;

    const sm_array* input = nullptr;
    uint32_t out_dtype = 0;
    uint64_t out_size = 0;
    uint8_t* out = nullptr;
    bool dense_safe = false, direct = true; // direct: the kernels store the result's own dtype
    BufferPtr scratch;
    uint8_t* memory = nullptr;    // of the scratch

    uint64_t groups() const noexcept { return (depth + group - 1) / group; }                      // per plane
    uint64_t strips() const noexcept { return width / (line * depth) * groups() * pieces; }       // per stack
    uint64_t blocks() const noexcept { return (rows - first_row + tile_rows - 1) / tile_rows; } // per strip
    uint64_t count() const noexcept { return (stacks - first_stack) * strips() * blocks(); }
    uint64_t piece_begin(uint64_t piece) const noexcept {
        return piece == pieces ? line : line * piece / pieces / 32 * 32;
    }
    uint64_t slabs() const noexcept { return ring + (mid ? batch : 0); }
    uint64_t scratch_bytes() const noexcept { // per lane
        return round_up((slabs() * slab + spares * stride) * sizeof(float), 16384);
    }
};

struct LaneFilter::Worker {
    const Tiles* t;
    SingleReader& reader;
    float* memory;
    std::vector<const float*> ring;  // twice over, so that any window is a run of pointers
    std::vector<const float*> inner; // the lines of one slab
    uint64_t strip = UINT64_MAX, expected = UINT64_MAX;
    int64_t loaded = 0; // the ring holds the rows before this one
    // The strip: its columns, its lines, and the element of the array at the start of the plane in row 0.
    uint64_t x0 = 0, x1 = 0, l0 = 0, l1 = 1, origin = 0;

    // Columns x0 - left .. x1 + right of a line of a row, at `to`, with the
    // samples `across` sees beyond the ends of the line.
    void load(uint64_t row, uint64_t line, float* to) {
        const int64_t n = static_cast<int64_t>(t->line), first = static_cast<int64_t>(x0) - static_cast<int64_t>(t->left);
        const int64_t last = static_cast<int64_t>(x1 + t->right);
        const int64_t begin = std::max<int64_t>(first, 0), end = std::min(last, n);
        const uint64_t base = origin + row * t->width + line * t->line;
        reader.read(base + static_cast<uint64_t>(begin), to + (begin - first), static_cast<uint64_t>(end - begin));
        if (first >= 0 && last <= n) return;
        const uint32_t mode = t->across.pass->mode;
        if (mode == SM_NDIMAGE_CONSTANT) return margins(to);
        if (mode == SM_NDIMAGE_WRAP) {
            if (first < 0) reader.read(base + static_cast<uint64_t>(first + n), to, static_cast<uint64_t>(-first));
            if (last > n) reader.read(base, to + (n - first), static_cast<uint64_t>(last - n));
            return;
        }
        for (int64_t x = first; x < 0; ++x) to[x - first] = to[extend(x, n, mode) - first];
        for (int64_t x = n; x < last; ++x) to[x - first] = to[extend(x, n, mode) - first];
    }
    // The constant beyond the ends of the line.
    void margins(float* to) const {
        const float value = static_cast<float>(t->across.pass->cval);
        if (x0 < t->left) std::fill_n(to, t->left - x0, value);
        const uint64_t inside = t->left + t->line - x0, all = t->left + (x1 - x0) + t->right;
        if (inside < all) std::fill_n(to + inside, all - inside, value);
    }

    uint64_t lines_here() const { return l1 - l0 + t->lines - t->group; }
    float* slab(uint64_t i) const { return memory + (t->ring + i) * t->slab; }
    float* spare(uint64_t i) const { return memory + t->slabs() * t->slab + i * t->stride; }
    uint64_t slot(int64_t row) const { return static_cast<uint64_t>(row + (int64_t{1} << 40)) % t->ring; }

    // Row `row` of what `down` reads, which may lie beyond either end.
    void feed(int64_t row) {
        const Pass& pass = *t->down.pass;
        const int64_t n = static_cast<int64_t>(t->rows);
        float* const to = memory + slot(row) * t->slab;
        const int64_t real = row >= 0 && row < n ? row : extend(row, n, pass.mode);
        if (real < 0) {
            std::fill_n(to, t->lines * t->stride, static_cast<float>(pass.cval));
        } else if (t->across_first) {
            float* const line = spare(t->spares - 1);
            load(static_cast<uint64_t>(real), 0, line);
            const FlushToZero flush;
            across_kernel<float>(t->across.kind)(line, t->across.weights.data(), t->across.pass->size, x1 - x0, to);
        } else if (t->mid) {
            for (uint64_t k = 0; k < lines_here(); ++k) {
                const int64_t line = line_of(k);
                if (line >= 0) load(static_cast<uint64_t>(real), static_cast<uint64_t>(line), to + k * t->stride);
                else std::fill_n(to + k * t->stride, t->stride, 0.0f); // close_slab() puts the constant here
            }
        } else load(static_cast<uint64_t>(real), 0, to);
    }
    // The line of the plane at line k of a slab; -1: the constant beyond its ends.
    int64_t line_of(uint64_t k) const {
        const int64_t n = static_cast<int64_t>(t->depth);
        const int64_t line = static_cast<int64_t>(l0 + k) - static_cast<int64_t>(t->mid.pass->before);
        return line >= 0 && line < n ? line : extend(line, n, t->mid.pass->mode);
    }
    void close_slab(float* slab) const {
        if (t->mid.pass->mode != SM_NDIMAGE_CONSTANT) return;
        for (uint64_t k = 0; k < lines_here(); ++k)
            if (line_of(k) < 0) std::fill_n(slab + k * t->stride, t->stride, static_cast<float>(t->mid.pass->cval));
    }

    uint8_t* result(uint64_t row, uint64_t line = 0) const {
        return t->out + (origin + row * t->width + line * t->line + x0) * t->out_size;
    }
    void cast(const float* from, uint64_t row, uint64_t line = 0) const {
        cast_run(from, t->out_dtype, result(row, line), x1 - x0, t->dense_safe);
    }

    // Outputs of `rows` rows, `width` columns from `first` on, at to(0), to(1), ...
    template <class Out>
    void filter_down(const Filter& filter, const float* const* in, uint64_t rows, uint64_t first, uint64_t width,
                     auto&& to) const {
        const auto kernel = down_kernel<Out>(filter.kind);
        Out* const nowhere = reinterpret_cast<Out*>(spare(t->spares - 3)); // two rows: room for doubles
        for (uint64_t x = 0; x < width; x += t->strip)
            for (uint64_t i = 0; i < rows; i += 2)
                kernel(in + i, filter.weights.data(), filter.pass->size, first + x, std::min(width - x, t->strip),
                       to(i) + x, (i + 1 < rows ? to(i + 1) : nowhere) + x);
    }
    template <class Out> void filter_across(const Filter& filter, const float* in, Out* to) const {
        across_kernel<Out>(filter.kind)(in, filter.weights.data(), filter.pass->size, x1 - x0, to);
    }

    template <class Out> void run(uint64_t tile) {
        const uint64_t blocks = t->blocks(), at = tile / blocks;
        if (at != strip) {
            strip = at;
            const uint64_t strips = t->strips(), s = at % strips, piece = s % t->pieces, group = s / t->pieces;
            origin = ((t->first_stack + at / strips) * t->rows * t->width) + group / t->groups() * t->depth * t->line;
            x0 = t->piece_begin(piece), x1 = t->piece_begin(piece + 1);
            l0 = group % t->groups() * t->group, l1 = std::min(t->depth, l0 + t->group);
        }
        if (tile != expected || tile % blocks == 0) loaded = INT64_MIN;
        expected = tile + 1;
        const uint64_t y0 = t->first_row + tile % blocks * tile_rows, y1 = std::min(t->rows, y0 + tile_rows);
        // The kernels write the row itself, or floats that are cast on their way there.
        const auto row_or = [&](uint64_t row, float* floats) {
            return t->direct ? reinterpret_cast<Out*>(result(row)) : reinterpret_cast<Out*>(floats);
        };
        if (!t->down) {
            for (uint64_t y = y0; y < y1; ++y) {
                load(y, 0, spare(0));
                const FlushToZero flush;
                Out* const to = row_or(y, spare(1));
                filter_across(t->across, spare(0), to);
                if (!t->direct) cast(spare(1), y);
            }
            return;
        }
        const Pass& pass = *t->down.pass;
        const bool only_down = !t->across || t->across_first;
        const uint64_t width = x1 - x0, all = t->left + width + t->right, extra = 2 * t->batch;
        for (uint64_t y = y0; y < y1; y += t->batch) {
            const uint64_t rows = std::min(t->batch, y1 - y);
            const int64_t first = static_cast<int64_t>(y) - static_cast<int64_t>(pass.before);
            for (loaded = std::max(loaded, first); loaded < first + static_cast<int64_t>(pass.size + rows - 1); ++loaded)
                feed(loaded);
            const float* const* const in = ring.data() + slot(first);
            const FlushToZero flush;
            if (only_down) {
                filter_down<Out>(t->down, in, rows, 0, width, [&](uint64_t i) { return row_or(y + i, spare(i)); });
                for (uint64_t i = 0; i < rows && !t->direct; ++i) cast(spare(i), y + i);
                continue;
            }
            if (t->mid) {
                // One run over the slab, unless its lines are far apart. Always the
                // whole batch: there is room for all of its slabs, if not a use.
                const uint64_t end = lines_here() * t->stride, run = t->stride - all < 128 ? end : round_up(all, down_block);
                for (uint64_t at = 0; at < end; at += run == end ? end : t->stride)
                    filter_down<float>(t->down, in, t->batch, at, run, [&](uint64_t i) { return slab(i) + at; });
                for (uint64_t i = 0; i < rows; ++i) {
                    close_slab(slab(i));
                    for (uint64_t k = 0; k < inner.size(); ++k) inner[k] = slab(i) + std::min(k, t->lines - 1) * t->stride;
                    for (uint64_t l = l0; l < l1; l += 2) {
                        const uint64_t pair = std::min<uint64_t>(2, l1 - l);
                        filter_down<float>(t->mid, inner.data() + (l - l0), pair, 0, all, [&](uint64_t k) { return spare(k); });
                        for (uint64_t k = 0; k < pair; ++k) {
                            if (t->across.pass->mode == SM_NDIMAGE_CONSTANT) margins(spare(k));
                            Out* const out = t->direct ? reinterpret_cast<Out*>(result(y + i, l + k)) : reinterpret_cast<Out*>(spare(2));
                            filter_across(t->across, spare(k), out);
                            if (!t->direct) cast(spare(2), y + i, l + k);
                        }
                    }
                }
                continue;
            }
            const bool add = t->form == SM_FIR_FORM_ADD; // `across` reads the source, not what went down
            filter_down<float>(t->down, in, rows, add ? t->left : 0, add ? width : all, [&](uint64_t i) { return spare(i); });
            if (t->down2)
                filter_down<float>(t->down2, in, rows, 0, all, [&](uint64_t i) { return spare(t->batch + i); });
            for (uint64_t i = 0; i < rows; ++i) {
                Out* const out = row_or(y + i, spare(extra));
                float *const one = spare(i), *const two = spare(t->batch + i);
                if (!add && t->across.pass->mode == SM_NDIMAGE_CONSTANT) {
                    margins(one);
                    if (t->down2) margins(two);
                }
                if (add) {
                    filter_across(t->across, in[pass.before + i], spare(extra + 1));
                    combine(t->form, spare(extra + 1), one, width, out);
                } else if (t->down2) {
                    filter_across(t->across, two, spare(extra + 1));
                    filter_across(t->across2, one, spare(extra + 2));
                    combine(t->form, spare(extra + 1), spare(extra + 2), width, out);
                } else filter_across(t->across, one, out);
                if (!t->direct) cast(spare(extra), y + i);
            }
        }
    }
};

namespace {
template <class AnyPlan> bool covered(const AnyPlan& plan, uint32_t dtype) {
    if (!array::is_real(dtype) || !plan.shape.elements) return false;
    sm_array input{};
    input.dtype = dtype;
    Program program;
    return build(plan, Rows(plan.shape), program) && LaneFilter::make(program, input, plan.out_dtype ? plan.out_dtype : dtype, false);
}
} // namespace
bool lanes_cover(const Plan& plan) { return covered(plan, plan.dtype); }
bool lanes_cover(const CompositePlan& plan) { return covered(plan, plan.in_dtype); }

LaneFilter::LaneFilter() = default;
LaneFilter::~LaneFilter() = default;

std::unique_ptr<LaneFilter> LaneFilter::make(const Program& program, const sm_array& input, uint32_t out_dtype,
                                             bool dense_safe) {
    auto tiles = std::make_unique<Tiles>();
    Tiles& t = *tiles;
    const auto& stages = program.stages;
    if (stages.empty() || stages.size() > 3) return nullptr;
    const auto lengthwise = [](const Stage& stage) { return stage.f->inner == 1; };
    if (stages.size() == 1) {
        if (stages[0].form != SM_FIR_FORM_ONE) return nullptr;
        (lengthwise(stages[0]) ? t.across : t.down) = Filter(stages[0].f);
    } else if (stages.size() == 3) {
        // Neighbouring axes, the outermost first.
        const Pass &x = *stages[0].f, &y = *stages[1].f, &z = *stages[2].f;
        for (const Stage& stage : stages)
            if (stage.form != SM_FIR_FORM_ONE) return nullptr;
        if (z.inner != 1 || y.inner != z.length || x.inner % (y.inner * y.length)) return nullptr;
        t.down = Filter(&x), t.mid = Filter(&y), t.across = Filter(&z);
        t.depth = y.length;
    } else {
        t.across_first = lengthwise(stages[0]);
        if (lengthwise(stages[1]) == t.across_first) return nullptr;
        t.form = stages[1].form;
        const bool split = stages[0].form == SM_FIR_FORM_SPLIT;
        if (split ? t.across_first || (t.form != SM_FIR_FORM_MERGE && t.form != SM_FIR_FORM_NORM)
                  : t.form != SM_FIR_FORM_ONE && (t.across_first || t.form != SM_FIR_FORM_ADD))
            return nullptr;
        (t.across_first ? t.across : t.down) = Filter(stages[0].f);
        (t.across_first ? t.down : t.across) = Filter(stages[1].f);
        if (split) t.down2 = Filter(stages[0].g), t.across2 = Filter(stages[1].g);
    }
    if (t.down) {
        const Pass& pass = *t.down.pass;
        t.stacks = pass.outer, t.rows = pass.length, t.width = pass.inner;
    } else t.rows = t.across.pass->outer, t.width = t.across.pass->length;
    t.line = t.across ? t.across.pass->length : t.width;
    if (t.width % (t.line * t.depth) || t.line < 2 * across_block) return nullptr;
    const uint64_t across_taps = t.across ? t.across.pass->size : 0, down_taps = t.down ? t.down.pass->size : 0;
    if (t.across) t.left = t.across.pass->before, t.right = t.across.pass->after;

    // Whole lines, so that the cores' prefetchers see long runs, up to a length
    // of which a window's worth still fits the L2 cache.
    t.pieces = std::max<uint64_t>(1, t.line / std::max<uint64_t>(longest_piece, 4 * across_taps));
    uint64_t widest = 0;
    for (uint64_t piece = 0; piece < t.pieces; ++piece)
        widest = std::max(widest, t.piece_begin(piece + 1) - t.piece_begin(piece));
    t.batch = t.mid ? row_batch / 2 : t.down ? row_batch : 0;
    t.strip = std::max<uint64_t>(64, strip_floats / (down_taps + 4) / 32 * 32);
    t.ring = t.down ? down_taps + t.batch : 0;
    t.spares = 2 * t.batch + 6;
    const uint64_t row = t.left + widest + t.right + across_block;
    t.stride = t.slab = spaced(row, t.strip);
    if (t.mid) {
        // As many lines at a time as the L2 cache holds rings of: each group
        // reads mid.size - 1 lines that belong to its neighbours.
        const uint64_t beside = t.mid.pass->size - 1, fit = slab_floats / ((t.ring + t.batch) * t.stride);
        t.group = std::min(t.depth, std::max<uint64_t>(fit > beside ? (fit - beside) / 8 * 8 : 0, 16));
        t.lines = t.group + beside;
        t.slab = spaced(t.lines * t.stride, t.strip);
    }
    if (t.count() >= UINT32_MAX) return nullptr;
    t.input = &input;
    t.out_dtype = out_dtype, t.out_size = array::dtype_size(out_dtype);
    t.direct = out_dtype == SM_FLOAT32 || out_dtype == SM_FLOAT64;
    t.dense_safe = dense_safe;
    std::unique_ptr<LaneFilter> filter(new LaneFilter);
    filter->tiles_ = std::move(tiles);
    return filter;
}

double LaneFilter::cost() const {
    const Tiles& t = *tiles_;
    const auto taps = [](const Filter& filter) { return static_cast<double>(filter.pass->size); };
    double cost = t.input->dtype == SM_FLOAT64 ? 27.0 : 12.0;
    if (t.mid) { // slabs that overlap, and too many of their rows for the L1 cache
        cost = (cost + 60.0 + 3.2 * taps(t.down)) * static_cast<double>(t.lines) / static_cast<double>(t.group);
        cost += 13.0 + 1.9 * taps(t.mid);
    } else {
        for (const Filter* filter : {&t.down, &t.down2})
            if (*filter) cost += 13.0 + 1.9 * taps(*filter);
    }
    for (const Filter* filter : {&t.across, &t.across2})
        if (*filter) cost += 3.0 + 2.1 * taps(*filter);
    if (t.form != SM_FIR_FORM_ONE) cost += 10.0;
    if (t.out_dtype != SM_FLOAT32) cost += 18.0;
    return cost;
}

bool LaneFilter::skip(uint64_t elements) {
    Tiles& t = *tiles_;
    const uint64_t unit = t.stacks > 1 ? t.rows * t.width : t.width;
    if (elements % unit) return false;
    (t.stacks > 1 ? t.first_stack : t.first_row) = elements / unit;
    return true;
}

void LaneFilter::start(sm_context* context, void* result, unsigned lanes) {
    Tiles& t = *tiles_;
    t.out = static_cast<uint8_t*>(result);
    t.scratch = array::allocate(context, std::bit_ceil(t.scratch_bytes() * lanes)); // few sizes: easily reused
    t.memory = mutable_data(t.scratch.get());
    shares_ = std::vector<Share>(lanes);
    const uint64_t count = t.count();
    for (uint64_t lane = 0; lane < lanes; ++lane)
        shares_[lane].span.store((count * lane / lanes) << 32 | (count * (lane + 1) / lanes), std::memory_order_relaxed);
}

// A lane works its share from the front, so that consecutive tiles go down the
// same strip; one that runs out takes the rear half of the largest share left.
bool LaneFilter::next(unsigned lane, uint64_t& tile) {
    auto& own = shares_[lane].span;
    for (uint64_t span = own.load(std::memory_order_relaxed);;) {
        const uint64_t first = span >> 32, end = span & UINT32_MAX;
        if (first >= end) break;
        if (own.compare_exchange_weak(span, (first + 1) << 32 | end, std::memory_order_relaxed)) {
            tile = first;
            return true;
        }
    }
    for (;;) {
        uint64_t most = 0, span = 0;
        size_t victim = 0;
        for (size_t i = 0; i < shares_.size(); ++i) {
            const uint64_t s = shares_[i].span.load(std::memory_order_relaxed), first = s >> 32, end = s & UINT32_MAX;
            if (first < end && end - first > most) most = end - first, span = s, victim = i;
        }
        if (!most) return false;
        const uint64_t first = span >> 32, end = span & UINT32_MAX, middle = first + most / 2;
        if (!shares_[victim].span.compare_exchange_strong(span, first << 32 | middle, std::memory_order_relaxed)) continue;
        tile = middle;
        own.store((middle + 1) << 32 | end, std::memory_order_relaxed);
        return true;
    }
}

void LaneFilter::work(unsigned lane, SingleReader& reader) {
    const Tiles& t = *tiles_;
    Worker worker{&t, reader, reinterpret_cast<float*>(t.memory + t.scratch_bytes() * lane), {}, {}};
    worker.ring.resize(2 * t.ring);
    for (uint64_t i = 0; i < worker.ring.size(); ++i) worker.ring[i] = worker.memory + i % t.ring * t.slab;
    if (t.mid) worker.inner.resize(t.lines + 1);
    for (uint64_t tile = 0; next(lane, tile);) {
        if (t.out_dtype == SM_FLOAT64) worker.run<double>(tile);
        else worker.run<float>(tile);
    }
}
} // namespace sm::detail::ndimage::fir
