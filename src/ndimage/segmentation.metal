#include <metal_stdlib>
using namespace metal;

constant int absent = 2147483647;

// All sites in the clipped 5x5 window have squared distance <= 8.
// Every site outside has squared distance >= 9, so every hit is exact.
kernel void sm_edt_nearby(constant int2& shape [[buffer(0)]],
                          device const uchar* mask [[buffer(1)]],
                          device int* squared [[buffer(2)]],
                          device atomic_uint& needs_envelope [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]],
                          uint2 tid [[thread_position_in_threadgroup]],
                          uint2 tgid [[threadgroup_position_in_grid]]) {
    threadgroup uchar cache[20 * 20];
    int2 base = int2(tgid * 16u) - int2(2, 2);
    uint flat = tid.y * 16u + tid.x;
    for (uint idx = flat; idx < 400u; idx += 256u) {
        int ly = int(idx / 20u);
        int lx = int(idx - uint(ly) * 20u);
        int2 g = base + int2(lx, ly);
        uchar v = 1u;
        if (g.x >= 0 && g.x < shape.x && g.y >= 0 && g.y < shape.y) v = mask[g.y * shape.x + g.x];
        cache[idx] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (any(gid >= uint2(shape))) return;
    int2 p = int2(gid);
    int at = p.y * shape.x + p.x;
    int cx = int(tid.x) + 2;
    int cy = int(tid.y) + 2;
    int best = cache[cy * 20 + cx] ? absent : 0;
    if (best) {
        for (int dy = -2; dy <= 2; ++dy) {
            int dy2 = dy * dy;
            int row_off = (cy + dy) * 20 + cx;
            for (int dx = -2; dx <= 2; ++dx)
                if (!cache[row_off + dx])
                    best = min(best, dy2 + dx * dx);
        }
    }
    squared[at] = best;
    if (simd_any(best == absent) && simd_is_first())
        atomic_store_explicit(&needs_envelope, 1u, memory_order_relaxed);
}

// For every column, find the exact vertical squared distance to a zero.
kernel void sm_edt_vertical(constant int2& shape [[buffer(0)]],
                            device const uchar* mask [[buffer(1)]],
                            device int* costs [[buffer(2)]],
                            uint column [[thread_position_in_grid]]) {
    if (column >= uint(shape.x)) return;
    int x = int(column);
    int last = -1;
    for (int y = 0; y < shape.y; ++y) {
        int at = y * shape.x + x;
        if (!mask[at]) last = y;
        costs[at] = last < 0 ? absent : (y - last) * (y - last);
    }
    last = -1;
    for (int y = shape.y - 1; y >= 0; --y) {
        int at = y * shape.x + x;
        if (!mask[at]) last = y;
        if (last >= 0) costs[at] = min(costs[at], (y - last) * (y - last));
    }
}

// Felzenszwalb and Huttenlocher, Distance Transforms of Sampled Functions,
// https://doi.org/10.4086/toc.2012.v008a019.
// A site at x contributes costs[x] + (query - x)^2. Keep the envelope
// of these parabolas and the first integer query where each one wins.
kernel void sm_edt_horizontal(constant int2& shape [[buffer(0)]],
                              device const int* costs [[buffer(1)]],
                              device int* squared [[buffer(2)]],
                              device int2* scratch [[buffer(3)]],
                              uint row [[thread_position_in_grid]]) {
    if (row >= uint(shape.y)) return;
    int y = int(row);
    device const int* line = costs + y * shape.x;
    device int2* hull = scratch + y;
    int count = 0;
    for (int x = 0; x < shape.x; ++x) {
        if (line[x] == absent) continue;
        int start = 0;
        while (count > 0) {
            int2 last = hull[(count - 1) * shape.y];
            int p = last.x;
            int numerator = (line[x] + x * x) - (line[p] + p * p);
            int denominator = 2 * (x - p);
            // Signed integer division rounds toward zero. For positive
            // numerators, add one exactly when truncation lost a fraction.
            start = numerator / denominator + int(numerator % denominator > 0);
            if (start > last.y) break;
            --count;
        }
        if (!count) start = 0;
        if (start < shape.x) hull[count++ * shape.y] = int2(x, start);
    }
    int active = 0;
    for (int x = 0; x < shape.x; ++x) {
        int result;
        if (count) {
            while (active + 1 < count && hull[(active + 1) * shape.y].y <= x) ++active;
            int site = hull[active * shape.y].x;
            result = line[site] + (x - site) * (x - site);
        } else {
            // SciPy's all-foreground convention is the implicit site (-1, 0).
            result = (y + 1) * (y + 1) + x * x;
        }
        squared[y * shape.x + x] = result;
    }
}


constant uint tile = 16;
constant uint block = 256;
constant uint background = 0xffffffffu;

// Parents only move toward smaller pixel indices. Attaching a verified root by
// CAS preserves earlier unions even when neighboring threads merge the same set.
template <typename Parents>
uint find_root(Parents parents, uint v) {
    for (;;) {
        uint next = atomic_load_explicit(&parents[v], memory_order_relaxed);
        if (next == v) return v;
        uint grand = atomic_load_explicit(&parents[next], memory_order_relaxed);
        if (grand == next) return next;
        atomic_fetch_min_explicit(&parents[v], grand, memory_order_relaxed);
        v = grand;
    }
}

template <typename Parents>
void merge(Parents parents, uint a, uint b) {
    for (;;) {
        a = find_root(parents, a);
        b = find_root(parents, b);
        if (a == b) return;
        uint high = max(a, b);
        uint low = min(a, b);
        uint expected = high;
        if (atomic_compare_exchange_weak_explicit(&parents[high], &expected, low,
                                                  memory_order_relaxed, memory_order_relaxed)) return;
    }
}

kernel void sm_ndimage_label_tiles(constant uint2& shape [[buffer(0)]],
                                   device const uchar *mask [[buffer(1)]],
                                   device uint *parents [[buffer(2)]],
                                   uint2 p [[thread_position_in_grid]],
                                   uint2 t [[thread_position_in_threadgroup]]) {
    threadgroup atomic_uint local[tile * tile];
    uint lid = t.y * tile + t.x;
    uint i = p.y * shape.x + p.x;
    bool valid = all(p < shape);
    bool fg = valid && mask[i] != 0;
    bool left = fg && t.x && mask[i-1] != 0;
    // Horizontal foreground runs already form trees. Only vertical unions remain.
    atomic_store_explicit(&local[lid], left ? lid-1 : lid, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (fg && t.y && mask[i-shape.x] && !(left && mask[i-shape.x-1])) {
        merge(local, lid, lid-tile);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid) {
        uint root = fg ? find_root(local, lid) : 0;
        uint2 origin = p-t;
        parents[i] = fg ? (origin.y + root/tile)*shape.x + origin.x + root%tile : background;
    }
}

kernel void sm_ndimage_stitch_tiles(constant uint2& shape [[buffer(0)]],
                                    device const uchar *mask [[buffer(1)]],
                                    device atomic_uint *parents [[buffer(2)]],
                                    uint2 p [[thread_position_in_grid]]) {
    if (any(p >= shape)) return;
    uint i = p.y * shape.x + p.x;
    if (!mask[i]) return;
    if (p.x != 0 && p.x%tile == 0 && mask[i-1]) merge(parents, i, i-1);
    if (p.y != 0 && p.y%tile == 0 && mask[i-shape.x]) merge(parents, i, i-shape.x);
}

// A root is the first pixel of its component in C-order. Rank roots in blocks
// then prefix-sum block totals to give every component SciPy's canonical label.
kernel void sm_ndimage_rank_roots(constant uint2& params [[buffer(0)]],
                                  device const uint *parents [[buffer(1)]],
                                  device uint *ranks [[buffer(2)]],
                                  device uint *counts [[buffer(3)]],
                                  uint i [[thread_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint simd [[simdgroup_index_in_threadgroup]],
                                  uint simds [[simdgroups_per_threadgroup]]) {
    uint n = params.x;
    threadgroup uint offsets[block];
    uint root = i < n && parents[i] == i;
    uint prefix = simd_prefix_exclusive_sum(root);
    uint total = simd_sum(root);
    if (lane == 0) offsets[simd] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint sum = 0;
        for (uint k = 0; k < simds; ++k) {
            uint count = offsets[k];
            offsets[k] = sum;
            sum += count;
        }
        counts[i/block] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (root) ranks[i] = offsets[simd] + prefix + 1;
}

kernel void sm_ndimage_scan_counts(constant uint2& params [[buffer(0)]],
                                   device uint *counts [[buffer(1)]],
                                   device uint *sums [[buffer(2)]],
                                   uint chunk [[thread_position_in_grid]]) {
    uint n = params.x, span = params.y;
    if (chunk >= (n + span - 1) / span) return;
    uint base = chunk * span;
    uint sum = 0;
    for (uint i = base; i < min(n, base+span); ++i) {
        uint value = counts[i];
        counts[i] = sum;
        sum += value;
    }
    sums[chunk] = sum;
}

kernel void sm_ndimage_write_labels(constant uint2& params [[buffer(0)]],
                                    device const uint *parents [[buffer(1)]],
                                    device const uint *ranks [[buffer(2)]],
                                    device const uint *counts [[buffer(3)]],
                                    device const uint *sums [[buffer(4)]],
                                    device uint *labels [[buffer(5)]],
                                    uint i [[thread_position_in_grid]]) {
    if (i >= params.x) return;
    uint root = parents[i];
    if (root == background) {
        labels[i] = 0;
        return;
    }
    while (parents[root] != root) root = parents[root];
    labels[i] = ranks[root] + counts[root/block] + sums[root/(block*block)];
}
