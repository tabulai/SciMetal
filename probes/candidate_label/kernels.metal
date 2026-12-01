#include <metal_stdlib>
using namespace metal;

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

kernel void label_tiles(device const uchar *mask [[buffer(0)]],
                        device uint *parents [[buffer(1)]],
                        constant uint2 &shape [[buffer(2)]],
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

kernel void stitch_tiles(device const uchar *mask [[buffer(0)]],
                         device atomic_uint *parents [[buffer(1)]],
                         constant uint2 &shape [[buffer(2)]],
                         uint2 p [[thread_position_in_grid]]) {
    if (any(p >= shape)) return;
    uint i = p.y * shape.x + p.x;
    if (!mask[i]) return;
    if (p.x != 0 && p.x%tile == 0 && mask[i-1]) merge(parents, i, i-1);
    if (p.y != 0 && p.y%tile == 0 && mask[i-shape.x]) merge(parents, i, i-shape.x);
}

// A root is the first pixel of its component in C-order. Rank roots in blocks
// then prefix-sum block totals to give every component SciPy's canonical label.
kernel void rank_roots(device const uint *parents [[buffer(0)]],
                       device uint *ranks [[buffer(1)]],
                       device uint *counts [[buffer(2)]],
                       constant uint &n [[buffer(3)]],
                       uint i [[thread_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint simd [[simdgroup_index_in_threadgroup]],
                       uint simds [[simdgroups_per_threadgroup]]) {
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

kernel void scan_counts(device uint *counts [[buffer(0)]],
                        device uint *sums [[buffer(1)]],
                        constant uint &n [[buffer(2)]],
                        constant uint &span [[buffer(3)]],
                        uint chunk [[thread_position_in_grid]]) {
    uint base = chunk * span;
    uint sum = 0;
    for (uint i = base; i < min(n, base+span); ++i) {
        uint value = counts[i];
        counts[i] = sum;
        sum += value;
    }
    sums[chunk] = sum;
}

kernel void write_labels(device const uint *parents [[buffer(0)]],
                         device const uint *ranks [[buffer(1)]],
                         device const uint *counts [[buffer(2)]],
                         device const uint *sums [[buffer(3)]],
                         device uint *labels [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    uint root = parents[i];
    if (root == background) {
        labels[i] = 0;
        return;
    }
    while (parents[root] != root) root = parents[root];
    labels[i] = ranks[root] + counts[root/block] + sums[root/(block*block)];
}
