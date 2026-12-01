#include <metal_stdlib>
using namespace metal;

constant int absent = 2147483647;

// All sites in the clipped 5x5 window have squared distance <= 8.
// Every site outside has squared distance >= 9, so every hit is exact.
kernel void nearby(device const uchar* mask [[buffer(0)]],
                   device int* squared [[buffer(1)]],
                   device atomic_uint& needs_envelope [[buffer(2)]],
                   constant int2& shape [[buffer(3)]],
                   uint2 gid [[thread_position_in_grid]]) {
    int2 p = int2(gid);
    int at = p.y * shape.x + p.x;
    int best = mask[at] ? absent : 0;
    if (best) {
        for (int y = max(0, p.y - 2); y <= min(shape.y - 1, p.y + 2); ++y)
            for (int x = max(0, p.x - 2); x <= min(shape.x - 1, p.x + 2); ++x)
                if (!mask[y * shape.x + x])
                    best = min(best, (y - p.y) * (y - p.y) + (x - p.x) * (x - p.x));
    }
    squared[at] = best;
    if (simd_any(best == absent) && simd_is_first())
        atomic_store_explicit(&needs_envelope, 1u, memory_order_relaxed);
}

// For every column, find the exact vertical squared distance to a zero.
kernel void vertical(device const uchar* mask [[buffer(0)]],
                     device int* costs [[buffer(1)]],
                     constant int2& shape [[buffer(2)]],
                     uint column [[thread_position_in_grid]]) {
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
kernel void horizontal(device const int* costs [[buffer(0)]],
                       device int* squared [[buffer(1)]],
                       device int2* scratch [[buffer(2)]],
                       constant int2& shape [[buffer(3)]],
                       uint row [[thread_position_in_grid]]) {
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
