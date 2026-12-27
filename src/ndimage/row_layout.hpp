#pragma once
// An N-D array as rows of samples, for filters whose taps are fixed offsets.
//
// Trailing axes that no tap moves along, such as the colours of an image, are
// channels: a pixel of a row is then several samples, and moving by a pixel
// moves by that many. Otherwise their few samples would be whole rows.
#include "filters.hpp"
#include "morphology.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace sm::detail::ndimage {

struct RowLayout {
    using Offsets = std::array<int64_t, SM_MAX_NDIM>;
    struct Tap {
        int source;      // index into `sources`
        int64_t column;  // pixels from the output pixel
    };

    uint32_t axes = 0;                                // before the one along the rows
    int64_t pixels = 1, channels = 1;                 // of a row
    int64_t height = 1, rows = 1;                     // rows of the last such axis, and in all
    std::array<int64_t, SM_MAX_NDIM> extents{}, strides{};  // of these axes, in rows
    std::vector<Offsets> sources;                     // distinct offsets between rows
    std::vector<Tap> taps;                            // in footprint order
    int64_t left = 0, right = 0;                      // extreme columns of all taps

    int64_t width() const noexcept { return pixels * channels; }

    // Channels take at most `most` samples per pixel.
    RowLayout(const array::Shape& shape, const std::vector<MorphTap>& all, uint64_t most) {
        uint32_t last = shape.ndim - 1;
        const auto still = [&](uint32_t axis) {
            return std::all_of(all.begin(), all.end(), [&](const MorphTap& tap) { return tap.coord[axis] == 0; });
        };
        while (last > 0 && static_cast<uint64_t>(channels) * shape.dims[last] <= most && still(last))
            channels *= static_cast<int64_t>(shape.dims[last--]);
        axes = last;
        pixels = static_cast<int64_t>(shape.dims[last]);
        for (uint32_t d = last; d-- > 0;) {
            extents[d] = static_cast<int64_t>(shape.dims[d]);
            strides[d] = rows;
            rows *= extents[d];
        }
        if (last) height = extents[last - 1];

        left = INT64_MAX, right = INT64_MIN;
        taps.reserve(all.size());
        for (const MorphTap& tap : all) {
            Offsets offsets{};
            for (uint32_t d = 0; d < last; ++d) offsets[d] = tap.coord[d];
            left = std::min(left, tap.coord[last]);
            right = std::max(right, tap.coord[last]);
            taps.push_back({source(offsets), tap.coord[last]});
        }
    }
    // The index of a source, which is added if it is new.
    int source(const Offsets& offsets) {
        const auto found = std::find(sources.rbegin(), sources.rend(), offsets);
        if (found != sources.rend()) return static_cast<int>(sources.rend() - found) - 1;
        sources.push_back(offsets);
        return static_cast<int>(sources.size()) - 1;
    }
    Offsets position(int64_t row) const noexcept {
        Offsets at{};
        for (uint32_t d = axes; d-- > 0;) at[d] = row % extents[d], row /= extents[d];
        return at;
    }
    // The row that a source brings to an output row at `at`, or -1 for the constant.
    int64_t row_of(const Offsets& at, const Offsets& offsets, uint32_t mode) const noexcept {
        int64_t row = 0;
        for (uint32_t d = 0; d < axes; ++d) {
            int64_t position = at[d] + offsets[d];
            if (position < 0 || position >= extents[d]) position = extend(position, extents[d], mode);
            if (position < 0) return -1;
            row += position * strides[d];
        }
        return row;
    }
    // The sample that the boundary mode puts at sample c of a row, or -1 for the constant.
    int64_t sample_of(int64_t c, uint32_t mode) const noexcept {
        if (c >= 0 && c < width()) return c;
        int64_t pixel = c / channels, channel = c % channels;
        if (channel < 0) --pixel, channel += channels;
        pixel = extend(pixel, pixels, mode);
        return pixel < 0 ? -1 : pixel * channels + channel;
    }
};

} // namespace sm::detail::ndimage
