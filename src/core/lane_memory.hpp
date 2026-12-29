#pragma once
// Memory that a lane needs for one call, and its thread keeps for the next.
// Fresh pages cost a fault each and have to be zeroed, which for the engines that
// stream over an array takes longer than their arithmetic, all the more as the
// lanes of a call ask for theirs at the same moment.
#include <cstddef>
#include <type_traits>
#include <utility>

namespace sm::detail::cpu {
struct LaneBlock {
    void* memory = nullptr;
    size_t bytes = 0;
};
LaneBlock take_lane_block(size_t bytes);   // at least so many, from a cache line on
void give_lane_block(LaneBlock) noexcept;  // from any thread

// Uninitialized elements.
template<class T> class LaneArray {
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);

public:
    LaneArray() = default;
    explicit LaneArray(size_t n) { reserve(n); }
    LaneArray(LaneArray&& other) noexcept : block_(std::exchange(other.block_, {})) {}
    LaneArray& operator=(LaneArray&& other) noexcept {
        std::swap(block_, other.block_);
        return *this;
    }
    ~LaneArray() { give_lane_block(block_); }

    // Room for n elements. Their values are lost if it has to grow.
    T* reserve(size_t n) {
        if (n * sizeof(T) > block_.bytes) {
            give_lane_block(std::exchange(block_, {}));
            block_ = take_lane_block(n * sizeof(T));
        }
        return get();
    }
    T* get() const noexcept { return static_cast<T*>(block_.memory); }
    T& operator[](size_t i) const noexcept { return get()[i]; }

private:
    LaneBlock block_;
};
}  // namespace sm::detail::cpu
