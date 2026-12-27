#pragma once
// Runs the network programs of rank_network.hpp with NEON: every instruction
// is one compiled loop over a chunk of tiles, reading and writing arrays that
// stay in the L1 cache.
#include "order_simd.hpp"
#include "rank_network.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <memory>
#include <new>
#include <vector>

namespace sm::detail::ndimage::network {

// Registers lie this many bytes apart, so that a list in consecutive registers
// needs one address: the others are constant offsets the instructions encode.
inline constexpr size_t register_bytes = 1088;

// p: the inputs, then the first output (all outputs, for a pair). Handles tiles
// 0 .. n - 1, rounded up to whole vectors.
template<class T> using Step = void (*)(T* const* p, size_t n);

template<class T> struct Steps {
    using L = simd::Lanes<T>;
    using V = typename L::V;
    using Net = simd::Network<L>;
    template<int N> using Sorted = typename Net::template Sorted<N>;
    static constexpr size_t distance = register_bytes / sizeof(T);

    // Addresses held in machine registers; they would be fetched again for
    // every vector if read through p, at a load per operand.
    template<int N> struct Scattered {
        T* at[N];
        SM_SIMD_INLINE explicit Scattered(T* const* p) noexcept {
            [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
                ((at[I] = p[I]), ...);
            }(std::make_integer_sequence<int, N>{});
        }
        SM_SIMD_INLINE T* operator[](int i) const noexcept { return at[i]; }
    };
    struct Consecutive {
        T* first;
        SM_SIMD_INLINE T* operator[](int i) const noexcept { return first + static_cast<size_t>(i) * distance; }
    };
    template<int N, class From> static SM_SIMD_INLINE void load(V* v, const From& from, size_t t) noexcept {
        [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
            ((v[I] = L::load(from[I] + t)), ...);
        }(std::make_integer_sequence<int, N>{});
    }
    template<int N> static SM_SIMD_INLINE void store(const V* v, T* first, size_t t) noexcept {
        [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
            (L::store(first + t + I * distance, v[I]), ...);
        }(std::make_integer_sequence<int, N>{});
    }

    template<int N> static void sort(T* const* p, size_t n) {
        const Scattered<N> in(p);
        T* const out = p[N];
        for (size_t t = 0; t < n; t += L::count) {
            V v[N];
            load<N>(v, in, t);
            Net::template sort<N>(v);
            store<N>(v, out, t);
        }
    }
    template<int A, int B, int First, int Count, class InA, class InB>
    static SM_SIMD_INLINE void merge_loop(const InA in_a, const InB in_b, T* const out, size_t n) noexcept {
        for (size_t t = 0; t < n; t += L::count) {
            Sorted<A> a;
            Sorted<B> b;
            load<A>(a.v, in_a, t);
            load<B>(b.v, in_b, t);
            const Sorted<A + B> all = Net::template merge<A, B>(a, b);
            store<Count>(all.v + First, out, t);
        }
    }
    template<int A, int B, int First = 0, int Count = A + B> static void merge(T* const* p, size_t n) {
        merge_loop<A, B, First, Count>(Scattered<A>(p), Scattered<B>(p + A), p[A + B], n);
    }
    template<int A, int B, int First = 0, int Count = A + B> static void merge_lists(T* const* p, size_t n) {
        merge_loop<A, B, First, Count>(Consecutive{p[0]}, Consecutive{p[A]}, p[A + B], n);
    }
    template<bool Low, bool High> static void pair(T* const* p, size_t n) {
        T *const x = p[0], *const y = p[1], *const first = p[2], *const last = p[2 + Low * High];
        for (size_t t = 0; t < n; t += L::count) {
            const V a = L::load(x + t), b = L::load(y + t);
            if constexpr (Low) L::store(first + t, L::min(a, b));
            if constexpr (High) L::store(last + t, L::max(a, b));
        }
    }
    template<int Pairs, int Singles> static void select(T* const* p, size_t n) {
        constexpr int count = Pairs + Singles;
        const Scattered<2 * Pairs + Singles> in(p);
        T* const out = p[2 * Pairs + Singles];
        for (size_t t = 0; t < n; t += L::count) {
            V v[count];
            [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
                ((v[I] = L::max(L::load(in[2 * I] + t), L::load(in[2 * I + 1] + t))), ...);
            }(std::make_integer_sequence<int, Pairs>{});
            [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
                ((v[Pairs + I] = L::load(in[2 * Pairs + I] + t)), ...);
            }(std::make_integer_sequence<int, Singles>{});
            // A balanced tree keeps the chain of dependent operations short.
            for (int left = count; left > 1; left = (left + 1) / 2) {
                for (int i = 0; i < left / 2; ++i) v[i] = L::min(v[2 * i], v[2 * i + 1]);
                if (left % 2) v[left / 2] = v[left - 1];
            }
            L::store(out + t, v[0]);
        }
    }

    static constexpr auto sorts = []<int... N>(std::integer_sequence<int, N...>) {
        return std::array<Step<T>, sizeof...(N)>{&sort<N + 1>...};
    }(std::make_integer_sequence<int, max_sort>{});
    // merges[a - 1][b - 1], a >= b
    template<int A> static constexpr auto merge_row = []<int... B>(std::integer_sequence<int, B...>) {
        return std::array<Step<T>, max_merge>{&merge<A, B + 1>...};
    }(std::make_integer_sequence<int, A>{});
    static constexpr auto merges = []<int... A>(std::integer_sequence<int, A...>) {
        return std::array<std::array<Step<T>, max_merge>, max_merge>{merge_row<A + 1>...};
    }(std::make_integer_sequence<int, max_merge>{});
    template<int I> static constexpr Step<T> partial = [] {
        constexpr PartialMerge m = partial_merges[I];
        if constexpr (m.lists) return &merge_lists<m.a, m.b, m.first, m.count>;
        else return &merge<m.a, m.b, m.first, m.count>;
    }();
    static constexpr auto partials = []<int... I>(std::integer_sequence<int, I...>) {
        return std::array<Step<T>, sizeof...(I)>{partial<I>...};
    }(std::make_integer_sequence<int, static_cast<int>(std::size(partial_merges))>{});
    // selects[pairs - 1][singles], up to two singles
    template<int P> static constexpr std::array<Step<T>, 3> select_row{&select<P, 0>, &select<P, 1>, &select<P, 2>};
    static constexpr auto selects = []<int... P>(std::integer_sequence<int, P...>) {
        return std::array<std::array<Step<T>, 3>, max_select>{select_row<P + 1>...};
    }(std::make_integer_sequence<int, max_select>{});

    static Step<T> find(const Instruction& step) noexcept {
        switch (step.kind) {
        case Kind::sort: return sorts[step.a - 1u];
        case Kind::merge: return merges[step.a - 1u][step.b - 1u];
        case Kind::partial: return partials[step.a];
        case Kind::pair: return &pair<true, true>;
        case Kind::low: return &pair<true, false>;
        case Kind::high: return &pair<false, true>;
        default: return selects[step.a - 1u][step.b];
        }
    }
};

// One lane's instance of a program: its registers and resolved operands.
template<class T> class Machine {
public:
    explicit Machine(const Program& program) : program_(program), pointers_(program.operands.size()) {
        // Chunks as long as the registers allow, but short enough for all of them to stay in the L1 cache.
        constexpr size_t vector = simd::Lanes<T>::count;
        const size_t room = (register_bytes / sizeof(T) - static_cast<size_t>(program.reach)) / vector - 1;
        const size_t cached = (size_t{88} << 10) / (16 * static_cast<size_t>(std::max(program.registers, 1)));
        tiles_ = std::min(room, std::max<size_t>(cached, 16)) * vector;
        memory_.reset(static_cast<char*>(std::aligned_alloc(
            128, (register_bytes * static_cast<size_t>(program.registers) + 127) / 128 * 128)));
        if (!memory_) throw std::bad_alloc();
        for (size_t i = 0; i < program.operands.size(); ++i) {
            const Operand& x = program.operands[i];
            if (x.value < 0) inputs_.push_back(static_cast<uint32_t>(i));
            else pointers_[i] = locate(x);
        }
        for (const Instruction& step : program.code) steps_.push_back(Steps<T>::find(step));
    }
    size_t tiles() const noexcept { return tiles_; }
    // sources[source row * phases + phase] is tile 0 of the chunk; n <= tiles().
    void run(const T* const* sources, size_t n) noexcept {
        for (uint32_t i : inputs_) {
            const Operand& x = program_.operands[i];
            pointers_[i] = const_cast<T*>(sources[~x.value]) + x.shift;
        }
        for (size_t i = 0; i < steps_.size(); ++i) {
            const Instruction& step = program_.code[i];
            steps_[i](pointers_.data() + step.first, n + static_cast<size_t>(step.reach));
        }
        sources_ = sources;
    }
    const T* result(size_t i) const noexcept {
        const Operand& x = program_.results[i];
        return x.value < 0 ? sources_[~x.value] + x.shift : locate(x);
    }

private:
    T* locate(const Operand& x) const noexcept {
        return reinterpret_cast<T*>(memory_.get() + register_bytes * static_cast<size_t>(x.value)) + x.shift;
    }
    struct Free {
        void operator()(char* p) const noexcept { std::free(p); }
    };
    const Program& program_;
    std::vector<T*> pointers_;
    std::vector<uint32_t> inputs_;
    std::vector<Step<T>> steps_;
    std::unique_ptr<char, Free> memory_;
    const T* const* sources_ = nullptr;
    size_t tiles_ = 0;
};

} // namespace sm::detail::ndimage::network
