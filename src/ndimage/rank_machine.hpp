#pragma once
// Runs the network programs of rank_network.hpp with NEON: every instruction
// is one compiled loop over a chunk of tiles, reading and writing arrays that
// stay in the L1 cache.
#include "core/lane_memory.hpp"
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
inline constexpr size_t compact_register_bytes = 576;

// p: the inputs, then the first output (all outputs, for a pair). Handles tiles
// 0 .. n - 1, rounded up to whole vectors.
template<class T> using Step = void (*)(T* const* p, size_t n);

template<class T, size_t RegBytes = register_bytes> struct Steps {
    using L = simd::Lanes<T>;
    using V = typename L::V;
    using Net = simd::Network<L>;
    template<int N> using Sorted = typename Net::template Sorted<N>;
    static constexpr size_t distance = RegBytes / sizeof(T);
    static constexpr size_t W = L::count;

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
    template<int N, int Stride, int Offset, class From>
    static SM_SIMD_INLINE void load_strided(V* v, const From& from, size_t t) noexcept {
        [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
            ((v[I] = L::load(from[Offset + I * Stride] + t)), ...);
        }(std::make_integer_sequence<int, N>{});
    }
    template<int N> static SM_SIMD_INLINE void store(const V* v, T* first, size_t t) noexcept {
        [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
            (L::store(first + t + I * distance, v[I]), ...);
        }(std::make_integer_sequence<int, N>{});
    }

    // Pruned Batcher odd-even merge returning ONLY ranks [First, First + Count).
    template<int A, int B, int First, int Count>
    static SM_SIMD_INLINE simd::List<V, Count>
    partial_merge_vec(const simd::List<V, A>& a, const simd::List<V, B>& b) noexcept {
        simd::List<V, Count> out;
        if constexpr (A == 0) {
            for (int i = 0; i < Count; ++i) out.v[i] = b.v[First + i];
            return out;
        } else if constexpr (B == 0) {
            for (int i = 0; i < Count; ++i) out.v[i] = a.v[First + i];
            return out;
        } else if constexpr (A == 1 && B == 1) {
            if constexpr (First == 0 && Count == 1) out.v[0] = L::min(a.v[0], b.v[0]);
            else if constexpr (First == 1 && Count == 1) out.v[0] = L::max(a.v[0], b.v[0]);
            else { out.v[0] = L::min(a.v[0], b.v[0]); out.v[1] = L::max(a.v[0], b.v[0]); }
            return out;
        } else {
            constexpr int ea = (A + 1) / 2, oa = A / 2, eb = (B + 1) / 2, ob = B / 2;
            constexpr int evens = ea + eb, odds = oa + ob;
            constexpr int Last = First + Count - 1;
            constexpr int ef = (First == 0) ? 0 : (First + 1) / 2;
            constexpr int el = (Last == 0 ? 0 : (Last + 1) / 2) < evens ? (Last == 0 ? 0 : (Last + 1) / 2) : evens - 1;
            constexpr int ec = el >= ef ? el - ef + 1 : 0;
            constexpr int of = (First == 0) ? 0 : (First - 1) / 2;
            constexpr int ol = Last == 0 ? -1 : ((Last - 1) / 2 < odds ? (Last - 1) / 2 : odds - 1);
            constexpr int oc = ol >= of ? ol - of + 1 : 0;

            simd::List<V, ea> ae;
            for (int i = 0; i < ea; ++i) ae.v[i] = a.v[2 * i];
            simd::List<V, eb> be;
            for (int i = 0; i < eb; ++i) be.v[i] = b.v[2 * i];
            simd::List<V, (ec > 0 ? ec : 1)> d{};
            if constexpr (ec > 0) d = partial_merge_vec<ea, eb, ef, ec>(ae, be);

            simd::List<V, (oa > 0 ? oa : 1)> ao{};
            for (int i = 0; i < oa; ++i) ao.v[i] = a.v[2 * i + 1];
            simd::List<V, (ob > 0 ? ob : 1)> bo{};
            for (int i = 0; i < ob; ++i) bo.v[i] = b.v[2 * i + 1];
            simd::List<V, (oc > 0 ? oc : 1)> e{};
            if constexpr (oc > 0) {
                if constexpr (oa == 0) {
                    for (int i = 0; i < oc; ++i) e.v[i] = bo.v[of + i];
                } else if constexpr (ob == 0) {
                    for (int i = 0; i < oc; ++i) e.v[i] = ao.v[of + i];
                } else {
                    e = partial_merge_vec<oa, ob, of, oc>(ao, bo);
                }
            }
            [&]<int... K>(std::integer_sequence<int, K...>) __attribute__((always_inline)) {
                ([&]() __attribute__((always_inline)) {
                    constexpr int t = First + K;
                    if constexpr (t == 0) {
                        out.v[K] = d.v[0];
                    } else {
                        constexpr int idx = (t - 1) / 2;
                        if constexpr (idx + 1 < evens && idx < odds) {
                            if constexpr (t % 2 == 1) out.v[K] = L::min(d.v[idx + 1 - ef], e.v[idx - of]);
                            else out.v[K] = L::max(d.v[idx + 1 - ef], e.v[idx - of]);
                        } else if constexpr (idx + 1 < evens) {
                            out.v[K] = d.v[idx + 1 - ef];
                        } else {
                            out.v[K] = e.v[idx - of];
                        }
                    }
                }(), ...);
            }(std::make_integer_sequence<int, Count>{});
            return out;
        }
    }

    // Two-phase split-load partial merge: loads evens first -> merges -> loads odds -> merges -> stores!
    // Keeps peak live NEON registers <= 25 even for <22, 14, 14, 8> and <14, 14, 3, 22> (zero stack spills!).
    template<int A, int B, int First, int Count, class InA, class InB>
    static SM_SIMD_INLINE void partial_merge_one(const InA& in_a, const InB& in_b, T* const out, size_t t) noexcept {
        constexpr int ea = (A + 1) / 2, oa = A / 2, eb = (B + 1) / 2, ob = B / 2;
        constexpr int evens = ea + eb, odds = oa + ob;
        constexpr int Last = First + Count - 1;
        constexpr int ef = (First == 0) ? 0 : (First + 1) / 2;
        constexpr int el = (Last == 0 ? 0 : (Last + 1) / 2) < evens ? (Last == 0 ? 0 : (Last + 1) / 2) : evens - 1;
        constexpr int ec = el >= ef ? el - ef + 1 : 0;
        constexpr int of = (First == 0) ? 0 : (First - 1) / 2;
        constexpr int ol = Last == 0 ? -1 : ((Last - 1) / 2 < odds ? (Last - 1) / 2 : odds - 1);
        constexpr int oc = ol >= of ? ol - of + 1 : 0;

        simd::List<V, (ec > 0 ? ec : 1)> d{};
        if constexpr (ec > 0) {
            simd::List<V, ea> ae;
            simd::List<V, eb> be;
            load_strided<ea, 2, 0>(ae.v, in_a, t);
            load_strided<eb, 2, 0>(be.v, in_b, t);
            d = partial_merge_vec<ea, eb, ef, ec>(ae, be);
        }
        simd::List<V, (oc > 0 ? oc : 1)> e{};
        if constexpr (oc > 0) {
            simd::List<V, (oa > 0 ? oa : 1)> ao{};
            simd::List<V, (ob > 0 ? ob : 1)> bo{};
            if constexpr (oa > 0) load_strided<oa, 2, 1>(ao.v, in_a, t);
            if constexpr (ob > 0) load_strided<ob, 2, 1>(bo.v, in_b, t);
            if constexpr (oa == 0) {
                for (int i = 0; i < oc; ++i) e.v[i] = bo.v[of + i];
            } else if constexpr (ob == 0) {
                for (int i = 0; i < oc; ++i) e.v[i] = ao.v[of + i];
            } else {
                e = partial_merge_vec<oa, ob, of, oc>(ao, bo);
            }
        }
        [&]<int... K>(std::integer_sequence<int, K...>) __attribute__((always_inline)) {
            ([&]() __attribute__((always_inline)) {
                constexpr int r = First + K;
                V res;
                if constexpr (r == 0) {
                    res = d.v[0];
                } else {
                    constexpr int idx = (r - 1) / 2;
                    if constexpr (idx + 1 < evens && idx < odds) {
                        if constexpr (r % 2 == 1) res = L::min(d.v[idx + 1 - ef], e.v[idx - of]);
                        else res = L::max(d.v[idx + 1 - ef], e.v[idx - of]);
                    } else if constexpr (idx + 1 < evens) {
                        res = d.v[idx + 1 - ef];
                    } else {
                        res = e.v[idx - of];
                    }
                }
                L::store(out + t + K * distance, res);
            }(), ...);
        }(std::make_integer_sequence<int, Count>{});
    }

    template<int N> static void sort(T* const* p, size_t n) {
        const Scattered<N> in(p);
        T* const out = p[N];
        size_t t = 0;
        if constexpr (N <= 3) {
            for (; t + 4 * W <= n; t += 4 * W) {
                V v0[N], v1[N], v2[N], v3[N];
                load<N>(v0, in, t);           load<N>(v1, in, t + W);
                load<N>(v2, in, t + 2 * W);   load<N>(v3, in, t + 3 * W);
                Net::template sort<N>(v0);    Net::template sort<N>(v1);
                Net::template sort<N>(v2);    Net::template sort<N>(v3);
                store<N>(v0, out, t);         store<N>(v1, out, t + W);
                store<N>(v2, out, t + 2 * W); store<N>(v3, out, t + 3 * W);
            }
        }
        if constexpr (N <= 7) {
            for (; t + 2 * W <= n; t += 2 * W) {
                V v0[N], v1[N];
                load<N>(v0, in, t);     load<N>(v1, in, t + W);
                Net::template sort<N>(v0); Net::template sort<N>(v1);
                store<N>(v0, out, t);   store<N>(v1, out, t + W);
            }
        }
        for (; t < n; t += W) {
            V v[N];
            load<N>(v, in, t);
            Net::template sort<N>(v);
            store<N>(v, out, t);
        }
    }

    template<int A, int B, int First, int Count, class InA, class InB>
    static SM_SIMD_INLINE void merge_loop(const InA in_a, const InB in_b, T* const out, size_t n) noexcept {
        size_t t = 0;
        if constexpr (A + B >= 16 && Count < A + B) {
            // Split evens-then-odds partial merge (zero vector & GP register spills, pruned comparators!).
            for (; t < n; t += W) partial_merge_one<A, B, First, Count>(in_a, in_b, out, t);
            return;
        }
        if constexpr (A + B <= 6) {
            for (; t + 4 * W <= n; t += 4 * W) {
                Sorted<A> a0, a1, a2, a3;
                Sorted<B> b0, b1, b2, b3;
                load<A>(a0.v, in_a, t);           load<B>(b0.v, in_b, t);
                load<A>(a1.v, in_a, t + W);       load<B>(b1.v, in_b, t + W);
                load<A>(a2.v, in_a, t + 2 * W);   load<B>(b2.v, in_b, t + 2 * W);
                load<A>(a3.v, in_a, t + 3 * W);   load<B>(b3.v, in_b, t + 3 * W);
                const auto r0 = Net::template merge<A, B>(a0, b0);
                const auto r1 = Net::template merge<A, B>(a1, b1);
                const auto r2 = Net::template merge<A, B>(a2, b2);
                const auto r3 = Net::template merge<A, B>(a3, b3);
                store<Count>(r0.v + First, out, t);
                store<Count>(r1.v + First, out, t + W);
                store<Count>(r2.v + First, out, t + 2 * W);
                store<Count>(r3.v + First, out, t + 3 * W);
            }
        }
        if constexpr (A + B <= 12) {
            for (; t + 2 * W <= n; t += 2 * W) {
                Sorted<A> a0, a1;
                Sorted<B> b0, b1;
                load<A>(a0.v, in_a, t);     load<B>(b0.v, in_b, t);
                load<A>(a1.v, in_a, t + W); load<B>(b1.v, in_b, t + W);
                const auto r0 = Net::template merge<A, B>(a0, b0);
                const auto r1 = Net::template merge<A, B>(a1, b1);
                store<Count>(r0.v + First, out, t);
                store<Count>(r1.v + First, out, t + W);
            }
        }
        for (; t < n; t += W) {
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
        T *const __restrict x = p[0], *const __restrict y = p[1], *const __restrict first = p[2], *const __restrict last = p[2 + Low * High];
        size_t t = 0;
        for (; t + 4 * W <= n; t += 4 * W) {
            for (size_t k = 0; k < 4; ++k) {
                const size_t o = t + k * W;
                const V a = L::load(x + o), b = L::load(y + o);
                if constexpr (Low) L::store(first + o, L::min(a, b));
                if constexpr (High) L::store(last + o, L::max(a, b));
            }
        }
        for (; t < n; t += W) {
            const V a = L::load(x + t), b = L::load(y + t);
            if constexpr (Low) L::store(first + t, L::min(a, b));
            if constexpr (High) L::store(last + t, L::max(a, b));
        }
    }
    template<int Pairs, int Singles>
    static SM_SIMD_INLINE V select_one(const Scattered<2 * Pairs + Singles>& in, size_t t) noexcept {
        constexpr int count = Pairs + Singles;
        V v[count];
        [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
            ((v[I] = L::max(L::load(in[2 * I] + t), L::load(in[2 * I + 1] + t))), ...);
        }(std::make_integer_sequence<int, Pairs>{});
        [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
            ((v[Pairs + I] = L::load(in[2 * Pairs + I] + t)), ...);
        }(std::make_integer_sequence<int, Singles>{});
        for (int left = count; left > 1; left = (left + 1) / 2) {
            for (int i = 0; i < left / 2; ++i) v[i] = L::min(v[2 * i], v[2 * i + 1]);
            if (left % 2) v[left / 2] = v[left - 1];
        }
        return v[0];
    }
    template<int Pairs, int Singles> static void select(T* const* p, size_t n) {
        constexpr int count = Pairs + Singles;
        const Scattered<2 * Pairs + Singles> in(p);
        T* const out = p[2 * Pairs + Singles];
        size_t t = 0;
        if constexpr (count <= 6) {
            for (; t + 4 * W <= n; t += 4 * W) {
                const V r0 = select_one<Pairs, Singles>(in, t);
                const V r1 = select_one<Pairs, Singles>(in, t + W);
                const V r2 = select_one<Pairs, Singles>(in, t + 2 * W);
                const V r3 = select_one<Pairs, Singles>(in, t + 3 * W);
                L::store(out + t, r0);
                L::store(out + t + W, r1);
                L::store(out + t + 2 * W, r2);
                L::store(out + t + 3 * W, r3);
            }
        }
        if constexpr (count <= 10) {
            for (; t + 2 * W <= n; t += 2 * W) {
                const V r0 = select_one<Pairs, Singles>(in, t);
                const V r1 = select_one<Pairs, Singles>(in, t + W);
                L::store(out + t, r0);
                L::store(out + t + W, r1);
            }
        }
        for (; t < n; t += W) L::store(out + t, select_one<Pairs, Singles>(in, t));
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
        // Use compact 576B register stride for register-heavy programs (>48 regs) so all registers stay L1D-resident.
        constexpr size_t vector = simd::Lanes<T>::count;
        const bool compact = program.registers > 48 &&
                             (static_cast<size_t>(program.reach) + 17 * vector) * sizeof(T) <= compact_register_bytes;
        reg_bytes_ = compact ? compact_register_bytes : register_bytes;
        const size_t room = (reg_bytes_ / sizeof(T) - static_cast<size_t>(program.reach)) / vector - 1;
        const size_t cached = (size_t{88} << 10) / (16 * static_cast<size_t>(std::max(program.registers, 1)));
        tiles_ = std::min(room, std::max<size_t>(cached, 16)) * vector;
        memory_.reserve(reg_bytes_ * static_cast<size_t>(program.registers));
        for (size_t i = 0; i < program.operands.size(); ++i) {
            const Operand& x = program.operands[i];
            if (x.value < 0) inputs_.push_back(static_cast<uint32_t>(i));
            else pointers_[i] = locate(x);
        }
        for (const Instruction& step : program.code)
            steps_.push_back(compact ? Steps<T, compact_register_bytes>::find(step)
                                     : Steps<T, register_bytes>::find(step));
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
        return reinterpret_cast<T*>(memory_.get() + reg_bytes_ * static_cast<size_t>(x.value)) + x.shift;
    }
    const Program& program_;
    std::vector<T*> pointers_;
    std::vector<uint32_t> inputs_;
    std::vector<Step<T>> steps_;
    cpu::LaneArray<char> memory_;
    const T* const* sources_ = nullptr;
    size_t reg_bytes_ = register_bytes;
    size_t tiles_ = 0;
};

} // namespace sm::detail::ndimage::network
