// The passes of the streamed FFT engine for strict precision: the arithmetic
// of the older engine (fft_kernels.metal), operation for operation, in fewer
// and quicker passes (fft_pass.h, "Exact passes").
//
// A pass of the older engine transforms one factor of a length in Stockham's
// stages, one butterfly per thread and stage with a trip through threadgroup
// memory in between, and ends with the twiddle factors to the next factor.
// What a butterfly computes does not depend on where its points lie. So a
// pass here makes one or several older passes in a row on the layout of
// fft_layout.h, and its threads take 8 or 16 points through two stages at a
// time. The codelets and the roots of unity are the older engine's own, and
// every product is formed from the same factors in the same order.
//
// Lengths are powers of two. For others the bits of a root would depend on the
// compiler: get_twiddle divides by the length, and by a number that is known
// when the pipeline is built it does so with a multiplication, which rounds
// differently, except by a power of two. The same goes for the tables: only
// for a power of two is a root the same for every way to write k / p.
#include "fft_layout.h"
#include "fft_twiddle.h"

// The vendored sources are not ours to tidy: keep their warnings out of the build.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wall"
#pragma clang diagnostic ignored "-Wextra"
#include "mlx/backend/metal/kernels/fft/radix.h"
#pragma clang diagnostic pop

constant uint fc_g1 [[function_constant(0)]];
constant uint fc_g2 [[function_constant(1)]];
constant uint fc_g3 [[function_constant(2)]];
constant uint fc_g4 [[function_constant(3)]];
constant uint fc_prior [[function_constant(10)]];

constant uint Q1 = SM_FFT_GROUP_POINTS(fc_g1);
constant uint Q2 = SM_FFT_GROUP_POINTS(fc_g2);
constant uint Q3 = SM_FFT_GROUP_POINTS(fc_g3);
constant uint Q4 = SM_FFT_GROUP_POINTS(fc_g4);
constant uint S = Q1 * Q2 * Q3 * Q4;
constant bool by_length = (fc_flags & SM_FFT_PASS_DIVIDE) != 0u;
constant bool pair_spectrum = fc_out == SM_FFT_OUT_SPECTRUM_PAIR;

// Points are counted from the start of the older pass that is under way when
// the pass begins. Those that whole older passes have transformed before
// groups 2, 3, 4:
#define SM_CUT_AFTER(before, cut, g)                                           \
  (SM_FFT_CUT_SECOND(g) != 0u ? (before) * SM_FFT_GROUP_POINTS(g)               \
                              : SM_FFT_CUT_FIRST(g) != 0u ? (before) * ((g) & 15u) : (cut))
constant uint cut_2 = SM_CUT_AFTER(fc_prior, 1u, fc_g1);
constant uint cut_3 = SM_CUT_AFTER(fc_prior * Q1, cut_2, fc_g2);
constant uint cut_4 = SM_CUT_AFTER(fc_prior * Q1 * Q2, cut_3, fc_g3);

typedef const device float2* Roots;

template <uint Q> struct Radix { // Q = 1 is never called
  static inline void run(thread float2*, thread float2*) {}
};
#define SM_RADIX(Q) \
  template <> struct Radix<Q> { static inline void run(thread float2* x, thread float2* y) { radix##Q(x, y); } };
SM_RADIX(2) SM_RADIX(4) SM_RADIX(8)
#undef SM_RADIX

// The twiddle factors of a stage that merges transforms of `length` points,
// for frequency k: one root, and its powers by repeated multiplication.
template <uint Q>
static inline void stage_roots(thread float2* w, uint k, uint length, Roots roots) {
  w[1] = roots[Q * length + k];
#pragma clang loop unroll(full)
  for (uint r = 2; r < Q; ++r) w[r] = complex_mul(w[r - 1u], w[1]);
}
static inline float2 cut_root(uint kind, uint e, uint period, float inverse, Roots roots) {
  const bool strided = (kind & SM_FFT_CUT_STRIDED) != 0u;
  if ((kind & SM_FFT_CUT_TABLE) != 0u) return roots[(strided ? 2u * SM_FFT_ROOTS : 0u) + period + e];
  return strided ? sm_fft_twiddle(e, period, inverse) : get_twiddle(int(e), int(period));
}

// Where a register group stands in the pass, and one of its butterflies in it.
struct Stage {
  uint group;        // SM_FFT_GROUP
  uint before, cut;  // points transformed before it, and by whole older passes among them
};
struct Butterfly {
  uint done;         // the frequency of the points before
  uint rest, place;  // the points after it in the pass: how many, and which
  uint after;        // the axis' points after the pass, as in the form `point`
};

// Point (i, j) of the group, v[i B + j], becomes frequency (t, s), v[t + A s].
template <uint A, uint B>
static inline void transform(thread float2* v, Stage stage, Butterfly at, constant MSFFTPassParams& p, Roots roots) {
  constexpr uint Q = A * B;
  const uint cut_a = SM_FFT_CUT_FIRST(stage.group), cut_b = SM_FFT_CUT_SECOND(stage.group);
  uint cut = stage.cut;
  float2 u[Q], x[Q], y[Q], w[Q];
  {
    const uint length = stage.before / cut;
    if (length > 1u) stage_roots<A>(w, at.done / cut, length, roots);
#pragma clang loop unroll(full)
    for (uint j = 0; j < B; ++j) {
#pragma clang loop unroll(full)
      for (uint i = 0; i < A; ++i) x[i] = v[i * B + j];
      if (length > 1u) {
#pragma clang loop unroll(full)
        for (uint i = 1; i < A; ++i) x[i] = complex_mul(x[i], w[i]);
      }
      Radix<A>::run(x, y);
#pragma clang loop unroll(full)
      for (uint t = 0; t < A; ++t) u[t + A * j] = y[t];
    }
  }
  if (cut_a != 0u) {
    const uint period = p.period / cut;
    const float inverse = 1.0f / float(period);
#pragma clang loop unroll(full)
    for (uint j = 0; j < B; ++j) {
      const uint m = (j * at.rest + at.place) * p.after + at.after;
#pragma clang loop unroll(full)
      for (uint t = 0; t < A; ++t) {
        const uint k = (at.done + stage.before * t) / cut + p.zero; // a root the compiler evaluated would have other bits
        u[t + A * j] = complex_mul(u[t + A * j], cut_root(cut_a, k * m, period, inverse, roots));
      }
    }
    cut = stage.before * A;
  }
  if (B > 1u) {
    const uint length = stage.before * A / cut;
#pragma clang loop unroll(full)
    for (uint t = 0; t < A; ++t) {
#pragma clang loop unroll(full)
      for (uint j = 0; j < B; ++j) x[j] = u[t + A * j];
      if (length > 1u) {
        stage_roots<B>(w, (at.done + stage.before * t) / cut, length, roots);
#pragma clang loop unroll(full)
        for (uint j = 1; j < B; ++j) x[j] = complex_mul(x[j], w[j]);
      }
      Radix<B>::run(x, y);
#pragma clang loop unroll(full)
      for (uint s = 0; s < B; ++s) u[t + A * s] = y[s];
    }
  }
  if (cut_b != 0u) {
    const uint period = p.period / cut, m = at.place * p.after + at.after;
    const float inverse = 1.0f / float(period);
#pragma clang loop unroll(full)
    for (uint r = 0; r < Q; ++r) {
      const uint k = (at.done + stage.before * r) / cut + p.zero;
      u[r] = complex_mul(u[r], cut_root(cut_b, k * m, period, inverse, roots));
    }
  }
#pragma clang loop unroll(full)
  for (uint r = 0; r < Q; ++r) v[r] = u[r];
}

// ---------------------------------------------------------------------------
// Loads. Element 0 of the row or column lies at `at`; s counts its points.
static inline float2 load_point(Source in, uint at, uint s, uint key, constant MSFFTPassParams& p) {
  const float2 conj = float2(1.0f, -1.0f), plus_i = float2(0.0f, 1.0f);
  const SM_FFT_DEVICE float* reals = (const SM_FFT_DEVICE float*)in;
  if (fc_in == SM_FFT_IN_REAL) return float2(reals[2u * at + key + s * p.in_step], 0.0f);
  if (fc_in == SM_FFT_IN_REAL_PAIR) return float2(reals[2u * at + s], reals[2u * (at + p.pair_in) + s]);
  if (fc_in == SM_FFT_IN_SPECTRUM) {
    // The conjugate of a Hermitian spectrum, from its first half.
    const uint k = key + s * p.key_step;
    const bool stored = k <= p.half_points;
    const uint i = stored ? k : 2u * p.half_points - k;
    float2 value = in[at + i + ((max(i, 1u) - 1u) >> ctz(p.key_step)) * p.in_gap];
    if (i == 0u || i == p.half_points) value.y = 0.0f;
    return stored ? value * conj : value;
  }
  if (fc_in == SM_FFT_IN_SPECTRUM_PAIR) {
    // conj(X + i Y) of two Hermitian spectra.
    const bool stored = s <= p.half_points;
    const uint i = stored ? s : 2u * p.half_points - s;
    float2 x = in[at + i], y = in[at + p.pair_in + i];
    if (i == 0u || i == p.half_points) {
      x = float2(x.x, 0.0f);
      y = float2(y.x, 0.0f);
    }
    float2 value = stored ? x + complex_mul(y, plus_i) : x * conj + complex_mul(y * conj, plus_i);
    value.y = -value.y;
    return value;
  }
  float2 value = in[at + s * p.in_step];
  if (conj_in) value.y = -value.y;
  return value;
}

// Stores frequencies k0 + r step of a column.
template <uint Q>
static inline void store_outputs(thread float2* v, Column c, uint k0, uint step, thread const Group& g, Target out,
                                 constant MSFFTPassParams& p) {
  if (!live(g, c, p)) return;
  const uint at = at_column(g.out, p.out, c), key = at_column(g.mirror, p.mirror, c);
  const bool scaled = p.scale != 1.0f;
  SM_FFT_DEVICE float* reals = (SM_FFT_DEVICE float*)out;
#pragma clang loop unroll(full)
  for (uint r = 0; r < Q; ++r) {
    const uint k = k0 + r * step;
    float2 value = v[r];
    if (fc_out == SM_FFT_OUT_REAL_PAIR) {
      value = float2(value.x / float(p.length), value.y / float(-p.length));
      if (scaled) value *= p.scale;
      reals[2u * at + k] = value.x;
      reals[2u * (at + p.pair_out) + k] = value.y;
      continue;
    }
    if (conj_out) value.y = -value.y;
    if (by_length) value = value / float(p.length);
    if (scaled) value *= p.scale;
    if (fc_out == SM_FFT_OUT_REAL) {
      reals[2u * at + key + k * p.out_step] = value.x;
    } else if (fc_out != SM_FFT_OUT_HALF || key + k * p.out_step <= p.half_points) {
      out[at + k * p.out_step] = value;
    }
  }
}

// ---------------------------------------------------------------------------
// The register groups. Points and frequencies are numbered as in
// fft_pass.metal: point [n1][n2][n3][n4] of a column, a digit per group,
// becomes frequency k1 + Q1 (k2 + Q2 (k3 + Q3 k4)) at place [k1][k2][k3][k4].

// The place the first digits of a frequency below Q1 Q2 Q3 select.
static inline uint reversed(uint k) {
  const uint k1 = k % Q1, high = k / Q1;
  return (k1 * Q2 + high % Q2) * Q3 + high / Q2;
}

template <uint A, uint B>
static inline void first_group(uint t, thread const Group& g, Source in, Target out, threadgroup float2* shared,
                               constant MSFFTPassParams& p, Roots roots) {
  constexpr uint Q = A * B;
  const uint rest = S / Q;
  for (uint u = t; u < W * rest; u += fc_threads) {
    const uint place = by_rows ? u % rest : u / W;
    const Column c = column_of(by_rows ? u / rest : u % W, in_b_first);
    const bool present = live(g, c, p);
    const uint at = at_column(g.in, p.in, c), key = at_column(g.point, p.point, c);
    float2 v[Q];
#pragma clang loop unroll(full)
    for (uint r = 0; r < Q; ++r) v[r] = present ? load_point(in, at, place + r * rest, key, p) : float2(0.0f);
    transform<A, B>(v, {fc_g1, fc_prior, 1u}, {at_column(g.prior, p.prior, c), rest, place, key}, p, roots);
    if (S == Q && !pair_spectrum) {
      store_outputs<Q>(v, c, 0u, 1u, g, out, p);
    } else {
#pragma clang loop unroll(full)
      for (uint r = 0; r < Q; ++r) shared[place_of(c.slot, r * rest + place, S)] = v[r];
    }
  }
}

// A group between the first and the last, in place. `earlier` is the size of
// the second group for the third one, which finds [k1][k2] before it.
template <uint A, uint B>
static inline void middle_group(uint t, thread const Group& g, Stage stage, uint earlier, threadgroup float2* shared,
                                constant MSFFTPassParams& p, Roots roots) {
  constexpr uint Q = A * B;
  const uint length = S * fc_prior / stage.before, rest = length / Q, per_column = S / Q;
  for (uint u = t; u < W * per_column; u += fc_threads) {
    const uint slot = by_rows ? u / per_column : u % W, i = by_rows ? u % per_column : u / W;
    const uint place = i % rest, block = i / rest, first = block * length + place;
    const uint done = block / earlier + Q1 * (block % earlier);
    const Column c = column_of(slot, false);
    float2 v[Q];
#pragma clang loop unroll(full)
    for (uint r = 0; r < Q; ++r) v[r] = shared[place_of(slot, first + r * rest, S)];
    transform<A, B>(v, stage, {at_column(g.prior, p.prior, c) + fc_prior * done, rest, place, at_column(g.point, p.point, c)}, p,
                    roots);
#pragma clang loop unroll(full)
    for (uint r = 0; r < Q; ++r) shared[place_of(slot, first + r * rest, S)] = v[r];
  }
}

// The last group, stored to the device in natural order.
template <uint A, uint B>
static inline void last_group(uint t, thread const Group& g, Target out, threadgroup float2* shared,
                              constant MSFFTPassParams& p, Roots roots) {
  constexpr uint Q = A * B;
  const uint done = S / Q;
  for (uint u = t; u < W * done; u += fc_threads) {
    const uint k0 = by_rows ? u % done : u / W;
    const Column c = column_of(by_rows ? u / done : u % W, false);
    const uint first = reversed(k0) * Q;
    float2 v[Q];
#pragma clang loop unroll(full)
    for (uint r = 0; r < Q; ++r) v[r] = shared[place_of(c.slot, first + r, S)];
    transform<A, B>(v, {fc_g4, fc_prior * done, cut_4},
                    {at_column(g.prior, p.prior, c) + fc_prior * k0, 1u, 0u, at_column(g.point, p.point, c)}, p, roots);
    if (pair_spectrum) {
#pragma clang loop unroll(full)
      for (uint r = 0; r < Q; ++r) shared[place_of(c.slot, first + r, S)] = v[r];
    } else {
      store_outputs<Q>(v, c, k0, done, g, out, p);
    }
  }
}

// Two real rows were transformed as the real and the imaginary part of one.
static inline void split_pairs(uint t, thread const Group& g, Target out, threadgroup float2* shared,
                               constant MSFFTPassParams& p) {
  const uint last = S == Q1 ? S : Q4, done = S / last, count = S / 2u + 1u;
  const bool scaled = p.scale != 1.0f;
  const float2 conj = float2(1.0f, -1.0f), minus_i = float2(0.0f, -1.0f);
  for (uint u = t; u < W * count; u += fc_threads) {
    const uint k = by_rows ? u % count : u / W;
    const Column c = column_of(by_rows ? u / count : u % W, false);
    if (!live(g, c, p)) continue;
    const float2 z = shared[place_of(c.slot, reversed(k % done) * last + k / done, S)];
    float2 x, y;
    if (k == 0u) {
      x = float2(z.x, 0.0f);
      y = float2(z.y, 0.0f);
    } else {
      const float2 other = shared[place_of(c.slot, reversed((S - k) % done) * last + (S - k) / done, S)] * conj;
      x = (z + other) / 2.0f;
      y = complex_mul((z - other) / 2.0f, minus_i);
    }
    if (scaled) {
      x *= p.scale;
      y *= p.scale;
    }
    const uint at = at_column(g.out, p.out, c) + k;
    out[at] = x;
    out[at + p.pair_out] = y;
  }
}

// The groups there is code for (exact_groups in stream_plan.cpp).
#define SM_GROUPS(X) X(2, 1) X(4, 1) X(8, 1) X(2, 4) X(4, 2) X(4, 4) X(2, 8) X(8, 2)

template <uint Elements>
[[kernel]] void sm_fft_exact(Source in [[buffer(0)]], Target out [[buffer(1)]],
                             constant MSFFTPassParams& p [[buffer(2)]], Roots roots [[buffer(3)]],
                             uint3 group [[threadgroup_position_in_grid]],
                             uint t [[thread_index_in_threadgroup]]) {
  threadgroup float2 shared[Elements];
  const Group g = group_of(group, p);
  switch (fc_g1 & 255u) {
#define SM_FIRST(A, B) case A | B << 4: first_group<A, B>(t, g, in, out, shared, p, roots); break;
    SM_GROUPS(SM_FIRST)
#undef SM_FIRST
    default: break;
  }
#define SM_MIDDLE(A, B) case A | B << 4: middle_group<A, B>(t, g, stage, earlier, shared, p, roots); break;
  if (Q2 > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const Stage stage = {fc_g2, fc_prior * Q1, cut_2};
    const uint earlier = 1u;
    switch (fc_g2 & 255u) {
      SM_GROUPS(SM_MIDDLE)
      default: break;
    }
  }
  if (Q3 > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const Stage stage = {fc_g3, fc_prior * Q1 * Q2, cut_3};
    const uint earlier = Q2;
    switch (fc_g3 & 255u) {
      SM_GROUPS(SM_MIDDLE)
      default: break;
    }
  }
#undef SM_MIDDLE
  if (Q4 > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    switch (fc_g4 & 255u) {
#define SM_LAST(A, B) case A | B << 4: last_group<A, B>(t, g, out, shared, p, roots); break;
      SM_GROUPS(SM_LAST)
#undef SM_LAST
      default: break;
    }
  }
  if (pair_spectrum) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    split_pairs(t, g, out, shared, p);
  }
}
#define SM_FFT_EXACT(elements) \
  template [[host_name(SM_FFT_NAME("exact_" #elements))]] [[kernel]] decltype(sm_fft_exact<elements>) sm_fft_exact<elements>;
SM_FFT_EXACT(256)
SM_FFT_EXACT(1024)
SM_FFT_EXACT(2048)
SM_FFT_EXACT(4096)

// Single-group exact pass (Q2 == Q3 == Q4 == 1, !pair_spectrum): ZERO threadgroup memory!
template <uint A, uint B>
static inline void first_group_direct(uint t, thread const Group& g, Source in, Target out,
                                      constant MSFFTPassParams& p, Roots roots) {
  constexpr uint Q = A * B;
  for (uint u = t; u < W; u += fc_threads) {
    const Column c = column_of(u, in_b_first);
    const bool present = live(g, c, p);
    const uint at = at_column(g.in, p.in, c), key = at_column(g.point, p.point, c);
    float2 v[Q];
#pragma clang loop unroll(full)
    for (uint r = 0; r < Q; ++r) v[r] = present ? load_point(in, at, r, key, p) : float2(0.0f);
    transform<A, B>(v, {fc_g1, fc_prior, 1u}, {at_column(g.prior, p.prior, c), 1u, 0u, key}, p, roots);
    store_outputs<Q>(v, c, 0u, 1u, g, out, p);
  }
}

[[kernel]] void sm_fft_exact_0(Source in [[buffer(0)]], Target out [[buffer(1)]],
                               constant MSFFTPassParams& p [[buffer(2)]], Roots roots [[buffer(3)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint t [[thread_index_in_threadgroup]]) {
  const Group g = group_of(group, p);
  switch (fc_g1 & 255u) {
#define SM_DIRECT(A, B) case A | B << 4: first_group_direct<A, B>(t, g, in, out, p, roots); break;
    SM_GROUPS(SM_DIRECT)
#undef SM_DIRECT
    default: break;
  }
}

#ifndef SM_FFT_SHARED
[[kernel]] void sm_fft_exact_roots(device float2* roots [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  if (i == 0u || i >= 2u * SM_FFT_ROOTS) return;
  const uint period = 1u << (31u - clz(i)), k = i - period;
  roots[i] = get_twiddle(int(k), int(period));
  roots[2u * SM_FFT_ROOTS + i] = sm_fft_twiddle(k, period, 1.0f / float(period));
}
#endif
