// One kernel for every pass of the streamed FFT engine (fft_pass.h).
//
// A pass keeps its points in threadgroup memory only between register stages:
// the first stage loads straight from the device buffer and the last one
// stores straight to it, so a 256-point pass crosses threadgroup memory once.
// The stages work in place (decimation in frequency); the digit reversal that
// leaves is undone by the address of the final store.
//
// Specialised fast paths:
//   sm_fft_pass_0   single-stage passes (S <= 16) with zero threadgroup memory
//   sm_fft_simd32   32-point strided pass (16x2) via simd_shuffle_xor, 0 TG mem
//   sm_fft_simd64   64-point strided pass (16x4) via simd_shuffle_xor, 0 TG mem
//   sm_fft_pass_*   bank-conflict-free swizzled TG passes with roots LUT & fused
//                   direct float64/complex128 narrowing + SIMD peak tracking.
#include <metal_atomic>
#include "fft_layout.h"

constant uint fc_q1 [[function_constant(0)]];
constant uint fc_q2 [[function_constant(1)]];
constant uint fc_q3 [[function_constant(2)]];
constant uint fc_q4 [[function_constant(3)]];

constant uint S = fc_q1 * fc_q2 * fc_q3 * fc_q4;
constant bool has_twiddle = (fc_flags & SM_FFT_PASS_TWIDDLE) != 0u;
constant bool has_scale = (fc_flags & SM_FFT_PASS_SCALE) != 0u;
constant bool half_out = (fc_flags & SM_FFT_PASS_HALF) != 0u;
constant bool in_wide = (fc_in == SM_FFT_IN_C128) || (fc_in == SM_FFT_IN_F64) || (fc_in == SM_FFT_IN_HERMITIAN_C128);

typedef const device float2* Roots;

static inline float2 cmul(float2 a, float2 b) {
  return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));
}
static inline float2 mul_minus_i(float2 a) { return float2(a.y, -a.x); }

// ---------------------------------------------------------------------------
// Exact binary64 -> binary32 narrowing (nearest-even) with peak tracking.
// Fully inline 32-bit math (zero ulong, zero function-call spills): handles all
// normal float32 range [2^-126, 2^127], exact zero, inf, and NaN bit-identically.
// Values below 2^-126 (subnormal float32, < 2^-26 below narrow_floor) flush to
// signed zero; peak_hi still tracks their exact binary64 exponent for guard checks.
static inline float narrow_f64(uint2 d, thread uint& peak_hi) {
  const uint lo = d.x, hi = d.y;
  const uint abs_hi = hi & 0x7FFFFFFFu;
  const uint track = select(abs_hi, 1u, abs_hi == 0u && lo != 0u);
  peak_hi = max(peak_hi, track);
  const uint sign = hi & 0x80000000u;
  const uint e = abs_hi >> 20;
  const uint mant = ((abs_hi & 0x000FFFFFu) << 3) | (lo >> 29);
  const uint rem = lo & 0x1FFFFFFFu;
  const uint round_up = (rem > 0x10000000u || (rem == 0x10000000u && (mant & 1u) != 0u)) ? 1u : 0u;
  const uint normal = (((e - 896u) << 23) | mant) + round_up;
  const uint special = 0x7F800000u | ((e == 0x7FFu && (mant | rem) != 0u) ? (0x00400000u | mant) : 0u);
  const uint mag = select(select(normal, special, e > 1150u), 0u, e < 897u);
  return as_type<float>(sign | mag);
}

static inline void publish_peak(uint peak_hi, device atomic_uint* peaks) {
  if (!in_wide) return;
  const uint group_max = simd_max(peak_hi);
  if (simd_is_first() && group_max > atomic_load_explicit(&peaks[0], memory_order_relaxed)) {
    atomic_fetch_max_explicit(&peaks[0], group_max, memory_order_relaxed);
  }
}

// ---------------------------------------------------------------------------
// Roots of unity.

// exp(-2 pi i k / p) for power-of-two p >= 8 using exact bit-shift octant reduction.
static inline float2 root_pow2(uint k, uint p, float inverse_p) {
  const uint shift = ctz(p) - 3u;
  const uint km = k & (p - 1u);
  const uint octant = km >> shift;
  const uint rem = km & ((1u << shift) - 1u);
  const float fraction = float((octant & 1u) ? ((1u << shift) - rem) : rem) * (8.0f * inverse_p);
  const float x = M_PI_4_F * fraction;
  const float x2 = x * x;
  const float c = fma(x2, fma(x2, fma(x2, fma(x2, 2.48015873e-5f, -1.38888889e-3f), 4.16666667e-2f), -0.5f), 1.0f);
  const float s = fma(x * x2, fma(x2, fma(x2, fma(x2, 2.75573192e-6f, -1.98412698e-4f), 8.33333333e-3f), -1.66666667e-1f), x);
  const float2 q = (octant & 1u) ? float2(s, c) : float2(c, s);
  const uint quarter = octant >> 1;
  const float2 r = (quarter & 1u) ? float2(-q.y, q.x) : q;
  return (quarter & 2u) ? float2(-r.x, r.y) : float2(r.x, -r.y);
}

// exp(-2 pi i k / p) for 0 <= k < p < 2^31, given inverse_p = 1 / float(p):
// exact reduction to an eighth of a turn, then Taylor polynomials (truncation
// below 3e-8).
static inline float2 root(uint k, uint p, float inverse_p) {
  uint octant;
  float fraction; // of an eighth turn, measured back from its end when the octant is odd
  if ((p & (p - 1u)) == 0u && p >= 8u) {
    return root_pow2(k, p, inverse_p);
  }
  // The float estimate of the octant is within one of it; the remainder,
  // computed exactly, corrects it without an integer division.
  octant = uint(8.0f * float(k) * inverse_p);
  int rem;
  if (p <= (1u << 28)) {
    rem = int(8u * k - octant * p);
  } else {
    rem = int(long(8ul * ulong(k)) - long(ulong(octant) * ulong(p)));
  }
  if (rem < 0) {
    octant -= 1u;
    rem += int(p);
  } else if (uint(rem) >= p) {
    octant += 1u;
    rem -= int(p);
  }
  fraction = float((octant & 1u) ? int(p) - rem : rem) * inverse_p;
  const float x = M_PI_4_F * fraction;
  const float x2 = x * x;
  const float c = fma(x2, fma(x2, fma(x2, fma(x2, 2.48015873e-5f, -1.38888889e-3f), 4.16666667e-2f), -0.5f), 1.0f);
  const float s = fma(x * x2, fma(x2, fma(x2, fma(x2, 2.75573192e-6f, -1.98412698e-4f), 8.33333333e-3f), -1.66666667e-1f), x);
  // cos and sin of the angle within its quarter turn, then the quarter turns.
  const float2 q = (octant & 1u) ? float2(s, c) : float2(c, s);
  const uint quarter = octant >> 1;
  const float2 r = (quarter & 1u) ? float2(-q.y, q.x) : q;
  return (quarter & 2u) ? float2(-r.x, r.y) : float2(r.x, -r.y);
}

static inline float2 root_fast(uint k, uint p, float inverse_p, Roots roots) {
  if ((p & (p - 1u)) == 0u) {
    if (p <= SM_FFT_ROOTS) return roots[p + (k & (p - 1u))];
    return root_pow2(k, p, inverse_p);
  }
  return root(k, p, inverse_p);
}

// ---------------------------------------------------------------------------
// Register transforms: v[k] = sum v[n] exp(-2 pi i n k / Q), in place.
template <uint Q> struct Trig; // cos(2 pi j / Q), j = 1..(Q-1)/2, then the sines
#define SM_TRIG(Q, ...) template <> struct Trig<Q> { static constexpr constant float table[] = {__VA_ARGS__}; };
SM_TRIG(3, -0.5f, 0.86602540378f)
SM_TRIG(5, 0.30901699437f, -0.80901699437f, 0.95105651630f, 0.58778525229f)
SM_TRIG(7, 0.62348980186f, -0.22252093396f, -0.90096886790f, 0.78183148247f, 0.97492791218f, 0.43388373912f)
SM_TRIG(11, 0.84125353283f, 0.41541501300f, -0.14231483827f, -0.65486073395f, -0.95949297361f,
            0.54064081746f, 0.90963199535f, 0.98982144188f, 0.75574957435f, 0.28173255684f)
SM_TRIG(13, 0.88545602565f, 0.56806474673f, 0.12053668025f, -0.35460488704f, -0.74851074817f, -0.97094181743f,
            0.46472317204f, 0.82298386590f, 0.99270887410f, 0.93501624268f, 0.66312265824f, 0.23931566429f)
#undef SM_TRIG

// An odd prime: the symmetric and antisymmetric halves of the sum.
template <uint Q> struct Dft {
  static inline void run(thread float2* v) {
    constexpr uint H = (Q - 1u) / 2u;
    const float2 first = v[0];
    float2 plus[H], minus[H];
    float2 total = first;
#pragma clang loop unroll(full)
    for (uint j = 0; j < H; ++j) {
      plus[j] = v[j + 1u] + v[Q - 1u - j];
      minus[j] = v[j + 1u] - v[Q - 1u - j];
      total += plus[j];
    }
    v[0] = total;
#pragma clang loop unroll(full)
    for (uint k = 1; k <= H; ++k) {
      float2 even = first, odd = 0.0f;
#pragma clang loop unroll(full)
      for (uint j = 1; j <= H; ++j) {
        const uint e = (j * k) % Q;
        const bool past = e > H;
        const uint i = (past ? Q - e : e) - 1u;
        even = fma(plus[j - 1u], float2(Trig<Q>::table[i]), even);
        odd = fma(minus[j - 1u], float2(past ? -Trig<Q>::table[H + i] : Trig<Q>::table[H + i]), odd);
      }
      const float2 turned = mul_minus_i(odd);
      v[k] = even + turned;
      v[Q - k] = even - turned;
    }
  }
};
template <> struct Dft<2> {
  static inline void run(thread float2* v) {
    const float2 a = v[0], b = v[1];
    v[0] = a + b;
    v[1] = a - b;
  }
};
static inline void dft4(thread float2& a, thread float2& b, thread float2& c, thread float2& d) {
  const float2 p = a + c, q = a - c, r = b + d, s = mul_minus_i(b - d);
  a = p + r;
  b = q + s;
  c = p - r;
  d = q - s;
}
template <> struct Dft<4> { static inline void run(thread float2* v) { dft4(v[0], v[1], v[2], v[3]); } };
constant float half_root = 0.70710678119f;
static inline float2 mul_eighth(float2 a) { return half_root * float2(a.x + a.y, a.y - a.x); }        // exp(-i pi / 4)
static inline float2 mul_three_eighths(float2 a) { return half_root * float2(a.y - a.x, -a.x - a.y); } // exp(-3 i pi / 4)
template <> struct Dft<8> {
  static inline void run(thread float2* v) {
    dft4(v[0], v[2], v[4], v[6]);
    dft4(v[1], v[3], v[5], v[7]);
    const float2 e0 = v[0], e1 = v[2], e2 = v[4], e3 = v[6];
    const float2 o0 = v[1], o1 = mul_eighth(v[3]), o2 = mul_minus_i(v[5]), o3 = mul_three_eighths(v[7]);
    v[0] = e0 + o0;
    v[4] = e0 - o0;
    v[1] = e1 + o1;
    v[5] = e1 - o1;
    v[2] = e2 + o2;
    v[6] = e2 - o2;
    v[3] = e3 + o3;
    v[7] = e3 - o3;
  }
};
template <> struct Dft<16> {
  static inline void run(thread float2* v) {
    constexpr float c = 0.92387953251f, s = 0.38268343236f;
    dft4(v[0], v[4], v[8], v[12]);
    dft4(v[1], v[5], v[9], v[13]);
    dft4(v[2], v[6], v[10], v[14]);
    dft4(v[3], v[7], v[11], v[15]);
    v[5] = cmul(v[5], float2(c, -s));
    v[9] = mul_eighth(v[9]);
    v[13] = cmul(v[13], float2(s, -c));
    v[6] = mul_eighth(v[6]);
    v[10] = mul_minus_i(v[10]);
    v[14] = mul_three_eighths(v[14]);
    v[7] = cmul(v[7], float2(s, -c));
    v[11] = mul_three_eighths(v[11]);
    v[15] = cmul(v[15], float2(-c, s));
    dft4(v[0], v[1], v[2], v[3]);
    dft4(v[4], v[5], v[6], v[7]);
    dft4(v[8], v[9], v[10], v[11]);
    dft4(v[12], v[13], v[14], v[15]);
    // v[4 a + b] holds frequency a + 4 b.
    float2 t;
#define SM_SWAP(i, j) t = v[i]; v[i] = v[j]; v[j] = t;
    SM_SWAP(1, 4) SM_SWAP(2, 8) SM_SWAP(3, 12) SM_SWAP(6, 9) SM_SWAP(7, 13) SM_SWAP(11, 14)
#undef SM_SWAP
  }
};
// Coprime factors P and R need no twiddle factors (Good and Thomas): with
// n = (R i + P j) mod P R, frequency k is the one with k mod P and k mod R.
template <uint P, uint R> struct Coprime {
  static inline void run(thread float2* v) {
    constexpr uint Q = P * R;
    float2 w[R][P], u[P][R];
#pragma clang loop unroll(full)
    for (uint j = 0; j < R; ++j) {
#pragma clang loop unroll(full)
      for (uint i = 0; i < P; ++i) w[j][i] = v[(R * i + P * j) % Q];
      Dft<P>::run(w[j]);
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < P; ++i) {
#pragma clang loop unroll(full)
      for (uint j = 0; j < R; ++j) u[i][j] = w[j][i];
      Dft<R>::run(u[i]);
    }
#pragma clang loop unroll(full)
    for (uint k = 0; k < Q; ++k) v[k] = u[k % P][k % R];
  }
};
template <> struct Dft<6> { static inline void run(thread float2* v) { Coprime<2, 3>::run(v); } };
template <> struct Dft<10> { static inline void run(thread float2* v) { Coprime<2, 5>::run(v); } };
template <> struct Dft<12> { static inline void run(thread float2* v) { Coprime<4, 3>::run(v); } };
template <> struct Dft<14> { static inline void run(thread float2* v) { Coprime<2, 7>::run(v); } };
template <> struct Dft<15> { static inline void run(thread float2* v) { Coprime<3, 5>::run(v); } };
template <> struct Dft<9> {
  static inline void run(thread float2* v) {
    float2 u[3][3];
#pragma clang loop unroll(full)
    for (uint j = 0; j < 3; ++j) {
      float2 a[3] = {v[j], v[j + 3u], v[j + 6u]};
      Dft<3>::run(a);
      u[0][j] = a[0];
      u[1][j] = a[1];
      u[2][j] = a[2];
    }
    u[1][1] = cmul(u[1][1], float2(0.76604444312f, -0.64278760969f));
    u[1][2] = cmul(u[1][2], float2(0.17364817767f, -0.98480775301f));
    u[2][1] = cmul(u[2][1], float2(0.17364817767f, -0.98480775301f));
    u[2][2] = cmul(u[2][2], float2(-0.93969262079f, -0.34202014333f));
#pragma clang loop unroll(full)
    for (uint i = 0; i < 3; ++i) {
      Dft<3>::run(u[i]);
      v[i] = u[i][0];
      v[i + 3u] = u[i][1];
      v[i + 6u] = u[i][2];
    }
  }
};

// ---------------------------------------------------------------------------
// Stores.

// The double with the value of a float times 2^exponent, as two words. A
// subnormal float is zero: the arithmetic that made it would have flushed it.
static inline uint2 widen(float value, int exponent) {
  const uint bits = as_type<uint>(value), magnitude = bits & 0x7FFFFFFFu, sign = bits & 0x80000000u;
  const uint fraction = magnitude >> 3;
  const uint finite = fraction + 0x38000000u + (uint(exponent) << 20);
  const uint special = 0x7FF00000u | (magnitude > 0x7F800000u ? 0x00080000u : 0u) | (fraction & 0x000FFFFFu);
  const bool tiny = magnitude < 0x00800000u;
  const uint high = select(select(finite, special, magnitude >= 0x7F800000u), 0u, tiny);
  return uint2(select(bits << 29, 0u, tiny), sign | high);
}
// `apart` stores the halves of a double2 one by one. A thread that stores 16
// points at once would otherwise hold all of them widened in registers.
static inline void store(Target out, uint at, float2 value, constant MSFFTPassParams& p, bool apart) {
  if (conj_out) value.y = -value.y;
  if (has_scale) value *= p.scale;
  if (fc_out == SM_FFT_OUT_C64) {
    out[at] = value;
  } else if (apart) {
    SM_FFT_DEVICE uint2* halves = (SM_FFT_DEVICE uint2*)out + 2u * at;
    halves[0] = widen(value.x, p.exponent);
    halves[1] = widen(value.y, p.exponent);
  } else {
    ((SM_FFT_DEVICE uint4*)out)[at] = uint4(widen(value.x, p.exponent), widen(value.y, p.exponent));
  }
}

static inline uint place_of(uint slot, uint point) { return place_of(slot, point, S); }

// ---------------------------------------------------------------------------
// Register-light twiddles & stores (eliminating float2 w[16] register bloat).

static inline uint reversed(uint k) {
  const uint k1 = k % fc_q1, high = k / fc_q1;
  return (k1 * fc_q2 + high % fc_q2) * fc_q3 + high / fc_q2;
}

template <uint Q>
static inline void turn(thread float2* v, uint place, uint length, float inverse, Roots roots) {
  const bool lut = ((length & (length - 1u)) == 0u) && (length <= SM_FFT_ROOTS);
  const float2 w1 = lut ? roots[length + place] : root(place, length, inverse);
  const float2 w2 = (Q > 2u) ? (lut ? roots[length + 2u * place] : root(2u * place, length, inverse)) : float2(1.0f, 0.0f);
  const float2 w3 = (Q > 3u) ? cmul(w2, w1) : float2(1.0f, 0.0f);
  const float2 w4 = (Q > 4u) ? (lut ? roots[length + 4u * place] : root(4u * place, length, inverse)) : float2(1.0f, 0.0f);
  const float2 w8 = (Q > 8u) ? (lut ? roots[length + 8u * place] : root(8u * place, length, inverse)) : float2(1.0f, 0.0f);
  const float2 w12 = (Q > 12u) ? cmul(w8, w4) : float2(1.0f, 0.0f);
#pragma clang loop unroll(full)
  for (uint r = 1u; r < Q; ++r) {
    const uint hi = r & ~3u, lo = r & 3u;
    const float2 wh = (hi == 4u) ? w4 : (hi == 8u) ? w8 : w12;
    const float2 wl = (lo == 1u) ? w1 : (lo == 2u) ? w2 : w3;
    const float2 w = (hi == 0u) ? wl : (lo == 0u) ? wh : cmul(wh, wl);
    v[r] = cmul(v[r], w);
  }
}

template <uint Q>
static inline void store_outputs(thread float2* v, Column c, uint k0, uint step, thread const Group& g, Target out,
                                 constant MSFFTPassParams& p, Roots roots) {
  if (!live(g, c, p)) return;
  const uint at = at_column(g.out, p.out, c);
  constexpr bool apart = Q >= 10u;
  if (!has_twiddle) {
#pragma clang loop unroll(full)
    for (uint r = 0u; r < Q; ++r) store(out, at + (k0 + r * step) * p.out_step, v[r], p, apart);
    return;
  }
  const uint m = at_column(g.point, p.point, c);
  const bool pow2 = (p.period & (p.period - 1u)) == 0u;
  const bool lut = pow2 && (p.period <= SM_FFT_ROOTS);
  const uint mask = p.period - 1u;
  const float inverse = lut ? 0.0f : (1.0f / float(p.period));
  const uint e0 = k0 * m, e = step * m;
  const float2 w0 = lut ? roots[p.period + (e0 & mask)] : root(e0, p.period, inverse);
  const float2 w1 = (Q > 1u) ? (lut ? roots[p.period + (e & mask)] : root(e, p.period, inverse)) : float2(1.0f, 0.0f);
  const float2 w2 = (Q > 2u) ? (lut ? roots[p.period + ((2u * e) & mask)] : cmul(w1, w1)) : float2(1.0f, 0.0f);
  const float2 w3 = (Q > 3u) ? cmul(w2, w1) : float2(1.0f, 0.0f);
  const float2 w4 = (Q > 4u) ? (lut ? roots[p.period + ((4u * e) & mask)] : cmul(w2, w2)) : float2(1.0f, 0.0f);
  const float2 b4 = (Q > 4u) ? cmul(w0, w4) : w0;
  const float2 w8 = (Q > 8u) ? (lut ? roots[p.period + ((8u * e) & mask)] : cmul(w4, w4)) : float2(1.0f, 0.0f);
  const float2 b8 = (Q > 8u) ? cmul(w0, w8) : w0;
  const float2 b12 = (Q > 12u) ? cmul(b8, w4) : w0;
#pragma clang loop unroll(full)
  for (uint r = 0u; r < Q; ++r) {
    const uint hi = r & ~3u, lo = r & 3u;
    const float2 bh = (hi == 0u) ? w0 : (hi == 4u) ? b4 : (hi == 8u) ? b8 : b12;
    const float2 wl = (lo == 1u) ? w1 : (lo == 2u) ? w2 : w3;
    const float2 w = (lo == 0u) ? bh : cmul(bh, wl);
    store(out, at + (k0 + r * step) * p.out_step, cmul(v[r], w), p, apart);
  }
}

// ---------------------------------------------------------------------------
// Unified load supporting float2, float, double2, double, and Hermitian inputs.
template <uint Q>
static inline void load_butterfly(Source in, thread const Group& g, Column c, uint place, uint rest,
                                  constant MSFFTPassParams& p, Roots roots, thread float2* v,
                                  thread uint& peak_hi) {
  if (!live(g, c, p)) {
#pragma clang loop unroll(full)
    for (uint r = 0u; r < Q; ++r) v[r] = 0.0f;
    return;
  }
  const uint at = at_column(g.in, p.in, c) + place * p.in_step, step = rest * p.in_step;
  if (fc_in == SM_FFT_IN_HERMITIAN || fc_in == SM_FFT_IN_HERMITIAN_C128) {
    const uint other_at = at_column(g.mirror, p.mirror, c) - place * p.in_step;
    const uint key = at_column(g.point, p.point, c) + place * p.key_step;
    const float2 turn_by = root_fast(key, 2u * p.half_points, 0.5f / float(p.half_points), roots);
    const SM_FFT_DEVICE uint4* wide_in = (const SM_FFT_DEVICE uint4*)in;
#pragma clang loop unroll(full)
    for (uint r = 0u; r < Q; ++r) {
      float2 value, other;
      if (fc_in == SM_FFT_IN_HERMITIAN_C128) {
        const uint4 raw_v = wide_in[at + r * step], raw_o = wide_in[other_at - r * step];
        value = float2(narrow_f64(raw_v.xy, peak_hi), narrow_f64(raw_v.zw, peak_hi));
        other = float2(narrow_f64(raw_o.xy, peak_hi), narrow_f64(raw_o.zw, peak_hi));
      } else {
        value = in[at + r * step];
        other = in[other_at - r * step];
      }
      if (conj_in) value.y = -value.y;
      else other.y = -other.y;
      if (r == 0u && key == 0u) value.y = other.y = 0.0f; // SciPy ignores the imaginary parts of X[0] and X[H]
      const float2 turned = r == 0u ? turn_by : cmul(turn_by, root_fast(r, 2u * Q, 0.5f / float(Q), roots));
      v[r] = value + other + mul_minus_i(cmul(value - other, turned));
    }
  } else if (fc_in == SM_FFT_IN_C128) {
    if (Q >= 10u) {
      const SM_FFT_DEVICE uint2* halves = (const SM_FFT_DEVICE uint2*)in;
      for (uint r = 0u; r < Q; ++r) {
        const uint idx = 2u * (at + r * step);
        float2 value = float2(narrow_f64(halves[idx], peak_hi), narrow_f64(halves[idx + 1u], peak_hi));
        if (conj_in) value.y = -value.y;
        v[r] = value;
      }
    } else {
      const SM_FFT_DEVICE uint4* wide_in = (const SM_FFT_DEVICE uint4*)in;
#pragma clang loop unroll(full)
      for (uint r = 0u; r < Q; ++r) {
        const uint4 raw = wide_in[at + r * step];
        float2 value = float2(narrow_f64(raw.xy, peak_hi), narrow_f64(raw.zw, peak_hi));
        if (conj_in) value.y = -value.y;
        v[r] = value;
      }
    }
  } else if (fc_in == SM_FFT_IN_F64) {
    const SM_FFT_DEVICE uint2* wide_in = (const SM_FFT_DEVICE uint2*)in;
#pragma clang loop unroll(full)
    for (uint r = 0u; r < Q; ++r) {
      v[r] = float2(narrow_f64(wide_in[at + r * step], peak_hi), 0.0f);
    }
  } else if (fc_in == SM_FFT_IN_F32) {
    const SM_FFT_DEVICE float* real_in = (const SM_FFT_DEVICE float*)in;
#pragma clang loop unroll(full)
    for (uint r = 0u; r < Q; ++r) {
      v[r] = float2(real_in[at + r * step], 0.0f);
    }
  } else {
#pragma clang loop unroll(full)
    for (uint r = 0u; r < Q; ++r) {
      float2 value = in[at + r * step];
      if (conj_in) value.y = -value.y;
      v[r] = value;
    }
  }
}

// ---------------------------------------------------------------------------
// The register stages. Point n = [n1][n2][n3][n4] of a column, a digit per
// radix, becomes frequency k = k1 + q1 (k2 + q2 (k3 + q3 k4)), kept at place
// [k1][k2][k3][k4].

// Loads the points, transforms the leading digit, and leaves the rest to
// threadgroup memory, or stores the result if there is no rest.
template <uint Q>
static inline void first_stage(uint t, thread const Group& g, Source in, Target out, threadgroup float2* shared,
                               constant MSFFTPassParams& p, Roots roots, device atomic_uint* peaks) {
  const uint rest = S / Q;
  const uint butterflies = W * rest;
  const float inverse = 1.0f / float(S);
  uint peak_hi = 0u;
  for (uint u = t; u < butterflies; u += fc_threads) {
    const uint place = by_rows ? u % rest : u / W;
    const Column c = column_of(by_rows ? u / rest : u % W, in_b_first);
    float2 v[Q];
    load_butterfly<Q>(in, g, c, place, rest, p, roots, v, peak_hi);
    Dft<Q>::run(v);
    if (rest == 1u && !half_out) {
      store_outputs<Q>(v, c, 0u, 1u, g, out, p, roots);
    } else {
      if (rest > 1u) turn<Q>(v, place, S, inverse, roots);
#pragma clang loop unroll(full)
      for (uint r = 0u; r < Q; ++r) shared[place_of(c.slot, r * rest + place)] = v[r];
    }
  }
  publish_peak(peak_hi, peaks);
}

// Single-stage direct pass with zero threadgroup memory.
template <uint Q>
static inline void first_stage_direct(uint t, thread const Group& g, Source in, Target out,
                                      constant MSFFTPassParams& p, Roots roots, device atomic_uint* peaks) {
  uint peak_hi = 0u;
  for (uint u = t; u < W; u += fc_threads) {
    const Column c = column_of(u, in_b_first);
    float2 v[Q];
    load_butterfly<Q>(in, g, c, 0u, 1u, p, roots, v, peak_hi);
    Dft<Q>::run(v);
    store_outputs<Q>(v, c, 0u, 1u, g, out, p, roots);
  }
  publish_peak(peak_hi, peaks);
}

// A digit between the first and the last, in place: `blocks` settings of the
// digits before it, `rest` of those after.
template <uint Q>
static inline void middle_stage(uint t, uint blocks, uint rest, threadgroup float2* shared, Roots roots) {
  const uint per_column = blocks * rest, length = Q * rest;
  const float inverse = 1.0f / float(length);
  for (uint u = t; u < W * per_column; u += fc_threads) {
    const uint slot = by_rows ? u / per_column : u % W, i = by_rows ? u % per_column : u / W;
    const uint place = i % rest, first = (i / rest) * length + place;
    float2 v[Q];
#pragma clang loop unroll(full)
    for (uint r = 0u; r < Q; ++r) v[r] = shared[place_of(slot, first + r * rest)];
    Dft<Q>::run(v);
    turn<Q>(v, place, length, inverse, roots);
#pragma clang loop unroll(full)
    for (uint r = 0u; r < Q; ++r) shared[place_of(slot, first + r * rest)] = v[r];
  }
}

// The last digit, stored to the device in natural order.
template <uint Q>
static inline void last_stage(uint t, thread const Group& g, Target out, threadgroup float2* shared,
                              constant MSFFTPassParams& p, Roots roots) {
  const uint done = S / Q;
  for (uint u = t; u < W * done; u += fc_threads) {
    const uint k0 = by_rows ? u % done : u / W;
    const Column c = column_of(by_rows ? u / done : u % W, false);
    const uint first = reversed(k0) * Q;
    float2 v[Q];
#pragma clang loop unroll(full)
    for (uint r = 0u; r < Q; ++r) v[r] = shared[place_of(c.slot, first + r)];
    Dft<Q>::run(v);
    if (half_out) {
#pragma clang loop unroll(full)
      for (uint r = 0u; r < Q; ++r) shared[place_of(c.slot, first + r)] = v[r];
    } else {
      store_outputs<Q>(v, c, k0, done, g, out, p, roots);
    }
  }
}

// Frequencies k and H - k of the real samples from those of their packed
// halves, for 0 < k < H / 2: X[k] = (Z[k] + conj Z[H-k]) / 2
// - i exp(-2 pi i k / 2H) (Z[k] - conj Z[H-k]) / 2, and the root of H - k is
// minus the conjugate of that of k.
static inline void split(float2 z, float2 mirrored, float2 turn_by, thread float2& low, thread float2& high) {
  const float2 other = float2(mirrored.x, -mirrored.y);
  const float2 even = 0.5f * (z + other), odd = cmul(mul_minus_i(0.5f * (z - other)), turn_by);
  low = even + odd;
  high = float2(even.x - odd.x, odd.y - even.y);
}
// The frequencies a thread stores for k = 0 are 0, H and, for an even H, H / 2.
static inline void split_ends(Target out, uint at, uint step, uint H, float2 zero, float2 middle, constant MSFFTPassParams& p) {
  store(out, at, float2(zero.x + zero.y, 0.0f), p, false);
  store(out, at + H * step, float2(zero.x - zero.y, 0.0f), p, false);
  if ((H & 1u) == 0u) store(out, at + H / 2u * step, float2(middle.x, -middle.y), p, false);
}
static inline void split_stage(uint t, thread const Group& g, Target out, threadgroup float2* shared,
                               constant MSFFTPassParams& p, Roots roots) {
  const uint done = S / fc_q4, pairs = (S + 1u) / 2u;
  const float inverse = 0.5f / float(S);
  for (uint u = t; u < W * pairs; u += fc_threads) {
    const uint k = by_rows ? u % pairs : u / W;
    const Column c = column_of(by_rows ? u / pairs : u % W, false);
    if (!live(g, c, p)) continue;
    const uint at = at_column(g.out, p.out, c), mirrored = k == 0u ? S / 2u : S - k;
    const float2 z = shared[place_of(c.slot, reversed(k % done) * fc_q4 + k / done)];
    const float2 other = shared[place_of(c.slot, reversed(mirrored % done) * fc_q4 + mirrored / done)];
    if (k == 0u) {
      split_ends(out, at, p.out_step, S, z, other, p);
    } else {
      float2 low, high;
      split(z, other, root_fast(k, 2u * S, inverse, roots), low, high);
      store(out, at + k * p.out_step, low, p, false);
      store(out, at + mirrored * p.out_step, high, p, false);
    }
  }
}

#define SM_RADICES(X) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) X(16)

template <uint Elements>
[[kernel]] void sm_fft_pass(Source in [[buffer(0)]], Target out [[buffer(1)]],
                            constant MSFFTPassParams& p [[buffer(2)]],
                            Roots roots [[buffer(3)]],
                            device atomic_uint* peaks [[buffer(4)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint t [[thread_index_in_threadgroup]]) {
  threadgroup float2 shared[Elements];
  const Group g = group_of(group, p);

  switch (fc_q1) {
#define SM_FIRST(Q) case Q: first_stage<Q>(t, g, in, out, shared, p, roots, peaks); break;
    SM_RADICES(SM_FIRST)
#undef SM_FIRST
    default: break;
  }
#define SM_MIDDLE(Q) case Q: middle_stage<Q>(t, blocks, rest, shared, roots); break;
  if (fc_q2 > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint blocks = fc_q1, rest = fc_q3 * fc_q4;
    switch (fc_q2) {
      SM_RADICES(SM_MIDDLE)
      default: break;
    }
  }
  if (fc_q3 > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint blocks = fc_q1 * fc_q2, rest = fc_q4;
    switch (fc_q3) {
      SM_RADICES(SM_MIDDLE)
      default: break;
    }
  }
#undef SM_MIDDLE
  if (fc_q4 > 1u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    switch (fc_q4) {
#define SM_LAST(Q) case Q: last_stage<Q>(t, g, out, shared, p, roots); break;
      SM_RADICES(SM_LAST)
#undef SM_LAST
      default: break;
    }
  }
  if (half_out) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    split_stage(t, g, out, shared, p, roots);
  }
}
#define SM_FFT_PASS(elements) \
  template [[host_name(SM_FFT_NAME("pass_" #elements))]] [[kernel]] decltype(sm_fft_pass<elements>) sm_fft_pass<elements>;
SM_FFT_PASS(256)
SM_FFT_PASS(1024)
SM_FFT_PASS(2048)
SM_FFT_PASS(4096)

// Single-stage pass (fc_q2 == fc_q3 == fc_q4 == 1, !half_out): ZERO threadgroup memory!
[[kernel]] void sm_fft_pass_0(Source in [[buffer(0)]], Target out [[buffer(1)]],
                              constant MSFFTPassParams& p [[buffer(2)]],
                              Roots roots [[buffer(3)]],
                              device atomic_uint* peaks [[buffer(4)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              uint t [[thread_index_in_threadgroup]]) {
  const Group g = group_of(group, p);
  switch (fc_q1) {
#define SM_DIRECT(Q) case Q: first_stage_direct<Q>(t, g, in, out, p, roots, peaks); break;
    SM_RADICES(SM_DIRECT)
#undef SM_DIRECT
    default: break;
  }
}

// 32-point strided pass (16 x 2): 16 consecutive columns per 32-thread simdgroup,
// 128-byte coalesced loads/stores, ZERO threadgroup memory, ZERO barriers!
// Requires: S == 32, !by_rows, !half_out, !in_b_first, W % 16 == 0, fc_threads % 32 == 0.
[[kernel]] void sm_fft_simd32(Source in [[buffer(0)]], Target out [[buffer(1)]],
                              constant MSFFTPassParams& p [[buffer(2)]],
                              Roots roots [[buffer(3)]],
                              device atomic_uint* peaks [[buffer(4)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              uint t [[thread_index_in_threadgroup]]) {
  const Group g = group_of(group, p);
  const uint lane = t & 31u, sg = t >> 5, sgs = fc_threads >> 5;
  const uint col_lane = lane & 15u, part = lane >> 4;
  uint peak_hi = 0u;
  for (uint base_col = sg * 16u; base_col < W; base_col += sgs * 16u) {
    const Column c = column_of(base_col + col_lane, false);
    float2 v[16];
    load_butterfly<16>(in, g, c, part, 2u, p, roots, v, peak_hi);
    Dft<16>::run(v);
    if (part == 1u) {
#pragma clang loop unroll(full)
      for (uint r = 1u; r < 16u; ++r) v[r] = cmul(v[r], roots[32u + r]);
    }
#pragma clang loop unroll(full)
    for (uint r = 0u; r < 16u; ++r) {
      const float2 peer = simd_shuffle_xor(v[r], 16u);
      v[r] = (part == 0u) ? (v[r] + peer) : (peer - v[r]);
    }
    store_outputs<16>(v, c, part * 16u, 1u, g, out, p, roots);
  }
  publish_peak(peak_hi, peaks);
}

// 64-point strided pass (16 x 4): 8 consecutive columns per 32-thread simdgroup,
// 64-byte coalesced loads/stores, ZERO threadgroup memory, ZERO barriers!
// Requires: S == 64, !by_rows, !half_out, !in_b_first, W % 8 == 0, fc_threads % 32 == 0.
[[kernel]] void sm_fft_simd64(Source in [[buffer(0)]], Target out [[buffer(1)]],
                              constant MSFFTPassParams& p [[buffer(2)]],
                              Roots roots [[buffer(3)]],
                              device atomic_uint* peaks [[buffer(4)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              uint t [[thread_index_in_threadgroup]]) {
  const Group g = group_of(group, p);
  const uint lane = t & 31u, sg = t >> 5, sgs = fc_threads >> 5;
  const uint col_lane = lane & 7u, part = lane >> 3;
  const uint k2 = ((part & 1u) << 1) | (part >> 1);
  uint peak_hi = 0u;
  for (uint base_col = sg * 8u; base_col < W; base_col += sgs * 8u) {
    const Column c = column_of(base_col + col_lane, false);
    float2 v[16];
    load_butterfly<16>(in, g, c, part, 4u, p, roots, v, peak_hi);
    Dft<16>::run(v);
    if (part != 0u) {
#pragma clang loop unroll(full)
      for (uint r = 1u; r < 16u; ++r) v[r] = cmul(v[r], roots[64u + r * part]);
    }
#pragma clang loop unroll(full)
    for (uint r = 0u; r < 16u; ++r) {
      const float2 p0 = simd_shuffle_xor(v[r], 16u);
      float2 a = (part < 2u) ? (v[r] + p0) : (p0 - v[r]);
      if (part == 3u) a = mul_minus_i(a);
      const float2 p1 = simd_shuffle_xor(a, 8u);
      v[r] = ((part & 1u) == 0u) ? (a + p1) : (p1 - a);
    }
    store_outputs<16>(v, c, k2 * 16u, 1u, g, out, p, roots);
  }
  publish_peak(peak_hi, peaks);
}

[[kernel]] void sm_fft_split(Source in [[buffer(0)]], Target out [[buffer(1)]],
                             constant MSFFTPassParams& p [[buffer(2)]],
                             Roots roots [[buffer(3)]],
                             uint3 group [[threadgroup_position_in_grid]],
                             uint t [[thread_index_in_threadgroup]]) {
  const uint H = p.half_points;
  const uint3 row = uint3(0u, group.yz);
  const uint from = at_group(p.in, row, p.split_z), to = at_group(p.out, row, p.split_z);
  const uint first = group.x * SM_FFT_SPLIT_GROUP + t;
  if (2u * first >= H) return;
  // Roots of a few points far apart are products with the first one's.
  const float inverse = 0.5f / float(H);
  const float2 base = root_fast(first, 2u * H, inverse, roots);
  constexpr uint points = SM_FFT_SPLIT_GROUP / SM_FFT_SPLIT_THREADS;
#pragma clang loop unroll(full)
  for (uint r = 0u; r < points; ++r) {
    const uint k = first + r * SM_FFT_SPLIT_THREADS;
    if (2u * k >= H) return;
    const uint mirrored = k == 0u ? H / 2u : H - k;
    const float2 z = in[from + k + k / p.limit_x * p.limit];
    const float2 other = in[from + mirrored + mirrored / p.limit_x * p.limit];
    if (k == 0u) {
      split_ends(out, to, 1u, H, z, other, p);
    } else {
      float2 low, high;
      split(z, other, r == 0u ? base : cmul(base, root_fast(r * SM_FFT_SPLIT_THREADS, 2u * H, inverse, roots)), low, high);
      store(out, to + k, low, p, false);
      store(out, to + mirrored, high, p, false);
    }
  }
}

// Exact IEEE-754 binary64 multiplication by 2^shift (shift <= 0, e.g. FFT 1/N or 1/sqrt(N)).
// Handles normal, subnormal, underflow to signed zero (round-to-nearest-even),
// signed zero, Inf, and NaN bit-identically to hardware FP64 multiplication.
#ifndef SM_FFT_SHARED
static inline uint2 scale_f64_pow2(uint2 d, int shift) {
  if (shift == 0) return d;
  const uint lo = d.x, hi = d.y;
  const uint sign = hi & 0x80000000u;
  const uint e = (hi >> 20) & 0x7FFu;
  const uint mant_hi = hi & 0x000FFFFFu;
  if (e == 0x7FFu) {
    return ((mant_hi | lo) != 0u) ? uint2(lo, hi | 0x00080000u) : d;
  }
  if (e == 0u && mant_hi == 0u && lo == 0u) return d;
  if (shift < 0) {
    const int new_e = int(e) + shift;
    if (e != 0u && new_e >= 1) {
      return uint2(lo, sign | (uint(new_e) << 20) | mant_hi);
    }
    const ulong sig = (e == 0u ? 0ul : (1ul << 52)) | (ulong(mant_hi) << 32) | ulong(lo);
    const uint rshift = (e == 0u) ? uint(-shift) : uint(1 - new_e);
    if (rshift >= 55u) return uint2(0u, sign);
    ulong q = sig >> rshift;
    const ulong rem = sig & ((1ul << rshift) - 1ul);
    const ulong half_bit = 1ul << (rshift - 1u);
    if (rem > half_bit || (rem == half_bit && (q & 1ul) != 0ul)) q += 1ul;
    return uint2(uint(q), sign | uint(q >> 32));
  }
  return d;
}

// 100% bit-exact 16x16 tiled transpose of 16-byte elements (complex128 / uint4),
// with optional fused exact IEEE-754 power-of-two scaling (p.exp_shift <= 0).
// Uses 16x17 padded TG tile (4.25 KiB) + 8-row super-tile Z-order swizzling so
// adjacent threadgroups stay within 128x128 blocks on both reads and writes,
// eliminating GPU TLB/L2 thrashing on large power-of-two matrices.
[[kernel]] void sm_fft_transpose_c128(const SM_FFT_DEVICE uint4* in [[buffer(0)]],
                                      SM_FFT_DEVICE uint4* out [[buffer(1)]],
                                      constant MSFFTTransposeParams& p [[buffer(2)]],
                                      uint3 group [[threadgroup_position_in_grid]],
                                      uint3 groups [[threadgroups_per_grid]],
                                      uint t [[thread_index_in_threadgroup]]) {
  threadgroup uint4 tile[16][17];
  const uint sy = group.y & ~7u;
  const uint super_rows = min(8u, groups.y - sy);
  const uint local_id = (group.y - sy) * groups.x + group.x;
  const uint tile_x = local_id / super_rows;
  const uint tile_y = sy + (local_id - tile_x * super_rows);

  const uint tx = t & 15u, ty = t >> 4;
  const ulong batch_base = ulong(group.z) * ulong(p.rows) * ulong(p.cols);
  const uint r = tile_y * 16u + ty;
  const uint c = tile_x * 16u + tx;
  if (r < p.rows && c < p.cols) {
    tile[ty][tx] = in[batch_base + ulong(r) * ulong(p.cols) + ulong(c)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint r2 = tile_x * 16u + ty;
  const uint c2 = tile_y * 16u + tx;
  if (r2 < p.cols && c2 < p.rows) {
    uint4 val = tile[tx][ty];
    if (p.exp_shift != 0) {
      val = uint4(scale_f64_pow2(val.xy, p.exp_shift), scale_f64_pow2(val.zw, p.exp_shift));
    }
    out[batch_base + ulong(r2) * ulong(p.rows) + ulong(c2)] = val;
  }
}
#endif
