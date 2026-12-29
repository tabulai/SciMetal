// The twiddle factors between the passes of the older engine's multi-pass
// plans (fft_kernels.metal), which strict precision reproduces in the streamed
// one (fft_exact.metal).
#ifndef SM_FFT_TWIDDLE_H
#define SM_FFT_TWIDDLE_H

#include <metal_stdlib>
using namespace metal;

// exp(-2 pi i k / p) for 0 <= k < p < 2^31, given inverse_p = 1 / float(p).
//
// The angle is reduced to [0, pi/4] with exact integer arithmetic before any
// rounding, and cos and sin are evaluated there by their Taylor polynomials
// (truncation below 3e-8). The result is within about 2e-7 of the exact root
// of unity for every k, where forming -2 pi k / p directly (MLX's get_twiddle)
// loses up to ~1e-6 near k = p, and it does not depend on the accuracy of the
// device's fast trigonometric functions.
METAL_FUNC float2 sm_fft_twiddle(uint k, uint p, float inverse_p) {
  // octant = floor(8k / p). The float estimate is within one of it; the
  // remainder, computed exactly, corrects it without an integer division.
  uint octant = uint(8.0f * float(k) * inverse_p);
  uint rem;
  if (p <= (1u << 28)) {
    // 8k < 2^31: the difference, in (-p, 2p), is exact in 32 bits.
    int difference = int(8u * k - octant * p);
    if (difference < 0) {
      octant -= 1u;
      difference += int(p);
    } else if (difference >= int(p)) {
      octant += 1u;
      difference -= int(p);
    }
    rem = uint(difference);
  } else {
    long difference = long(8ul * ulong(k)) - long(ulong(octant) * ulong(p));
    if (difference < 0) {
      octant -= 1u;
      difference += long(p);
    } else if (difference >= long(p)) {
      octant += 1u;
      difference -= long(p);
    }
    rem = uint(difference);
  }
  // Within its quarter turn the angle is (pi/4) ((octant & 1) + rem / p). In
  // the second half, cos and sin are the sin and cos of the angle measured
  // back from the quarter's end, which is again at most pi/4.
  const bool mirror = (octant & 1u) != 0u;
  const float x = M_PI_4_F * (float(mirror ? p - rem : rem) * inverse_p);
  const float x2 = x * x;
  float c = 1.0f + x2 * (-0.5f + x2 * (4.16666667e-2f + x2 * (-1.38888889e-3f + x2 * 2.48015873e-5f)));
  float s = x * (1.0f + x2 * (-1.66666667e-1f + x2 * (8.33333333e-3f + x2 * (-1.98412698e-4f + x2 * 2.75573192e-6f))));
  if (mirror) {
    const float t = c;
    c = s;
    s = t;
  }
  // Advance by the whole quarter turns, then conjugate for the -i sign.
  switch (octant >> 1) {
    case 0:
      return float2(c, -s);
    case 1:
      return float2(-s, -c);
    case 2:
      return float2(-c, s);
    default:
      return float2(s, c);
  }
}

#endif // SM_FFT_TWIDDLE_H
