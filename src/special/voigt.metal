#include <metal_stdlib>
#include "voigt_kernels.h"
using namespace metal;

namespace {
constant float inv_sqrt_pi = 0.5641895835477563f;
constant float inv_sqrt_two_pi = 0.3989422804014327f;

// Weideman (1994), N=24. With M=2*N, L=sqrt(N/sqrt(2)), let
// t=L*tan(k*pi/(2*M)) for k=-M+1,...,M-1. Prepend zero to
// (L*L+t*t)*exp(-t*t); take real(FFT(fftshift(f)))/(2*M), indices N,...,1.
constant float coefficients[] = {
    -1.513746536e-10f, 4.904820374e-09f, 1.331045354e-09f, -3.008282355e-08f,
    -1.912225884e-08f, 1.873834345e-07f, 2.568264134e-07f, -1.085647580e-06f,
    -3.038893184e-06f, 4.139461724e-06f, 3.047106608e-05f, 2.433141546e-05f,
    -2.074843151e-04f, -7.816642996e-04f, -4.936426901e-04f, 6.215006363e-03f,
    3.372336686e-02f, 1.083872348e-01f, 2.654963960e-01f, 5.361139536e-01f,
    9.257087139e-01f, 1.394819673e+00f, 1.856286499e+00f, 2.197858937e+00f
};

inline float2 mul(float2 a, float2 b) {
    return {fma(a.x,b.x,-a.y*b.y), fma(a.x,b.y,a.y*b.x)};
}

inline float2 weideman(float x, float y) {
    constexpr float L = 4.119534287814235f;
    float2 inverse = float2(L+y,x) / ((L+y)*(L+y) + x*x);
    float2 zeta = mul(float2(L-y,x), inverse);
    float2 zeta2 = mul(zeta, zeta);
    float2 even_p = float2(coefficients[0], 0);
    float2 odd_p = float2(coefficients[1], 0);
    for (uint j = 2; j < 24; j += 2) {
        even_p = mul(even_p, zeta2) + float2(coefficients[j], 0);
        odd_p = mul(odd_p, zeta2) + float2(coefficients[j + 1], 0);
    }
    float2 polynomial = mul(even_p, zeta) + odd_p;
    return mul(mul(2*polynomial,inverse) + float2(inv_sqrt_pi,0),inverse);
}

inline float probability_real(float x, float y) {
    float norm2 = x*x + y*y;
    if (norm2 >= 49.f) {
        // w(z) ~ i/(sqrt(pi)*z) * [1 + 1/(2*z*z) + 3/(2*z*z)^2 + ...].
        float2 inverse = float2(x,-y)/norm2;
        float2 ratio = 0.5f*mul(inverse,inverse);
        float2 term = float2(1,0);
        float2 series = term;
        for (uint k=1; k<=10; ++k) {
            term = mul(term,ratio)*float(2*k-1);
            series += term;
        }
        float result = -inv_sqrt_pi*mul(inverse,series).y;
        if (y < 0.1f) result += exp(-x*x);
        return result;
    }
    if (y < 0.1f) {
        // Direct evaluation loses the small real part near the real axis.
        // Start with its exact Gaussian value there, then Taylor-expand in y
        // using w'(z)=-2*z*w(z)+2i/sqrt(pi).
        float2 prev = float2(exp(-x*x),weideman(x,0).y);
        float2 current = float2(fma(2*x,prev.y,-2*inv_sqrt_pi), -2*x*prev.x)*y;
        float sum = prev.x + current.x;
        for (uint n=1; n<10; ++n) {
            float2 next = (2*y*y*prev + 2*x*y*float2(current.y,-current.x)) / float(n+1);
            sum += next.x;
            prev = current;
            current = next;
        }
        return sum;
    }
    return weideman(x,y).x;
}

inline bool subnormal_bits(uint v) {
    uint magnitude = v & 0x7fffffffu;
    return magnitude != 0 && magnitude < 0x00800000u;
}

} // namespace

kernel void sm_special_voigt_profile(constant SMVoigtParams& p [[buffer(0)]],
                                     device const uint* positions [[buffer(1)]],
                                     device const uint* sigmas [[buffer(2)]],
                                     device const uint* gammas [[buffer(3)]],
                                     device float* result [[buffer(4)]],
                                     device atomic_uint& unsupported [[buffer(5)]],
                                     uint i [[thread_position_in_grid]]) {
    if (i >= p.count) return;
    uint index[3] = {(p.direct_mask & 1u) ? i : 0u,
                     (p.direct_mask & 2u) ? i : 0u,
                     (p.direct_mask & 4u) ? i : 0u};
    if (p.strided_mask) {
        uint remainder = i;
        for (uint axis = p.ndim; axis-- > 0;) {
            uint coord = remainder % p.extent[axis];
            remainder /= p.extent[axis];
            for (uint arg = 0; arg < 3; ++arg)
                index[arg] += coord * p.stride[arg][axis];
        }
    }
    uint x_bits = positions[index[0]];
    uint s_bits = sigmas[index[1]];
    uint g_bits = gammas[index[2]];
    if (subnormal_bits(x_bits) || subnormal_bits(s_bits) || subnormal_bits(g_bits)) {
        atomic_store_explicit(&unsupported, 1u, memory_order_relaxed);
        return;
    }
    float x = fabs(as_type<float>(x_bits));
    float s = as_type<float>(s_bits);
    float g = as_type<float>(g_bits);
    // Bounds keep all squared dimensionless coordinates representable.
    if (!(x <= 1e8f && (s == 0 || (s >= 1e-8f && s <= 1e8f))
                     && (g == 0 || (g >= 1e-8f && g <= 1e8f)))) {
        atomic_store_explicit(&unsupported, 1u, memory_order_relaxed);
        return;
    }
    if (s == 0) {
        result[i] = g == 0 ? (x == 0 ? INFINITY : 0.f) : (g/(x*x+g*g))*M_1_PI_F;
        return;
    }
    float u = (x/s)*M_SQRT1_2_F;
    if (g == 0) {
        // Applying the scale in log space here avoids premature underflow.
        if (u*u > 60.f) {
            float log_value = -u*u + log(inv_sqrt_two_pi/s);
            // Near the float32 underflow boundary let SciPy round the result.
            if (log_value < -86.f && log_value > -105.f) {
                atomic_store_explicit(&unsupported, 1u, memory_order_relaxed);
                return;
            }
            result[i] = log_value <= -105.f ? 0.f : exp(log_value);
        } else {
            result[i] = exp(-u*u)*(inv_sqrt_two_pi/s);
        }
    } else {
        result[i] = probability_real(u,(g/s)*M_SQRT1_2_F)*(inv_sqrt_two_pi/s);
    }
}
