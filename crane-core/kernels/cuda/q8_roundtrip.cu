/**
 * Fused ggml-exact Q8_0 activation quantize->dequantize round trip.
 *
 * One warp per 32-element quantization block: lane l loads element l
 * (coalesced), butterfly-shuffle reduces the block amax, and every lane
 * writes its dequantized element (coalesced). Replicates ggml's
 * quantize_row_q8_0_ref + dequantize_row_q8_0 bit-for-bit:
 *   d  = amax / 127.f        (IEEE f32 division)
 *   id = d != 0 ? 1.f / d : 0.f
 *   d16 = FP32_TO_FP16(d)    (__float2half_rn, round-to-nearest-even)
 *   qs = roundf(x * id)      (ties away from zero)
 *   out = qs * f16_to_f32(d16)
 *
 * Built without --use_fast_math (see build.rs), so `/`, `roundf` and the
 * half conversion are the exact IEEE/libm semantics the reference engine
 * runs on CPU. No mul+add patterns, so FMA contraction cannot alter results.
 */

#include <cuda_fp16.h>
#include <stdint.h>

extern "C" __global__ void q8_roundtrip_f32(
    const float * __restrict__ x,
    float       * __restrict__ dst,
    const uint32_t n
) {
    // n is a multiple of 32 (k % 32 == 0 for every projection).
    const uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t base = warp * 32;
    if (base >= n) return;

    const float v = x[base + lane];
    float a = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, a, off);
        if (o > a) a = o;
    }
    // a == block amax on every lane; max is exact, so the warp reduction
    // matches ggml's sequential max bit-for-bit.
    const float d = a / 127.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    const float d16 = __half2float(__float2half_rn(d));
    dst[base + lane] = roundf(v * id) * d16;
}