/**
 * Fused kernels for the NeuTTS Mini backbone (CUDA).
 *
 * Both kernels reproduce the candle op chains they replace *bit-for-bit*:
 * every intermediate is forced through __fmul_rn / __fadd_rn / __fsub_rn /
 * __fdiv_rn so nvcc cannot contract into FMA, and expf is the same math
 * library call candle's Exp op uses. That keeps GPU trajectories identical
 * to the op-chain path (verified: stream-level alignment with the reference
 * engine).
 */

#include <stdint.h>

/**
 * RoPE (split-half / GPT-J style), applied in place per row.
 *
 * x, dst: [n, H, dh] f32 contiguous, dh = 2 * half.
 * cosp, sinp: [n_pos, half] f32 tables; pos: [n] u32 positions.
 *
 * Per (row, head, i < half):
 *   x1 = x[r,h,i], x2 = x[r,h,i+half]
 *   c  = cosp[pos[r], i], s = sinp[pos[r], i]
 *   dst[r,h,i]      = x1*c - x2*s
 *   dst[r,h,i+half] = x1*s + x2*c
 *
 * One thread per (row, head, i) pair; writes both halves.
 */
extern "C" __global__ void rope_split_half_f32(
    const float  * __restrict__ x,
    const float  * __restrict__ cosp,
    const float  * __restrict__ sinp,
    const uint32_t * __restrict__ pos,
    float        * __restrict__ dst,
    const uint32_t n,
    const uint32_t H,
    const uint32_t half,
    const uint32_t sx0,
    const uint32_t sx1
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = n * H * half;
    if (idx >= total) return;

    const uint32_t i   = idx % half;
    const uint32_t rh  = idx / half;
    const uint32_t h   = rh % H;
    const uint32_t r   = rh / H;

    const uint32_t dh  = 2 * half;
    const uint32_t row = (r * H + h) * dh;

    // Input may be a strided view (e.g. narrow over a fused qkv buffer).
    const float x1 = x[r * sx0 + h * sx1 + i];
    const float x2 = x[r * sx0 + h * sx1 + i + half];
    const uint32_t p = pos[r];
    const float c = cosp[p * half + i];
    const float s = sinp[p * half + i];

    dst[row + i]      = __fsub_rn(__fmul_rn(x1, c), __fmul_rn(x2, s));
    dst[row + i + half] = __fadd_rn(__fmul_rn(x1, s), __fmul_rn(x2, c));
}

/**
 * Fast tanh-GELU in sigmoid form (the reference's `gelu_fast_op` for
 * quantized models):  v / (1 + exp(-2 * BETA * (v + KAPPA * v^3))).
 *
 * Matches the candle chain (x*x)*x -> cube*KAPPA -> +v -> *BETA -> *(-2)
 * -> expf -> +1 -> divide, with every step individually rounded.
 */
extern "C" __global__ void gelu_fast_f32(
    const float * __restrict__ x,
    float       * __restrict__ dst,
    const uint32_t n
) {
    const float kB = (float) (1.41421356237309504880 * 1.12837916709551257390 * 0.5);
    const float kK = 0.044715f;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const float v = x[idx];
    const float cube = __fmul_rn(__fmul_rn(v, v), v);
    const float inner = __fmul_rn(__fadd_rn(v, __fmul_rn(cube, kK)), kB);
    const float e = expf(__fmul_rn(inner, -2.0f));
    const float den = __fadd_rn(e, 1.0f);
    dst[idx] = __fdiv_rn(v, den);
}