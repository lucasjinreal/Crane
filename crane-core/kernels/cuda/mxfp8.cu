// SPDX-License-Identifier: MIT
//
// OCP MXFP8 (E4M3 elements + E8M0 shared 32-element block scales, OCP MX v1.1
// expAdj) CUDA kernels:
//
// - `mxfp8_quantize_f32`: one warp (32 lanes) per 32-element MXFP8 block.
//   Checks non-finite values with `__any_sync`, finds warp-wide `max_abs` with
//   `__shfl_xor_sync`, computes the v1.1 E8M0 scale, and quantizes all 32 lanes
//   via `<cuda_fp8.h>`.
// - `mxfp8_matmul_t_f32`: one warp per output element `Y[row, out_col]` for
//   `Y = lhs @ rhs^T` (`[M, K] @ [N, K]^T -> [M, N]`) with FP32 accumulation.
//   Portable across CUDA architectures; Blackwell SM120 Tensor Core GEMM plugs
//   in alongside this reference kernel.

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

constexpr int MXFP8_BLOCK_SIZE = 32;
constexpr int F32_BIAS = 127;
constexpr int E4M3_EMAX = 8;
constexpr uint32_t E4M3_MAX_MANTISSA_F32 = 0x600000u;

__device__ __forceinline__ float e8m0_to_f32(uint8_t bits) {
    if (bits == 0xFFu) {
        return __uint_as_float(0x7FC00000u);  // quiet NaN
    }
    if (bits == 0x00u) {
        return __uint_as_float(0x00400000u);  // 2^-127 (f32 subnormal)
    }
    return __uint_as_float(static_cast<uint32_t>(bits) << 23);
}

__device__ __forceinline__ uint8_t e8m0_from_unbiased_exp(int exp) {
    int biased = exp + F32_BIAS;
    if (biased < 0) biased = 0;
    if (biased > 254) biased = 254;
    return static_cast<uint8_t>(biased);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t bits) {
    __half_raw h = __nv_cvt_fp8_to_halfraw(bits, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

__device__ __forceinline__ uint8_t f32_to_e4m3(float val) {
    return static_cast<uint8_t>(
        __nv_cvt_float_to_fp8(val, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float warp_sum(float value) {
    constexpr unsigned mask = 0xffffffffu;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(mask, value, offset);
    }
    return value;
}

extern "C" __global__ void mxfp8_quantize_f32(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst_data,
    uint8_t* __restrict__ dst_scales,
    int num_blocks) {
    constexpr unsigned mask = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int block_idx = blockIdx.x * 4 + warp;
    if (block_idx >= num_blocks) return;

    const size_t elem_idx = static_cast<size_t>(block_idx) * MXFP8_BLOCK_SIZE + lane;
    const float val = src[elem_idx];

    // If any lane in the 32-element block is NaN or +/-Inf, poison the whole block.
    if (__any_sync(mask, !isfinite(val))) {
        dst_data[elem_idx] = 0x7Fu;
        if (lane == 0) {
            dst_scales[block_idx] = 0xFFu;
        }
        return;
    }

    // Warp-wide max(|val|): after 5 XOR shuffles, every lane holds the same max.
    float max_abs = fabsf(val);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(mask, max_abs, offset));
    }

    // OCP MX v1.1 expAdj: bump exponent by +1 when max_abs mantissa > 1.75 (0x600000).
    const uint32_t max_bits = __float_as_uint(max_abs);
    const int exp_adj = ((max_bits & 0x7FFFFFu) > E4M3_MAX_MANTISSA_F32) ? 1 : 0;
    const int shared_exp =
        static_cast<int>((max_bits >> 23) & 0xFFu) - (F32_BIAS + E4M3_EMAX) + exp_adj;
    const uint8_t scale_bits = e8m0_from_unbiased_exp(shared_exp);

    if (lane == 0) {
        dst_scales[block_idx] = scale_bits;
    }
    const float scale_f32 = e8m0_to_f32(scale_bits);
    dst_data[elem_idx] = f32_to_e4m3(val / scale_f32);
}

extern "C" __global__ void mxfp8_matmul_t_f32(
    const uint8_t* __restrict__ lhs_data,
    const uint8_t* __restrict__ lhs_scales,
    const uint8_t* __restrict__ rhs_data,
    const uint8_t* __restrict__ rhs_scales,
    float* __restrict__ output,
    int m,
    int n,
    int k) {
    // 4 warps (128 threads) per block -> 4 independent output features per block.
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int out_col = blockIdx.x * 4 + warp;
    const int row = blockIdx.y;
    if (out_col >= n || row >= m) return;

    const int k_blocks = k / MXFP8_BLOCK_SIZE;
    const uint8_t* lhs_row_data = lhs_data + static_cast<size_t>(row) * k;
    const uint8_t* lhs_row_scales = lhs_scales + static_cast<size_t>(row) * k_blocks;
    const uint8_t* rhs_row_data = rhs_data + static_cast<size_t>(out_col) * k;
    const uint8_t* rhs_row_scales = rhs_scales + static_cast<size_t>(out_col) * k_blocks;

    float acc = 0.0f;
    for (int b = 0; b < k_blocks; ++b) {
        const size_t offset = static_cast<size_t>(b) * MXFP8_BLOCK_SIZE + lane;
        const float a = e4m3_to_f32(lhs_row_data[offset]);
        const float w = e4m3_to_f32(rhs_row_data[offset]);
        const float block_dot = warp_sum(a * w);
        if (lane == 0) {
            const double scale_prod = static_cast<double>(e8m0_to_f32(lhs_row_scales[b])) *
                                      static_cast<double>(e8m0_to_f32(rhs_row_scales[b]));
            acc += static_cast<float>(static_cast<double>(block_dot) * scale_prod);
        }
    }

    if (lane == 0) {
        output[static_cast<size_t>(row) * n + out_col] = acc;
    }
}
