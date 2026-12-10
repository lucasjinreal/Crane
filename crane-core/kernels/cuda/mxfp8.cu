// SPDX-License-Identifier: MIT
//
// OCP MXFP8 (E4M3 elements + E8M0 shared 32-element block scales, OCP MX v1.1
// expAdj) CUDA kernels:
//
// - `mxfp8_quantize_swizzled_{f32,bf16}`: one warp (32 lanes) per 32-element
//   MXFP8 block. Quantizes F32 or BF16 activations/weights into E4M3 and writes
//   E8M0 scales directly into the Blackwell 128x4 swizzled layout consumed by
//   cuBLASLt `CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0`.
// - `mxfp8_decode_m1_{w1r8,w2r4,w4r1}_{bf16_bf16,bf16_f32,f32_f32}`: single-
//   launch fused decode kernels for `M = 1`. Cooperatively quantizes `X[K]`
//   into FP16-unpacked shared memory (exact for every E4M3 value), then computes
//   `Y = X_q @ W_q^T (+ bias)` using 16-byte `uint4` weight loads, 4-lane
//   `uint32_t` scale gathers broadcast via `__shfl_sync`, and pure FP32 E8M0
//   exponent scaling (zero FP64 instructions).
// - `mxfp8_matmul_t_swizzled_{bf16,f32}`: portable `uint4`-vectorized fallback
//   reading the same 128x4 swizzled scales for non-Blackwell GPUs or shapes
//   where cuBLASLt MXFP8 is unavailable.

#include <cuda_bf16.h>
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

__device__ __forceinline__ uint8_t f32_to_e4m3(float val) {
    return static_cast<uint8_t>(
        __nv_cvt_float_to_fp8(val, __NV_SATFINITE, __NV_E4M3));
}

// Computes `partial * 2^(sa - 127) * 2^(sw - 127)` in pure FP32 without FP64.
// Exact across the full 0..=255 x 0..=255 E8M0 domain (including NaN = 0xFF and
// extreme exponent sums via `ldexpf`).
__device__ __forceinline__ float scale_pair_f32(float partial, uint8_t sa, uint8_t sw) {
    const int biased = static_cast<int>(sa) + static_cast<int>(sw) - F32_BIAS;
    if (__builtin_expect(
            sa != 0xFFu && sw != 0xFFu && static_cast<unsigned>(biased - 1) < 254u, 1)) {
        return partial * __uint_as_float(static_cast<uint32_t>(biased) << 23);
    }
    if (sa == 0xFFu || sw == 0xFFu) {
        return __uint_as_float(0x7FC00000u);  // quiet NaN
    }
    return ldexpf(partial, biased - F32_BIAS);
}

// Blackwell 128x4 scale-factor swizzle layout expected by cuBLASLt VEC32_UE8M0.
// `k_blocks_pad` must be a multiple of 4.
__device__ __forceinline__ size_t swizzle_scale_idx(int row, int kb, int k_blocks_pad) {
    const int tile_r = row >> 7;
    const int in_r = row & 127;
    const int tile_c = kb >> 2;
    const int in_c = kb & 3;
    const size_t tile_idx =
        static_cast<size_t>(tile_r) * static_cast<size_t>(k_blocks_pad >> 2) + tile_c;
    return tile_idx * 512u + static_cast<size_t>((in_r & 31) * 16 + (in_r >> 5) * 4 + in_c);
}

__device__ __forceinline__ float warp_sum(float value) {
    constexpr unsigned mask = 0xffffffffu;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(mask, value, offset);
    }
    return value;
}

__device__ __forceinline__ float dot4_e4m3_u32(uint32_t a4, uint32_t w4) {
    const __half2_raw ah0 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(a4 & 0xFFFFu), __NV_E4M3);
    const __half2_raw wh0 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 & 0xFFFFu), __NV_E4M3);
    const float2 af0 = __half22float2(*reinterpret_cast<const __half2*>(&ah0));
    const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&wh0));

    const __half2_raw ah1 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(a4 >> 16), __NV_E4M3);
    const __half2_raw wh1 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 >> 16), __NV_E4M3);
    const float2 af1 = __half22float2(*reinterpret_cast<const __half2*>(&ah1));
    const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&wh1));

    return fmaf(af0.x, wf0.x, fmaf(af0.y, wf0.y, fmaf(af1.x, wf1.x, af1.y * wf1.y)));
}

__device__ __forceinline__ float dot16_e4m3(uint4 a, uint4 w) {
    return (dot4_e4m3_u32(a.x, w.x) + dot4_e4m3_u32(a.y, w.y)) +
           (dot4_e4m3_u32(a.z, w.z) + dot4_e4m3_u32(a.w, w.w));
}

// Dot product of 4 pre-unpacked FP16 activations (`ah0_bits`, `ah1_bits`, each
// holding 2 packed `__half` values) against 4 packed E4M3 weights (`w4`).
__device__ __forceinline__ float dot4_half2_e4m3(
    uint32_t ah0_bits, uint32_t ah1_bits, uint32_t w4) {
    const float2 af0 = __half22float2(*reinterpret_cast<const __half2*>(&ah0_bits));
    const __half2_raw wh0 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 & 0xFFFFu), __NV_E4M3);
    const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&wh0));

    const float2 af1 = __half22float2(*reinterpret_cast<const __half2*>(&ah1_bits));
    const __half2_raw wh1 =
        __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 >> 16), __NV_E4M3);
    const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&wh1));

    return fmaf(af0.x, wf0.x, fmaf(af0.y, wf0.y, fmaf(af1.x, wf1.x, af1.y * wf1.y)));
}

__device__ __forceinline__ float dot16_half_e4m3(uint4 a_lo, uint4 a_hi, uint4 w) {
    return (dot4_half2_e4m3(a_lo.x, a_lo.y, w.x) + dot4_half2_e4m3(a_lo.z, a_lo.w, w.y)) +
           (dot4_half2_e4m3(a_hi.x, a_hi.y, w.z) + dot4_half2_e4m3(a_hi.z, a_hi.w, w.w));
}

template <typename T>
__device__ __forceinline__ float load_f32(const T* ptr, size_t idx);

template <>
__device__ __forceinline__ float load_f32<float>(const float* ptr, size_t idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float load_f32<__nv_bfloat16>(const __nv_bfloat16* ptr, size_t idx) {
    return __bfloat162float(ptr[idx]);
}

template <typename T>
__device__ __forceinline__ void store_f32(T* ptr, size_t idx, float val);

template <>
__device__ __forceinline__ void store_f32<float>(float* ptr, size_t idx, float val) {
    ptr[idx] = val;
}

template <>
__device__ __forceinline__ void store_f32<__nv_bfloat16>(
    __nv_bfloat16* ptr, size_t idx, float val) {
    ptr[idx] = __float2bfloat16(val);
}

// Quantizes one 32-element block across the 32 lanes of a warp using OCP MX
// v1.1 `expAdj`. Returns the lane's E4M3 byte and writes the shared E8M0 scale
// byte to `*out_scale_bits` on every lane.
__device__ __forceinline__ uint8_t quantize_warp_val(float val, uint8_t* out_scale_bits) {
    constexpr unsigned mask = 0xffffffffu;
    if (__any_sync(mask, !isfinite(val))) {
        *out_scale_bits = 0xFFu;
        return 0x7Fu;
    }

    float max_abs = fabsf(val);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(mask, max_abs, offset));
    }

    const uint32_t max_bits = __float_as_uint(max_abs);
    const int exp_adj = ((max_bits & 0x7FFFFFu) > E4M3_MAX_MANTISSA_F32) ? 1 : 0;
    const int shared_exp =
        static_cast<int>((max_bits >> 23) & 0xFFu) - (F32_BIAS + E4M3_EMAX) + exp_adj;
    const uint8_t scale_bits = e8m0_from_unbiased_exp(shared_exp);
    *out_scale_bits = scale_bits;

    // For normal scales 1..=253, 1 / 2^(s - 127) = 2^((254 - s) - 127) is an
    // exact normal FP32 power of two, making multiplication bit-identical to
    // division while avoiding slow FP32 division.
    const float scaled =
        (scale_bits >= 1u && scale_bits <= 253u)
            ? (val * __uint_as_float(static_cast<uint32_t>(254u - scale_bits) << 23))
            : (val / e8m0_to_f32(scale_bits));
    return f32_to_e4m3(scaled);
}

template <typename InT>
__device__ __forceinline__ void mxfp8_quantize_swizzled_impl(
    const InT* __restrict__ src,
    uint8_t* __restrict__ dst_data,
    uint8_t* __restrict__ dst_scales_swizzled,
    int m,
    int k_blocks) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int block_idx = blockIdx.x * 4 + warp;
    const int m_pad = (m + 127) & ~127;
    const int k_blocks_pad = (k_blocks + 3) & ~3;
    const int total_padded_blocks = m_pad * k_blocks_pad;
    if (block_idx >= total_padded_blocks) return;

    const int row = block_idx / k_blocks_pad;
    const int kb = block_idx - row * k_blocks_pad;

    // Zero Blackwell 128x4 padding slots inside the same kernel launch so
    // non-128-multiple prefills (e.g. M=238, M=854) need no separate memset.
    if (row >= m || kb >= k_blocks) {
        if (lane == 0) {
            dst_scales_swizzled[swizzle_scale_idx(row, kb, k_blocks_pad)] = 0u;
        }
        return;
    }

    const size_t elem_idx =
        (static_cast<size_t>(row) * static_cast<size_t>(k_blocks) + static_cast<size_t>(kb)) *
            MXFP8_BLOCK_SIZE +
        lane;
    const float val = load_f32(src, elem_idx);
    uint8_t scale_bits = 0;
    dst_data[elem_idx] = quantize_warp_val(val, &scale_bits);

    if (lane == 0) {
        dst_scales_swizzled[swizzle_scale_idx(row, kb, k_blocks_pad)] = scale_bits;
    }
}

extern "C" __global__ void mxfp8_quantize_swizzled_f32(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst_data,
    uint8_t* __restrict__ dst_scales_swizzled,
    int m,
    int k_blocks) {
    mxfp8_quantize_swizzled_impl(src, dst_data, dst_scales_swizzled, m, k_blocks);
}

extern "C" __global__ void mxfp8_quantize_swizzled_bf16(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_data,
    uint8_t* __restrict__ dst_scales_swizzled,
    int m,
    int k_blocks) {
    mxfp8_quantize_swizzled_impl(src, dst_data, dst_scales_swizzled, m, k_blocks);
}

template <typename InT, typename OutT, int WARPS_PER_ROW, int ROWS_PER_BLOCK>
__device__ __forceinline__ void mxfp8_decode_m1_impl(
    const InT* __restrict__ src_x,
    const uint8_t* __restrict__ rhs_data,
    const uint8_t* __restrict__ rhs_scales_swizzled,
    const OutT* __restrict__ bias,
    OutT* __restrict__ output,
    int n,
    int k) {
    constexpr int TOTAL_WARPS = WARPS_PER_ROW * ROWS_PER_BLOCK;
    constexpr unsigned mask = 0xffffffffu;

    // Shared memory layout (16-byte aligned base):
    //   [0..32)             : float sh_partial[8] (cross-warp reduction)
    //   [32..32 + 2*K)      : __half_raw sh_x_half[K] (exact FP16-unpacked E4M3)
    //   [32 + 2*K..+ K/32)  : uint8_t sh_x_scales[K/32]
    extern __shared__ uint8_t smem[];
    float* sh_partial = reinterpret_cast<float*>(smem);
    __half_raw* sh_x_half = reinterpret_cast<__half_raw*>(smem + 32);
    uint8_t* sh_x_scales = smem + 32 + static_cast<size_t>(k) * 2u;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int k_blocks = k >> 5;
    const int k_blocks_pad = (k_blocks + 3) & ~3;

    // Phase 1: Cooperatively quantize X[0..K] and unpack E4M3 -> FP16 once.
    for (int kb = warp; kb < k_blocks; kb += TOTAL_WARPS) {
        const size_t elem_idx = static_cast<size_t>(kb) * MXFP8_BLOCK_SIZE + lane;
        const float val = load_f32(src_x, elem_idx);
        uint8_t scale_bits = 0;
        const uint8_t q = quantize_warp_val(val, &scale_bits);
        sh_x_half[elem_idx] = __nv_cvt_fp8_to_halfraw(q, __NV_E4M3);
        if (lane == 0) {
            sh_x_scales[kb] = scale_bits;
        }
    }
    __syncthreads();

    // Phase 2: WARPS_PER_ROW warps cooperate along K for each output row.
    const int row_in_block = warp / WARPS_PER_ROW;
    const int warp_sub = warp - row_in_block * WARPS_PER_ROW;
    const int out_col = blockIdx.x * ROWS_PER_BLOCK + row_in_block;

    float acc = 0.0f;
    if (out_col < n) {
        const uint8_t* w_row = rhs_data + static_cast<size_t>(out_col) * k;
        const int tile_r = out_col >> 7;
        const int in_r = out_col & 127;
        const size_t w_scale_row_base =
            static_cast<size_t>(tile_r) * static_cast<size_t>(k_blocks_pad >> 2) * 512u +
            static_cast<size_t>((in_r & 31) * 16 + (in_r >> 5) * 4);

        const int lane_half_block = lane >> 1;
        const int lane_tile_c = lane_half_block >> 2;
        const int lane_in_c = lane_half_block & 3;
        const int lane_shift = lane_in_c * 8;

        for (int k_base = warp_sub * 512; k_base < k; k_base += WARPS_PER_ROW * 512) {
            const int rem = k - k_base;
            if (rem >= 512) {
                const size_t elem_off =
                    static_cast<size_t>(k_base) + static_cast<size_t>(lane) * 16u;
                const uint4* a_ptr = reinterpret_cast<const uint4*>(sh_x_half + elem_off);
                const uint4 a_lo = a_ptr[0];
                const uint4 a_hi = a_ptr[1];
                const uint4 w_vec = *reinterpret_cast<const uint4*>(w_row + elem_off);

                const uint32_t s4 =
                    (lane < 4)
                        ? *reinterpret_cast<const uint32_t*>(
                              rhs_scales_swizzled + w_scale_row_base +
                              static_cast<size_t>((k_base >> 7) + lane) * 512u)
                        : 0u;
                const uint32_t tile_s4 = __shfl_sync(mask, s4, lane_tile_c);
                const uint8_t sw = static_cast<uint8_t>((tile_s4 >> lane_shift) & 0xFFu);
                const uint8_t sa = sh_x_scales[(k_base >> 5) + lane_half_block];

                const float partial = dot16_half_e4m3(a_lo, a_hi, w_vec);
                acc += scale_pair_f32(partial, sa, sw);
            } else {
                const int rem_tiles = ((rem >> 5) + 3) >> 2;
                const uint32_t s4 =
                    (lane < rem_tiles)
                        ? *reinterpret_cast<const uint32_t*>(
                              rhs_scales_swizzled + w_scale_row_base +
                              static_cast<size_t>((k_base >> 7) + lane) * 512u)
                        : 0u;
                const uint32_t tile_s4 = __shfl_sync(mask, s4, lane_tile_c);
                if (lane * 16 < rem) {
                    const size_t elem_off =
                        static_cast<size_t>(k_base) + static_cast<size_t>(lane) * 16u;
                    const uint4* a_ptr = reinterpret_cast<const uint4*>(sh_x_half + elem_off);
                    const uint4 a_lo = a_ptr[0];
                    const uint4 a_hi = a_ptr[1];
                    const uint4 w_vec = *reinterpret_cast<const uint4*>(w_row + elem_off);

                    const uint8_t sw = static_cast<uint8_t>((tile_s4 >> lane_shift) & 0xFFu);
                    const uint8_t sa = sh_x_scales[(k_base >> 5) + lane_half_block];
                    const float partial = dot16_half_e4m3(a_lo, a_hi, w_vec);
                    acc += scale_pair_f32(partial, sa, sw);
                }
            }
        }
        acc = warp_sum(acc);
    }

    if constexpr (WARPS_PER_ROW == 1) {
        if (out_col < n && lane == 0) {
            if (bias != nullptr) {
                acc += load_f32(bias, static_cast<size_t>(out_col));
            }
            store_f32(output, static_cast<size_t>(out_col), acc);
        }
    } else {
        if (lane == 0) {
            sh_partial[warp] = acc;
        }
        __syncthreads();
        if (out_col < n && warp_sub == 0 && lane == 0) {
            float total = sh_partial[row_in_block * WARPS_PER_ROW];
#pragma unroll
            for (int s = 1; s < WARPS_PER_ROW; ++s) {
                total += sh_partial[row_in_block * WARPS_PER_ROW + s];
            }
            if (bias != nullptr) {
                total += load_f32(bias, static_cast<size_t>(out_col));
            }
            store_f32(output, static_cast<size_t>(out_col), total);
        }
    }
}

#define DEFINE_DECODE_M1_VARIANT(TAG, WPR, RPB)                                          \
    extern "C" __global__ void mxfp8_decode_m1_##TAG##_bf16_bf16(                        \
        const __nv_bfloat16* __restrict__ src_x,                                         \
        const uint8_t* __restrict__ rhs_data,                                            \
        const uint8_t* __restrict__ rhs_scales_swizzled,                                 \
        const __nv_bfloat16* __restrict__ bias,                                          \
        __nv_bfloat16* __restrict__ output,                                              \
        int n,                                                                           \
        int k) {                                                                         \
        mxfp8_decode_m1_impl<__nv_bfloat16, __nv_bfloat16, WPR, RPB>(                    \
            src_x, rhs_data, rhs_scales_swizzled, bias, output, n, k);                   \
    }                                                                                    \
    extern "C" __global__ void mxfp8_decode_m1_##TAG##_bf16_f32(                         \
        const __nv_bfloat16* __restrict__ src_x,                                         \
        const uint8_t* __restrict__ rhs_data,                                            \
        const uint8_t* __restrict__ rhs_scales_swizzled,                                 \
        const float* __restrict__ bias,                                                  \
        float* __restrict__ output,                                                      \
        int n,                                                                           \
        int k) {                                                                         \
        mxfp8_decode_m1_impl<__nv_bfloat16, float, WPR, RPB>(                            \
            src_x, rhs_data, rhs_scales_swizzled, bias, output, n, k);                   \
    }                                                                                    \
    extern "C" __global__ void mxfp8_decode_m1_##TAG##_f32_f32(                          \
        const float* __restrict__ src_x,                                                 \
        const uint8_t* __restrict__ rhs_data,                                            \
        const uint8_t* __restrict__ rhs_scales_swizzled,                                 \
        const float* __restrict__ bias,                                                  \
        float* __restrict__ output,                                                      \
        int n,                                                                           \
        int k) {                                                                         \
        mxfp8_decode_m1_impl<float, float, WPR, RPB>(                                    \
            src_x, rhs_data, rhs_scales_swizzled, bias, output, n, k);                   \
    }

DEFINE_DECODE_M1_VARIANT(w1r8, 1, 8)
DEFINE_DECODE_M1_VARIANT(w2r4, 2, 4)
DEFINE_DECODE_M1_VARIANT(w4r1, 4, 1)

#undef DEFINE_DECODE_M1_VARIANT

template <typename OutT>
__device__ __forceinline__ void mxfp8_matmul_t_swizzled_impl(
    const uint8_t* __restrict__ lhs_data,
    const uint8_t* __restrict__ lhs_scales_swizzled,
    const uint8_t* __restrict__ rhs_data,
    const uint8_t* __restrict__ rhs_scales_swizzled,
    const OutT* __restrict__ bias,
    OutT* __restrict__ output,
    int m,
    int n,
    int k) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int out_col = blockIdx.x * 4 + warp;
    const int row = blockIdx.y;
    if (out_col >= n || row >= m) return;

    const int k_blocks = k >> 5;
    const int k_blocks_pad = (k_blocks + 3) & ~3;
    const size_t k_tiles = static_cast<size_t>(k_blocks_pad >> 2);

    const uint8_t* a_row = lhs_data + static_cast<size_t>(row) * k;
    const uint8_t* w_row = rhs_data + static_cast<size_t>(out_col) * k;

    const int a_tile_r = row >> 7;
    const int a_in_r = row & 127;
    const size_t a_scale_row_base =
        static_cast<size_t>(a_tile_r) * k_tiles * 512u +
        static_cast<size_t>((a_in_r & 31) * 16 + (a_in_r >> 5) * 4);

    const int w_tile_r = out_col >> 7;
    const int w_in_r = out_col & 127;
    const size_t w_scale_row_base =
        static_cast<size_t>(w_tile_r) * k_tiles * 512u +
        static_cast<size_t>((w_in_r & 31) * 16 + (w_in_r >> 5) * 4);

    const int lane_half_block = lane >> 1;
    const int lane_tile_c = lane_half_block >> 2;
    const int lane_in_c = lane_half_block & 3;

    float acc = 0.0f;
    int k_base = 0;
    for (; k_base + 512 <= k; k_base += 512) {
        const size_t elem_off = static_cast<size_t>(k_base) + static_cast<size_t>(lane) * 16u;
        const uint4 a_vec = *reinterpret_cast<const uint4*>(a_row + elem_off);
        const uint4 w_vec = *reinterpret_cast<const uint4*>(w_row + elem_off);
        const float partial = dot16_e4m3(a_vec, w_vec);

        const size_t tile_off =
            static_cast<size_t>((k_base >> 7) + lane_tile_c) * 512u + lane_in_c;
        const uint8_t sa = lhs_scales_swizzled[a_scale_row_base + tile_off];
        const uint8_t sw = rhs_scales_swizzled[w_scale_row_base + tile_off];
        acc += scale_pair_f32(partial, sa, sw);
    }

    const int rem = k - k_base;
    if (rem > 0 && lane * 16 < rem) {
        const size_t elem_off = static_cast<size_t>(k_base) + static_cast<size_t>(lane) * 16u;
        const uint4 a_vec = *reinterpret_cast<const uint4*>(a_row + elem_off);
        const uint4 w_vec = *reinterpret_cast<const uint4*>(w_row + elem_off);
        const float partial = dot16_e4m3(a_vec, w_vec);

        const size_t tile_off =
            static_cast<size_t>((k_base >> 7) + lane_tile_c) * 512u + lane_in_c;
        const uint8_t sa = lhs_scales_swizzled[a_scale_row_base + tile_off];
        const uint8_t sw = rhs_scales_swizzled[w_scale_row_base + tile_off];
        acc += scale_pair_f32(partial, sa, sw);
    }

    acc = warp_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) {
            acc += load_f32(bias, static_cast<size_t>(out_col));
        }
        store_f32(output, static_cast<size_t>(row) * n + out_col, acc);
    }
}

extern "C" __global__ void mxfp8_matmul_t_swizzled_f32(
    const uint8_t* __restrict__ lhs_data,
    const uint8_t* __restrict__ lhs_scales_swizzled,
    const uint8_t* __restrict__ rhs_data,
    const uint8_t* __restrict__ rhs_scales_swizzled,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int m,
    int n,
    int k) {
    mxfp8_matmul_t_swizzled_impl(
        lhs_data, lhs_scales_swizzled, rhs_data, rhs_scales_swizzled, bias, output, m, n, k);
}

extern "C" __global__ void mxfp8_matmul_t_swizzled_bf16(
    const uint8_t* __restrict__ lhs_data,
    const uint8_t* __restrict__ lhs_scales_swizzled,
    const uint8_t* __restrict__ rhs_data,
    const uint8_t* __restrict__ rhs_scales_swizzled,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ output,
    int m,
    int n,
    int k) {
    mxfp8_matmul_t_swizzled_impl(
        lhs_data, lhs_scales_swizzled, rhs_data, rhs_scales_swizzled, bias, output, m, n, k);
}
