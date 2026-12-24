// SPDX-License-Identifier: MIT

//! 4-column-interleaved AVX2/FMA q8_0 dot products — the latency-hungry twin
//! of candle's `vec_dot_q8_0_q8_0`, bit-identical per column.
//!
//! ggml's AVX2 dot keeps one 8-lane FMA accumulator per column; a column's
//! 32-element block chain (load → maddubs → madd → FMA) is a dependent
//! ~15-25-cycle sequence, and decode gemvs are latency-bound (the ~35 MB
//! weight working set is L3-sized, so loads miss often). Processing four
//! output columns in one pass gives the CPU four independent accumulator
//! chains to overlap. Each column still sees the same block order, the same
//! `d = f32(x.d) * f32(y.d)`, the same maddubs/madd/FMA sequence and the same
//! final horizontal sum — so results are bit-identical to candle's per-column
//! kernel (unit-tested against `k_quants::matmul`).
//!
//! The SIMD helpers are verbatim copies of candle-core's `quantized/avx.rs`
//! (themselves ports of ggml's AVX2 kernels). `BlockQ8_0`'s fields are
//! crate-private, so blocks are read through their repr(C) layout — u16 f16
//! scale at offset 0, 32 × i8 at offset 2, 34 bytes total (candle asserts the
//! size).

use candle_core::quantized::k_quants::BlockQ8_0;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use half::f16;

/// `size_of::<BlockQ8_0>()` — repr(C): f16 d + [i8; 32], no padding.
#[cfg(target_arch = "x86_64")]
const BLK: usize = 34;

/// Four q8_0 dot products over the same activation blocks `xs`, sharing one
/// pass over them. `nb` = blocks per side (k/32). Bit-identical to four
/// sequential [`BlockQ8_0::vec_dot`] calls.
pub fn q8_dot4(xs: &[BlockQ8_0], ys: [&[BlockQ8_0]; 4], nb: usize) -> (f32, f32, f32, f32) {
    debug_assert!(xs.len() >= nb && ys.iter().all(|y| y.len() >= nb));
    #[cfg(target_arch = "x86_64")]
    {
        use candle_core::quantized::k_quants::GgmlType;
        // SAFETY: the pointers come from `&[BlockQ8_0]` slices of at least
        // `nb` elements each; the impls read only their 34-byte repr(C)
        // blocks, unaligned-safe (loadu + byte reads).
        if is_x86_feature_detected!("avxvnni") {
            // ggml's AVX-VNNI path (`arch/x86/quants.c`: dpbusd for the
            // u8×s8 block dot) — the int32 block sums are exact integers,
            // so this is bit-identical to the maddubs/madd path below.
            return unsafe {
                q8_dot4_impl_vnni(
                    xs.as_ptr(),
                    ys[0].as_ptr(),
                    ys[1].as_ptr(),
                    ys[2].as_ptr(),
                    ys[3].as_ptr(),
                    nb,
                )
            };
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe {
                q8_dot4_impl(
                    xs.as_ptr(),
                    ys[0].as_ptr(),
                    ys[1].as_ptr(),
                    ys[2].as_ptr(),
                    ys[3].as_ptr(),
                    nb,
                )
            };
        }
        (
            BlockQ8_0::vec_dot(nb * 32, xs, ys[0]),
            BlockQ8_0::vec_dot(nb * 32, xs, ys[1]),
            BlockQ8_0::vec_dot(nb * 32, xs, ys[2]),
            BlockQ8_0::vec_dot(nb * 32, xs, ys[3]),
        )
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        use candle_core::quantized::k_quants::GgmlType;
        (
            BlockQ8_0::vec_dot(nb * 32, xs, ys[0]),
            BlockQ8_0::vec_dot(nb * 32, xs, ys[1]),
            BlockQ8_0::vec_dot(nb * 32, xs, ys[2]),
            BlockQ8_0::vec_dot(nb * 32, xs, ys[3]),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn sum_i16_pairs_float(x: __m256i) -> __m256 {
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let summed_pairs = _mm256_madd_epi16(ones, x);
        _mm256_cvtepi32_ps(summed_pairs)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn mul_sum_i8_pairs_float(x: __m256i, y: __m256i) -> __m256 {
    unsafe {
        let ax = _mm256_sign_epi8(x, x);
        let sy = _mm256_sign_epi8(y, x);
        let dot = _mm256_maddubs_epi16(ax, sy);
        sum_i16_pairs_float(dot)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum_float_8(x: __m256) -> f32 {
    unsafe {
        let res = _mm256_extractf128_ps(x, 1);
        let res = _mm_add_ps(res, _mm256_castps256_ps128(x));
        let res = _mm_add_ps(res, _mm_movehl_ps(res, res));
        let res = _mm_add_ss(res, _mm_movehdup_ps(res));
        _mm_cvtss_f32(res)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avxvnni")]
unsafe fn mul_sum_i8_pairs_float_vnni(x: __m256i, y: __m256i) -> __m256 {
    unsafe {
        let ax = _mm256_sign_epi8(x, x);
        let sy = _mm256_sign_epi8(y, x);
        let zero = _mm256_setzero_si256();
        // u8×s8 four-way dot into int32 lanes — ggml's AVX-VNNI kernel.
        let summed = _mm256_dpbusd_avx_epi32(zero, ax, sy);
        _mm256_cvtepi32_ps(summed)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn q8_dot4_impl_vnni(
    xs: *const BlockQ8_0,
    y0: *const BlockQ8_0,
    y1: *const BlockQ8_0,
    y2: *const BlockQ8_0,
    y3: *const BlockQ8_0,
    nb: usize,
) -> (f32, f32, f32, f32) {
  unsafe {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    for i in 0..nb {
        let xb = (xs as *const u8).add(i * BLK);
        let bx = _mm256_loadu_si256(xb.add(2).cast::<__m256i>());
        let fdx = f16::from_bits(u16::from_le_bytes([*xb, *xb.add(1)])).to_f32();
        macro_rules! col {
            ($yptr:expr, $acc:expr) => {{
                let yb = ($yptr as *const u8).add(i * BLK);
                let by = _mm256_loadu_si256(yb.add(2).cast::<__m256i>());
                let dy = f16::from_bits(u16::from_le_bytes([*yb, *yb.add(1)])).to_f32();
                let d = _mm256_set1_ps(fdx * dy);
                let q = mul_sum_i8_pairs_float_vnni(bx, by);
                _mm256_fmadd_ps(d, q, $acc)
            }};
        }
        acc0 = col!(y0, acc0);
        acc1 = col!(y1, acc1);
        acc2 = col!(y2, acc2);
        acc3 = col!(y3, acc3);
    }
    (
        hsum_float_8(acc0),
        hsum_float_8(acc1),
        hsum_float_8(acc2),
        hsum_float_8(acc3),
    )
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q8_dot4_impl(
    xs: *const BlockQ8_0,
    y0: *const BlockQ8_0,
    y1: *const BlockQ8_0,
    y2: *const BlockQ8_0,
    y3: *const BlockQ8_0,
    nb: usize,
) -> (f32, f32, f32, f32) {
  unsafe {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    for i in 0..nb {
        let xb = (xs as *const u8).add(i * BLK);
        let bx = _mm256_loadu_si256(xb.add(2).cast::<__m256i>());
        let fdx = f16::from_bits(u16::from_le_bytes([*xb, *xb.add(1)])).to_f32();
        macro_rules! col {
            ($yptr:expr, $acc:expr) => {{
                let yb = ($yptr as *const u8).add(i * BLK);
                let by = _mm256_loadu_si256(yb.add(2).cast::<__m256i>());
                let dy = f16::from_bits(u16::from_le_bytes([*yb, *yb.add(1)])).to_f32();
                let d = _mm256_set1_ps(fdx * dy);
                let q = mul_sum_i8_pairs_float(bx, by);
                _mm256_fmadd_ps(d, q, $acc)
            }};
        }
        acc0 = col!(y0, acc0);
        acc1 = col!(y1, acc1);
        acc2 = col!(y2, acc2);
        acc3 = col!(y3, acc3);
    }
    (
        hsum_float_8(acc0),
        hsum_float_8(acc1),
        hsum_float_8(acc2),
        hsum_float_8(acc3),
    )
  }
}