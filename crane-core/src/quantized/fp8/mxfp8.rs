// SPDX-License-Identifier: MIT

//! OCP Microscaling FP8 (`MXFP8`, E4M3 elements with E8M0 shared block scales)
//! CPU reference quantization and storage.

use super::e4m3::Fp8E4M3;
use super::e8m0::E8M0;
use candle_core::{Result, bail};

/// Number of FP8 elements per MXFP8 scaling block (OCP MX v1.0 / v1.1).
pub const MXFP8_BLOCK_SIZE: usize = 32;
const F32_BIAS: i32 = 127;
const E4M3_EMAX: i32 = 8;
/// 23-bit IEEE-754 `f32` mantissa of `1.75` (`448.0 / 256.0`): values with
/// mantissa strictly greater than this exceed E4M3's max (`448.0`) at the
/// floor scale and trigger OCP MX v1.1 `expAdj = 1`.
const E4M3_MAX_MANTISSA_F32: u32 = 0x60_0000;

/// Row-major MXFP8 matrix storing element bytes (`data`) and shared block
/// exponents (`scales`) in separate contiguous buffers (`SoA` layout) suitable
/// for direct GPU upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mxfp8Matrix {
    rows: usize,
    cols: usize,
    data: Vec<Fp8E4M3>,
    scales: Vec<E8M0>,
}

impl Mxfp8Matrix {
    /// Quantizes one 32-element `f32` block to MXFP8 (E4M3 + E8M0) following
    /// OCP MX v1.1 (`shared_exp = floor(log2(max_abs)) - 8 + expAdj`,
    /// equivalent to `ceil(log2(max_abs / 448.0))`).
    #[must_use]
    pub fn quantize_block(vals: &[f32; MXFP8_BLOCK_SIZE]) -> ([Fp8E4M3; MXFP8_BLOCK_SIZE], E8M0) {
        if vals.iter().any(|v| !v.is_finite()) {
            ([Fp8E4M3::NAN; MXFP8_BLOCK_SIZE], E8M0::NAN)
        } else {
            let mut max = 0.0f32;
            for val in vals {
                if val.abs() > max {
                    max = val.abs();
                }
            }
            let max_bits = max.to_bits();
            let exp_adj = i32::from((max_bits & 0x7F_FFFF) > E4M3_MAX_MANTISSA_F32);
            let shared_exp =
                ((max_bits >> 23) & 0xFF).cast_signed() - (F32_BIAS + E4M3_EMAX) + exp_adj;
            let scale = E8M0::from_unbiased_exp(shared_exp);
            let scale_f32 = scale.to_f32();
            let quantized = vals.map(|v| Fp8E4M3::from_f32(v / scale_f32));
            (quantized, scale)
        }
    }

    /// Dequantizes one 32-element MXFP8 block back to `f32`.
    #[must_use]
    pub fn dequantize_block(
        blocks: &[Fp8E4M3; MXFP8_BLOCK_SIZE],
        scale: E8M0,
    ) -> [f32; MXFP8_BLOCK_SIZE] {
        if scale.is_nan() {
            [f32::NAN; MXFP8_BLOCK_SIZE]
        } else {
            let s = scale.to_f32();
            blocks.map(|val| s * val.to_f32())
        }
    }

    /// Quantizes a row-major `[rows, cols]` `f32` matrix into MXFP8.
    ///
    /// # Errors
    ///
    /// Returns an error if `cols` is not divisible by [`MXFP8_BLOCK_SIZE`] (32),
    /// if `rows * cols` overflows `usize`, or if `vals.len() != rows * cols`.
    pub fn from_f32(vals: &[f32], rows: usize, cols: usize) -> Result<Self> {
        if !cols.is_multiple_of(MXFP8_BLOCK_SIZE) {
            bail!("Columns must be cleanly divisible by block size {MXFP8_BLOCK_SIZE}");
        }

        if rows.checked_mul(cols) != Some(vals.len()) {
            bail!("Length of val must be the product of rows and cols");
        }

        let mut data = Vec::with_capacity(vals.len());
        let mut scales = Vec::with_capacity(vals.len() / MXFP8_BLOCK_SIZE);

        let (chunks, _) = vals.as_chunks::<MXFP8_BLOCK_SIZE>();

        for chunk in chunks {
            let (block, scale) = Self::quantize_block(chunk);
            data.extend_from_slice(&block);
            scales.push(scale);
        }

        Ok(Self {
            rows,
            cols,
            data,
            scales,
        })
    }

    /// Reconstructs an [`Mxfp8Matrix`] from raw E4M3 element bytes and E8M0
    /// scale bytes (e.g., when transferring a quantized weight back from GPU
    /// storage to CPU).
    ///
    /// # Errors
    ///
    /// Returns an error if `cols` is not divisible by [`MXFP8_BLOCK_SIZE`],
    /// if `rows * cols` overflows `usize`, or if `data`/`scales` lengths do not
    /// match `(rows, cols)`.
    pub fn from_parts(rows: usize, cols: usize, data: Vec<u8>, scales: Vec<u8>) -> Result<Self> {
        if !cols.is_multiple_of(MXFP8_BLOCK_SIZE) {
            bail!("Columns must be cleanly divisible by block size {MXFP8_BLOCK_SIZE}");
        }
        let expected_data = rows
            .checked_mul(cols)
            .ok_or_else(|| candle_core::Error::Msg("mxfp8 matrix size overflow".into()))?;
        let expected_scales = expected_data / MXFP8_BLOCK_SIZE;
        if data.len() != expected_data {
            bail!(
                "mxfp8 data length ({}) does not match {rows}x{cols} ({expected_data})",
                data.len()
            );
        }
        if scales.len() != expected_scales {
            bail!(
                "mxfp8 scales length ({}) does not match expected block count ({expected_scales})",
                scales.len()
            );
        }
        Ok(Self {
            rows,
            cols,
            data: data.into_iter().map(Fp8E4M3).collect(),
            scales: scales.into_iter().map(E8M0).collect(),
        })
    }

    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    #[must_use]
    pub fn data(&self) -> &[Fp8E4M3] {
        &self.data
    }

    #[must_use]
    pub fn scales(&self) -> &[E8M0] {
        &self.scales
    }

    #[must_use]
    pub fn to_f32(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.data.len());
        let (chunks, _) = self.data.as_chunks::<MXFP8_BLOCK_SIZE>();
        for (block, scale) in chunks.iter().zip(&self.scales) {
            let dequantized = Self::dequantize_block(block, *scale);
            out.extend_from_slice(&dequantized);
        }
        out
    }

    /// Computes the unscaled FP32 dot product of two 32-element `Fp8E4M3` blocks.
    #[must_use]
    pub fn block_dot_product(
        x: &[Fp8E4M3; MXFP8_BLOCK_SIZE],
        y: &[Fp8E4M3; MXFP8_BLOCK_SIZE],
    ) -> f32 {
        x.iter()
            .zip(y)
            .map(|(x_elm, y_elm)| x_elm.to_f32() * y_elm.to_f32())
            .sum()
    }

    /// Computes `Y = self @ rhs^T` (`[M, K] @ [N, K]^T -> [M, N]`) in row-major
    /// `f32` with FP32 accumulation across MXFP8 blocks (matching Blackwell W8A8
    /// block-scaled GEMM semantics).
    ///
    /// # Errors
    ///
    /// Returns an error if `self.cols != rhs.cols` or if `self.rows * rhs.rows`
    /// overflows `usize`.
    pub fn matmul_t(&self, rhs: &Self) -> Result<Vec<f32>> {
        if self.cols != rhs.cols {
            bail!(
                "mxfp8 matmul_t column mismatch: lhs is [{}x{}], rhs is [{}x{}]",
                self.rows,
                self.cols,
                rhs.rows,
                rhs.cols
            );
        }

        let out_len = self
            .rows
            .checked_mul(rhs.rows)
            .ok_or_else(|| candle_core::Error::Msg("mxfp8 matmul_t output size overflow".into()))?;
        let k_blocks = self.cols / MXFP8_BLOCK_SIZE;
        if k_blocks == 0 {
            return Ok(vec![0.0; out_len]);
        }

        let (lhs_blocks, _) = self.data.as_chunks::<MXFP8_BLOCK_SIZE>();
        let (rhs_blocks, _) = rhs.data.as_chunks::<MXFP8_BLOCK_SIZE>();
        let mut out = Vec::with_capacity(out_len);

        for (lhs_row_blocks, lhs_row_scales) in lhs_blocks
            .chunks_exact(k_blocks)
            .zip(self.scales.chunks_exact(k_blocks))
        {
            for (rhs_row_blocks, rhs_row_scales) in rhs_blocks
                .chunks_exact(k_blocks)
                .zip(rhs.scales.chunks_exact(k_blocks))
            {
                let mut acc = 0.0f32;
                for b in 0..k_blocks {
                    let dot = Self::block_dot_product(&lhs_row_blocks[b], &rhs_row_blocks[b]);
                    // Widen to f64 for the scale product so extreme E8M0 pairs
                    // (e.g. 2^100 * 2^100) do not overflow to Inf before scaling.
                    let scale_prod = f64::from(lhs_row_scales[b].to_f32())
                        * f64::from(rhs_row_scales[b].to_f32());
                    #[allow(clippy::cast_possible_truncation)]
                    let scaled = (f64::from(dot) * scale_prod) as f32;
                    acc += scaled;
                }
                out.push(acc);
            }
        }

        Ok(out)
    }

    #[must_use]
    pub fn data_bytes(&self) -> Vec<u8> {
        self.data.iter().map(|v| v.0).collect()
    }

    #[must_use]
    pub fn scales_bytes(&self) -> Vec<u8> {
        self.scales.iter().map(|s| s.0).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_all_zeros_and_negative_zero() {
        let (q, scale) = Mxfp8Matrix::quantize_block(&[0.0; MXFP8_BLOCK_SIZE]);
        assert_eq!(scale, E8M0(0x00));
        assert!(q.iter().all(|&el| el == Fp8E4M3::ZERO));
        let out = Mxfp8Matrix::dequantize_block(&q, scale);
        assert!(out.iter().all(|v| v.to_bits() == 0.0f32.to_bits()));

        let (q_neg, scale_neg) = Mxfp8Matrix::quantize_block(&[-0.0; MXFP8_BLOCK_SIZE]);
        assert_eq!(scale_neg, E8M0(0x00));
        assert!(q_neg.iter().all(|&el| el == Fp8E4M3(0x80)));
        let out_neg = Mxfp8Matrix::dequantize_block(&q_neg, scale_neg);
        assert!(out_neg.iter().all(|v| v.to_bits() == (-0.0f32).to_bits()));
    }

    #[test]
    fn block_exact_powers_of_two_and_shared_scale() {
        // Max is 448.0 (= 1.75 * 2^8) -> shared_exp = 8 - 8 = 0 -> scale = 1.0.
        let mut vals = [0.0f32; MXFP8_BLOCK_SIZE];
        vals[0] = 448.0;
        vals[1] = -448.0;
        vals[2] = 256.0;
        vals[3] = 1.5;
        vals[4] = -0.25;
        let (q, scale) = Mxfp8Matrix::quantize_block(&vals);
        assert_eq!(scale, E8M0::ONE);
        let out = Mxfp8Matrix::dequantize_block(&q, scale);
        for (got, expected) in out.iter().zip(&vals) {
            assert_eq!(got.to_bits(), expected.to_bits());
        }

        // Max is 1792.0 (= 1.75 * 2^10) -> shared_exp = 10 - 8 = 2 -> scale = 4.0.
        let mut scaled = [0.0f32; MXFP8_BLOCK_SIZE];
        scaled[0] = 1792.0;
        scaled[1] = -1024.0;
        scaled[2] = 4.0;
        scaled[3] = -2.0;
        let (q, scale) = Mxfp8Matrix::quantize_block(&scaled);
        assert_eq!(scale, E8M0::from_unbiased_exp(2));
        let out = Mxfp8Matrix::dequantize_block(&q, scale);
        for (got, expected) in out.iter().zip(&scaled) {
            assert_eq!(got.to_bits(), expected.to_bits());
        }

        // Tiny values around 2^-20 (would underflow plain unscaled FP8 E4M3).
        let base = 2.0f32.powi(-20);
        let mut tiny = [0.0f32; MXFP8_BLOCK_SIZE];
        tiny[0] = base;
        tiny[1] = -base * 0.5;
        tiny[2] = base * 1.5;
        let (q, scale) = Mxfp8Matrix::quantize_block(&tiny);
        assert_eq!(scale, E8M0::from_unbiased_exp(-28));
        let out = Mxfp8Matrix::dequantize_block(&q, scale);
        for (got, expected) in out.iter().zip(&tiny) {
            assert_eq!(got.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn block_ocp_v1_1_exp_adj_boundaries() {
        // Exactly 448.0 (mantissa == 0x60_0000): expAdj = 0 -> scale = 1.0, exact.
        let mut at_max = [0.0f32; MXFP8_BLOCK_SIZE];
        at_max[0] = 448.0;
        let (q, scale) = Mxfp8Matrix::quantize_block(&at_max);
        assert_eq!(scale, E8M0::ONE);
        assert_eq!(q[0], Fp8E4M3::MAX);

        // 1 ULP above 448.0 (mantissa == 0x60_0001): expAdj = 1 -> scale = 2.0.
        let mut above_max = [0.0f32; MXFP8_BLOCK_SIZE];
        above_max[0] = f32::from_bits(448.0f32.to_bits() + 1);
        let (_, scale) = Mxfp8Matrix::quantize_block(&above_max);
        assert_eq!(scale, E8M0::from_unbiased_exp(1));

        // 480.0 (= 1.875 * 2^8) gets expAdj = 1 -> scale = 2.0 -> 240.0 in E4M3 (exact!).
        let mut vals = [0.0f32; MXFP8_BLOCK_SIZE];
        vals[0] = 480.0;
        vals[1] = -480.0;
        vals[2] = 16.0;
        let (q, scale) = Mxfp8Matrix::quantize_block(&vals);
        assert_eq!(scale, E8M0::from_unbiased_exp(1));
        assert_eq!(q[0], Fp8E4M3::from_f32(240.0));
        assert_eq!(q[1], Fp8E4M3::from_f32(-240.0));

        let out = Mxfp8Matrix::dequantize_block(&q, scale);
        assert_eq!(out[0].to_bits(), 480.0f32.to_bits());
        assert_eq!(out[1].to_bits(), (-480.0f32).to_bits());
        assert_eq!(out[2].to_bits(), 16.0f32.to_bits());

        // 512.0 (= 1.0 * 2^9, mantissa == 0): expAdj = 0 -> shared_exp = 9 - 8 = 1 -> scale = 2.0.
        let mut next_pow2 = [0.0f32; MXFP8_BLOCK_SIZE];
        next_pow2[0] = 512.0;
        let (q, scale) = Mxfp8Matrix::quantize_block(&next_pow2);
        assert_eq!(scale, E8M0::from_unbiased_exp(1));
        assert_eq!(
            Mxfp8Matrix::dequantize_block(&q, scale)[0].to_bits(),
            512.0f32.to_bits()
        );
    }

    #[test]
    fn block_nan_and_inf_poison_whole_block() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut vals = [1.0f32; MXFP8_BLOCK_SIZE];
            vals[17] = bad;
            let (q, scale) = Mxfp8Matrix::quantize_block(&vals);
            assert_eq!(scale, E8M0::NAN);
            assert!(q.iter().all(|&el| el == Fp8E4M3::NAN));
            let out = Mxfp8Matrix::dequantize_block(&q, scale);
            assert!(out.iter().all(|v| v.is_nan()));
        }

        // E8M0::NAN must poison even zero elements on dequantization.
        let out = Mxfp8Matrix::dequantize_block(&[Fp8E4M3::ZERO; MXFP8_BLOCK_SIZE], E8M0::NAN);
        assert!(out.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn block_extreme_subnormal_and_f32_max() {
        // f32 subnormal (2^-130): scale clamps to E8M0(0x00) = 2^-127, element = 0.125.
        let sub = 2.0f32.powi(-130);
        let mut tiny = [0.0f32; MXFP8_BLOCK_SIZE];
        tiny[0] = sub;
        tiny[1] = -sub;
        let (q, scale) = Mxfp8Matrix::quantize_block(&tiny);
        assert_eq!(scale, E8M0(0x00));
        let out = Mxfp8Matrix::dequantize_block(&q, scale);
        assert_eq!(out[0].to_bits(), sub.to_bits());
        assert_eq!(out[1].to_bits(), (-sub).to_bits());

        // Large value near f32::MAX (240 * 2^120 = 1.875 * 2^127): expAdj = 1
        // gives scale = 2^120 and exact round-trip (no v1.0 clipping).
        let huge_exact = 240.0 * 2.0f32.powi(120);
        let mut huge = [0.0f32; MXFP8_BLOCK_SIZE];
        huge[0] = huge_exact;
        huge[1] = -huge_exact;
        let (q, scale) = Mxfp8Matrix::quantize_block(&huge);
        assert_eq!(scale, E8M0::from_unbiased_exp(120));
        let out = Mxfp8Matrix::dequantize_block(&q, scale);
        assert_eq!(out[0].to_bits(), huge_exact.to_bits());
        assert_eq!(out[1].to_bits(), (-huge_exact).to_bits());

        // f32::MAX (~2^128): exp_bits = 254, expAdj = 1 -> scale = 2^120,
        // quantized element is finite 256.0 (never NaN).
        let mut max_block = [0.0f32; MXFP8_BLOCK_SIZE];
        max_block[0] = f32::MAX;
        max_block[1] = -f32::MAX;
        let (q, scale) = Mxfp8Matrix::quantize_block(&max_block);
        assert_eq!(scale, E8M0::from_unbiased_exp(120));
        assert_eq!(q[0], Fp8E4M3::from_f32(256.0));
        assert_eq!(q[1], Fp8E4M3::from_f32(-256.0));
    }

    #[test]
    fn matrix_multi_row_independent_scales_and_roundtrip() -> Result<()> {
        // 2x64 matrix = 4 blocks with wildly different magnitudes (no scale pollution).
        let mut vals = vec![0.0f32; 2 * 64];
        // Row 0, block 0: ~2^-20
        vals[0] = 2.0f32.powi(-20);
        vals[1] = -2.0f32.powi(-21);
        // Row 0, block 1: ~2^20
        vals[32] = 2.0f32.powi(20);
        vals[33] = -2.0f32.powi(19);
        // Row 1, block 0: all zeros (already 0.0)
        // Row 1, block 1: ~1.0
        vals[96] = 1.5;
        vals[97] = -0.75;

        let mat = Mxfp8Matrix::from_f32(&vals, 2, 64)?;
        assert_eq!(mat.rows(), 2);
        assert_eq!(mat.cols(), 64);
        assert_eq!(mat.data().len(), 128);
        assert_eq!(mat.scales().len(), 4);
        assert_eq!(
            mat.scales(),
            &[
                E8M0::from_unbiased_exp(-28),
                E8M0::from_unbiased_exp(12),
                E8M0(0x00),
                E8M0::from_unbiased_exp(-8),
            ]
        );

        let out = mat.to_f32();
        assert_eq!(out.len(), vals.len());
        for (got, expected) in out.iter().zip(&vals) {
            assert_eq!(got.to_bits(), expected.to_bits());
        }
        Ok(())
    }

    #[test]
    fn matrix_validation_errors_and_empty() -> Result<()> {
        // Cols not divisible by 32.
        assert!(Mxfp8Matrix::from_f32(&[0.0; 32], 2, 16).is_err());

        // Length mismatch (too short / too long).
        assert!(Mxfp8Matrix::from_f32(&[0.0; 31], 1, 32).is_err());
        assert!(Mxfp8Matrix::from_f32(&[0.0; 33], 1, 32).is_err());

        // rows * cols overflow.
        assert!(Mxfp8Matrix::from_f32(&[], usize::MAX, 32).is_err());

        // Empty valid matrix (0 rows).
        let empty = Mxfp8Matrix::from_f32(&[], 0, 32)?;
        assert_eq!(empty.rows(), 0);
        assert_eq!(empty.cols(), 32);
        assert_eq!(empty.data(), &[]);
        assert_eq!(empty.scales(), &[]);
        assert!(matches!(empty.to_f32().as_slice(), []));
        Ok(())
    }

    #[test]
    fn matrix_quantization_relative_accuracy() -> Result<()> {
        // 4x128 smooth synthetic weights spanning negative/positive values.
        let vals: Vec<f32> = (0..4 * 128)
            .map(|i| {
                let x = f32::from(u16::try_from(i).unwrap_or(0));
                (x * 0.13).sin() * (1.0 + (x * 0.01))
            })
            .collect();

        let mat = Mxfp8Matrix::from_f32(&vals, 4, 128)?;
        let out = mat.to_f32();

        let err_sq: f64 = vals
            .iter()
            .zip(&out)
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum();
        let ref_sq: f64 = vals.iter().map(|&a| f64::from(a) * f64::from(a)).sum();
        let rel_l2 = (err_sq / ref_sq).sqrt();

        // E4M3 with 3 mantissa bits has ~2-4% RMS relative quantization error on smooth signals.
        assert!(rel_l2 < 0.05, "relative L2 error too high: {rel_l2}");
        Ok(())
    }

    #[test]
    fn matmul_t_exact_and_matches_dequantized_reference() -> Result<()> {
        // 2x64 @ 3x64^T -> 2x3 with exact E4M3-representable values per block.
        let mut lhs_vals = vec![0.0f32; 2 * 64];
        lhs_vals[0] = 2.0;
        lhs_vals[32] = 4.0;
        lhs_vals[64] = -1.5;
        lhs_vals[96] = 8.0;

        let mut rhs_vals = vec![0.0f32; 3 * 64];
        // Row 0: [3.0 @ 0, 1.0 @ 32] -> dot(lhs0)=10.0, dot(lhs1)=3.5
        rhs_vals[0] = 3.0;
        rhs_vals[32] = 1.0;
        // Row 1: [-2.0 @ 0, 0.5 @ 32] -> dot(lhs0)=-2.0, dot(lhs1)=7.0
        rhs_vals[64] = -2.0;
        rhs_vals[96] = 0.5;
        // Row 2: all zeros -> [0.0, 0.0]

        let lhs = Mxfp8Matrix::from_f32(&lhs_vals, 2, 64)?;
        let rhs = Mxfp8Matrix::from_f32(&rhs_vals, 3, 64)?;

        let out = lhs.matmul_t(&rhs)?;
        let expected = [10.0f32, -2.0, 0.0, 3.5, 7.0, 0.0];
        assert_eq!(out.len(), expected.len());
        for (got, exp) in out.iter().zip(&expected) {
            assert_eq!(got.to_bits(), exp.to_bits());
        }
        Ok(())
    }

    #[test]
    fn matmul_t_extreme_scales_nan_and_errors() -> Result<()> {
        // Extreme scales (2^100 and 2^100) with orthogonal non-zero positions
        // must produce 0.0 rather than 0.0 * Inf = NaN.
        let big = 2.0f32.powi(108); // shared_exp = 100
        let mut a = [0.0f32; MXFP8_BLOCK_SIZE];
        let mut b = [0.0f32; MXFP8_BLOCK_SIZE];
        a[0] = big;
        b[1] = big;
        let lhs = Mxfp8Matrix::from_f32(&a, 1, MXFP8_BLOCK_SIZE)?;
        let rhs = Mxfp8Matrix::from_f32(&b, 1, MXFP8_BLOCK_SIZE)?;
        let out = lhs.matmul_t(&rhs)?;
        assert_eq!(out[0].to_bits(), 0.0f32.to_bits());

        // Complementary extreme scales (2^100 * 2^-100 = 1.0) recover exact product.
        let small = 2.0f32.powi(-92); // shared_exp = -100
        let mut c = [0.0f32; MXFP8_BLOCK_SIZE];
        c[0] = small;
        let rhs_small = Mxfp8Matrix::from_f32(&c, 1, MXFP8_BLOCK_SIZE)?;
        let out = lhs.matmul_t(&rhs_small)?;
        let expected = 2.0f32.powi(16); // 2^108 * 2^-92
        assert_eq!(out[0].to_bits(), expected.to_bits());

        // NaN scale propagates NaN.
        let mut bad = [1.0f32; MXFP8_BLOCK_SIZE];
        bad[0] = f32::NAN;
        let lhs_nan = Mxfp8Matrix::from_f32(&bad, 1, MXFP8_BLOCK_SIZE)?;
        let out_nan = lhs_nan.matmul_t(&rhs_small)?;
        assert!(out_nan[0].is_nan());

        // Column mismatch fails.
        let wide = Mxfp8Matrix::from_f32(&vec![0.0; 64], 1, 64)?;
        assert!(lhs.matmul_t(&wide).is_err());

        // Zero-width (k_blocks == 0) returns zeros without panicking.
        let z_lhs = Mxfp8Matrix::from_f32(&[], 2, 0)?;
        let z_rhs = Mxfp8Matrix::from_f32(&[], 3, 0)?;
        assert_eq!(z_lhs.matmul_t(&z_rhs)?, vec![0.0; 6]);
        Ok(())
    }

    #[test]
    fn from_parts_roundtrip_and_validation() -> Result<()> {
        let vals: Vec<f32> = (0u16..64).map(|i| f32::from(i) * 0.25).collect();
        let mat = Mxfp8Matrix::from_f32(&vals, 2, 32)?;
        let rebuilt = Mxfp8Matrix::from_parts(2, 32, mat.data_bytes(), mat.scales_bytes())?;
        assert_eq!(rebuilt, mat);

        // Wrong data length, wrong scales length, bad cols.
        assert!(Mxfp8Matrix::from_parts(2, 32, vec![0; 63], vec![0; 2]).is_err());
        assert!(Mxfp8Matrix::from_parts(2, 32, vec![0; 64], vec![0; 1]).is_err());
        assert!(Mxfp8Matrix::from_parts(2, 16, vec![0; 32], vec![0; 1]).is_err());
        Ok(())
    }
}
