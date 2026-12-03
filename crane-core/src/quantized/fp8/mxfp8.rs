// SPDX-License-Identifier: MIT

//! OCP Microscaling FP8 (`MXFP8`, E4M3 elements with E8M0 shared block scales)
//! CPU reference quantization and storage.

use super::e4m3::Fp8E4M3;
use super::e8m0::E8M0;
use candle_core::{Result, bail};

/// Number of FP8 elements per MXFP8 scaling block (OCP MX v1.0).
pub const MXFP8_BLOCK_SIZE: usize = 32;
const F32_BIAS: i32 = 127;
const E4M3_EMAX: i32 = 8;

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
    /// OCP MX v1.0 §6.3 (`shared_exp = floor(log2(max_abs)) - 8`).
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
            let shared_exp = ((max.to_bits() >> 23) & 0xFF).cast_signed() - (F32_BIAS + E4M3_EMAX);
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
    fn block_ocp_section_6_3_saturation_in_top_binade() {
        // 450.0 is in (448, 512): floor(log2(450)) = 8 -> shared_exp = 0 -> scale = 1.0.
        // Under OCP MX v1.0 §6.3, 450.0 saturates to E4M3::MAX (448.0).
        let mut vals = [0.0f32; MXFP8_BLOCK_SIZE];
        vals[0] = 450.0;
        vals[1] = -450.0;
        vals[2] = 16.0;
        let (q, scale) = Mxfp8Matrix::quantize_block(&vals);
        assert_eq!(scale, E8M0::ONE);
        assert_eq!(q[0], Fp8E4M3::MAX);
        assert_eq!(q[1], Fp8E4M3::MIN);

        let out = Mxfp8Matrix::dequantize_block(&q, scale);
        assert_eq!(out[0].to_bits(), 448.0f32.to_bits());
        assert_eq!(out[1].to_bits(), (-448.0f32).to_bits());
        assert_eq!(out[2].to_bits(), 16.0f32.to_bits());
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

        // f32::MAX (~2^128): exp_bits = 254 -> shared_exp = 119 -> finite scale 2^119.
        let mut huge = [0.0f32; MXFP8_BLOCK_SIZE];
        huge[0] = f32::MAX;
        huge[1] = -f32::MAX;
        let (q, scale) = Mxfp8Matrix::quantize_block(&huge);
        assert_eq!(scale, E8M0::from_unbiased_exp(119));
        let out = Mxfp8Matrix::dequantize_block(&q, scale);
        let expected = 448.0 * 2.0f32.powi(119);
        assert_eq!(out[0].to_bits(), expected.to_bits());
        assert_eq!(out[1].to_bits(), (-expected).to_bits());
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
        assert!(empty.data().is_empty());
        assert!(empty.scales().is_empty());
        assert!(empty.to_f32().is_empty());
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
}
