// SPDX-License-Identifier: MIT

#![warn(clippy::pedantic)]

use crane_core::quantized::fp8::{E8M0, Fp8E4M3, MXFP8_BLOCK_SIZE, Mxfp8Matrix};

#[test]
fn public_api_exports_and_conversions() {
    assert_eq!(MXFP8_BLOCK_SIZE, 32);

    let x = Fp8E4M3::from_f32(1.5);
    assert_eq!(f32::from(x).to_bits(), 1.5f32.to_bits());
    assert!(!x.is_nan());
    assert!(Fp8E4M3::NAN.is_nan());

    let s = E8M0::from_unbiased_exp(3);
    assert_eq!(f32::from(s).to_bits(), 8.0f32.to_bits());
    assert!(!s.is_nan());
    assert!(E8M0::NAN.is_nan());
}

#[test]
fn mxfp8_reference_linear_accuracy() -> crane_core::Result<()> {
    // Small [M=8, K=128] @ [N=16, K=128]^T linear projection comparing MXFP8
    // quantized weights + activations against the full-precision f32 reference.
    // Uses a deterministic PRNG summed to a roughly Gaussian distribution (like
    // real transformer activations and weights).
    let (m, n, k) = (8usize, 16usize, 128usize);
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut next_bell = || -> f32 {
        let mut sum = 0.0f32;
        for _ in 0..4 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = f32::from(u16::try_from((state >> 48) & 0xFFFF).unwrap_or(0)) / 65536.0;
            sum += u - 0.5;
        }
        sum
    };

    let x_f32: Vec<f32> = (0..m * k).map(|_| next_bell()).collect();
    let w_f32: Vec<f32> = (0..n * k).map(|_| next_bell() * 0.25).collect();

    let x_mxfp8 = Mxfp8Matrix::from_f32(&x_f32, m, k)?;
    let w_mxfp8 = Mxfp8Matrix::from_f32(&w_f32, n, k)?;
    let y_mxfp8 = x_mxfp8.matmul_t(&w_mxfp8)?;

    let x_q = x_mxfp8.to_f32();
    let w_q = w_mxfp8.to_f32();

    let mut err_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut quant_sq = 0.0f64;
    let mut dot = 0.0f64;
    for row in 0..m {
        for out_row in 0..n {
            let mut y_ref = 0.0f64;
            let mut y_dequant = 0.0f64;
            for col in 0..k {
                y_ref += f64::from(x_f32[row * k + col]) * f64::from(w_f32[out_row * k + col]);
                y_dequant += f64::from(x_q[row * k + col]) * f64::from(w_q[out_row * k + col]);
            }
            let y_got = f64::from(y_mxfp8[row * n + out_row]);
            assert!(
                (y_got - y_dequant).abs() < 1e-5,
                "matmul_t drifted from dequantized reference: got {y_got}, expected {y_dequant}"
            );
            let diff = y_ref - y_got;
            err_sq += diff * diff;
            ref_sq += y_ref * y_ref;
            quant_sq += y_got * y_got;
            dot += y_ref * y_got;
        }
    }

    let rel_l2 = (err_sq / ref_sq).sqrt();
    let cosine = dot / (ref_sq.sqrt() * quant_sq.sqrt());
    assert!(
        rel_l2 < 0.06,
        "MXFP8 matmul relative L2 error too high: {rel_l2}"
    );
    assert!(
        cosine > 0.998,
        "MXFP8 matmul cosine similarity too low: {cosine}"
    );
    Ok(())
}
