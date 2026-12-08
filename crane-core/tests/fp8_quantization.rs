// SPDX-License-Identifier: MIT

#![warn(clippy::pedantic)]

use crane_core::candle_core::{DType, Device, Module, Tensor};
use crane_core::candle_nn::Linear;
use crane_core::ops::LinearLayer;
use crane_core::ops::fp8::Mxfp8Linear;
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

#[test]
fn linear_layer_mxfp8_matches_standard_decode_and_prefill() -> crane_core::Result<()> {
    let dev = Device::Cpu;
    let (out_features, in_features) = (16usize, 64usize);

    let mut state = 0xCAFE_BABE_1234_5678u64;
    let mut next_val = || -> f32 {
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

    let w_vals: Vec<f32> = (0..out_features * in_features)
        .map(|_| next_val() * 0.5)
        .collect();
    let b_vals: Vec<f32> = (0..out_features).map(|_| next_val() * 0.1).collect();

    let w = Tensor::from_vec(w_vals, (out_features, in_features), &dev)?;
    let bias = Tensor::from_vec(b_vals, out_features, &dev)?;

    let std_layer = LinearLayer::Standard(Linear::new(w.clone(), Some(bias.clone())));
    let fp8_layer = LinearLayer::Mxfp8(Mxfp8Linear::from_weight(&w, Some(bias))?);

    // Check both decode ([1, 1, K]) and prefill ([2, 8, K]) in F32 and BF16.
    for shape in [&[1usize, 1, in_features][..], &[2, 8, in_features][..]] {
        let count: usize = shape.iter().product();
        let x_vals: Vec<f32> = (0..count).map(|_| next_val()).collect();
        let x_f32 = Tensor::from_vec(x_vals, shape, &dev)?;

        let y_ref = std_layer.forward(&x_f32)?.flatten_all()?.to_vec1::<f32>()?;
        let y_got = fp8_layer.forward(&x_f32)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(y_ref.len(), y_got.len());

        let err_sq: f64 = y_ref
            .iter()
            .zip(&y_got)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum();
        let ref_sq: f64 = y_ref.iter().map(|&a| f64::from(a).powi(2)).sum();
        let rel_l2 = (err_sq / ref_sq).sqrt();
        assert!(
            rel_l2 < 0.06,
            "LinearLayer::Mxfp8 relative L2 error too high for shape {shape:?}: {rel_l2}"
        );

        let x_bf16 = x_f32.to_dtype(DType::BF16)?;
        let y_bf16 = fp8_layer.forward(&x_bf16)?;
        assert_eq!(y_bf16.dtype(), DType::BF16);
        assert_eq!(y_bf16.dims(), &[shape[0], shape[1], out_features]);

        let y_f32 = fp8_layer.forward_f32(&x_bf16)?;
        assert_eq!(y_f32.dtype(), DType::F32);
    }

    Ok(())
}

/// Independent exact-f64 reference E4M3 encoder (no bit-twiddling): evaluates
/// all 127 non-negative E4M3 magnitudes from the OCP formula and selects the
/// closest one with IEEE round-to-nearest-even tie breaking and saturation.
fn reference_e4m3_from_f32(val: f32) -> Fp8E4M3 {
    if val.is_nan() {
        return Fp8E4M3::NAN;
    }
    let sign_bit: u8 = if val.is_sign_negative() { 0x80 } else { 0x00 };
    let abs = f64::from(val.abs());
    if abs >= 448.0 {
        return Fp8E4M3(sign_bit | 0x7E);
    }

    let mut best_code = 0u8;
    let mut best_dist = f64::INFINITY;
    for raw in 0u8..=0x7Eu8 {
        let e = i32::from((raw >> 3) & 0xF);
        let m = f64::from(raw & 0x7);
        let candidate = if e == 0 {
            m * 2.0f64.powi(-9)
        } else {
            (1.0 + m / 8.0) * 2.0f64.powi(e - 7)
        };
        let dist = (abs - candidate).abs();
        let better_tie = (dist - best_dist).abs() == 0.0 && (raw & 1) == 0;
        if dist < best_dist || better_tie {
            best_dist = dist;
            best_code = raw;
        }
    }
    Fp8E4M3(sign_bit | best_code)
}

#[test]
fn e4m3_matches_exact_f64_reference_oracle() {
    // 1. Every finite E4M3 value, every exact midpoint between adjacent E4M3
    //    values, and +/- 1 f32 ULP around every midpoint (both signs).
    let mut grid = [0.0f32; 127];
    for (raw, slot) in grid.iter_mut().enumerate() {
        let code = u8::try_from(raw).unwrap_or(0);
        *slot = Fp8E4M3(code).to_f32();
    }

    let mut probe_values = vec![0.0f32, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    for i in 0..grid.len() {
        let v = grid[i];
        probe_values.push(v);
        probe_values.push(-v);
        if i + 1 < grid.len() {
            #[allow(clippy::cast_possible_truncation)]
            let mid = f64::midpoint(f64::from(v), f64::from(grid[i + 1])) as f32;
            let below = f32::from_bits(mid.to_bits() - 1);
            let above = f32::from_bits(mid.to_bits() + 1);
            for p in [below, mid, above] {
                probe_values.push(p);
                probe_values.push(-p);
            }
        }
    }

    // 2. 10,000 pseudo-random floats spanning subnormals through overflow.
    let mut state = 0xDEAD_BEEF_CAFE_0001u64;
    for _ in 0..10_000 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let sign = if (state >> 63) == 1 { -1.0f32 } else { 1.0f32 };
        // Exponents spanning 2^-14..2^10 covers underflow, subnormals, normals, overflow.
        let exp = i32::try_from((state >> 56) % 25).unwrap_or(0) - 14;
        let mant = 1.0 + f32::from(u16::try_from((state >> 32) & 0xFFFF).unwrap_or(0)) / 65536.0;
        probe_values.push(sign * mant * 2.0f32.powi(exp));
    }

    for val in probe_values {
        assert_eq!(
            Fp8E4M3::from_f32(val),
            reference_e4m3_from_f32(val),
            "E4M3 oracle mismatch for {val} ({:#010x})",
            val.to_bits()
        );
    }
}

#[test]
fn mxfp8_scale_matches_f64_ceil_reference_across_all_binades() {
    // Independent f64 reference for OCP MX v1.1 expAdj scale:
    //   shared_exp = clamp(ceil(log2(max_abs / 448.0)), -127, 127)
    let mut test_maxes = vec![0.0f32, f32::MIN_POSITIVE, f32::MAX, 2.0f32.powi(-140)];
    for exp in -126..=126 {
        let base = 2.0f32.powi(exp);
        let edge = 1.75 * base; // exact E4M3 max mantissa boundary (0x60_0000)
        test_maxes.push(base);
        test_maxes.push(f32::from_bits(edge.to_bits() - 1));
        test_maxes.push(edge);
        test_maxes.push(f32::from_bits(edge.to_bits() + 1));
        test_maxes.push(1.875 * base);
    }

    for max_abs in test_maxes {
        let mut block = [0.0f32; MXFP8_BLOCK_SIZE];
        block[0] = max_abs;
        let (_, scale) = Mxfp8Matrix::quantize_block(&block);

        let expected = if max_abs == 0.0 {
            E8M0(0x00)
        } else {
            #[allow(clippy::cast_possible_truncation)]
            let exp = (f64::from(max_abs) / 448.0_f64).log2().ceil() as i32;
            E8M0::from_unbiased_exp(exp)
        };
        assert_eq!(
            scale,
            expected,
            "MXFP8 v1.1 scale mismatch for max_abs={max_abs:e} ({:#010x})",
            max_abs.to_bits()
        );
    }
}

#[cfg(feature = "cuda")]
fn assert_cuda_shape_matches_cpu(
    ref_linear: &Mxfp8Linear,
    cuda_linear: &Mxfp8Linear,
    ref_bf16_linear: &Mxfp8Linear,
    cuda_bf16_linear: &Mxfp8Linear,
    host_x: &Tensor,
    cpu: &Device,
    cuda: &Device,
) -> crane_core::Result<()> {
    let shape = host_x.dims();
    let (out_features, in_features) = (ref_linear.out_features(), ref_linear.in_features());
    let device_x = host_x.to_device(cuda)?;

    // 1. F32 input -> F32 output must match CPU reference within 1e-4.
    let host_y = ref_linear
        .forward_f32(host_x)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let device_y = cuda_linear
        .forward_f32(&device_x)?
        .to_device(cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert_eq!(host_y.len(), device_y.len());
    let max_diff = host_y
        .iter()
        .zip(&device_y)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "CUDA MXFP8 F32 diverged on weight=({out_features}x{in_features}) shape={shape:?}: max_abs_diff={max_diff}"
    );

    // 2. BF16 input -> F32 output must match CPU BF16-input reference within 1e-4.
    let input_bf16_host = host_x.to_dtype(DType::BF16)?;
    let input_bf16_cuda = input_bf16_host.to_device(cuda)?;
    let host_y_bf16_f32 = ref_linear
        .forward_f32(&input_bf16_host)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let device_y_bf16_f32 = cuda_linear
        .forward_f32(&input_bf16_cuda)?
        .to_device(cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let bf16_in_diff = host_y_bf16_f32
        .iter()
        .zip(&device_y_bf16_f32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        bf16_in_diff < 1e-4,
        "CUDA MXFP8 BF16->F32 diverged on weight=({out_features}x{in_features}) shape={shape:?}: max_abs_diff={bf16_in_diff}"
    );

    // 3. BF16 input + BF16 bias -> native BF16 output (fused epilogue / decode).
    let expected_bf16_out = ref_bf16_linear
        .forward(&input_bf16_host)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let cuda_bf16_tensor = cuda_bf16_linear.forward(&input_bf16_cuda)?;
    assert_eq!(cuda_bf16_tensor.dtype(), DType::BF16);
    assert!(cuda_bf16_tensor.device().is_cuda());
    let actual_bf16_out = cuda_bf16_tensor
        .to_dtype(DType::F32)?
        .to_device(cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let err_sq: f64 = expected_bf16_out
        .iter()
        .zip(&actual_bf16_out)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum();
    let ref_sq: f64 = expected_bf16_out
        .iter()
        .map(|&a| f64::from(a).powi(2))
        .sum();
    let rel_l2 = (err_sq / ref_sq.max(1e-12)).sqrt();
    assert!(
        rel_l2 < 1e-2,
        "CUDA MXFP8 BF16->BF16 diverged on weight=({out_features}x{in_features}) shape={shape:?}: rel_l2={rel_l2}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn assert_cuda_shared_matches_solo(
    layers: &[&Mxfp8Linear],
    host_x: &Tensor,
    cpu: &Device,
    cuda: &Device,
) -> crane_core::Result<()> {
    let x_bf16_cuda = host_x.to_dtype(DType::BF16)?.to_device(cuda)?;
    let shared_outs = Mxfp8Linear::forward_shared(layers, &x_bf16_cuda)?;
    assert_eq!(shared_outs.len(), layers.len());
    for (shared, &layer) in shared_outs.iter().zip(layers) {
        let solo = layer.forward(&x_bf16_cuda)?;
        let shared_vals = shared
            .to_dtype(DType::F32)?
            .to_device(cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let solo_vals = solo
            .to_dtype(DType::F32)?
            .to_device(cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let diff = shared_vals
            .iter()
            .zip(&solo_vals)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff < 1e-4,
            "CUDA forward_shared diverged from solo forward on shape={:?}: max_diff={diff}",
            host_x.dims()
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a CUDA GPU"]
fn cuda_mxfp8_linear_matches_cpu_reference() -> crane_core::Result<()> {
    let cpu = Device::Cpu;
    let cuda = Device::new_cuda(0)?;

    let mut state = 0x517C_C1B7_2722_0A95u64;
    let mut next_val = || -> f32 {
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

    // Cover all three M=1 decode geometries (w4r1: N<=512, w2r4: 512<N<=3072,
    // w1r8: N>3072), non-128-multiple dimensions, multi-tile 128x4 swizzle,
    // K%512 tails, and cuBLASLt Tensor Core prefill.
    for (out_features, in_features) in [(192usize, 160usize), (640, 640), (3200, 160)] {
        let w_vals: Vec<f32> = (0..out_features * in_features)
            .map(|_| next_val() * 0.5)
            .collect();
        let b_vals: Vec<f32> = (0..out_features).map(|_| next_val() * 0.1).collect();

        let weights_host = Tensor::from_vec(w_vals, (out_features, in_features), &cpu)?;
        let bias_host = Tensor::from_vec(b_vals, out_features, &cpu)?;

        let ref_linear = Mxfp8Linear::from_weight(&weights_host, Some(bias_host.clone()))?;
        let cuda_linear = ref_linear.to_device(&cuda)?;
        assert!(cuda_linear.weight().is_none());
        assert!(cuda_linear.cuda_tensors().is_some());

        // Round-trip Cuda -> Cpu preserves quantized weights and scales bit-for-bit.
        let roundtrip_host = cuda_linear.to_device(&cpu)?;
        assert_eq!(roundtrip_host.weight(), ref_linear.weight());

        // GPU-native from_weight must match CPU from_weight bit-for-bit (F32 & BF16).
        let gpu_direct = Mxfp8Linear::from_weight(&weights_host.to_device(&cuda)?, None)?;
        assert_eq!(gpu_direct.to_device(&cpu)?.weight(), ref_linear.weight());
        let weights_bf16_host = weights_host.to_dtype(DType::BF16)?;
        let ref_bf16_weights = Mxfp8Linear::from_weight(&weights_bf16_host, None)?;
        let cuda_bf16_weights =
            Mxfp8Linear::from_weight(&weights_bf16_host.to_device(&cuda)?, None)?;
        assert_eq!(
            cuda_bf16_weights.to_device(&cpu)?.weight(),
            ref_bf16_weights.weight()
        );

        let ref_bf16_linear =
            Mxfp8Linear::from_weight(&weights_host, Some(bias_host.to_dtype(DType::BF16)?))?;
        let cuda_bf16_linear = ref_bf16_linear.to_device(&cuda)?;

        let shapes: [&[usize]; 3] = [
            &[1, 1, in_features],  // single-launch fused M=1 decode
            &[5, in_features],     // non-128-multiple M prefill (padded scale tiles)
            &[2, 64, in_features], // M=128 exact-tile prefill (cuBLASLt SM120)
        ];

        for shape in shapes {
            let count: usize = shape.iter().product();
            let x_vals: Vec<f32> = (0..count).map(|_| next_val()).collect();
            let host_x = Tensor::from_vec(x_vals, shape, &cpu)?;
            assert_cuda_shape_matches_cpu(
                &ref_linear,
                &cuda_linear,
                &ref_bf16_linear,
                &cuda_bf16_linear,
                &host_x,
                &cpu,
                &cuda,
            )?;

            assert_cuda_shared_matches_solo(
                &[&cuda_linear, &cuda_bf16_linear],
                &host_x,
                &cpu,
                &cuda,
            )?;
        }
    }

    Ok(())
}
