// SPDX-License-Identifier: MIT

//! Micro-benchmark comparing `Mxfp8Linear` against standard `BF16` `Linear` on
//! CUDA across Decode (`M=1`) and Prefill (`M=128, 238, 512, 854, 2048`), plus
//! a CUDA-event stage breakdown (activation quantization, GEMM, launch/alloc
//! overhead) and shared-input (`gate` + `up`) comparison at `M=238` and `M=854`.
//!
//! Usage: `cargo run --release --features cuda -p crane-core --bin fp8_bench -- [out_features] [in_features] [iters]`

#[cfg(not(feature = "cuda"))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("fp8_bench needs --features cuda")
}

#[cfg(feature = "cuda")]
use std::time::Instant;

#[cfg(feature = "cuda")]
use crane_core::candle_core::{DType, Device, Module, Tensor};
#[cfg(feature = "cuda")]
use crane_core::candle_nn::Linear;
#[cfg(feature = "cuda")]
use crane_core::ops::fp8::Mxfp8Linear;
#[cfg(feature = "cuda")]
use crane_core::quantized::fp8::MXFP8_BLOCK_SIZE;

#[cfg(feature = "cuda")]
fn arg(index: usize, default: usize) -> usize {
    std::env::args()
        .nth(index)
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

#[cfg(feature = "cuda")]
fn bench_layer<F, T>(device: &Device, iters: usize, mut run: F) -> anyhow::Result<f64>
where
    F: FnMut() -> crane_core::candle_core::Result<T>,
{
    for _ in 0..10 {
        std::hint::black_box(run()?);
    }
    device.synchronize()?;
    let start = Instant::now();
    for _ in 0..iters {
        std::hint::black_box(run()?);
    }
    device.synchronize()?;
    let iters_f64 = f64::from(u32::try_from(iters)?);
    Ok(start.elapsed().as_secs_f64() * 1000.0 / iters_f64)
}

#[cfg(feature = "cuda")]
fn main() -> anyhow::Result<()> {
    let out_features = arg(1, 2048);
    let in_features = arg(2, 2048);
    let iters = arg(3, 200);
    let device = Device::new_cuda(0)?;

    let w_f32 = Tensor::randn(0.0f32, 0.02, (out_features, in_features), &device)?;
    let w_bf16 = w_f32.to_dtype(DType::BF16)?;
    let w2_f32 = Tensor::randn(0.0f32, 0.02, (out_features, in_features), &device)?;
    let w2_bf16 = w2_f32.to_dtype(DType::BF16)?;

    let bf16_linear = Linear::new(w_bf16, None);
    let bf16_linear2 = Linear::new(w2_bf16, None);
    let fp8_linear = Mxfp8Linear::from_weight(&w_f32, None)?;
    let fp8_linear2 = Mxfp8Linear::from_weight(&w2_f32, None)?;

    let bf16_mib = (out_features * in_features * 2) as f64 / (1024.0 * 1024.0);
    let fp8_bytes = out_features * in_features + out_features * (in_features / MXFP8_BLOCK_SIZE);
    let fp8_mib = fp8_bytes as f64 / (1024.0 * 1024.0);

    println!(
        "MXFP8 vs BF16 CUDA  shape=[{out_features}x{in_features}] iters={iters}  \
         weights: BF16={bf16_mib:.2} MiB vs MXFP8={fp8_mib:.2} MiB ({:.1}% saved)",
        (1.0 - fp8_mib / bf16_mib) * 100.0
    );

    for m in [1usize, 128, 238, 512, 854, 2048] {
        let mode = if m == 1 { "decode" } else { "prefill" };
        let x_bf16 =
            Tensor::randn(0.0f32, 1.0, (m, in_features), &device)?.to_dtype(DType::BF16)?;

        let bf16_ms = bench_layer(&device, iters, || bf16_linear.forward(&x_bf16))?;
        let fp8_ms = bench_layer(&device, iters, || fp8_linear.forward(&x_bf16))?;

        let y_ref = bf16_linear
            .forward(&x_bf16)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let y_fp8 = fp8_linear
            .forward_f32(&x_bf16)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let err_sq: f64 = y_ref
            .iter()
            .zip(&y_fp8)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum();
        let ref_sq: f64 = y_ref.iter().map(|&a| f64::from(a).powi(2)).sum();
        let rel_l2 = (err_sq / ref_sq).sqrt();

        println!(
            "  {mode:<7} M={m:<4}  BF16={bf16_ms:7.3} ms  MXFP8={fp8_ms:7.3} ms  \
             ratio={:5.2}x  rel_l2={rel_l2:.4}",
            bf16_ms / fp8_ms
        );
    }

    println!(
        "\nPrefill stage breakdown & shared gate/up pair  shape=[{out_features}x{in_features}] iters={iters}:"
    );
    for m in [238usize, 854] {
        let x_bf16 =
            Tensor::randn(0.0f32, 1.0, (m, in_features), &device)?.to_dtype(DType::BF16)?;
        let solo = Mxfp8Linear::profile_cuda_prefill(&[&fp8_linear], &x_bf16, iters)?;
        let shared =
            Mxfp8Linear::profile_cuda_prefill(&[&fp8_linear, &fp8_linear2], &x_bf16, iters)?;

        let bf16_pair_ms = bench_layer(&device, iters, || {
            let a = bf16_linear.forward(&x_bf16)?;
            let b = bf16_linear2.forward(&x_bf16)?;
            Ok((a, b))
        })?;
        let separate_pair_ms = bench_layer(&device, iters, || {
            let a = fp8_linear.forward(&x_bf16)?;
            let b = fp8_linear2.forward(&x_bf16)?;
            Ok((a, b))
        })?;

        println!(
            "  M={m:<4} single:   quant={:.4} ms  gemm={:.4} ms  launch/alloc={:.4} ms  total={:.4} ms",
            solo.quant_gpu_ms, solo.gemm_gpu_ms, solo.overhead_ms, solo.total_wall_ms
        );
        println!(
            "  M={m:<4} pair(2x): BF16={bf16_pair_ms:.4} ms  MXFP8_separate={separate_pair_ms:.4} ms  \
             MXFP8_shared={:.4} ms  (quant={:.4} gemm={:.4} ovhd={:.4})  vs_BF16={:.2}x  shared_gain={:.2}x",
            shared.total_wall_ms,
            shared.quant_gpu_ms,
            shared.gemm_gpu_ms,
            shared.overhead_ms,
            bf16_pair_ms / shared.total_wall_ms,
            separate_pair_ms / shared.total_wall_ms,
        );
    }

    Ok(())
}
