// SPDX-License-Identifier: MIT

//! Micro-benchmark comparing `Mxfp8Linear` against standard `BF16` `Linear` on
//! CUDA across Decode (`M=1`) and Prefill (`M=128`, `M=512`) workloads.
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
fn bench_layer<F>(device: &Device, iters: usize, mut run: F) -> anyhow::Result<f64>
where
    F: FnMut() -> crane_core::candle_core::Result<Tensor>,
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
    Ok(start.elapsed().as_secs_f64() * 1000.0 / iters as f64)
}

#[cfg(feature = "cuda")]
fn main() -> anyhow::Result<()> {
    let out_features = arg(1, 2048);
    let in_features = arg(2, 2048);
    let iters = arg(3, 100);
    let device = Device::new_cuda(0)?;

    let w_f32 = Tensor::randn(0.0f32, 0.02, (out_features, in_features), &device)?;
    let w_bf16 = w_f32.to_dtype(DType::BF16)?;

    let bf16_linear = Linear::new(w_bf16, None);
    let fp8_linear = Mxfp8Linear::from_weight(&w_f32, None)?;

    let bf16_mib = (out_features * in_features * 2) as f64 / (1024.0 * 1024.0);
    let fp8_bytes = out_features * in_features + out_features * (in_features / MXFP8_BLOCK_SIZE);
    let fp8_mib = fp8_bytes as f64 / (1024.0 * 1024.0);

    println!(
        "MXFP8 vs BF16 CUDA  shape=[{out_features}x{in_features}] iters={iters}  \
         weights: BF16={bf16_mib:.2} MiB vs MXFP8={fp8_mib:.2} MiB ({:.1}% saved)",
        (1.0 - fp8_mib / bf16_mib) * 100.0
    );

    for m in [1usize, 128, 512, 2048] {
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

    Ok(())
}
