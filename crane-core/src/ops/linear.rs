//! Polymorphic linear layer shared by the safetensors, in-situ-quantized (ISQ)
//! and GGUF loading paths.
//!
//! [`LinearLayer`] lives here (rather than in a model module) so that shared
//! ops like [`crate::ops::gdn`] can use it without depending on a specific
//! model; `models::hunyuan_dense::modeling` re-exports it for its existing
//! users (hunyuan, qwen3).

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{Linear, VarBuilder, linear_no_bias};
use std::sync::Arc;

/// A `QMatMul` with an optional bias. `QMatMul` itself has no bias — Qwen2's
/// Q/K/V projections need this wrapper to be quantizable at all.
#[derive(Clone)]
pub struct QuantizedLinear {
    pub matmul: QMatMul,
    pub bias: Option<Tensor>,
}

impl QuantizedLinear {
    pub fn new(qmm: QMatMul) -> Self {
        Self {
            matmul: qmm,
            bias: None,
        }
    }

    pub fn with_bias(qmm: QMatMul, bias: Tensor) -> Self {
        Self {
            matmul: qmm,
            bias: Some(bias),
        }
    }

    /// Apply the quantized matmul + optional bias. `QMatMul` dequantizes to
    /// F32 internally and requires F32 input; we round-trip the input dtype
    /// so BF16/F16 activation pipelines keep their dtype downstream
    /// (residual adds, etc.).
    ///
    /// # Errors
    ///
    /// Returns an error if the dtype cast, quantized matmul, or bias add
    /// fails.
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let input_dtype = xs.dtype();
        // SYCL's quantized matmul takes an F16 activation directly and returns
        // the same dtype, so both casts are wasted kernel launches. Only when
        // the weight is still quantized: a dequantized `QMatMul` is a plain F32
        // `matmul` and does need the cast. `QMatMul::is_quantized` only exists
        // on the SYCL candle fork, hence the feature gate.
        #[cfg(feature = "sycl")]
        if xs.device().is_sycl() && input_dtype == DType::F16 && self.matmul.is_quantized() {
            let out = self.matmul.forward(xs)?;
            return match &self.bias {
                Some(b) => out.broadcast_add(&b.to_dtype(DType::F16)?),
                None => Ok(out),
            };
        }
        // Candle's CUDA MMVQ/MMQ kernels also take F16/BF16 activations (they
        // quantize to q8_1 themselves and round the F32 result to the input
        // dtype), so the round trip through F32 would be two extra launches
        // per projection: ~850 per decoded token on Qwen4-35B-A3B.
        #[cfg(feature = "cuda")]
        if self.cuda_takes_half_input(xs) {
            let out = self.matmul.forward(xs)?;
            return match &self.bias {
                Some(b) => out.broadcast_add(&b.to_dtype(input_dtype)?),
                None => Ok(out),
            };
        }
        let xs_f32 = if input_dtype != DType::F32 {
            xs.to_dtype(DType::F32)?
        } else {
            xs.clone()
        };
        let out = self.matmul.forward(&xs_f32)?;
        let out = match &self.bias {
            Some(b) => out.broadcast_add(&b.to_dtype(DType::F32)?)?,
            None => out,
        };
        if input_dtype != DType::F32 {
            out.to_dtype(input_dtype)
        } else {
            Ok(out)
        }
    }
}

#[cfg(feature = "cuda")]
impl QuantizedLinear {
    /// Whether Candle (0.11) runs this matmul in one of its fast quantized
    /// paths (`fast_mmvq`, `fast_mmq`) for a half-precision `xs`. Those paths
    /// accept a contiguous rank-2/3 F16/BF16 input for these weight formats;
    /// every other case reaches the legacy dequantize kernels, which take F32
    /// only, so it must keep the cast.
    fn cuda_takes_half_input(&self, xs: &Tensor) -> bool {
        let QMatMul::QTensor(w) = &self.matmul else {
            return false;
        };
        xs.device().is_cuda()
            && matches!(xs.dtype(), DType::F16 | DType::BF16)
            && matches!(xs.rank(), 2 | 3)
            && xs.is_contiguous()
            && matches!(
                w.dtype(),
                GgmlDType::Q4_0
                    | GgmlDType::Q4_1
                    | GgmlDType::Q5_0
                    | GgmlDType::Q5_1
                    | GgmlDType::Q8_0
                    | GgmlDType::Q2K
                    | GgmlDType::Q3K
                    | GgmlDType::Q4K
                    | GgmlDType::Q5K
                    | GgmlDType::Q6K
            )
    }
}

/// A linear layer that can be either a standard (f16/f32) Linear or a
/// quantized `QMatMul`. Both implement `Module::forward` identically from the
/// caller's perspective. This allows the same model code to serve both
/// safetensors and GGUF weights with zero duplication.
#[derive(Clone)]
pub enum LinearLayer {
    Standard(Linear),
    Quantized(QuantizedLinear),
    Ternary(crate::quantized::ternary::TernaryLinear),
    /// llama.cpp i-quant weight kept in its packed encoding (CUDA only;
    /// see [`crate::quantized::iquant::IQuantLinear`]).
    IQuant(crate::quantized::iquant::IQuantLinear),
    /// OCP Microscaling FP8 (`MXFP8`, E4M3 + E8M0 block-scaled) linear layer.
    Mxfp8(crate::ops::fp8::Mxfp8Linear),
}

impl LinearLayer {
    /// Construct a bias-free [`LinearLayer::Quantized`] (the common case —
    /// GGUF loaders for non-Qwen2 models, etc.).
    pub fn quantized(qmm: QMatMul) -> Self {
        Self::Quantized(QuantizedLinear::new(qmm))
    }

    /// Construct a [`LinearLayer::Quantized`] with a bias carried over
    /// unquantized. Used by Qwen2's Q/K/V projections — `QMatMul` has no
    /// bias of its own, so the bias lives alongside in the wrapper.
    pub fn quantized_with_bias(qmm: QMatMul, bias: Tensor) -> Self {
        Self::Quantized(QuantizedLinear::with_bias(qmm, bias))
    }

    /// Moves this layer's weights to `device`, in `dtype`.
    ///
    /// `Standard` moves its tensors directly, casting to `dtype`. `QTensor`
    /// has no device-transfer primitive, so `Quantized` dequantizes (via
    /// `QMatMul::dequantize_f16`, then casts to `dtype`) and returns a
    /// `Standard` layer on `device` — this loses the quantized memory
    /// footprint for the moved weight, a deliberate tradeoff for promoting
    /// an expert from CPU to GPU once real headroom is known (see
    /// `Qwen3Model::promote_experts_to_gpu`). `dtype` must match the
    /// model's compute dtype: candle's matmul requires both operands to
    /// share a dtype, so a promoted weight left in the wrong dtype fails
    /// on its very next forward pass.
    ///
    /// # Errors
    ///
    /// Returns an error if the dequantization, dtype cast, or device
    /// transfer fails.
    pub fn to_device(&self, device: &Device, dtype: DType) -> Result<LinearLayer> {
        match self {
            Self::Standard(l) => {
                let weight = l.weight().to_device(device)?.to_dtype(dtype)?;
                let bias = l
                    .bias()
                    .map(|b| b.to_device(device)?.to_dtype(dtype))
                    .transpose()?;
                Ok(Self::Standard(Linear::new(weight, bias)))
            },
            Self::Quantized(q) => {
                let weight = q
                    .matmul
                    .dequantize_f16()?
                    .to_device(device)?
                    .to_dtype(dtype)?;
                Ok(Self::Standard(Linear::new(weight, None)))
            },
            Self::Ternary(_) => {
                candle_core::bail!(
                    "promoting a Ternary-quantized layer to another device is not supported"
                )
            },
            // The packed encoding moves as-is; forward casts to the input dtype.
            Self::IQuant(l) => Ok(Self::IQuant(l.to_device(device)?)),
            Self::Mxfp8(l) => Ok(Self::Mxfp8(l.to_device(device)?)),
        }
    }
}

impl Module for LinearLayer {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            // A dense weight kept in another dtype than the activations (e.g.
            // F32 side weights during a BF16 prefill) runs in its own dtype.
            Self::Standard(l) if l.weight().dtype() != xs.dtype() => l
                .forward(&xs.to_dtype(l.weight().dtype())?)?
                .to_dtype(xs.dtype()),
            Self::Standard(l) => l.forward(xs),
            Self::Quantized(q) => q.forward(xs),
            Self::Ternary(t) => t.forward(xs),
            Self::IQuant(l) => l.forward(xs),
            Self::Mxfp8(l) => l.forward(xs),
        }
    }
}

impl LinearLayer {
    /// Projects `xs` through two sibling layers sharing the same input tensor
    /// (e.g., MLP `gate`/`up` or GDN `in_proj_qkv`/`in_proj_z`).
    ///
    /// When both layers are [`LinearLayer::Mxfp8`], `xs` is quantized to MXFP8
    /// once and reused across both GEMMs. Other variants fall back to calling
    /// [`Module::forward`] on each layer.
    ///
    /// # Errors
    ///
    /// Returns an error if either projection fails.
    pub fn forward_pair(first: &Self, second: &Self, xs: &Tensor) -> Result<(Tensor, Tensor)> {
        if let (Self::Mxfp8(a), Self::Mxfp8(b)) = (first, second) {
            let mut outs = crate::ops::fp8::Mxfp8Linear::forward_shared(&[a, b], xs)?.into_iter();
            let first_out = outs.next().expect("forward_shared returned 2 outputs");
            let second_out = outs.next().expect("forward_shared returned 2 outputs");
            return Ok((first_out, second_out));
        }
        Ok((first.forward(xs)?, second.forward(xs)?))
    }

    /// Projects `xs` through three sibling layers sharing the same input tensor
    /// (e.g., Attention `q_proj`/`k_proj`/`v_proj`).
    ///
    /// When all three layers are [`LinearLayer::Mxfp8`], `xs` is quantized to
    /// MXFP8 once and reused across all three GEMMs.
    ///
    /// # Errors
    ///
    /// Returns an error if any projection fails.
    pub fn forward_triple(
        first: &Self,
        second: &Self,
        third: &Self,
        xs: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        if let (Self::Mxfp8(a), Self::Mxfp8(b), Self::Mxfp8(c)) = (first, second, third) {
            let mut outs =
                crate::ops::fp8::Mxfp8Linear::forward_shared(&[a, b, c], xs)?.into_iter();
            let first_out = outs.next().expect("forward_shared returned 3 outputs");
            let second_out = outs.next().expect("forward_shared returned 3 outputs");
            let third_out = outs.next().expect("forward_shared returned 3 outputs");
            return Ok((first_out, second_out, third_out));
        }
        Ok((first.forward(xs)?, second.forward(xs)?, third.forward(xs)?))
    }

    /// Projects in F32, returning F32 output regardless of the stored weight
    /// dtype.
    ///
    /// [`Module::forward`] casts `Quantized` output back to the input dtype,
    /// which overflows to Inf for wide projections (e.g. a vocab-sized
    /// `lm_head`) in F16 — F16's max representable value is 65504, and raw
    /// logits routinely exceed it. Use this instead of `forward` at the
    /// final logit projection so downstream sampling always sees finite
    /// values.
    ///
    /// `Quantized` layers get this for free (`QMatMul` already computes in
    /// F32 internally). `Standard` layers pay for it: this recasts the
    /// *entire weight matrix* to F32 on every call, not just the activation.
    /// A caller that only wants F32 output for accumulation purposes (not
    /// F16-overflow protection) and may hit `Standard` layers on a hot path
    /// should prefer `forward` followed by `to_dtype(DType::F32)` on the
    /// (small) output instead.
    ///
    /// # Errors
    ///
    /// Returns an error if the dtype cast or underlying matmul fails.
    pub fn forward_f32(&self, xs: &Tensor) -> Result<Tensor> {
        let xs_f32 = if xs.dtype() == DType::F32 {
            xs.clone()
        } else {
            xs.to_dtype(DType::F32)?
        };
        match self {
            Self::Standard(l) => {
                let weight = l.weight();
                let weight_f32 = if weight.dtype() == DType::F32 {
                    weight.clone()
                } else {
                    weight.to_dtype(DType::F32)?
                };
                let bias_f32 = l.bias().map(|b| b.to_dtype(DType::F32)).transpose()?;
                Linear::new(weight_f32, bias_f32).forward(&xs_f32)
            },
            // QMatMul already dequantizes and computes in F32 internally;
            // with F32 input the matmul runs natively, no cast needed.
            Self::Quantized(q) => q.forward(&xs_f32),
            Self::Ternary(t) => t.forward_f32(&xs_f32),
            Self::IQuant(l) => l.forward_f32(&xs_f32),
            Self::Mxfp8(l) => l.forward_f32(&xs_f32),
        }
    }

    /// Vocab projection that avoids F16 overflow on wide `lm_head` matmuls
    /// while leaving other dtypes on their normal, cheaper path.
    ///
    /// F16 inputs are upcast via [`Self::forward_f32`] since F16's max
    /// representable value (~65504) is easily exceeded by raw logits over a
    /// 100k+ vocab. BF16 and F32 inputs pass through [`Module::forward`]
    /// unchanged: BF16 shares F32's 8-bit exponent (max ~3.4e38) and cannot
    /// overflow, so upcasting it would only waste memory and, for backends
    /// whose sampling fast path requires BF16 logits, break sampling.
    ///
    /// # Errors
    ///
    /// Returns an error if the dtype cast or underlying matmul fails.
    pub fn forward_logits(&self, xs: &Tensor) -> Result<Tensor> {
        if xs.dtype() == DType::F16 {
            self.forward_f32(xs)
        } else {
            self.forward(xs)
        }
    }
}

/// In-situ quantization target accepted by `--quant` / `CRANE_ISQ`.
///
/// Covers both llama.cpp GGUF dtypes (`Ggml`) and Crane's native OCP MXFP8
/// format (`Mxfp8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizationDType {
    Ggml(GgmlDType),
    Mxfp8,
}

impl From<GgmlDType> for QuantizationDType {
    fn from(dtype: GgmlDType) -> Self {
        Self::Ggml(dtype)
    }
}

/// Parse any in-situ quantization name accepted by `--quant` / `CRANE_ISQ`,
/// including `mxfp8` / `fp8` and all GGUF dtypes from [`parse_ggml_dtype`].
///
/// # Errors
///
/// Returns an error if `name` is not a recognized quantization level.
pub fn parse_quant_dtype(name: &str) -> Result<QuantizationDType> {
    let normalized = name.trim().to_lowercase();
    match normalized.as_str() {
        "mxfp8" | "fp8" => Ok(QuantizationDType::Mxfp8),
        _ => parse_ggml_dtype(name)
            .map(QuantizationDType::Ggml)
            .map_err(|_| {
                candle_core::Error::Msg(format!(
                    "unknown quantization level '{name}' (expected mxfp8, fp8, or one of q4_0, q4_1, q5_0, q5_1, q8_0, q2k, q3k, q4k, q5k, q6k)"
                ))
            }),
    }
}

/// Parse a quantization level name as accepted by `--quant` / `CRANE_ISQ`
/// (e.g. `q4_0`, `q8_0`, `q4k` / `q4_k`, case-insensitive).
///
/// # Errors
///
/// Returns an error if `name` does not match one of the supported
/// quantization level spellings.
pub fn parse_ggml_dtype(name: &str) -> Result<GgmlDType> {
    let normalized = name.trim().to_lowercase().replace("_k", "k");
    let dt = match normalized.as_str() {
        "q4_0" => GgmlDType::Q4_0,
        "q4_1" => GgmlDType::Q4_1,
        "q5_0" => GgmlDType::Q5_0,
        "q5_1" => GgmlDType::Q5_1,
        "q8_0" => GgmlDType::Q8_0,
        "q2k" => GgmlDType::Q2K,
        "q3k" => GgmlDType::Q3K,
        "q4k" => GgmlDType::Q4K,
        "q5k" => GgmlDType::Q5K,
        "q6k" => GgmlDType::Q6K,
        _ => candle_core::bail!(
            "unknown quantization level '{name}' (expected one of q4_0, q4_1, q5_0, q5_1, q8_0, q2k, q3k, q4k, q5k, q6k)"
        ),
    };
    Ok(dt)
}

/// Quantize a loaded linear's weight in place (ISQ), returning a
/// [`LinearLayer::Quantized`].
///
/// K-quants need the input dim to be a multiple of 256; when it isn't, fall
/// back to `Q8_0` (block size 32) so oddly-shaped projections still shrink
/// instead of erroring out. A bias, if present, is carried over unquantized
/// (see [`QuantizedLinear`]) — e.g. Qwen2's biased Q/K/V projections.
///
/// # Errors
///
/// Returns an error if the weight's input dimension cannot be read or the
/// quantization of the weight tensor fails.
pub fn quantize_linear(linear: Linear, dtype: GgmlDType) -> Result<LinearLayer> {
    let bias = linear.bias().cloned();
    let weight = linear.weight();
    let in_dim = weight.dim(candle_core::D::Minus1)?;
    let dtype = if in_dim % dtype.block_size() == 0 {
        dtype
    } else {
        GgmlDType::Q8_0
    };
    if in_dim % dtype.block_size() != 0 {
        // Even Q8_0 can't represent this shape; keep it in full precision.
        return Ok(LinearLayer::Standard(linear));
    }
    let qt = QTensor::quantize(weight, dtype)?;
    let qmm = QMatMul::from_arc(Arc::new(qt))?;
    Ok(match bias {
        Some(b) => LinearLayer::quantized_with_bias(qmm, b),
        None => LinearLayer::quantized(qmm),
    })
}

/// Quantize a loaded linear's weight in place using any [`QuantizationDType`]
/// (GGUF `QMatMul` or native OCP `MXFP8`).
///
/// For `Mxfp8`, weights whose input dimension is not a multiple of
/// [`crate::quantized::fp8::MXFP8_BLOCK_SIZE`] (32) are kept in full precision
/// as [`LinearLayer::Standard`].
///
/// # Errors
///
/// Returns an error if the weight's dimensions cannot be read, if MXFP8 is
/// requested on an unsupported device, or if quantization fails.
pub fn quantize_linear_with(linear: Linear, quant: QuantizationDType) -> Result<LinearLayer> {
    match quant {
        QuantizationDType::Ggml(dt) => quantize_linear(linear, dt),
        QuantizationDType::Mxfp8 => {
            let weight = linear.weight();
            let in_dim = weight.dim(candle_core::D::Minus1)?;
            if !in_dim.is_multiple_of(crate::quantized::fp8::MXFP8_BLOCK_SIZE) {
                return Ok(LinearLayer::Standard(linear));
            }
            let bias = linear.bias().cloned();
            let fp8 = crate::ops::fp8::Mxfp8Linear::from_weight(weight, bias)?;
            Ok(LinearLayer::Mxfp8(fp8))
        },
    }
}

/// Load a bias-free linear from `vb`, optionally quantizing it at load time
/// using any [`QuantizationDType`] (GGUF or native `MXFP8`).
///
/// # Errors
///
/// Returns an error if the weight is missing from `vb` or if quantization fails.
pub fn linear_layer_with(
    in_dim: usize,
    out_dim: usize,
    vb: VarBuilder,
    quant: Option<QuantizationDType>,
) -> Result<LinearLayer> {
    let linear = linear_no_bias(in_dim, out_dim, vb)?;
    match quant {
        None => Ok(LinearLayer::Standard(linear)),
        Some(q) => quantize_linear_with(linear, q),
    }
}

/// Load a bias-free linear from `vb`, optionally quantizing it at load time.
///
/// With `quant: None` this is exactly `linear_no_bias` wrapped in
/// [`LinearLayer::Standard`]; with `Some(dtype)` the bf16/f16 weight is
/// quantized immediately and dropped, keeping peak memory near the quantized
/// size when loading from mmaped safetensors.
///
/// # Errors
///
/// Returns an error if the weight is missing from `vb` or, when `quant` is
/// set, if quantizing it fails.
pub fn linear_layer(
    in_dim: usize,
    out_dim: usize,
    vb: VarBuilder,
    quant: Option<GgmlDType>,
) -> Result<LinearLayer> {
    let linear = linear_no_bias(in_dim, out_dim, vb)?;
    match quant {
        None => Ok(LinearLayer::Standard(linear)),
        Some(dt) => quantize_linear(linear, dt),
    }
}

/// Like [`linear_layer`], but `vb_cpu` must be scoped to [`Device::Cpu`]
/// and the result is quantized directly onto `target_device` via
/// [`QTensor::quantize_onto`] instead of [`QTensor::quantize`].
///
/// Reads from a CPU-scoped `vb_cpu` so the transient unquantized weight is
/// ordinary, promptly-freed heap memory that never touches the target
/// device — only the smaller quantized buffer does. Used by the
/// `KugelAudio` decoder's `new_with_quant` path: per-tensor GPU-side staging
/// wasn't being reclaimed between layers otherwise on Metal with an 18GB
/// unified-memory budget.
///
/// # Errors
///
/// Returns an error if `weight`/`bias` are missing from `vb_cpu`, or if the
/// device transfer or quantization onto `target_device` fails.
pub fn quantize_linear_onto(
    in_dim: usize,
    out_dim: usize,
    bias: bool,
    vb_cpu: &VarBuilder,
    dtype: GgmlDType,
    target_device: &Device,
) -> Result<LinearLayer> {
    debug_assert!(
        vb_cpu.device().is_cpu(),
        "quantize_linear_onto: vb_cpu must be scoped to Device::Cpu"
    );
    let weight = vb_cpu.get((out_dim, in_dim), "weight")?;
    let bias = if bias {
        Some(vb_cpu.get(out_dim, "bias")?.to_device(target_device)?)
    } else {
        None
    };
    let dtype = if in_dim % dtype.block_size() == 0 {
        dtype
    } else {
        GgmlDType::Q8_0
    };
    if in_dim % dtype.block_size() != 0 {
        // Even Q8_0 can't represent this shape; keep it in full precision
        // (still only ever materialized on the target device once, here).
        let weight = weight.to_device(target_device)?;
        return Ok(LinearLayer::Standard(Linear::new(weight, bias)));
    }
    let qt = QTensor::quantize_onto(&weight, dtype, target_device)?;
    let qmm = QMatMul::from_arc(Arc::new(qt))?;
    Ok(match bias {
        Some(b) => LinearLayer::quantized_with_bias(qmm, b),
        None => LinearLayer::quantized(qmm),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The half-precision fast path must equal the F32 round trip bit for bit,
    /// for MMVQ (batch <= 8) and MMQ (larger batches) shapes.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs a CUDA GPU"]
    fn cuda_half_input_matches_f32_round_trip() {
        let dev = Device::new_cuda(0).unwrap();
        let mut dtypes = vec![DType::F16];
        if crate::utils::cuda_has_bf16(&dev) {
            dtypes.push(DType::BF16);
        }
        let (rows, k) = (384, 512);
        let w = Tensor::randn(0f32, 0.05, (rows, k), &Device::Cpu).unwrap();
        for wq in [GgmlDType::Q8_0, GgmlDType::Q4K, GgmlDType::Q6K] {
            let qt = QTensor::quantize_onto(&w, wq, &dev).unwrap();
            let layer = QuantizedLinear::new(QMatMul::from_arc(Arc::new(qt)).unwrap());
            for &dt in &dtypes {
                for tokens in [1, 3, 8, 9, 70] {
                    let x = Tensor::randn(0f32, 1., (1, tokens, k), &dev)
                        .unwrap()
                        .to_dtype(dt)
                        .unwrap();
                    assert!(layer.cuda_takes_half_input(&x));
                    let fast = layer.forward(&x).unwrap();
                    let slow = layer
                        .matmul
                        .forward(&x.to_dtype(DType::F32).unwrap())
                        .unwrap()
                        .to_dtype(dt)
                        .unwrap();
                    assert_eq!(fast.dtype(), dt);
                    let ne = fast
                        .ne(&slow)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap()
                        .sum_all()
                        .unwrap()
                        .to_scalar::<f32>()
                        .unwrap();
                    assert_eq!(ne, 0., "{wq:?} {dt:?} tokens={tokens}");
                }
            }
        }
    }
    use candle_core::Device;

    // A 4x2 weight and matching input whose dot products (4 * 300 * 300 =
    // 360,000) exceed F16's ~65504 max but fit comfortably in F32 — the
    // exact overflow shape of a wide `lm_head` projection at model scale.
    fn overflow_weight_and_input() -> (Tensor, Tensor) {
        let device = Device::Cpu;
        let weight = Tensor::from_vec(vec![300.0_f32; 4 * 4], (4, 4), &device).unwrap();
        let input = Tensor::from_vec(vec![300.0_f32; 4], (1, 4), &device).unwrap();
        (weight, input)
    }

    // Verifies a `Standard` layer with an F32-stored weight produces a
    // finite F32 result for inputs that would overflow if computed in F16.
    #[test]
    fn forward_f32_standard_avoids_f16_overflow() {
        let (weight, input) = overflow_weight_and_input();
        let layer = LinearLayer::Standard(Linear::new(weight, None));
        let input_f16 = input.to_dtype(DType::F16).unwrap();

        let out = layer.forward_f32(&input_f16).unwrap();
        assert_eq!(out.dtype(), DType::F32);
        let values = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(values.iter().all(|v| v.is_finite()));
        assert!((values[0] - 360_000.0).abs() < 1.0);
    }

    // Demonstrates the bug `forward_f32` fixes: the same weight/input pair,
    // computed via the regular `Module::forward` path in F16, overflows to
    // Inf instead of the finite value above.
    #[test]
    fn forward_standard_f16_overflows_to_inf() {
        let (weight, input) = overflow_weight_and_input();
        let layer = LinearLayer::Standard(Linear::new(weight.to_dtype(DType::F16).unwrap(), None));
        let input_f16 = input.to_dtype(DType::F16).unwrap();

        let out = layer.forward(&input_f16).unwrap();
        let values = out
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(values[0].is_infinite());
    }

    // Verifies a `Quantized` layer's `forward_f32` returns finite F32
    // output even when the caller passes an F16 input.
    #[test]
    fn forward_f32_quantized_returns_f32() {
        let (weight, input) = overflow_weight_and_input();
        let qt = QTensor::quantize(&weight, GgmlDType::F32).unwrap();
        let layer = LinearLayer::quantized(QMatMul::from_arc(Arc::new(qt)).unwrap());
        let input_f16 = input.to_dtype(DType::F16).unwrap();

        let out = layer.forward_f32(&input_f16).unwrap();
        assert_eq!(out.dtype(), DType::F32);
        let values = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(values.iter().all(|v| v.is_finite()));
        assert!((values[0] - 360_000.0).abs() < 1.0);
    }

    // `forward_f32` on already-F32 input/weight should be a pure passthrough
    // with no unnecessary casting, and still produce the correct value.
    #[test]
    fn forward_f32_noop_when_already_f32() {
        let (weight, input) = overflow_weight_and_input();
        let layer = LinearLayer::Standard(Linear::new(weight, None));

        let out = layer.forward_f32(&input).unwrap();
        assert_eq!(out.dtype(), DType::F32);
        let values = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!((values[0] - 360_000.0).abs() < 1.0);
    }

    // `forward_logits` must upcast F16 to F32, the only dtype narrow enough
    // to overflow at this magnitude.
    #[test]
    fn forward_logits_f16_upcasts_to_f32() {
        let (weight, input) = overflow_weight_and_input();
        let layer = LinearLayer::Standard(Linear::new(weight.to_dtype(DType::F16).unwrap(), None));
        let input_f16 = input.to_dtype(DType::F16).unwrap();

        let out = layer.forward_logits(&input_f16).unwrap();
        assert_eq!(out.dtype(), DType::F32);
        let values = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(values.iter().all(|v| v.is_finite()));
        assert!((values[0] - 360_000.0).abs() < 1.0);
    }

    // BF16 shares F32's exponent range, so `forward_logits` must leave it on
    // the regular `forward` path instead of upcasting it. Uses `Quantized`
    // rather than `Standard` because candle's CPU backend has no BF16 matmul
    // kernel; `QMatMul` sidesteps that by always matmul-ing in F32 and only
    // `to_dtype`-casting the result back to BF16, which CPU does support.
    #[test]
    fn forward_logits_bf16_stays_bf16() {
        let (weight, input) = overflow_weight_and_input();
        let qt = QTensor::quantize(&weight, GgmlDType::F32).unwrap();
        let layer = LinearLayer::quantized(QMatMul::from_arc(Arc::new(qt)).unwrap());
        let input_bf16 = input.to_dtype(DType::BF16).unwrap();

        let out = layer.forward_logits(&input_bf16).unwrap();
        assert_eq!(out.dtype(), DType::BF16);
        let values = out
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(values.iter().all(|v| v.is_finite()));
    }

    // F32 input should pass straight through `forward_logits` unchanged.
    #[test]
    fn forward_logits_f32_stays_f32() {
        let (weight, input) = overflow_weight_and_input();
        let layer = LinearLayer::Standard(Linear::new(weight, None));

        let out = layer.forward_logits(&input).unwrap();
        assert_eq!(out.dtype(), DType::F32);
        let values = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!((values[0] - 360_000.0).abs() < 1.0);
    }

    #[test]
    fn parse_quant_dtype_accepts_mxfp8_and_ggml() {
        assert_eq!(
            parse_quant_dtype("mxfp8").unwrap(),
            QuantizationDType::Mxfp8
        );
        assert_eq!(parse_quant_dtype("FP8").unwrap(), QuantizationDType::Mxfp8);
        assert_eq!(
            parse_quant_dtype("q4_k").unwrap(),
            QuantizationDType::Ggml(GgmlDType::Q4K)
        );
        assert!(parse_quant_dtype("not_a_quant").is_err());
    }

    #[test]
    fn quantize_linear_with_mxfp8_and_non_multiple_fallback() {
        let dev = Device::Cpu;
        // Input dim 64 (multiple of 32) becomes LinearLayer::Mxfp8.
        let w = Tensor::ones((8, 64), DType::F32, &dev).unwrap();
        let layer = quantize_linear_with(Linear::new(w, None), QuantizationDType::Mxfp8).unwrap();
        assert!(matches!(layer, LinearLayer::Mxfp8(_)));

        // Odd input dim 20 (not a multiple of 32) stays LinearLayer::Standard.
        let w_odd = Tensor::ones((8, 20), DType::F32, &dev).unwrap();
        let layer_odd =
            quantize_linear_with(Linear::new(w_odd, None), QuantizationDType::Mxfp8).unwrap();
        assert!(matches!(layer_odd, LinearLayer::Standard(_)));
    }

    #[test]
    fn forward_pair_and_triple_match_individual_forwards() {
        let dev = Device::Cpu;
        let make = |scale: f32, rows: usize| -> Tensor {
            let vals: Vec<f32> = (0..rows * 32)
                .map(|i| ((i % 13) as f32 - 6.0) * scale)
                .collect();
            Tensor::from_vec(vals, (rows, 32), &dev).unwrap()
        };
        let xs_vals: Vec<f32> = (0..2 * 3 * 32)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.25)
            .collect();
        let xs = Tensor::from_vec(xs_vals, (2, 3, 32), &dev).unwrap();

        let s0 = LinearLayer::Standard(Linear::new(make(0.1, 4), None));
        let s1 = LinearLayer::Standard(Linear::new(make(0.2, 6), None));
        let s2 = LinearLayer::Standard(Linear::new(make(0.15, 8), None));

        let m0 = quantize_linear_with(Linear::new(make(0.1, 4), None), QuantizationDType::Mxfp8)
            .unwrap();
        let m1 = quantize_linear_with(Linear::new(make(0.2, 6), None), QuantizationDType::Mxfp8)
            .unwrap();
        let m2 = quantize_linear_with(Linear::new(make(0.15, 8), None), QuantizationDType::Mxfp8)
            .unwrap();

        let to_bits = |t: &Tensor| -> Vec<u32> {
            t.flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        };

        // All-MXFP8 pair & triple take the shared quantization path.
        let (p0, p1) = LinearLayer::forward_pair(&m0, &m1, &xs).unwrap();
        assert_eq!(to_bits(&p0), to_bits(&m0.forward(&xs).unwrap()));
        assert_eq!(to_bits(&p1), to_bits(&m1.forward(&xs).unwrap()));

        let (t0, t1, t2) = LinearLayer::forward_triple(&m0, &m1, &m2, &xs).unwrap();
        assert_eq!(to_bits(&t0), to_bits(&m0.forward(&xs).unwrap()));
        assert_eq!(to_bits(&t1), to_bits(&m1.forward(&xs).unwrap()));
        assert_eq!(to_bits(&t2), to_bits(&m2.forward(&xs).unwrap()));

        // Standard and mixed variants fall back cleanly to individual forwards.
        let (sp0, sp1) = LinearLayer::forward_pair(&s0, &m1, &xs).unwrap();
        assert_eq!(to_bits(&sp0), to_bits(&s0.forward(&xs).unwrap()));
        assert_eq!(to_bits(&sp1), to_bits(&m1.forward(&xs).unwrap()));

        let (st0, st1, st2) = LinearLayer::forward_triple(&s0, &s1, &s2, &xs).unwrap();
        assert_eq!(to_bits(&st0), to_bits(&s0.forward(&xs).unwrap()));
        assert_eq!(to_bits(&st1), to_bits(&s1.forward(&xs).unwrap()));
        assert_eq!(to_bits(&st2), to_bits(&s2.forward(&xs).unwrap()));
    }
}
