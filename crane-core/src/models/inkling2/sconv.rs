// SPDX-License-Identifier: MIT

//! Inkling 2's causal short convolutions: depthwise over channels, with a
//! residual and a fixed scale, continuing from the previous call's inputs.
//!
//! Each layer visit convolves four streams (K, V, the attention output and the
//! FFN output), each with its own [`ConvState`]. Full-attention layers add
//! input-dependent taps to the K and V convolutions, one set per KV head.
//!
//! Semantics (llama.cpp `llama_model_inkling2::graph::convolve`, and the vLLM
//! plugin's `_conv`): with `x[t]` the input, `W` the kernel width and `w` the
//! `[channels, W]` weight,
//!
//! ```text
//! y[t, c] = (x[t, c] + sum_k w[c, k] x[t - (W - 1) + k, c]
//!                    + sum_l taps[t, head(c), l] x[t - l, c]) / sqrt(n W + 1)
//! ```
//!
//! where `n` is 2 with dynamic taps and 1 without, and inputs before the first
//! token are zero.

use candle_core::{D, DType, Module, Result, Tensor, bail};

use crate::ops::linear::LinearLayer;

/// The last `W - 1` inputs of one stream (`[W - 1, channels]`, F32); zeros
/// before the first call.
#[derive(Debug, Default, Clone)]
pub struct ConvState(Option<Tensor>);

impl ConvState {
    /// Forget the history (between unrelated sequences).
    pub fn reset(&mut self) {
        self.0 = None;
    }
}

/// One short convolution: static taps, plus per-head taps projected from the
/// layer input on full-attention layers.
#[derive(Clone)]
pub struct ShortConv {
    /// `[W, channels]` F32: row `k` multiplies the input `W - 1 - k` steps back.
    weight: Tensor,
    /// Projects the layer input to `[heads * W]` taps, laid out head-major
    /// (`head * W + lag`, lag 0 = the current input).
    taps: Option<(LinearLayer, usize)>,
}

impl ShortConv {
    /// `weight` is `[channels, W]` (the GGUF `[W, channels]` tensor as Candle
    /// reads it). `taps` is the dynamic projection and its head count.
    ///
    /// # Errors
    ///
    /// Returns an error if `weight` is not 2-D or `channels` is not divisible
    /// by the tap head count.
    pub fn new(weight: &Tensor, taps: Option<(LinearLayer, usize)>) -> Result<Self> {
        let (channels, _) = weight.dims2()?;
        if let Some((_, heads)) = &taps
            && (*heads == 0 || channels % heads != 0)
        {
            bail!("short conv: {channels} channels do not split into {heads} tap heads");
        }
        Ok(Self {
            weight: weight.to_dtype(DType::F32)?.t()?.contiguous()?,
            taps,
        })
    }

    fn width(&self) -> usize {
        self.weight.dims()[0]
    }

    /// Convolve `x` (`[seq, channels]`, any float dtype) after the inputs held
    /// in `state`, and move `state` past `x` (see [`Self::forward_keep`]). `taps_input` (`[seq, hidden]`) is
    /// the projection input of dynamic taps, and must be given exactly when
    /// this convolution has them. Returns F32 `[seq, channels]`.
    ///
    /// # Errors
    ///
    /// Returns an error on a missing or unexpected `taps_input`, or if a
    /// tensor op fails.
    pub fn forward(
        &self,
        x: &Tensor,
        taps_input: Option<&Tensor>,
        state: &mut ConvState,
    ) -> Result<Tensor> {
        self.forward_keep(x, taps_input, state, x.dim(0)?)
    }

    /// [`Self::forward`], but `state` moves past only the first `keep` rows
    /// of `x`, as if the rest had not been fed (speculative verification:
    /// the rejected drafts leave no trace).
    ///
    /// # Errors
    ///
    /// As [`Self::forward`], or if `keep` exceeds the rows of `x`.
    pub fn forward_keep(
        &self,
        x: &Tensor,
        taps_input: Option<&Tensor>,
        state: &mut ConvState,
        keep: usize,
    ) -> Result<Tensor> {
        if keep > x.dim(0)? {
            bail!("short conv: keep {keep} of {} rows", x.dim(0)?);
        }
        let width = self.width();
        let taps = match (&self.taps, taps_input) {
            (Some((proj, heads)), Some(input)) => Some((proj.forward(input)?, *heads)),
            (None, None) => None,
            (Some(_), None) => bail!("short conv: dynamic taps need their input"),
            (None, Some(_)) => bail!("short conv: taps input given to a static conv"),
        };
        let scale = 1.0 / (((width * if taps.is_some() { 2 } else { 1 }) + 1) as f64).sqrt();
        if let Some((y, next)) = super::fused::sconv(
            x,
            state.0.as_ref(),
            &self.weight,
            taps.as_ref().map(|(t, h)| (t, *h)),
            scale,
            keep,
        )? {
            state.0 = Some(next);
            return Ok(y);
        }
        let x = x.to_dtype(DType::F32)?;
        let (seq, channels) = x.dims2()?;
        let past = match &state.0 {
            Some(past) => past.clone(),
            None => Tensor::zeros((width - 1, channels), DType::F32, x.device())?,
        };
        // Row `width - 1 + t` is input `t`.
        let window = Tensor::cat(&[&past, &x], 0)?;
        state.0 = Some(window.narrow(0, keep, width - 1)?.contiguous()?);

        let mut acc = x.clone();
        for k in 0..width {
            let tap = self.weight.narrow(0, k, 1)?;
            acc = (acc + window.narrow(0, k, seq)?.broadcast_mul(&tap)?)?;
        }
        if let Some((taps, heads)) = taps {
            let taps = taps.to_dtype(DType::F32)?.reshape((seq, heads, width))?;
            for lag in 0..width {
                let shifted = window.narrow(0, width - 1 - lag, seq)?.reshape((
                    seq,
                    heads,
                    channels / heads,
                ))?;
                let term = shifted.broadcast_mul(&taps.narrow(D::Minus1, lag, 1)?)?;
                acc = (acc + term.reshape((seq, channels))?)?;
            }
        }
        acc * scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    /// Static conv by hand: W = 2, one channel, weight [a, b] (b on the
    /// current input): y[t] = (x[t] + a x[t-1] + b x[t]) / sqrt(3).
    #[test]
    fn static_conv_by_hand_and_across_calls() -> Result<()> {
        let dev = Device::Cpu;
        let conv = ShortConv::new(&Tensor::new(&[[0.5f32, 2.0]], &dev)?, None)?;
        let x = [1.0f32, -2.0, 4.0];
        let expect: Vec<f32> = (0..3)
            .map(|t| {
                let prev = if t == 0 { 0.0 } else { x[t - 1] };
                (x[t] + 0.5 * prev + 2.0 * x[t]) / 3f32.sqrt()
            })
            .collect();

        let mut state = ConvState::default();
        let whole = conv.forward(&Tensor::new(&x, &dev)?.unsqueeze(1)?, None, &mut state)?;
        assert_close(&whole.flatten_all()?.to_vec1()?, &expect);

        // The same inputs one call at a time continue from the state.
        let mut state = ConvState::default();
        let mut parts = Vec::new();
        for v in x {
            let y = conv.forward(&Tensor::new(&[[v]], &dev)?, None, &mut state)?;
            parts.push(y.flatten_all()?.to_vec1::<f32>()?[0]);
        }
        assert_close(&parts, &expect);
        Ok(())
    }

    /// Dynamic taps by hand: W = 2, two channels in one head, taps [p, q]
    /// (p on the current input): adds p x[t] + q x[t-1], scale 1/sqrt(5).
    #[test]
    fn dynamic_taps_by_hand() -> Result<()> {
        let dev = Device::Cpu;
        // Taps projected from a 1-wide input u: [p, q] = [u, -u].
        let proj = Tensor::new(&[[1.0f32], [-1.0]], &dev)?;
        let taps = LinearLayer::Standard(candle_nn::Linear::new(proj, None));
        let weight = Tensor::new(&[[0.0f32, 1.0], [0.0, 1.0]], &dev)?;
        let conv = ShortConv::new(&weight, Some((taps, 1)))?;
        let x = Tensor::new(&[[1.0f32, 2.0], [3.0, 5.0]], &dev)?;
        let u = Tensor::new(&[[0.5f32], [2.0]], &dev)?;
        let y = conv.forward(&x, Some(&u), &mut ConvState::default())?;
        let s = 1.0 / 5f32.sqrt();
        // t0: x + x (static, current) + 0.5 x - 0.5 * 0
        // t1: x + x + 2 x - 2 x[t0]
        let expect = [
            (1.0 + 1.0 + 0.5) * s,
            (2.0 + 2.0 + 1.0) * s,
            (3.0 + 3.0 + 6.0 - 2.0) * s,
            (5.0 + 5.0 + 10.0 - 4.0) * s,
        ];
        assert_close(&y.flatten_all()?.to_vec1()?, &expect);

        let err = conv
            .forward(&x, None, &mut ConvState::default())
            .unwrap_err();
        assert!(err.to_string().contains("need their input"), "{err}");
        Ok(())
    }

    /// The fused SYCL conv against the candle chain on the CPU, static and
    /// with dynamic taps, carried across uneven chunks, F32 and F16 inputs.
    #[cfg(feature = "sycl")]
    #[test]
    fn sycl_conv_matches_cpu() -> Result<()> {
        if !candle_core::utils::sycl_is_available() {
            return Ok(());
        }
        let gpu = Device::new_sycl(0)?;
        let cpu = Device::Cpu;
        let (channels, width, heads, hidden) = (96, 4, 3, 40);
        let weight = Tensor::randn(0f32, 0.5, (channels, width), &cpu)?;
        let proj = Tensor::randn(0f32, 0.2, (heads * width, hidden), &cpu)?;
        let x = Tensor::randn(0f32, 1.0, (6, channels), &cpu)?;
        let u = Tensor::randn(0f32, 1.0, (6, hidden), &cpu)?;
        for dynamic in [false, true] {
            for dtype in [DType::F32, DType::F16] {
                let build = |dev: &Device| -> Result<ShortConv> {
                    let taps = dynamic.then(|| -> Result<_> {
                        let w = proj.to_device(dev)?.to_dtype(dtype)?;
                        Ok((
                            LinearLayer::Standard(candle_nn::Linear::new(w, None)),
                            heads,
                        ))
                    });
                    ShortConv::new(&weight.to_device(dev)?, taps.transpose()?)
                };
                let run = |dev: &Device| -> Result<Vec<f32>> {
                    let conv = build(dev)?;
                    let mut state = ConvState::default();
                    let mut out = Vec::new();
                    let mut at = 0;
                    for n in [3, 1, 2] {
                        let xs = x.narrow(0, at, n)?.to_device(dev)?.to_dtype(dtype)?;
                        let us = u.narrow(0, at, n)?.to_device(dev)?.to_dtype(dtype)?;
                        let y = conv.forward(&xs, dynamic.then_some(&us), &mut state)?;
                        out.extend(y.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?);
                        at += n;
                    }
                    Ok(out)
                };
                let (want, got) = (run(&cpu)?, run(&gpu)?);
                let tol = if dtype == DType::F32 { 1e-4 } else { 2e-2 };
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (g - w).abs() <= tol * (1.0 + w.abs()),
                        "dynamic {dynamic} {dtype:?} [{i}] {g} != {w}"
                    );
                }
            }
        }
        Ok(())
    }

    fn assert_close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() < 1e-5, "[{i}] {g} != {w}");
        }
    }
}
