// SPDX-License-Identifier: MIT

//! Inkling 2 attention: no `RoPE`; positions come from a learned
//! relative-position bias, plus per-query attention sinks.
//!
//! Per layer visit, from llama.cpp `llama_model_inkling2::graph::build_layer`
//! (checked against the vLLM XPU plugin's `attention_prologue`):
//!
//! - `q`, `r` (relative query, `d_rel` per head), the output gate and the sink
//!   logit are projected from the Q input; `k` and `v` from the K and V inputs,
//!   each through a [`ShortConv`] (dynamic taps on full-attention layers).
//! - `q` is scaled per channel, then `q`, `k` and `r` (also scaled per channel)
//!   are L2-clipped: `x * t / max(|x|, t)` per head. `v` is RMS-normed per head
//!   without a gain.
//! - Full-attention layers multiply `q` and `r` by
//!   `tau = 1 + alpha ln(max(1, (pos + 1) / floor))`.
//! - The logit of query `i` on key `j` is `q.k / sqrt(head_dim) + r_i .
//!   rel_bias[:, i - j]` for `i - j < extent`; beyond the extent a full layer
//!   adds 0 and a sliding-window layer (extent = window) masks the key.
//! - A sink `t` per query and head joins the softmax as one more logit:
//!   `p_j = exp(s_j) / (exp(t) + sum exp(s))`.
//! - The output is gated (`sigmoid(gate)`), projected, and goes through the
//!   post-attention [`ShortConv`].

use std::io::{Read, Seek};

use candle_core::{D, DType, Device, Module, Result, Tensor, bail};
use candle_nn::RmsNorm;

use super::sconv::{ConvState, ShortConv};
use crate::models::qwen3_5::{KvCache, attn_query_slice};
use crate::ops::linear::LinearLayer;
use crate::quantized::gguf_file::Gguf;

/// Chunks of at most this many tokens (decode, speculative verification)
/// take the fused kernels where they apply; longer ones (prefill) the
/// sliced `rel_sdpa`. Bounds the fused path's `[heads, tokens, keys]` score
/// scratch.
const FUSED_MAX_QUERIES: usize = 16;

/// Shape and constants of one attention layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttnDims {
    pub hidden: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    /// Distances with a learned bias (the window on sliding-window layers).
    pub rel_extent: usize,
    /// Sliding window (keys with `i - j >= window` are masked), or `None` for
    /// a full-attention layer.
    pub window: Option<usize>,
    pub qk_clip: f64,
    pub rel_clip: f64,
    pub rms_eps: f64,
}

impl AttnDims {
    fn is_full(&self) -> bool {
        self.window.is_none()
    }
}

/// `1 + alpha ln(max(1, (pos + 1) / floor))`, the full-attention layers' scale
/// of `q` and `r`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogScale {
    pub floor: f64,
    pub alpha: f64,
}

impl LogScale {
    fn tau(&self, pos: usize) -> f32 {
        let ratio = (pos as f64 + 1.0) / self.floor;
        (1.0 + self.alpha * ratio.max(1.0).ln()) as f32
    }
}

/// Per-forward position inputs of one layer kind (sliding or full), shared by
/// every visit of that kind: which bias column each (query, key) pair reads,
/// and `tau` on full layers.
#[derive(Debug, Clone)]
pub struct RelPositions {
    /// `[seq, cells]` U32: the distance, `extent` for "no bias", or
    /// `extent + 1` for "masked".
    index: Tensor,
    /// `[seq, 1, 1]` F32.
    tau: Option<Tensor>,
    /// Position of the first cached key the index assumes.
    base: usize,
}

impl RelPositions {
    /// Inputs for `seq` queries at positions `start..start + seq` over the
    /// keys at `base..start + seq` (the cache after this chunk is appended).
    ///
    /// # Errors
    ///
    /// Returns an error if `base > start` or the upload fails.
    pub fn new(
        dims: &AttnDims,
        log_scale: Option<LogScale>,
        start: usize,
        seq: usize,
        base: usize,
        device: &Device,
    ) -> Result<Self> {
        if base > start {
            bail!("inkling2 attention: first cached key {base} is past the queries at {start}");
        }
        let cells = start + seq - base;
        let extent = dims.rel_extent;
        let (zero, masked) = (extent as u32, extent as u32 + 1);
        let mut index = Vec::with_capacity(seq * cells);
        for i in 0..seq {
            let pos = start + i;
            for j in 0..cells {
                let key = base + j;
                index.push(if key > pos {
                    masked
                } else if pos - key < extent {
                    (pos - key) as u32
                } else if dims.window.is_some_and(|w| pos - key >= w) {
                    masked
                } else {
                    zero
                });
            }
        }
        let index = Tensor::from_vec(index, (seq, cells), device)?;
        let tau = match log_scale.filter(|_| dims.is_full()) {
            Some(ls) => {
                let tau: Vec<f32> = (start..start + seq).map(|p| ls.tau(p)).collect();
                Some(Tensor::from_vec(tau, (seq, 1, 1), device)?)
            },
            None => None,
        };
        Ok(Self { index, tau, base })
    }
}

/// One layer visit's attention state: K/V (post conv, clip and norm) and the
/// K, V and output convolution histories.
#[derive(Debug, Default)]
pub struct AttnCache {
    kv: KvCache,
    /// Position of the first cached key.
    base: usize,
    k_conv: ConvState,
    v_conv: ConvState,
    out_conv: ConvState,
}

impl AttnCache {
    /// Position of the first key still cached (non-zero once a sliding
    /// window has dropped old keys); pass it to [`RelPositions::new`].
    #[must_use]
    pub fn base(&self) -> usize {
        self.base
    }

    /// Positions cached so far.
    #[must_use]
    pub fn end(&self) -> usize {
        self.base + self.kv.len()
    }

    /// Forget everything (between unrelated sequences).
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Bytes held by the K/V buffers.
    #[must_use]
    pub fn byte_size(&self) -> usize {
        self.kv.byte_size()
    }

    /// After a forward appended `k`/`v` (the cache views it returned): drop
    /// the newest `discard` positions (fed but not kept, see
    /// [`Attention::forward_keep`]), then trim a sliding window.
    fn commit(
        &mut self,
        k: &Tensor,
        v: &Tensor,
        discard: usize,
        window: Option<usize>,
    ) -> Result<()> {
        let len = k.dim(2)?;
        let kept = len - discard;
        if discard > 0 {
            self.kv.truncate(self.kv.len() - discard);
        }
        match window {
            Some(window) => self.trim(&k.narrow(2, 0, kept)?, &v.narrow(2, 0, kept)?, window),
            None => Ok(()),
        }
    }

    /// Keep the last `window - 1` keys once twice that many are cached, so a
    /// sliding-window layer holds O(window) and the copy amortizes.
    fn trim(&mut self, k: &Tensor, v: &Tensor, window: usize) -> Result<()> {
        let keep = window - 1;
        let len = k.dim(2)?;
        if len <= 2 * keep.max(1) {
            return Ok(());
        }
        let k = k.narrow(2, len - keep, keep)?.contiguous()?;
        let v = v.narrow(2, len - keep, keep)?.contiguous()?;
        self.kv.reset();
        self.kv.append(&k, &v)?;
        self.base += len - keep;
        Ok(())
    }
}

/// Attention inputs (before the input norms): one shared by Q, K and V, or
/// one each (full-attention layers, and every layer in a loop pass after the
/// first).
#[derive(Debug, Clone, Copy)]
pub enum AttnInput<'a> {
    Shared(&'a Tensor),
    Split([&'a Tensor; 3]),
}

/// Input norms: one on sliding layers, separate Q/K/V norms on full layers.
#[derive(Debug, Clone)]
enum InputNorms {
    One(RmsNorm),
    Qkv([RmsNorm; 3]),
}

/// One Inkling 2 attention layer.
#[derive(Clone)]
pub struct Attention {
    dims: AttnDims,
    norms: InputNorms,
    wq: LinearLayer,
    wk: LinearLayer,
    wv: LinearLayer,
    wo: LinearLayer,
    wgate: LinearLayer,
    wrel: LinearLayer,
    wsink: LinearLayer,
    /// One-token steps with a shared input: `[q; gate; rel; k; v]` stacked
    /// into one weight, so the five projections are one launch (see
    /// [`Self::project`]). Prefill
    /// keeps the separate weights, which this duplicates.
    wfused: Option<LinearLayer>,
    /// `[heads, 1, head_dim]` F32 per-channel scale of `q`.
    q_scale: Tensor,
    /// `[heads, 1, d_rel]` F32 per-channel scale of `r`.
    r_scale: Tensor,
    /// `[d_rel, extent]` F32: the learned bias per distance.
    rel_table: Tensor,
    k_conv: ShortConv,
    v_conv: ShortConv,
    out_conv: ShortConv,
}

impl Attention {
    /// Load layer `layer` (`blk.{layer}.attn_*`).
    ///
    /// # Errors
    ///
    /// Returns an error if a tensor is missing or has an unexpected shape.
    pub fn load<R: Read + Seek>(gg: &mut Gguf<R>, layer: usize, dims: AttnDims) -> Result<Self> {
        let p = format!("blk.{layer}");
        let mut f32_tensor = |name: &str| -> Result<Tensor> {
            gg.dequant_tensor(&format!("{p}.{name}.weight"))?
                .to_dtype(DType::F32)
        };
        let q_clip = f32_tensor("attn_q_clip")?;
        let rel_clip = f32_tensor("attn_rel_clip")?;
        let rel_bias = f32_tensor("attn_rel_bias")?;
        let k_conv_w = f32_tensor("attn_k_conv")?;
        let v_conv_w = f32_tensor("attn_v_conv")?;
        let out_conv_w = f32_tensor("attn_post_conv")?;
        let eps = dims.rms_eps;
        let (norms, k_taps, v_taps) = if dims.is_full() {
            let norm = |gg: &mut Gguf<R>, n: &str| gg.rms_norm(&format!("{p}.{n}.weight"), eps);
            let norms = [
                norm(gg, "attn_q_inp_norm")?,
                norm(gg, "attn_k_inp_norm")?,
                norm(gg, "attn_v_inp_norm")?,
            ];
            let k = gg.linear_compact(&format!("{p}.attn_k_conv_proj.weight"))?;
            let v = gg.linear_compact(&format!("{p}.attn_v_conv_proj.weight"))?;
            (
                InputNorms::Qkv(norms),
                Some((k, dims.num_kv_heads)),
                Some((v, dims.num_kv_heads)),
            )
        } else {
            let norm = gg.rms_norm(&format!("{p}.attn_norm.weight"), eps)?;
            (InputNorms::One(norm), None, None)
        };
        let mut linear = |name: &str| gg.linear(&format!("{p}.{name}.weight"));
        let parts = Parts {
            norms,
            wq: linear("attn_q")?,
            wk: linear("attn_k")?,
            wv: linear("attn_v")?,
            wo: linear("attn_output")?,
            wgate: linear("attn_gate")?,
            wrel: linear("attn_rel")?,
            wsink: gg.linear_compact(&format!("{p}.attn_sink_proj.weight"))?,
            wfused: gg.linear_fused(&[
                &format!("{p}.attn_q.weight"),
                &format!("{p}.attn_gate.weight"),
                &format!("{p}.attn_rel.weight"),
                &format!("{p}.attn_k.weight"),
                &format!("{p}.attn_v.weight"),
            ])?,
            q_clip,
            rel_clip,
            rel_bias,
            k_conv: ShortConv::new(&k_conv_w, k_taps)?,
            v_conv: ShortConv::new(&v_conv_w, v_taps)?,
            out_conv: ShortConv::new(&out_conv_w, None)?,
        };
        Self::from_parts(dims, parts)
    }

    fn from_parts(dims: AttnDims, parts: Parts) -> Result<Self> {
        let (h, d, r) = (dims.num_heads, dims.head_dim, dims.d_rel);
        if h % dims.num_kv_heads != 0 {
            bail!(
                "inkling2 attention: {h} heads do not group into {} KV heads",
                dims.num_kv_heads
            );
        }
        if parts.q_clip.dims() != [h, d] || parts.rel_clip.dims() != [h, r] {
            bail!(
                "inkling2 attention: q/rel clip scales are {:?}/{:?}, expected [{h}, {d}]/[{h}, {r}]",
                parts.q_clip.dims(),
                parts.rel_clip.dims()
            );
        }
        if parts.rel_bias.dims() != [dims.rel_extent, r] {
            bail!(
                "inkling2 attention: rel bias is {:?}, expected [{}, {r}]",
                parts.rel_bias.dims(),
                dims.rel_extent
            );
        }
        Ok(Self {
            dims,
            norms: parts.norms,
            wq: parts.wq,
            wk: parts.wk,
            wv: parts.wv,
            wo: parts.wo,
            wgate: parts.wgate,
            wrel: parts.wrel,
            wsink: parts.wsink,
            wfused: parts.wfused,
            q_scale: parts.q_clip.to_dtype(DType::F32)?.unsqueeze(1)?,
            r_scale: parts.rel_clip.to_dtype(DType::F32)?.unsqueeze(1)?,
            rel_table: parts.rel_bias.to_dtype(DType::F32)?.t()?.contiguous()?,
            k_conv: parts.k_conv,
            v_conv: parts.v_conv,
            out_conv: parts.out_conv,
        })
    }

    #[must_use]
    pub fn dims(&self) -> &AttnDims {
        &self.dims
    }

    /// Attend `seq` new tokens (`input` rows, `[seq, hidden]`) over `cache`
    /// plus themselves, and append them to `cache`. `pos` must have been built
    /// for this layer kind with `base = cache.base()` and `start =
    /// cache.end()`. Returns `[seq, hidden]` in the input dtype.
    ///
    /// # Errors
    ///
    /// Returns an error if `pos` does not match the cache, or a tensor op
    /// fails.
    pub fn forward(
        &self,
        input: AttnInput<'_>,
        pos: &RelPositions,
        cache: &mut AttnCache,
    ) -> Result<Tensor> {
        let seq = match input {
            AttnInput::Shared(x) | AttnInput::Split([x, _, _]) => x.dim(0)?,
        };
        self.forward_keep(input, pos, cache, seq)
    }

    /// [`Self::forward`] for all rows of `input`, but `cache` keeps only the
    /// first `keep` of them (K/V and convolution states), as if the rest had
    /// not been fed: speculative verification without rollback.
    ///
    /// # Errors
    ///
    /// As [`Self::forward`], or if `keep` exceeds the rows.
    // h/d/q/k/v/r are the standard attention-shape names.
    #[allow(clippy::many_single_char_names)]
    pub fn forward_keep(
        &self,
        input: AttnInput<'_>,
        pos: &RelPositions,
        cache: &mut AttnCache,
        keep: usize,
    ) -> Result<Tensor> {
        let AttnDims {
            num_heads: h,
            num_kv_heads: hkv,
            head_dim: d,
            d_rel,
            ..
        } = self.dims;
        let shared = matches!(
            (input, &self.norms),
            (AttnInput::Shared(_), InputNorms::One(_))
        );
        let [xq, xk, xv] = self.normed(input)?;
        let dtype = xq.dtype();
        let seq = xq.dim(0)?;
        if keep > seq {
            bail!("inkling2 attention: keep {keep} of {seq} rows");
        }
        if pos.base != cache.base || pos.index.dims() != [seq, cache.end() + seq - cache.base] {
            bail!(
                "inkling2 attention: positions for base {} / {:?} do not match the cache ({}..{}) + {seq}",
                pos.base,
                pos.index.dims(),
                cache.base,
                cache.end()
            );
        }
        let f32_heads = |x: Tensor, heads: usize, width: usize| {
            x.to_dtype(DType::F32)?
                .reshape((seq, heads, width))?
                .transpose(0, 1)
        };
        let full = self.dims.is_full();
        let proj = self.project(&xq, &xk, &xv, shared)?;
        let k = self
            .k_conv
            .forward_keep(&proj.k, full.then_some(&xk), &mut cache.k_conv, keep)?;
        let v = self
            .v_conv
            .forward_keep(&proj.v, full.then_some(&xv), &mut cache.v_conv, keep)?;
        let (q_raw, r_raw) = (proj.q, proj.r);
        if seq <= FUSED_MAX_QUERIES
            && let Some(out) =
                self.fused_chunk(&xq, &q_raw, &r_raw, &proj.gate, &k, &v, pos, cache, keep)?
        {
            return Ok(out);
        }
        // Heads first: [heads, seq, width].
        let mut q = l2_clip(
            &f32_heads(q_raw, h, d)?.broadcast_mul(&self.q_scale)?,
            self.dims.qk_clip,
        )?;
        let mut r = l2_clip(
            &f32_heads(r_raw, h, d_rel)?.broadcast_mul(&self.r_scale)?,
            self.dims.rel_clip,
        )?;
        if let Some(tau) = &pos.tau {
            let tau = tau.transpose(0, 1)?; // [1, seq, 1]
            q = q.broadcast_mul(&tau)?;
            r = r.broadcast_mul(&tau)?;
        }
        let k = l2_clip(&f32_heads(k, hkv, d)?, self.dims.qk_clip)?;
        let v = rms_no_gain(&f32_heads(v, hkv, d)?, self.dims.rms_eps)?;
        let sinks = self
            .wsink
            .forward(&xq)?
            .to_dtype(DType::F32)?
            .t()?
            .unsqueeze(2)?;

        let (k, v) = cache.kv.append(
            &k.unsqueeze(0)?.to_dtype(dtype)?,
            &v.unsqueeze(0)?.to_dtype(dtype)?,
        )?;
        let out = rel_sdpa(
            &q,
            &k.squeeze(0)?.to_dtype(DType::F32)?,
            &v.squeeze(0)?.to_dtype(DType::F32)?,
            &r,
            &sinks,
            &self.rel_table,
            &pos.index,
            1.0 / (d as f64).sqrt(),
        )?;
        cache.commit(&k, &v, seq - keep, self.dims.window)?;

        let gate = candle_nn::ops::sigmoid(&proj.gate.to_dtype(DType::F32)?)?;
        let out = (out * gate)?.to_dtype(dtype)?;
        self.out_conv
            .forward_keep(&self.wo.forward(&out)?, None, &mut cache.out_conv, keep)?
            .to_dtype(dtype)
    }

    /// A short chunk (decode, speculative verification) through the fused
    /// kernels ([`super::fused`]), from the projections and conv outputs on,
    /// keeping `keep` tokens: `None` where they do not apply (the K/V cache is
    /// then untouched).
    #[allow(clippy::too_many_arguments)]
    fn fused_chunk(
        &self,
        xq: &Tensor,
        q_raw: &Tensor,
        r_raw: &Tensor,
        gate: &Tensor,
        k: &Tensor,
        v: &Tensor,
        pos: &RelPositions,
        cache: &mut AttnCache,
        keep: usize,
    ) -> Result<Option<Tensor>> {
        let dims = super::fused::DecodeDims {
            heads: self.dims.num_heads,
            kv_heads: self.dims.num_kv_heads,
            head_dim: self.dims.head_dim,
            d_rel: self.dims.d_rel,
            extent: self.dims.rel_extent,
            window: self.dims.window.unwrap_or(0),
            qk_clip: self.dims.qk_clip,
            rel_clip: self.dims.rel_clip,
            rms_eps: self.dims.rms_eps,
        };
        let seq = xq.dim(0)?;
        let Some([q, r, k_rows, v_rows]) = super::fused::attn_prep(
            &dims,
            q_raw,
            r_raw,
            k,
            v,
            &self.q_scale,
            &self.r_scale,
            pos.tau.as_ref(),
        )?
        else {
            return Ok(None);
        };
        // [seq, Hkv, D] -> the cache's [1, Hkv, seq, D].
        let to_cache = |t: Tensor| t.transpose(0, 1)?.unsqueeze(0)?.contiguous();
        let (k_all, v_all) = cache.kv.append(&to_cache(k_rows)?, &to_cache(v_rows)?)?;
        let sinks = self.wsink.forward(xq)?;
        let Some(out) = super::fused::attn_decode(
            &dims,
            &q,
            &r,
            &k_all,
            &v_all,
            &self.rel_table,
            &sinks,
            gate,
        )?
        else {
            bail!("inkling2 attention: the fused prologue ran without its decode kernel");
        };
        cache.commit(&k_all, &v_all, seq - keep, self.dims.window)?;
        let dtype = xq.dtype();
        Ok(Some(
            self.out_conv
                .forward_keep(&self.wo.forward(&out)?, None, &mut cache.out_conv, keep)?
                .to_dtype(dtype)?,
        ))
    }

    /// The q, gate, r, k and v projections. One-token steps with one shared
    /// input use the stacked weight, each output a slice of its row. (Stacking
    /// separate Q/K/V inputs as three rows was measured slower on the B70: the
    /// multi-row `Q8_0` kernel costs more GPU time than the launches it saves.)
    fn project(&self, xq: &Tensor, xk: &Tensor, xv: &Tensor, shared: bool) -> Result<Projections> {
        let seq = xq.dim(0)?;
        let Some(fused) = self.wfused.as_ref().filter(|_| seq == 1 && shared) else {
            return Ok(Projections {
                q: self.wq.forward(xq)?,
                gate: self.wgate.forward(xq)?,
                r: self.wrel.forward(xq)?,
                k: self.wk.forward(xk)?,
                v: self.wv.forward(xv)?,
            });
        };
        let out = fused.forward(xq)?;
        let AttnDims {
            num_heads: h,
            num_kv_heads: hkv,
            head_dim: d,
            d_rel,
            ..
        } = self.dims;
        let slice = |start: usize, len: usize| out.narrow(1, start, len);
        let r0 = 2 * h * d;
        let k0 = r0 + h * d_rel;
        Ok(Projections {
            q: slice(0, h * d)?,
            gate: slice(h * d, h * d)?,
            r: slice(r0, h * d_rel)?,
            k: slice(k0, hkv * d)?,
            v: slice(k0 + hkv * d, hkv * d)?,
        })
    }

    /// The Q, K and V inputs after their norms.
    fn normed(&self, input: AttnInput<'_>) -> Result<[Tensor; 3]> {
        Ok(match (input, &self.norms) {
            (AttnInput::Shared(x), InputNorms::One(norm)) => {
                let x = norm.forward(x)?;
                [x.clone(), x.clone(), x]
            },
            (AttnInput::Split(xs), InputNorms::One(norm)) => [
                norm.forward(xs[0])?,
                norm.forward(xs[1])?,
                norm.forward(xs[2])?,
            ],
            (AttnInput::Shared(x), InputNorms::Qkv(n)) => {
                [n[0].forward(x)?, n[1].forward(x)?, n[2].forward(x)?]
            },
            (AttnInput::Split(xs), InputNorms::Qkv(n)) => [
                n[0].forward(xs[0])?,
                n[1].forward(xs[1])?,
                n[2].forward(xs[2])?,
            ],
        })
    }
}

/// The raw projections of one forward (model dtype, `[seq, width]`).
struct Projections {
    q: Tensor,
    gate: Tensor,
    r: Tensor,
    k: Tensor,
    v: Tensor,
}

/// Scale each row (last dim) to an L2 norm of at most `threshold`:
/// `x * t / max(|x|, t)`.
fn l2_clip(x: &Tensor, threshold: f64) -> Result<Tensor> {
    let norm = x
        .sqr()?
        .sum_keepdim(D::Minus1)?
        .sqrt()?
        .maximum(threshold)?;
    x.broadcast_div(&norm)? * threshold
}

/// RMS norm over the last dim without a gain.
fn rms_no_gain(x: &Tensor, eps: f64) -> Result<Tensor> {
    let rms = (x.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?;
    x.broadcast_div(&rms)
}

/// Attention with the relative bias, the mask and the sinks, all F32.
///
/// `q` `[heads, seq, D]` (heads ordered `kv_head * n_rep + r`), `k`/`v`
/// `[kv_heads, cells, D]`, `r` `[heads, seq, d_rel]`, `sinks` `[heads, seq,
/// 1]`, `table` `[d_rel, extent]`, `index` `[seq, cells]` (see
/// [`RelPositions`]). Queries go in slices of [`attn_query_slice`] so the
/// score, bias and index tensors stay bounded. Returns `[seq, heads * D]`.
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
fn rel_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    r: &Tensor,
    sinks: &Tensor,
    table: &Tensor,
    index: &Tensor,
    scale: f64,
) -> Result<Tensor> {
    let (heads, seq, d) = q.dims3()?;
    let (kv_heads, cells, _) = k.dims3()?;
    let n_rep = heads / kv_heads;
    let k_t = k.t()?;
    let v = v.contiguous()?;
    let slice = attn_query_slice(heads, cells);
    let mut outs = Vec::with_capacity(seq.div_ceil(slice));
    let mut offset = 0;
    while offset < seq {
        let n = slice.min(seq - offset);
        let qs = q.narrow(1, offset, n)?.contiguous()?;
        let scores = (qs.reshape((kv_heads, n_rep * n, d))? * scale)?
            .matmul(&k_t)?
            .reshape((heads, n, cells))?;
        // Bias per distance, then the "no bias" and "masked" columns.
        let bias = r
            .narrow(1, offset, n)?
            .contiguous()?
            .broadcast_matmul(table)?;
        let pad = Tensor::cat(
            &[
                Tensor::zeros((heads, n, 1), DType::F32, q.device())?,
                Tensor::full(f32::NEG_INFINITY, (heads, n, 1), q.device())?,
            ],
            2,
        )?;
        let bias = Tensor::cat(&[&bias, &pad], 2)?;
        let idx = index
            .narrow(0, offset, n)?
            .unsqueeze(0)?
            .broadcast_as((heads, n, cells))?
            .contiguous()?;
        let logits = (scores + bias.gather(&idx, 2)?)?;
        // Both operands contiguous, or `cat` along the last dim returns a
        // strided result that softmax refuses.
        let sink = sinks.narrow(1, offset, n)?.contiguous()?;
        let logits = Tensor::cat(&[&logits, &sink], 2)?;
        let weights = candle_nn::ops::softmax_last_dim(&logits)?.narrow(2, 0, cells)?;
        outs.push(
            weights
                .reshape((kv_heads, n_rep * n, cells))?
                .matmul(&v)?
                .reshape((heads, n, d))?,
        );
        offset += n;
    }
    Tensor::cat(&outs, 1)?
        .transpose(0, 1)?
        .reshape((seq, heads * d))
}

/// Weights of one layer, as loaded.
#[derive(Clone)]
struct Parts {
    norms: InputNorms,
    wq: LinearLayer,
    wk: LinearLayer,
    wv: LinearLayer,
    wo: LinearLayer,
    wgate: LinearLayer,
    wrel: LinearLayer,
    wsink: LinearLayer,
    wfused: Option<LinearLayer>,
    /// `[heads, head_dim]`.
    q_clip: Tensor,
    /// `[heads, d_rel]`.
    rel_clip: Tensor,
    /// `[extent, d_rel]`.
    rel_bias: Tensor,
    k_conv: ShortConv,
    v_conv: ShortConv,
    out_conv: ShortConv,
}

#[cfg(test)]
#[path = "attention_tests.rs"]
mod tests;
