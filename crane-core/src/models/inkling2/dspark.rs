// SPDX-License-Identifier: MIT

//! Inkling 2's `DSpark` drafter (`mtp.safetensors` + `config.json`'s
//! `mtp_config`), for speculative decoding with [`super::model`].
//!
//! From vLLM's `models/inkling2/{speculator,configs}.py` and the XPU plugin's
//! `dspark.py`:
//!
//! - **Features.** For every committed token the target hands over four
//!   streams (`target_layer_ids`: the inputs of layer visits 5, 23 and 41 and
//!   the final-norm output). Each draft layer mixes them with its row of
//!   `softmax(fuse_weight)`, RMS-norms the mix (`dflare_norm`) and projects it
//!   to context K/V (`k/v_proj_ctx`, per-head `k_norm_ctx`, neox `RoPE`).
//! - **Block.** The anchor (the newest committed token, which has no features
//!   yet) embedded and normed as the target does, then `block_size - 1` copies
//!   of `mask_embed`, at the positions after the context. Mask `i` predicts the
//!   token at its own position. Three pre-norm layers (per-head Q/K norms,
//!   `RoPE`, `SiLU` MLP) attend bidirectionally over the block and the context;
//!   local layers see only the `sliding_window` positions before the block.
//! - **Markov head** (`rnn_hidden`). Left to right over the masks, from a zero
//!   state and the anchor:
//!   `raw = W[:, :2r] [state; w1[prev]] + W[:, 2r:] [h_i; f_rnn] + b`,
//!   `state = g state + (1 - g) tanh(c)` (`g = sigmoid`), and the logit bias is
//!   `(lm_head hidden_out)(tanh(o))`, folded once at load. `f_rnn` mixes the
//!   features of the token before the anchor (`fuse_weight`'s last row,
//!   `markov_head.dflare_norm`). Logits are `cap tanh((base + bias) / cap)`
//!   with `base` the target's `lm_head` of `h_i`; drafts are greedy.

use std::path::Path;

use candle_core::{D, DType, Device, Module, Result, Tensor, bail};
use candle_nn::{Linear, RmsNorm, VarBuilder};

use super::model::Inkling2TextModel;

/// The drafter's shape (`config.json` `mtp_config`).
#[derive(Debug, Clone, PartialEq)]
pub struct DSparkConfig {
    pub hidden: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub rms_eps: f64,
    pub rope_theta: f64,
    pub local_layers: Vec<usize>,
    pub window: usize,
    /// Anchor plus `block_size - 1` masks.
    pub block_size: usize,
    pub markov_rank: usize,
    /// Target layer visits whose input is a feature; the last is the visit
    /// count (the final-norm output).
    pub target_layer_ids: Vec<usize>,
}

impl DSparkConfig {
    /// From the checkpoint's `config.json` (its `mtp_config`).
    ///
    /// # Errors
    ///
    /// Returns an error if a field is missing or the head type is not
    /// `rnn_hidden`.
    pub fn from_json(json: &serde_json::Value) -> Result<Self> {
        let m = &json["mtp_config"];
        let uint = |k: &str| -> Result<usize> {
            m[k].as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| candle_core::Error::Msg(format!("mtp_config.{k} missing")))
        };
        let list = |k: &str| -> Result<Vec<usize>> {
            m[k].as_array()
                .ok_or_else(|| candle_core::Error::Msg(format!("mtp_config.{k} missing")))?
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(|| candle_core::Error::Msg(format!("mtp_config.{k}: {v}")))
                })
                .collect()
        };
        if m["markov_head_type"].as_str() != Some("rnn_hidden") {
            bail!("inkling2 DSpark: only the rnn_hidden Markov head is supported");
        }
        let float = |k: &str| {
            m[k].as_f64()
                .ok_or_else(|| candle_core::Error::Msg(format!("mtp_config.{k} missing")))
        };
        Ok(Self {
            hidden: uint("hidden_size")?,
            num_layers: uint("num_hidden_layers")?,
            num_heads: uint("num_attention_heads")?,
            num_kv_heads: uint("num_key_value_heads")?,
            head_dim: uint("head_dim")?,
            intermediate: uint("intermediate_size")?,
            rms_eps: float("rms_norm_eps")?,
            rope_theta: float("rope_theta")?,
            local_layers: list("local_layer_ids")?,
            window: uint("sliding_window_size")?,
            block_size: uint("block_size")?,
            markov_rank: uint("markov_rank")?,
            target_layer_ids: list("target_layer_ids")?,
        })
    }

    /// Draft tokens per round.
    #[must_use]
    pub fn num_drafts(&self) -> usize {
        self.block_size - 1
    }
}

/// `cos`/`sin` `[n, head_dim / 2]` (neox halves) for positions `start..start + n`.
fn rope_tables(
    theta: f64,
    head_dim: usize,
    start: usize,
    n: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let inv: Vec<f32> = (0..half)
        .map(|i| (1.0 / theta.powf(2.0 * i as f64 / head_dim as f64)) as f32)
        .collect();
    let pos: Vec<f32> = (start..start + n).map(|p| p as f32).collect();
    let inv = Tensor::from_vec(inv, (1, half), device)?;
    let pos = Tensor::from_vec(pos, (n, 1), device)?;
    let freqs = pos.broadcast_mul(&inv)?;
    Ok((freqs.cos()?, freqs.sin()?))
}

/// Neox `RoPE` of `x` `[heads, n, head_dim]` (F32).
fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    candle_nn::rotary_emb::rope_slow(&x.unsqueeze(0)?.contiguous()?, cos, sin)?.squeeze(0)
}

/// Per-head RMS norm with gain: `x` `[n, heads * d]` -> `[heads, n, d]` F32.
fn head_norm(x: &Tensor, heads: usize, d: usize, norm: &RmsNorm) -> Result<Tensor> {
    let n = x.dim(0)?;
    norm.forward(&x.to_dtype(DType::F32)?.reshape((n, heads, d))?)?
        .transpose(0, 1)?
        .contiguous()
}

/// One layer's context K/V (`[kv_heads, len, d]` F32, `RoPE` applied) and the
/// position of its first key (local layers drop keys past the window).
#[derive(Debug, Default)]
struct CtxCache {
    kv: Option<(Tensor, Tensor)>,
    base: usize,
}

struct DraftLayer {
    input_ln: RmsNorm,
    post_ln: RmsNorm,
    dflare_norm: RmsNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    k_ctx: Linear,
    v_ctx: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    k_norm_ctx: RmsNorm,
    gate: Linear,
    up: Linear,
    down: Linear,
    local: bool,
}

impl DraftLayer {
    fn load(vb: &VarBuilder, cfg: &DSparkConfig, local: bool) -> Result<Self> {
        let (h, d) = (cfg.hidden, cfg.head_dim);
        let (q, kv) = (cfg.num_heads * d, cfg.num_kv_heads * d);
        let lin = |name: &str, out: usize, inp: usize| -> Result<Linear> {
            Ok(Linear::new(
                vb.get((out, inp), &format!("{name}.weight"))?,
                None,
            ))
        };
        let norm = |name: &str, n: usize| -> Result<RmsNorm> {
            Ok(RmsNorm::new(
                vb.get(n, &format!("{name}.weight"))?.to_dtype(DType::F32)?,
                cfg.rms_eps,
            ))
        };
        Ok(Self {
            input_ln: norm("input_layernorm", h)?,
            post_ln: norm("post_attention_layernorm", h)?,
            dflare_norm: norm("dflare_norm", h)?,
            q: lin("self_attn.q_proj", q, h)?,
            k: lin("self_attn.k_proj", kv, h)?,
            v: lin("self_attn.v_proj", kv, h)?,
            o: lin("self_attn.o_proj", h, q)?,
            k_ctx: lin("self_attn.k_proj_ctx", kv, h)?,
            v_ctx: lin("self_attn.v_proj_ctx", kv, h)?,
            q_norm: norm("self_attn.q_norm", d)?,
            k_norm: norm("self_attn.k_norm", d)?,
            k_norm_ctx: norm("self_attn.k_norm_ctx", d)?,
            gate: lin("mlp.gate_proj", cfg.intermediate, h)?,
            up: lin("mlp.up_proj", cfg.intermediate, h)?,
            down: lin("mlp.down_proj", h, cfg.intermediate)?,
            local,
        })
    }
}

/// The recurrent Markov head with its `lm_head` fold.
struct MarkovHead {
    dflare_norm: RmsNorm,
    /// `[vocab_padded, r]` F32.
    w1: Tensor,
    /// `[2r, 3r]` F32: `rnn_proj`'s `[state; w1[prev]]` columns, transposed.
    w_state_t: Tensor,
    /// `[2 hidden, 3r]` F32: its `[h_i; f_rnn]` columns, transposed.
    w_ctx_t: Tensor,
    /// `[3r]` F32.
    bias: Tensor,
    /// `[r, vocab_padded]` F32: `(lm_head hidden_out.weight)^T`.
    fold_t: Tensor,
    /// `[1, vocab_padded]` F32: `lm_head hidden_out.bias`.
    fold_bias: Tensor,
}

/// The `DSpark` drafter and its context caches (one sequence).
pub struct Inkling2Drafter {
    cfg: DSparkConfig,
    layers: Vec<DraftLayer>,
    norm: RmsNorm,
    /// `[hidden]` in the model dtype.
    mask_embed: Tensor,
    /// `[layers + 1, taps]` F32: `softmax(fuse_weight)` rows.
    fuse_alpha: Tensor,
    markov: MarkovHead,
    ctx: Vec<CtxCache>,
    /// Context positions so far (the next block starts here).
    ctx_len: usize,
    /// `[taps, hidden]` F32: the features of the newest context token.
    last_features: Option<Tensor>,
    vocab: usize,
    softcap: f64,
    dtype: DType,
    device: Device,
}

impl Inkling2Drafter {
    /// Load from a checkpoint directory holding `config.json` and
    /// `mtp.safetensors`, for `target` (whose `lm_head` the Markov head folds).
    ///
    /// # Errors
    ///
    /// Returns an error if a file or tensor is missing, or the drafter does
    /// not fit the target.
    pub fn load(dir: &Path, target: &Inkling2TextModel) -> Result<Self> {
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)
                .map_err(|e| candle_core::Error::Msg(format!("config.json: {e}")))?;
        let cfg = DSparkConfig::from_json(&json)?;
        let tcfg = target.config();
        if cfg.hidden != tcfg.hidden
            || cfg.target_layer_ids.last() != Some(&tcfg.num_slots())
            || cfg.block_size < 2
        {
            bail!(
                "inkling2 DSpark: drafter (hidden {}, taps {:?}) does not fit the target (hidden {}, {} visits)",
                cfg.hidden,
                cfg.target_layer_ids,
                tcfg.hidden,
                tcfg.num_slots()
            );
        }
        let (device, dtype) = (target.device().clone(), target.dtype());
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[dir.join("mtp.safetensors")], dtype, &device)?
        };
        let layers = (0..cfg.num_layers)
            .map(|i| {
                DraftLayer::load(
                    &vb.pp(format!("layers.{i}")),
                    &cfg,
                    cfg.local_layers.contains(&i),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let taps = cfg.target_layer_ids.len();
        let fuse = vb
            .get((cfg.num_layers + 1, taps), "fuse_weight")?
            .to_dtype(DType::F32)?;
        let f32v = |name: &str, shape: &[usize]| -> Result<Tensor> {
            vb.get(shape, name)?.to_dtype(DType::F32)
        };
        let (h, r) = (cfg.hidden, cfg.markov_rank);
        let vocab_padded = tcfg.vocab_padded;
        let mh = vb.pp("markov_head");
        let rnn_w = mh
            .get((3 * r, 2 * r + 2 * h), "rnn_proj.weight")?
            .to_dtype(DType::F32)?;
        let hidden_out_w = mh.get((h, r), "hidden_out.weight")?;
        let hidden_out_b = mh.get(h, "hidden_out.bias")?;
        // (lm_head . hidden_out)^T through the target's own quantized head:
        // its rows are hidden_out's columns.
        let fold_t = target
            .lm_head_raw(&hidden_out_w.t()?.contiguous()?)?
            .to_dtype(DType::F32)?;
        let fold_bias = target
            .lm_head_raw(&hidden_out_b.unsqueeze(0)?)?
            .to_dtype(DType::F32)?;
        let markov = MarkovHead {
            dflare_norm: RmsNorm::new(
                mh.get(h, "dflare_norm.weight")?.to_dtype(DType::F32)?,
                cfg.rms_eps,
            ),
            w1: mh
                .get((vocab_padded, r), "markov_w1.weight")?
                .to_dtype(DType::F32)?,
            w_state_t: rnn_w.narrow(1, 0, 2 * r)?.t()?.contiguous()?,
            w_ctx_t: rnn_w.narrow(1, 2 * r, 2 * h)?.t()?.contiguous()?,
            bias: mh.get(3 * r, "rnn_proj.bias")?.to_dtype(DType::F32)?,
            fold_t,
            fold_bias,
        };
        Ok(Self {
            norm: RmsNorm::new(f32v("norm.weight", &[h])?, cfg.rms_eps),
            mask_embed: vb.get(h, "mask_embed")?,
            fuse_alpha: candle_nn::ops::softmax(&fuse, D::Minus1)?,
            ctx: (0..cfg.num_layers).map(|_| CtxCache::default()).collect(),
            layers,
            markov,
            ctx_len: 0,
            last_features: None,
            vocab: tcfg.vocab,
            softcap: tcfg.softcap.unwrap_or(0.0),
            dtype,
            device,
            cfg,
        })
    }

    #[must_use]
    pub fn config(&self) -> &DSparkConfig {
        &self.cfg
    }

    /// Context tokens so far: the next anchor's position.
    #[must_use]
    pub fn ctx_len(&self) -> usize {
        self.ctx_len
    }

    /// Forget the context (a new sequence).
    pub fn reset(&mut self) {
        self.ctx.iter_mut().for_each(|c| *c = CtxCache::default());
        self.ctx_len = 0;
        self.last_features = None;
    }

    /// RMS-normed `alpha`-row mix of `features` `[n, taps, hidden]`.
    fn mix(&self, features: &Tensor, row: usize, norm: &RmsNorm) -> Result<Tensor> {
        let alpha = self.fuse_alpha.narrow(0, row, 1)?.unsqueeze(2)?; // [1, taps, 1]
        let mixed = features
            .to_dtype(DType::F32)?
            .broadcast_mul(&alpha)?
            .sum(1)?;
        norm.forward(&mixed)
    }

    /// Append the next `n` committed tokens' target features (`[n, taps,
    /// hidden]`, as [`Inkling2TextModel::forward_spec`] returns them).
    ///
    /// # Errors
    ///
    /// Returns an error on a shape mismatch or a failed tensor op.
    pub fn append_context(&mut self, features: &Tensor) -> Result<()> {
        let (n, taps, hidden) = features.dims3()?;
        if taps != self.cfg.target_layer_ids.len() || hidden != self.cfg.hidden {
            bail!("inkling2 DSpark: features {:?}", features.dims());
        }
        if n == 0 {
            return Ok(());
        }
        let (hkv, d) = (self.cfg.num_kv_heads, self.cfg.head_dim);
        let (cos, sin) = rope_tables(self.cfg.rope_theta, d, self.ctx_len, n, &self.device)?;
        for (i, layer) in self.layers.iter().enumerate() {
            let ctx = self
                .mix(features, i, &layer.dflare_norm)?
                .to_dtype(self.dtype)?;
            let k = rope(
                &head_norm(&layer.k_ctx.forward(&ctx)?, hkv, d, &layer.k_norm_ctx)?,
                &cos,
                &sin,
            )?;
            let v = layer
                .v_ctx
                .forward(&ctx)?
                .to_dtype(DType::F32)?
                .reshape((n, hkv, d))?
                .transpose(0, 1)?
                .contiguous()?;
            let cache = &mut self.ctx[i];
            let (k, v) = match cache.kv.take() {
                Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 1)?, Tensor::cat(&[&pv, &v], 1)?),
                None => (k, v),
            };
            // Local layers only ever read the window before the block.
            let len = k.dim(1)?;
            let (k, v) = if layer.local && len > 2 * self.cfg.window {
                let drop = len - self.cfg.window;
                cache.base += drop;
                (
                    k.narrow(1, drop, self.cfg.window)?.contiguous()?,
                    v.narrow(1, drop, self.cfg.window)?.contiguous()?,
                )
            } else {
                (k, v)
            };
            cache.kv = Some((k, v));
        }
        self.ctx_len += n;
        self.last_features = Some(
            features
                .narrow(0, n - 1, 1)?
                .squeeze(0)?
                .to_dtype(DType::F32)?,
        );
        Ok(())
    }

    /// The block's final hidden states `[block_size, hidden]` (model dtype)
    /// for `anchor` at position [`Self::ctx_len`].
    // b/h/d/q/k/v are the standard attention-shape names.
    #[allow(clippy::many_single_char_names)]
    fn block_hidden(&self, anchor: u32, target: &Inkling2TextModel) -> Result<Tensor> {
        let cfg = &self.cfg;
        let (b, h, d) = (cfg.block_size, cfg.num_heads, cfg.head_dim);
        let hkv = cfg.num_kv_heads;
        let anchor_embed = target.embed_normed(&[anchor])?.to_dtype(self.dtype)?;
        let masks = self.mask_embed.unsqueeze(0)?.repeat((b - 1, 1))?;
        let mut x = Tensor::cat(&[&anchor_embed, &masks], 0)?.to_dtype(DType::F32)?;
        let (cos, sin) = rope_tables(cfg.rope_theta, d, self.ctx_len, b, &self.device)?;
        let scale = 1.0 / (d as f64).sqrt();
        for (layer, cache) in self.layers.iter().zip(&self.ctx) {
            let normed = layer.input_ln.forward(&x)?.to_dtype(self.dtype)?;
            let q = rope(
                &head_norm(&layer.q.forward(&normed)?, h, d, &layer.q_norm)?,
                &cos,
                &sin,
            )?;
            let k = rope(
                &head_norm(&layer.k.forward(&normed)?, hkv, d, &layer.k_norm)?,
                &cos,
                &sin,
            )?;
            let v = layer
                .v
                .forward(&normed)?
                .to_dtype(DType::F32)?
                .reshape((b, hkv, d))?
                .transpose(0, 1)?
                .contiguous()?;
            let (k, v) = match &cache.kv {
                Some((ck, cv)) => {
                    // Local layers: the `window` positions before the block.
                    let len = ck.dim(1)?;
                    let keep = if layer.local {
                        len.min(cfg.window)
                    } else {
                        len
                    };
                    (
                        Tensor::cat(&[&ck.narrow(1, len - keep, keep)?, &k], 1)?,
                        Tensor::cat(&[&cv.narrow(1, len - keep, keep)?, &v], 1)?,
                    )
                },
                None => (k, v),
            };
            // GQA: [hkv, rep * b, d] queries against [hkv, keys, d].
            let rep = h / hkv;
            let qg = q.reshape((hkv, rep * b, d))?;
            let scores = (qg.matmul(&k.t()?)? * scale)?;
            let probs = candle_nn::ops::softmax_last_dim(&scores)?;
            let attn = probs
                .matmul(&v)?
                .reshape((h, b, d))?
                .transpose(0, 1)?
                .reshape((b, h * d))?
                .to_dtype(self.dtype)?;
            let x_attn = layer.o.forward(&attn)?.to_dtype(DType::F32)?;
            x = (x + x_attn)?;
            let normed = layer.post_ln.forward(&x)?.to_dtype(self.dtype)?;
            let act = (candle_nn::ops::silu(&layer.gate.forward(&normed)?)?
                * layer.up.forward(&normed)?)?;
            x = (x + layer.down.forward(&act)?.to_dtype(DType::F32)?)?;
        }
        self.norm.forward(&x)?.to_dtype(self.dtype)
    }

    /// Draft the [`DSparkConfig::num_drafts`] tokens after `anchor`, which
    /// sits at position [`Self::ctx_len`] (the context covers every earlier
    /// position). Greedy.
    ///
    /// # Errors
    ///
    /// Returns an error if the context is empty or a tensor op fails.
    pub fn draft(&self, anchor: u32, target: &Inkling2TextModel) -> Result<Vec<u32>> {
        Ok(self.draft_traced(anchor, target, false)?.tokens)
    }

    /// [`Self::draft`] with its intermediates: the block's hidden states and,
    /// if `keep_logits`, each step's final logits (for reference checks).
    ///
    /// # Errors
    ///
    /// As [`Self::draft`].
    pub fn draft_traced(
        &self,
        anchor: u32,
        target: &Inkling2TextModel,
        keep_logits: bool,
    ) -> Result<DraftTrace> {
        let last = self
            .last_features
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("inkling2 DSpark: no context".into()))?;
        let n = self.cfg.num_drafts();
        let r = self.cfg.markov_rank;
        let block = self.block_hidden(anchor, target)?;
        let hidden = block.narrow(0, 1, n)?;
        let base = target.lm_head_raw(&hidden)?.to_dtype(DType::F32)?; // [n, vocab_padded]
        let m = &self.markov;
        let f_rnn = self.mix(&last.unsqueeze(0)?, self.cfg.num_layers, &m.dflare_norm)?; // [1, h]
        let ctx_in = Tensor::cat(&[&hidden.to_dtype(DType::F32)?, &f_rnn.repeat((n, 1))?], 1)?;
        let ctx_term = ctx_in.matmul(&m.w_ctx_t)?.broadcast_add(&m.bias)?; // [n, 3r]
        let mut state = Tensor::zeros((1, r), DType::F32, &self.device)?;
        let mut prev = Tensor::new(&[anchor], &self.device)?;
        let mut drafts = Vec::with_capacity(n);
        let mut step_logits = Vec::new();
        for i in 0..n {
            let inp = Tensor::cat(&[&state, &m.w1.index_select(&prev, 0)?], 1)?;
            let raw = (inp.matmul(&m.w_state_t)? + ctx_term.narrow(0, i, 1)?)?;
            let gate = candle_nn::ops::sigmoid(&raw.narrow(1, 0, r)?)?;
            let cand = raw.narrow(1, r, r)?.tanh()?;
            let latent = raw.narrow(1, 2 * r, r)?.tanh()?;
            state = ((&gate * &state)? + ((1.0 - &gate)? * cand)?)?;
            let bias = latent.matmul(&m.fold_t)?.broadcast_add(&m.fold_bias)?;
            let mut logits = (base.narrow(0, i, 1)? + bias)?;
            if self.softcap > 0.0 {
                logits = ((logits / self.softcap)?.tanh()? * self.softcap)?;
            }
            let logits = logits.narrow(1, 0, self.vocab)?;
            prev = logits.argmax(1)?;
            drafts.push(prev.clone());
            if keep_logits {
                step_logits.push(logits);
            }
        }
        Ok(DraftTrace {
            tokens: Tensor::cat(&drafts, 0)?.to_vec1::<u32>()?,
            hidden: block,
            logits: if keep_logits {
                Some(Tensor::cat(&step_logits, 0)?)
            } else {
                None
            },
        })
    }
}

/// One draft round's output and intermediates ([`Inkling2Drafter::draft_traced`]).
pub struct DraftTrace {
    pub tokens: Vec<u32>,
    /// `[block_size, hidden]`: the block's final hidden states (model dtype).
    pub hidden: Tensor,
    /// `[num_drafts, vocab]` F32 step logits, when asked for.
    pub logits: Option<Tensor>,
}
