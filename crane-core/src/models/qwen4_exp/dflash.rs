// SPDX-License-Identifier: MIT

//! DFlash2 block drafter for Qwen4 (`RadixArk/Qwen4-35B-A3B-Dflash2`,
//! `DFlash2DraftModel`), and greedy speculative decoding with it.
//!
//! The drafter reads the target's hidden states and proposes a whole block in
//! one forward of a small causal stack:
//!
//! * **Context.** At every target position, the token-mixer inputs of the
//!   layers after `target_layer_ids` (the attention or GDN input after the
//!   hyper-connection read, [`Qwen4ExpTextModel::set_taps`]) are put side by
//!   side, projected by `fc` and RMS-normed (`hidden_norm`). Each draft
//!   layer's `k_proj` / `v_proj` (then `k_norm` and RoPE) turn that into a
//!   context K/V entry at the position, kept for the sliding window.
//! * **Block.** `[anchor, mask x (block_size - 1)]`, embedded with the
//!   target's table, at positions `F..F + block_size` (`F`: the context
//!   positions so far; the anchor is the target's next token). Each layer is
//!   a pre-norm Qwen3 block whose attention and MLP are each wrapped in a
//!   *dynamic grouped convolution* along the block: before the projection
//!   (side 0) on the normed input and after it (side 1) on its output, with
//!   per-row, per-group tap deltas from a projection of the normed input.
//!   Attention is causal, over the context window and the block so far.
//! * **Head.** The final-normed mask rows go through the target's `lm_head`;
//!   a low-rank *candidate selector* then re-ranks each position's top
//!   `selector_top_k` tokens by their fit to the token drafted before it,
//!   left to right (`score = logit + <pred[prev] * g, succ[cand]>`, `g` a
//!   projection of the row).
//!
//! Semantics follow qwengine's DFlash2 kernels (`src/kernels/dflash/`), which
//! report matching SGLang's reference. A draft can only change how many
//! tokens a round keeps, never which: verification decides.

use candle_core::{D, DType, Device, Module, Result, Tensor, bail};
use candle_nn::{Linear, VarBuilder, linear_no_bias, ops::rms_norm, rotary_emb::rope};
use serde::Deserialize;

use super::model::Qwen4ExpTextModel;
use super::spec::SpecStats;

#[derive(Debug, Clone, Deserialize)]
struct DflashSection {
    block_size: usize,
    target_layer_ids: Vec<usize>,
    mask_token_id: u32,
    conv_kernel_size: usize,
    conv_group_size: usize,
    selector_rank: usize,
    selector_top_k: usize,
}

/// The drafter's `config.json`, as far as the forward pass needs it.
#[derive(Debug, Clone, Deserialize)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub num_hidden_layers: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub sliding_window: usize,
    #[serde(default = "causal")]
    pub is_causal: bool,
    dflash_config: DflashSection,
}

fn causal() -> bool {
    true
}

impl DFlash2Config {
    /// Positions per drafted block: the anchor and `block_size - 1` drafts.
    #[must_use]
    pub fn block_size(&self) -> usize {
        self.dflash_config.block_size
    }

    /// The target layers whose token-mixer inputs feed the context: one after
    /// each of `target_layer_ids` (whose output that input mixes).
    #[must_use]
    pub fn tap_layers(&self) -> Vec<usize> {
        self.dflash_config
            .target_layer_ids
            .iter()
            .map(|l| l + 1)
            .collect()
    }
}

/// A dynamic grouped convolution along the block (`conv_kernel_size` taps,
/// `conv_group_size` channels per group), both sides.
struct DynConv {
    /// `[2 * taps, hidden]` F32: side-major, then tap (tap 0 is the row
    /// itself, tap `j` the row `j` before).
    base: Tensor,
    /// The normed input -> `[2, taps, groups]` deltas per row.
    proj: Linear,
    taps: usize,
    group: usize,
}

impl DynConv {
    fn load(vb: &VarBuilder, hidden: usize, taps: usize, group: usize) -> Result<Self> {
        let groups = hidden / group;
        let base = vb
            .get((2, taps, hidden), "base_kernel")?
            .to_dtype(DType::F32)?
            .reshape((2 * taps, hidden))?;
        let proj = linear_no_bias(hidden, 2 * taps * groups, vb.pp("kernel_projection"))?;
        Ok(Self {
            base,
            proj,
            taps,
            group,
        })
    }

    /// The deltas for the rows of `normed` (`[rows, 2 * taps * groups]`).
    fn deltas(&self, normed: &Tensor) -> Result<Tensor> {
        self.proj.forward(normed)
    }

    /// `y[t] = sum_j (base[side, j] + d[t, side, j, group]) * x[t - j]`, rows
    /// before the block's first counting as zero; F32.
    fn apply(&self, x: &Tensor, deltas: &Tensor, side: usize) -> Result<Tensor> {
        let (rows, hidden) = x.dims2()?;
        let groups = hidden / self.group;
        let d = deltas
            .to_dtype(DType::F32)?
            .reshape((rows, 2, self.taps, groups))?;
        let x32 = x.to_dtype(DType::F32)?;
        let mut acc: Option<Tensor> = None;
        for j in 0..self.taps.min(rows) {
            let dj = d
                .narrow(1, side, 1)?
                .narrow(2, j, 1)?
                .reshape((rows, groups, 1))?
                .broadcast_as((rows, groups, self.group))?
                .reshape((rows, hidden))?;
            let w = dj.broadcast_add(&self.base.get(side * self.taps + j)?)?;
            let xs = if j == 0 {
                x32.clone()
            } else {
                Tensor::cat(
                    &[
                        &Tensor::zeros((j, hidden), DType::F32, x.device())?,
                        &x32.narrow(0, 0, rows - j)?,
                    ],
                    0,
                )?
            };
            let term = (w * xs)?;
            acc = Some(match acc {
                Some(a) => (a + term)?,
                None => term,
            });
        }
        acc.ok_or_else(|| candle_core::Error::Msg("dynamic conv over no rows".into()))
    }
}

struct Layer {
    /// F32, as the residual stream they norm.
    input_ln: Tensor,
    post_ln: Tensor,
    attn_conv: DynConv,
    mlp_conv: DynConv,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: Tensor,
    k_norm: Tensor,
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    /// Context keys (normed, rotated) and values, `[kv_heads, len, head_dim]`
    /// for positions `ctx_start..ctx_end`.
    ctx_k: Option<Tensor>,
    ctx_v: Option<Tensor>,
}

/// The DFlash2 drafter and its context cache.
pub struct DFlash2Drafter {
    cfg: DFlash2Config,
    fc: Linear,
    hidden_norm: Tensor,
    layers: Vec<Layer>,
    /// F32, as [`Layer::input_ln`].
    norm: Tensor,
    sel_proj: Linear,
    /// `[vocab, rank]`; rows are gathered per draft.
    pred_cb: Tensor,
    succ_cb: Tensor,
    inv_freq: Vec<f64>,
    ctx_start: usize,
    ctx_end: usize,
    device: Device,
    dtype: DType,
}

impl DFlash2Drafter {
    /// Load from a HF-format directory (`config.json` + `model.safetensors`),
    /// the weights cast to `dtype`.
    ///
    /// # Errors
    ///
    /// Returns an error if the config or a weight is missing or malformed.
    pub fn from_dir(dir: &std::path::Path, device: &Device, dtype: DType) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let cfg: DFlash2Config = serde_json::from_slice(&std::fs::read(&cfg_path)?)
            .map_err(|e| candle_core::Error::Msg(format!("{}: {e}", cfg_path.display())))?;
        let dir_str = dir
            .to_str()
            .ok_or_else(|| candle_core::Error::Msg("non-UTF-8 drafter path".into()))?;
        let files = crate::utils::utils::get_safetensors_files(dir_str)
            .map_err(|e| candle_core::Error::Msg(format!("{e}")))?;
        // Cast on the CPU and upload from heap memory (see
        // `DSparkDrafter::from_dir`: misaligned mmap uploads lose a SYCL device).
        let vb = unsafe {
            crate::utils::cast_var_builder::from_mmaped_safetensors_cpu_cast(&files, dtype, device)
        }
        .map_err(|e| candle_core::Error::Msg(format!("{e}")))?;
        Self::new(cfg, &vb, device, dtype)
    }

    /// Build from loaded weights.
    ///
    /// # Errors
    ///
    /// Returns an error if a weight is missing or the config is unsupported.
    pub fn new(cfg: DFlash2Config, vb: &VarBuilder, device: &Device, dtype: DType) -> Result<Self> {
        let d = &cfg.dflash_config;
        let (h, nh, nkv, hd) = (
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        );
        if d.block_size < 2
            || d.conv_kernel_size == 0
            || d.conv_group_size == 0
            || h % d.conv_group_size != 0
            || nkv == 0
            || nh % nkv != 0
            || hd % 2 != 0
            || cfg.sliding_window == 0
        {
            bail!("unsupported DFlash2 config: {cfg:?}")
        }
        let taps = d.target_layer_ids.len();
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| {
                let lv = vb.pp(format!("layers.{i}"));
                let at = lv.pp("self_attn");
                let mlp = lv.pp("mlp");
                Ok(Layer {
                    input_ln: lv.get(h, "input_layernorm.weight")?.to_dtype(DType::F32)?,
                    post_ln: lv
                        .get(h, "post_attention_layernorm.weight")?
                        .to_dtype(DType::F32)?,
                    attn_conv: DynConv::load(
                        &lv.pp("attention_conv"),
                        h,
                        d.conv_kernel_size,
                        d.conv_group_size,
                    )?,
                    mlp_conv: DynConv::load(
                        &lv.pp("mlp_conv"),
                        h,
                        d.conv_kernel_size,
                        d.conv_group_size,
                    )?,
                    q_proj: linear_no_bias(h, nh * hd, at.pp("q_proj"))?,
                    k_proj: linear_no_bias(h, nkv * hd, at.pp("k_proj"))?,
                    v_proj: linear_no_bias(h, nkv * hd, at.pp("v_proj"))?,
                    o_proj: linear_no_bias(nh * hd, h, at.pp("o_proj"))?,
                    q_norm: at.get(hd, "q_norm.weight")?,
                    k_norm: at.get(hd, "k_norm.weight")?,
                    gate_proj: linear_no_bias(h, cfg.intermediate_size, mlp.pp("gate_proj"))?,
                    up_proj: linear_no_bias(h, cfg.intermediate_size, mlp.pp("up_proj"))?,
                    down_proj: linear_no_bias(cfg.intermediate_size, h, mlp.pp("down_proj"))?,
                    ctx_k: None,
                    ctx_v: None,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let sel = vb.pp("candidate_selector");
        let inv_freq = (0..hd / 2)
            .map(|i| 1.0 / cfg.rope_theta.powf(2.0 * i as f64 / hd as f64))
            .collect();
        Ok(Self {
            fc: linear_no_bias(taps * h, h, vb.pp("fc"))?,
            hidden_norm: vb.get(h, "hidden_norm.weight")?,
            layers,
            norm: vb.get(h, "norm.weight")?.to_dtype(DType::F32)?,
            sel_proj: linear_no_bias(h, d.selector_rank, sel.pp("hidden_projection"))?,
            pred_cb: sel.get_unchecked("predecessor_codebook")?,
            succ_cb: sel.get_unchecked("successor_codebook")?,
            inv_freq,
            ctx_start: 0,
            ctx_end: 0,
            device: device.clone(),
            dtype,
            cfg,
        })
    }

    #[must_use]
    pub fn config(&self) -> &DFlash2Config {
        &self.cfg
    }

    /// The position after the last context entry.
    #[must_use]
    pub fn ctx_end(&self) -> usize {
        self.ctx_end
    }

    /// Forget the context (new sequence).
    pub fn reset(&mut self) {
        self.ctx_start = 0;
        self.ctx_end = 0;
        for l in &mut self.layers {
            l.ctx_k = None;
            l.ctx_v = None;
        }
    }

    /// RoPE tables `[len, head_dim / 2]` for positions `start..start + len`,
    /// the angles in f64 (positions run into the millions).
    fn rope_tables(&self, start: usize, len: usize) -> Result<(Tensor, Tensor)> {
        let half = self.inv_freq.len();
        let mut cos = Vec::with_capacity(len * half);
        let mut sin = Vec::with_capacity(len * half);
        for p in start..start + len {
            for f in &self.inv_freq {
                let a = p as f64 * f;
                cos.push(a.cos() as f32);
                sin.push(a.sin() as f32);
            }
        }
        Ok((
            Tensor::from_vec(cos, (len, half), &self.device)?.to_dtype(self.dtype)?,
            Tensor::from_vec(sin, (len, half), &self.device)?.to_dtype(self.dtype)?,
        ))
    }

    fn norm(&self, x: &Tensor, w: &Tensor) -> Result<Tensor> {
        rms_norm(&x.contiguous()?, w, self.cfg.rms_norm_eps as f32)
    }

    /// The F32 residual stream normed by an F32 weight, in the matmul dtype.
    fn norm_stream(&self, x: &Tensor, w: &Tensor) -> Result<Tensor> {
        self.norm(x, w)?.to_dtype(self.dtype)
    }

    /// Per-head norm and RoPE: `x` `[rows, heads * head_dim]` at positions
    /// `start..` -> `[heads, rows, head_dim]`.
    fn head_norm_rope(
        &self,
        x: &Tensor,
        w: &Tensor,
        heads: usize,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let rows = x.dim(0)?;
        let x = self.norm(&x.reshape((rows, heads, self.cfg.head_dim))?, w)?;
        rope(&x.transpose(0, 1)?.unsqueeze(0)?.contiguous()?, cos, sin)?.squeeze(0)
    }

    /// Append the target's taps for positions `start..start + n` (`[n, taps *
    /// hidden]`, [`Qwen4ExpTextModel::take_taps`]). `start` must continue the
    /// context, unless it is empty (a prompt may skip positions older than
    /// the window).
    ///
    /// # Errors
    ///
    /// Returns an error for a gap or if a projection fails.
    pub fn append_context(&mut self, taps: &Tensor, start: usize) -> Result<()> {
        let n = taps.dim(0)?;
        if n == 0 {
            return Ok(());
        }
        if self.ctx_end == 0 && self.ctx_start == 0 {
            self.ctx_start = start;
            self.ctx_end = start;
        } else if start != self.ctx_end {
            bail!("context at {start}, expected {}", self.ctx_end)
        }
        let nkv = self.cfg.num_key_value_heads;
        let ctx = self.fc.forward(&taps.to_dtype(self.dtype)?)?;
        let ctx = self.norm(&ctx, &self.hidden_norm)?;
        let (cos, sin) = self.rope_tables(start, n)?;
        let window = self.cfg.sliding_window;
        let mut keys = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let k =
                self.head_norm_rope(&layer.k_proj.forward(&ctx)?, &layer.k_norm, nkv, &cos, &sin)?;
            let v = layer
                .v_proj
                .forward(&ctx)?
                .reshape((n, nkv, self.cfg.head_dim))?
                .transpose(0, 1)?
                .contiguous()?;
            keys.push((k, v));
        }
        let end = start + n;
        // Keep the window the next blocks can see, with some slack so the
        // cache is not cut every round.
        let keep_from = end.saturating_sub(window + 64);
        let new_start = if keep_from > self.ctx_start + 64 {
            end.saturating_sub(window)
        } else {
            self.ctx_start
        };
        for (layer, (k, v)) in self.layers.iter_mut().zip(keys) {
            let join = |old: Option<Tensor>, new: Tensor| -> Result<Tensor> {
                let all = match old {
                    Some(old) => Tensor::cat(&[&old, &new], 1)?,
                    None => new,
                };
                let len = all.dim(1)?;
                let skip = new_start - self.ctx_start;
                all.narrow(1, skip, len - skip)?.contiguous()
            };
            layer.ctx_k = Some(join(layer.ctx_k.take(), k)?);
            layer.ctx_v = Some(join(layer.ctx_v.take(), v)?);
        }
        self.ctx_start = new_start;
        self.ctx_end = end;
        Ok(())
    }

    /// The final-normed hidden states of the block's mask rows (`[block_size
    /// - 1, hidden]`) for `anchor` at position [`Self::ctx_end`].
    ///
    /// # Errors
    ///
    /// Returns an error if a layer fails.
    pub fn block_hidden(&self, target: &Qwen4ExpTextModel, anchor: u32) -> Result<Tensor> {
        let d = &self.cfg.dflash_config;
        let blk = d.block_size;
        let (nh, nkv, hd) = (
            self.cfg.num_attention_heads,
            self.cfg.num_key_value_heads,
            self.cfg.head_dim,
        );
        let groups = nh / nkv;
        let f = self.ctx_end;
        let (cos, sin) = self.rope_tables(f, blk)?;
        let mut ids = vec![d.mask_token_id; blk];
        ids[0] = anchor;
        // The residual stream in F32: it outgrows F16 (~5e4 after two
        // layers of the BF16-trained checkpoint).
        let mut x = target.embed_tokens(&ids)?.to_dtype(DType::F32)?;

        // Query `t` (position `f + t`) sees context positions from
        // `f + t - (window - 1)` and the block up to itself.
        let window = self.cfg.sliding_window;
        let lo = f.saturating_sub(window - 1).max(self.ctx_start);
        let ctx_rows = f - lo;
        let cols = ctx_rows + blk;
        let mut mask = vec![0f32; blk * cols];
        for t in 0..blk {
            let first = (f + t).saturating_sub(window - 1);
            for c in 0..ctx_rows {
                if lo + c < first {
                    mask[t * cols + c] = f32::NEG_INFINITY;
                }
            }
            for j in 0..blk {
                if self.cfg.is_causal && j > t {
                    mask[t * cols + ctx_rows + j] = f32::NEG_INFINITY;
                }
            }
        }
        let mask = Tensor::from_vec(mask, (1, 1, blk, cols), &self.device)?;
        let scale = (hd as f64).powf(-0.5);

        for layer in &self.layers {
            // Attention, wrapped in the attention conv.
            let n = self.norm_stream(&x, &layer.input_ln)?;
            let dl = layer.attn_conv.deltas(&n)?;
            let ci = layer.attn_conv.apply(&n, &dl, 0)?.to_dtype(self.dtype)?;
            let q =
                self.head_norm_rope(&layer.q_proj.forward(&ci)?, &layer.q_norm, nh, &cos, &sin)?;
            let k =
                self.head_norm_rope(&layer.k_proj.forward(&ci)?, &layer.k_norm, nkv, &cos, &sin)?;
            let v = layer
                .v_proj
                .forward(&ci)?
                .reshape((blk, nkv, hd))?
                .transpose(0, 1)?
                .contiguous()?;
            let (k, v) = match (&layer.ctx_k, &layer.ctx_v) {
                (Some(ck), Some(cv)) if ctx_rows > 0 => {
                    let skip = lo - self.ctx_start;
                    (
                        Tensor::cat(&[&ck.narrow(1, skip, ctx_rows)?, &k], 1)?,
                        Tensor::cat(&[&cv.narrow(1, skip, ctx_rows)?, &v], 1)?,
                    )
                },
                _ => (k, v),
            };
            // Query head h reads KV head h / groups.
            let q = q.reshape((nkv, groups * blk, hd))?;
            let scores = (q
                .to_dtype(DType::F32)?
                .matmul(&k.to_dtype(DType::F32)?.transpose(1, 2)?.contiguous()?)?
                * scale)?
                .reshape((nkv, groups, blk, cols))?
                .broadcast_add(&mask)?;
            let probs = candle_nn::ops::softmax_last_dim(&scores)?
                .reshape((nkv, groups * blk, cols))?
                .to_dtype(self.dtype)?;
            let attn = probs
                .matmul(&v.contiguous()?)?
                .reshape((nh, blk, hd))?
                .transpose(0, 1)?
                .reshape((blk, nh * hd))?;
            let out = layer.o_proj.forward(&attn)?;
            x = (x + layer.attn_conv.apply(&out, &dl, 1)?)?;

            // MLP, wrapped in the MLP conv.
            let n = self.norm_stream(&x, &layer.post_ln)?;
            let dl = layer.mlp_conv.deltas(&n)?;
            let ci = layer.mlp_conv.apply(&n, &dl, 0)?.to_dtype(self.dtype)?;
            let h = (candle_nn::ops::silu(&layer.gate_proj.forward(&ci)?)?
                * layer.up_proj.forward(&ci)?)?;
            let out = layer.down_proj.forward(&h)?;
            x = (x + layer.mlp_conv.apply(&out, &dl, 1)?)?;
        }
        self.norm_stream(&x.narrow(0, 1, blk - 1)?, &self.norm)
    }

    /// Draft one block over an empty context, so the first real round does
    /// not pay the backend's first-use kernel builds (~3 s on SYCL).
    ///
    /// # Errors
    ///
    /// Returns an error if the forward fails.
    pub fn warmup(&mut self, target: &Qwen4ExpTextModel) -> Result<()> {
        self.reset();
        self.draft(
            target,
            self.cfg.dflash_config.mask_token_id,
            self.cfg.block_size() - 1,
        )?;
        self.device.synchronize()
    }

    /// Draft up to `block_size - 1` tokens after `anchor` (the first `n`).
    ///
    /// # Errors
    ///
    /// Returns an error if a forward or a device->host read fails.
    pub fn draft(&self, target: &Qwen4ExpTextModel, anchor: u32, n: usize) -> Result<Vec<u32>> {
        let d = &self.cfg.dflash_config;
        let n = n.min(d.block_size - 1);
        if n == 0 {
            return Ok(Vec::new());
        }
        let hidden = self.block_hidden(target, anchor)?.narrow(0, 0, n)?;
        let logits = target.head_logits(&hidden)?.contiguous()?;
        let top = d.selector_top_k;
        let ids = crate::ops::fused_ops::topk_indices_rows(&logits, top)?; // [n, top] u32
        let vals = logits.gather(&ids, 1)?.to_vec2::<f32>()?;
        let g = self
            .sel_proj
            .forward(&hidden)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        let flat = ids.flatten_all()?;
        let succ = self
            .succ_cb
            .index_select(&flat, 0)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        // The token before position `i` is the anchor or one of position
        // `i - 1`'s candidates.
        let pred_ids = Tensor::cat(
            &[
                &Tensor::new(&[anchor], &self.device)?,
                &flat.narrow(0, 0, (n - 1) * top)?,
            ],
            0,
        )?;
        let pred = self
            .pred_cb
            .index_select(&pred_ids, 0)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        let ids = ids.to_vec2::<u32>()?;
        Ok(select_chain(&vals, &ids, &g, &succ, &pred))
    }
}

/// The candidate selector's greedy walk: at position `i`, the candidate
/// `c` maximizing `vals[i][c] + <pred_row(prev) * g[i], succ[i * top + c]>`
/// (the first on ties), `prev` the token chosen before (`pred[0]`: the
/// anchor's row; then `pred[1 + (i - 1) * top + c]` for position `i - 1`'s
/// candidate `c`).
fn select_chain(
    vals: &[Vec<f32>],
    ids: &[Vec<u32>],
    g: &[Vec<f32>],
    succ: &[Vec<f32>],
    pred: &[Vec<f32>],
) -> Vec<u32> {
    let top = ids.first().map_or(0, Vec::len);
    let mut prev = 0;
    let mut out = Vec::with_capacity(ids.len());
    for i in 0..ids.len() {
        let pg: Vec<f32> = pred[prev].iter().zip(&g[i]).map(|(p, g)| p * g).collect();
        let mut best = 0;
        let mut best_s = f32::NEG_INFINITY;
        for c in 0..top {
            let dot: f32 = pg.iter().zip(&succ[i * top + c]).map(|(a, b)| a * b).sum();
            let s = vals[i][c] + dot;
            if s > best_s {
                best_s = s;
                best = c;
            }
        }
        out.push(ids[i][best]);
        prev = 1 + i * top + best;
    }
    out
}

fn argmax_rows(logits: &Tensor) -> Result<Vec<u32>> {
    logits.argmax(D::Minus1)?.to_dtype(DType::U32)?.to_vec1()
}

/// One sequence's greedy speculative decoding with a [`DFlash2Drafter`].
///
/// Each round drafts `k` tokens after `next`, verifies `[next, drafts..]` in
/// one target forward, keeps the longest agreeing prefix and rewinds the
/// rest; the kept positions' taps extend the drafter's context. A verify row
/// is bit-identical to feeding its token alone, so the output is exactly the
/// target's greedy decode.
pub struct DFlashSpec {
    k: usize,
    /// The target's prediction after the last fed token: not fed yet.
    next: u32,
    pub stats: SpecStats,
}

impl DFlashSpec {
    /// Start a sequence: prefill `prompt` into the target and the drafter's
    /// context. `k` drafts per round, at most `block_size - 1` and
    /// [`crate::models::qwen3_5::MAX_DECODE_TOKENS`] `- 1`.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty prompt or `k` out of range, or if a
    /// forward fails.
    pub fn prefill(
        model: &mut Qwen4ExpTextModel,
        drafter: &mut DFlash2Drafter,
        prompt: &[u32],
        k: usize,
    ) -> Result<Self> {
        let max_k =
            (drafter.cfg.block_size() - 1).min(crate::models::qwen3_5::MAX_DECODE_TOKENS - 1);
        if prompt.is_empty() || k == 0 || k > max_k {
            bail!("DFlashSpec needs a prompt and 1 <= k <= {max_k}")
        }
        model.reset()?;
        model.set_taps(&drafter.cfg.tap_layers())?;
        drafter.reset();
        let logits = model.forward(prompt)?;
        let taps = model
            .take_taps()?
            .ok_or_else(|| candle_core::Error::Msg("no taps recorded".into()))?;
        // Only the last window of the prompt is ever seen again.
        let p = prompt.len();
        let keep = p.min(drafter.cfg.sliding_window);
        drafter.append_context(&taps.narrow(0, p - keep, keep)?, p - keep)?;
        Ok(Self {
            k,
            next: logits.argmax(0)?.to_dtype(DType::U32)?.to_scalar()?,
            stats: SpecStats::default(),
        })
    }

    /// One round: returns the tokens it decoded (1 to `k + 1`), in order.
    ///
    /// # Errors
    ///
    /// Returns an error if a forward or the rewind fails.
    pub fn step(
        &mut self,
        model: &mut Qwen4ExpTextModel,
        drafter: &mut DFlash2Drafter,
    ) -> Result<Vec<u32>> {
        let start = model.seen_tokens();
        if drafter.ctx_end() != start {
            bail!(
                "drafter context at {}, target at {start}",
                drafter.ctx_end()
            )
        }
        let drafts = drafter.draft(model, self.next, self.k)?;
        let mut block = Vec::with_capacity(drafts.len() + 1);
        block.push(self.next);
        block.extend(&drafts);

        let (logits, _) = model.forward_verify(&block)?;
        let taps = model
            .take_taps()?
            .ok_or_else(|| candle_core::Error::Msg("no taps recorded".into()))?;
        let preds = argmax_rows(&logits)?;
        let accepted = (0..drafts.len())
            .take_while(|&i| preds[i] == block[i + 1])
            .count();
        model.rewind(accepted + 1)?;
        drafter.append_context(&taps.narrow(0, 0, accepted + 1)?, start)?;
        self.next = preds[accepted];
        self.stats.rounds += 1;
        self.stats.drafted += drafts.len();
        self.stats.accepted += accepted;
        block.truncate(accepted + 1);
        Ok(block)
    }
}

#[cfg(test)]
mod tests {
    use super::select_chain;

    /// The walk follows the chosen token's row: a strong pair bonus can beat
    /// a higher logit, and the bonus at the next position depends on what
    /// was chosen.
    #[test]
    fn selector_walk_conditions_on_the_chosen_token() {
        // 2 positions x 2 candidates, rank 1.
        let ids = vec![vec![10, 11], vec![20, 21]];
        let vals = vec![vec![1.0, 0.5], vec![1.0, 0.9]];
        let g = vec![vec![1.0], vec![1.0]];
        // succ rows: position 0's candidates, then position 1's.
        let succ = vec![vec![0.0], vec![1.0], vec![-1.0], vec![1.0]];
        // pred rows: anchor, then position 0's candidates 10, 11.
        let pred = vec![vec![1.0], vec![0.0], vec![1.0]];
        // Position 0: 10 -> 1.0 + 0, 11 -> 0.5 + 1.0: 11 wins. Position 1,
        // after 11 (pred 1.0): 20 -> 1.0 - 1.0, 21 -> 0.9 + 1.0: 21.
        assert_eq!(select_chain(&vals, &ids, &g, &succ, &pred), vec![11, 21]);
        // After 10 instead (pred 0.0), position 1 has no bonus: 20 wins.
        let vals0 = vec![vec![2.0, 0.5], vec![1.0, 0.9]];
        assert_eq!(select_chain(&vals0, &ids, &g, &succ, &pred), vec![10, 20]);
    }
}
