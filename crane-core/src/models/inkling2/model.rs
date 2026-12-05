// SPDX-License-Identifier: MIT

//! The Inkling 2 text model: block attention residuals around attention and
//! `MoE` sublayers, with the core layers looped and cross-pass messages.
//!
//! From llama.cpp `llama_model_inkling2{,_loop}::graph` (checked against the
//! vLLM XPU plugin's `Inkling2LoopModel`):
//!
//! - **Block residuals.** Every `block_size` layers the residual stream is
//!   banked and restarts from the attention output. A sublayer reads
//!   `mix(blocks, cur, q)`: per token, a softmax over the RMS-normed banked
//!   blocks and the RMS-normed current stream, scored by `q . state /
//!   sqrt(hidden)`, mixing the normed states. Full-attention layers have three
//!   queries (separate Q/K/V inputs), sliding layers one; layer 0 reads the
//!   stream directly.
//! - **Loop.** Layers `start..end` run `passes` times. Every pass restarts
//!   from the prelude's stream and blocks. Passes after the first blend a
//!   message into each sublayer input (Q, K, V, FFN): a mix of the previous
//!   pass's blocks (after the prelude's and its first) and output, merged by a
//!   low-rank controller `(1 - tanh(forget)) x + tanh(gain) msg`.
//! - Each visit has its own KV and convolution caches (48 for the release).
//! - The output mixes the blocks once more, then norm, `lm_head`, a `tanh`
//!   softcap, and the padded vocabulary is dropped.
//!
//! The residual stream, mixes and controllers run in F32; projections in the
//! model dtype.

use std::io::{Read, Seek};
use std::path::Path;

use candle_core::{D, DType, Device, Module, Result, Tensor, bail};
use candle_nn::{Linear, RmsNorm};

use super::attention::{Attention, AttnCache, AttnInput, RelPositions};
use super::config::Config;
use super::sconv::{ConvState, ShortConv};
use crate::models::modules::embedding::EmbeddingLayer;
use crate::models::modules::moe::SparseMoeBlock;
use crate::ops::linear::LinearLayer;
use crate::quantized::gguf_file::Gguf;
use crate::utils::prof::{Span, timed};

/// The epsilon of the residual mixes and controller norms (fixed in both
/// references, unlike the layers' `rms_eps`).
pub(crate) const MIX_EPS: f64 = 1e-6;

/// Default prefill chunk (`CRANE_PREFILL_CHUNK` overrides, `0` disables).
const DEFAULT_PREFILL_CHUNK: usize = 1024;

/// Chunks longer than this release the device's cached buffers after every
/// layer visit (prefill memory; see `crate::device::release_cached_memory`).
const RELEASE_MIN_TOKENS: usize = 64;

/// RMS norm over the last dim without a gain.
fn rms(x: &Tensor) -> Result<Tensor> {
    let r = (x.sqr()?.mean_keepdim(D::Minus1)? + MIX_EPS)?.sqrt()?;
    x.broadcast_div(&r)
}

/// The banked blocks of the residual stream, RMS-normed and stacked: `[seq,
/// blocks, hidden]` F32 (none before the first bank).
#[derive(Clone, Default)]
struct Blocks(Option<Tensor>);

impl Blocks {
    /// Bank the stream `cur` (`[seq, hidden]`).
    fn push(&mut self, cur: &Tensor) -> Result<()> {
        let row = rms(cur)?.unsqueeze(1)?;
        self.0 = Some(match &self.0 {
            Some(stack) => Tensor::cat(&[stack, &row], 1)?,
            None => row,
        });
        Ok(())
    }

    fn len(&self) -> usize {
        self.0.as_ref().map_or(0, |s| s.dims()[1])
    }

    /// The blocks from `first` on.
    fn from(&self, first: usize) -> Result<Self> {
        let n = self.len().saturating_sub(first);
        Ok(Self(match &self.0 {
            Some(stack) if n > 0 => Some(stack.narrow(1, first, n)?),
            _ => None,
        }))
    }

    /// Only tokens `first..first + n`.
    fn rows(&self, first: usize, n: usize) -> Result<Self> {
        Ok(Self(
            self.0.as_ref().map(|s| s.narrow(0, first, n)).transpose()?,
        ))
    }
}

/// Block attention residual: for each token, softmax over the banked
/// `blocks` and `rms(cur)` of `state . q / sqrt(hidden)`, per query of
/// `queries_t` (`[hidden, n]` F32), mixing the normed states. Returns `[n,
/// seq, hidden]` F32, so [`pick`] is a view.
fn mix(blocks: &Blocks, cur: &Tensor, queries_t: &Tensor) -> Result<Tensor> {
    if let Some(out) = super::fused::mix(blocks.0.as_ref(), cur, queries_t)? {
        return Ok(out);
    }
    let hidden = cur.dim(D::Minus1)?;
    let last = rms(cur)?.unsqueeze(1)?;
    let states = match &blocks.0 {
        Some(stack) => Tensor::cat(&[stack, &last], 1)?,
        None => last,
    }; // [seq, sources, hidden]
    let scores = (states.broadcast_matmul(queries_t)? / (hidden as f64).sqrt())?;
    let probs = candle_nn::ops::softmax(&scores, 1)?; // over the sources
    probs
        .transpose(1, 2)?
        .contiguous()?
        .matmul(&states)?
        .transpose(0, 1)?
        .contiguous()
}

/// Query `j` of a [`mix`] result, `[seq, hidden]`.
fn pick(mixed: &Tensor, j: usize) -> Result<Tensor> {
    mixed.narrow(0, j, 1)?.squeeze(0)
}

/// A dense F32 projection (the loop controllers are stored F32).
fn f32_linear<R: Read + Seek>(gg: &mut Gguf<R>, name: &str) -> Result<Linear> {
    Ok(Linear::new(
        gg.dequant_tensor(name)?.to_dtype(DType::F32)?,
        None,
    ))
}

/// A norm applied to the F32 stream.
fn f32_norm<R: Read + Seek>(gg: &mut Gguf<R>, name: &str, eps: f64) -> Result<RmsNorm> {
    Ok(RmsNorm::new(
        gg.dequant_tensor(name)?.to_dtype(DType::F32)?,
        eps,
    ))
}

/// Residual-mix queries `[hidden]` or `[n, hidden]`, as `[hidden, n]` F32.
fn queries<R: Read + Seek>(gg: &mut Gguf<R>, name: &str, hidden: usize) -> Result<Tensor> {
    let q = gg.dequant_tensor(name)?.to_dtype(DType::F32)?;
    let n = q.elem_count() / hidden;
    if n == 0 || n * hidden != q.elem_count() {
        bail!("{name}: {:?} is not a multiple of {hidden}", q.dims())
    }
    q.reshape((n, hidden))?.t()?.contiguous()
}

/// Blends a cross-pass message into a sublayer input.
struct Controller {
    /// `2 hidden -> rank` over `[rms(dest), rms(message)]`.
    down: Linear,
    /// `rank -> 2 hidden`: the gain and forget projections stacked.
    gain_forget: Linear,
}

impl Controller {
    /// `(1 - tanh(forget(h))) dest + tanh(gain(h)) message`, all F32 `[seq,
    /// hidden]`.
    fn blend(&self, dest: &Tensor, message: &Tensor) -> Result<Tensor> {
        let pair = match super::fused::pair_rms(dest, message)? {
            Some(pair) => pair,
            None => Tensor::cat(&[rms(dest)?, rms(message)?], 1)?,
        };
        let gf = self.gain_forget.forward(&self.down.forward(&pair)?)?;
        if let Some(out) = super::fused::blend(dest, message, &gf)? {
            return Ok(out);
        }
        let hidden = dest.dim(1)?;
        let gain = gf.narrow(1, 0, hidden)?.tanh()?;
        let forget = gf.narrow(1, hidden, hidden)?.tanh()?;
        (dest - (forget * dest)?)? + (gain * message)?
    }
}

/// A core layer's message queries and controllers (Q, K, V, FFN).
struct LoopLayer {
    /// `[hidden, 4]`.
    msg_queries_t: Tensor,
    ctrls: [Controller; 4],
}

impl LoopLayer {
    fn load<R: Read + Seek>(gg: &mut Gguf<R>, layer: usize, hidden: usize) -> Result<Self> {
        let p = format!("blk.{layer}");
        let ctrl = |gg: &mut Gguf<R>, which: &str| -> Result<Controller> {
            let gain = f32_linear(gg, &format!("{p}.loop_{which}_ctrl_gain.weight"))?;
            let forget = f32_linear(gg, &format!("{p}.loop_{which}_ctrl_forget.weight"))?;
            Ok(Controller {
                down: f32_linear(gg, &format!("{p}.loop_{which}_ctrl_down.weight"))?,
                gain_forget: Linear::new(Tensor::cat(&[gain.weight(), forget.weight()], 0)?, None),
            })
        };
        let msg_queries_t = queries(gg, &format!("{p}.loop_msg_query.weight"), hidden)?;
        if msg_queries_t.dim(1)? != 4 {
            bail!("{p}.loop_msg_query: expected 4 queries")
        }
        Ok(Self {
            msg_queries_t,
            ctrls: [
                ctrl(gg, "q")?,
                ctrl(gg, "k")?,
                ctrl(gg, "v")?,
                ctrl(gg, "ffn")?,
            ],
        })
    }
}

/// One physical decoder layer.
struct Layer {
    attn: Attention,
    /// `[hidden, 1 | 3]`; none on layer 0.
    attn_queries_t: Option<Tensor>,
    /// `[hidden, 1]`.
    ffn_queries_t: Tensor,
    ffn_norm: RmsNorm,
    moe: SparseMoeBlock,
    ffn_conv: ShortConv,
}

impl Layer {
    fn load<R: Read + Seek>(
        cfg: &Config,
        gg: &mut Gguf<R>,
        layer: usize,
        device: &Device,
    ) -> Result<Self> {
        let p = format!("blk.{layer}");
        let attn = Attention::load(gg, layer, cfg.attn_dims(layer))?;
        let res_query = format!("{p}.attn_res_query.weight");
        let attn_queries_t = if gg.contains_tensor(&res_query) {
            let q = queries(gg, &res_query, cfg.hidden)?;
            let want = if cfg.sliding[layer] { 1 } else { 3 };
            if q.dim(1)? != want {
                bail!("{res_query}: expected {want} queries")
            }
            Some(q)
        } else if layer > 0 {
            bail!("{res_query} is missing")
        } else {
            None
        };
        Ok(Self {
            attn,
            attn_queries_t,
            ffn_queries_t: queries(gg, &format!("{p}.ffn_res_query.weight"), cfg.hidden)?,
            ffn_norm: f32_norm(gg, &format!("{p}.ffn_norm.weight"), cfg.rms_eps)?,
            moe: SparseMoeBlock::new_from_gguf(&cfg.moe_config(), gg, layer, device)?,
            ffn_conv: ShortConv::new(
                &gg.dequant_tensor(&format!("{p}.ffn_post_conv.weight"))?,
                None,
            )?,
        })
    }
}

/// One layer visit's caches.
#[derive(Debug, Default)]
struct SlotCache {
    attn: AttnCache,
    ffn_conv: ConvState,
}

/// What one forward pass shares across its layer visits.
struct Pass<'a> {
    sliding: &'a RelPositions,
    full: &'a RelPositions,
    dtype: DType,
    release: bool,
}

/// Inkling 2 Mini (`inkling2_loop`) with the caches of one sequence.
pub struct Inkling2TextModel {
    cfg: Config,
    embed: EmbeddingLayer,
    embed_norm: RmsNorm,
    layers: Vec<Layer>,
    /// Indexed by `layer - loop.start`.
    loops: Vec<LoopLayer>,
    output_queries_t: Tensor,
    output_norm: RmsNorm,
    lm_head: LinearLayer,
    slots: Vec<SlotCache>,
    /// Tokens already in the caches.
    seen: usize,
    device: Device,
    dtype: DType,
}

impl Inkling2TextModel {
    /// Load from an `inkling2_loop` GGUF.
    ///
    /// # Errors
    ///
    /// Returns an error if the file, a tensor or a metadata key is missing or
    /// malformed.
    pub fn load_gguf(path: &Path, device: &Device) -> Result<Self> {
        let mmap = crate::quantized::gguf_file::mmap_gguf_file(path)?;
        let (ct, extended) = crate::quantized::extended_gguf::read_content(mmap.as_ref())?;
        let cfg = Config::from_gguf(&ct.metadata)?;
        let dtype = if device.is_cuda() {
            DType::BF16
        } else if device.is_cpu() {
            DType::F32
        } else {
            DType::F16
        };
        let mut gg = Gguf::new_extended(
            ct,
            std::io::Cursor::new(mmap.as_ref()),
            device.clone(),
            dtype,
            extended,
        )?;
        // Speculative verification feeds ~8-16 rows per projection.
        gg.pack_q8_0_linears(true);
        Self::load(cfg, &mut gg, device, dtype)
    }

    fn load<R: Read + Seek>(
        cfg: Config,
        gg: &mut Gguf<R>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let embed = gg.quantized_embedding("token_embd.weight", cfg.hidden)?;
        let embed_norm = f32_norm(gg, "token_embd_norm.weight", cfg.rms_eps)?;
        let layers = (0..cfg.num_layers)
            .map(|i| Layer::load(&cfg, gg, i, device))
            .collect::<Result<Vec<_>>>()?;
        let l = cfg.loop_spec;
        let loops = (l.start..l.end)
            .map(|i| LoopLayer::load(gg, i, cfg.hidden))
            .collect::<Result<Vec<_>>>()?;
        let output_queries_t = queries(gg, "output_res_query.weight", cfg.hidden)?;
        let output_norm = f32_norm(gg, "output_norm.weight", cfg.rms_eps)?;
        let lm_head = gg.linear("output.weight")?;
        let slots = (0..cfg.num_slots()).map(|_| SlotCache::default()).collect();
        Ok(Self {
            cfg,
            embed,
            embed_norm,
            layers,
            loops,
            output_queries_t,
            output_norm,
            lm_head,
            slots,
            seen: 0,
            device: device.clone(),
            dtype,
        })
    }

    #[must_use]
    pub fn config(&self) -> &Config {
        &self.cfg
    }

    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }

    #[must_use]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Tokens currently in the caches.
    #[must_use]
    pub fn seen_tokens(&self) -> usize {
        self.seen
    }

    /// Token embeddings after `token_embd_norm`, `[n, hidden]` F32 (what the
    /// first layer reads; the `DSpark` drafter embeds its anchor the same way).
    ///
    /// # Errors
    ///
    /// Returns an error if the lookup fails.
    pub fn embed_normed(&self, tokens: &[u32]) -> Result<Tensor> {
        let ids = Tensor::from_slice(tokens, (1, tokens.len()), &self.device)?;
        let embedded = self.embed.forward(&ids)?.squeeze(0)?.to_dtype(DType::F32)?;
        self.embed_norm.forward(&embedded)
    }

    /// The `lm_head` alone (no softcap, padded vocabulary) of `x` `[n,
    /// hidden]`: the `DSpark` drafter's base logits, and its Markov fold.
    ///
    /// # Errors
    ///
    /// Returns an error if the matmul fails.
    pub fn lm_head_raw(&self, x: &Tensor) -> Result<Tensor> {
        self.lm_head.forward_logits(&x.to_dtype(self.dtype)?)
    }

    /// Bytes held by the K/V caches of every visit.
    #[must_use]
    pub fn cache_bytes(&self) -> usize {
        self.slots.iter().map(|s| s.attn.byte_size()).sum()
    }

    /// Drop every cache, starting a new sequence.
    pub fn reset(&mut self) {
        self.slots
            .iter_mut()
            .for_each(|s| *s = SlotCache::default());
        self.seen = 0;
    }

    /// Feed the next `tokens` of the sequence and return the logits
    /// (`[vocab]`, F32) after its last token. Long inputs are prefilled in
    /// chunks (`CRANE_PREFILL_CHUNK`, default [`DEFAULT_PREFILL_CHUNK`]).
    ///
    /// # Errors
    ///
    /// Returns an error if `tokens` is empty or a forward step fails.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<Tensor> {
        if tokens.is_empty() {
            bail!("forward needs at least one token")
        }
        let step = match prefill_chunk() {
            0 => tokens.len(),
            n => n,
        };
        let mut logits = None;
        for part in tokens.chunks(step) {
            let (out, _) = self.forward_chunk(part, part.len(), 1, None)?;
            logits = Some(out.squeeze(0)?);
        }
        logits.ok_or_else(|| candle_core::Error::Msg("forward needs at least one token".into()))
    }

    /// Logits for every position of `tokens` (`[tokens.len(), vocab]`), in one
    /// pass. For tests and scoring; generation uses [`Self::forward`].
    ///
    /// # Errors
    ///
    /// Returns an error if `tokens` is empty or a forward step fails.
    pub fn forward_all(&mut self, tokens: &[u32]) -> Result<Tensor> {
        if tokens.is_empty() {
            bail!("forward needs at least one token")
        }
        Ok(self
            .forward_chunk(tokens, tokens.len(), tokens.len(), None)?
            .0)
    }

    /// Speculative decoding's forward: feed `tokens` in one pass, but leave
    /// the caches as if only the first `keep` had been fed (the rest are
    /// drafts under verification). Returns the logits of the last
    /// `logits_rows` tokens (`[logits_rows, vocab]`) and the target features
    /// of every token, `[tokens, taps.len(), hidden]` F32: tap `i` is the
    /// stream entering layer visit `i` (as [`Config::visits`] orders them),
    /// and tap [`Config::num_slots`] (the visit count) the final-norm output.
    ///
    /// # Errors
    ///
    /// Returns an error if `tokens` is empty, `keep` or `logits_rows` exceed
    /// it, a tap is out of range, or a forward step fails.
    pub fn forward_spec(
        &mut self,
        tokens: &[u32],
        keep: usize,
        logits_rows: usize,
        taps: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let visits = self.cfg.num_slots();
        if let Some(&bad) = taps.iter().find(|&&t| t > visits) {
            bail!("inkling2: feature tap {bad} past the {visits} layer visits");
        }
        let (logits, features) = self.forward_chunk(tokens, keep, logits_rows, Some(taps))?;
        let features = features.ok_or_else(|| candle_core::Error::Msg("no features".into()))?;
        Ok((logits, features))
    }

    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        keep: usize,
        logits_rows: usize,
        taps: Option<&[usize]>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let timer = crate::utils::prof::pass(tokens.len(), &self.device);
        let out = self.forward_chunk_inner(tokens, keep, logits_rows, taps);
        if let Some(timer) = timer {
            timer.finish(&self.device);
        }
        out
    }

    // One pass over the 48 visits with the loop's restart and bank logic in
    // line: splitting it would thread most of its state through arguments.
    #[allow(clippy::too_many_lines)]
    fn forward_chunk_inner(
        &mut self,
        tokens: &[u32],
        keep: usize,
        logits_rows: usize,
        taps: Option<&[usize]>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let start = self.seen;
        let seq = tokens.len();
        if seq == 0 || keep > seq || logits_rows == 0 || logits_rows > seq {
            bail!("inkling2: {seq} tokens, keep {keep}, {logits_rows} logit rows");
        }
        let mut cur = timed(Span::Embed, || self.embed_normed(tokens))?;

        // Every visit of a kind sees the same tokens, so the caches of one
        // kind agree on their first key (checked in `Attention::forward`).
        let positions = |sliding: bool| -> Result<RelPositions> {
            let layer = (0..self.cfg.num_layers)
                .find(|&i| self.cfg.sliding[i] == sliding)
                .unwrap_or(0);
            let base = self.slots[layer].attn.base();
            let ls = Some(self.cfg.log_scale);
            RelPositions::new(
                &self.cfg.attn_dims(layer),
                ls,
                start,
                seq,
                base,
                &self.device,
            )
        };
        let (sliding, full) = (positions(true)?, positions(false)?);
        let pass = Pass {
            sliding: &sliding,
            full: &full,
            dtype: self.dtype,
            // Draining the device pool per visit frees a big prefill's
            // temporaries; for a short (verification) chunk it only costs.
            release: seq > RELEASE_MIN_TOKENS,
        };

        let l = self.cfg.loop_spec;
        let mut blocks = Blocks::default();
        // The prelude's stream and blocks, where every pass restarts.
        let mut prelude: Option<(Tensor, Blocks)> = None;
        // The previous pass's blocks (after the prelude's and its first) and
        // output, which the messages mix.
        let mut bank: Option<(Blocks, Tensor)> = None;
        let mut tapped: Vec<Tensor> = Vec::new();
        for (visit, (layer, pass_idx, slot)) in self.cfg.visits().into_iter().enumerate() {
            if layer == l.start {
                match &prelude {
                    None => prelude = Some((cur.clone(), blocks.clone())),
                    Some((stream, prelude_blocks)) => {
                        let first = prelude_blocks.len() + 1;
                        bank = Some((blocks.from(first)?, cur));
                        cur = stream.clone();
                        blocks.clone_from(prelude_blocks);
                    },
                }
            }
            let messages = match &bank {
                Some((bank_blocks, bank_out)) if pass_idx > 0 => {
                    let lp = &self.loops[layer - l.start];
                    let msgs = timed(Span::Resid, || {
                        mix(bank_blocks, bank_out, &lp.msg_queries_t)
                    })?;
                    Some((msgs, lp))
                },
                _ => None,
            };
            let messages = messages.as_ref().map(|(m, lp)| (m, *lp));
            if taps.is_some_and(|t| t.contains(&visit)) {
                tapped.push(cur.clone());
            }
            cur = self.layers[layer].visit(
                layer,
                self.cfg.block_size,
                &cur,
                &mut blocks,
                messages,
                &pass,
                keep,
                &mut self.slots[slot],
            )?;
            if pass.release {
                crate::device::release_cached_memory(&self.device);
            }
        }
        self.seen += keep;

        timed(Span::Head, || -> Result<(Tensor, Option<Tensor>)> {
            let visits = self.cfg.num_slots();
            let final_tap = taps.is_some_and(|t| t.contains(&visits));
            // The final norm of every row when it is a feature, else only of
            // the rows that need logits.
            let rows = if final_tap { seq } else { logits_rows };
            let first = seq - rows;
            let (cur, blocks) = if first > 0 {
                (cur.narrow(0, first, rows)?, blocks.rows(first, rows)?)
            } else {
                (cur, blocks)
            };
            let normed = self.final_norm(&cur, &blocks)?;
            let logits = self.logits(&normed.narrow(0, rows - logits_rows, logits_rows)?)?;
            let features = match taps {
                Some(taps) => {
                    let mut tapped = tapped.into_iter();
                    let cols = taps
                        .iter()
                        .map(|&t| {
                            if t == visits {
                                Ok(normed.clone())
                            } else {
                                tapped.next().ok_or_else(|| {
                                    candle_core::Error::Msg(format!("tap {t} not captured"))
                                })
                            }
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Some(Tensor::stack(&cols, 1)?)
                },
                None => None,
            };
            Ok((logits, features))
        })
    }

    /// The output mix and final norm, `[rows, hidden]` F32.
    fn final_norm(&self, cur: &Tensor, blocks: &Blocks) -> Result<Tensor> {
        let x = pick(&mix(blocks, cur, &self.output_queries_t)?, 0)?;
        self.output_norm.forward(&x)
    }

    /// `lm_head`, softcap and vocabulary trim of final-norm outputs.
    fn logits(&self, normed: &Tensor) -> Result<Tensor> {
        let x = normed.to_dtype(self.dtype)?;
        let mut logits = self.lm_head.forward_logits(&x)?.to_dtype(DType::F32)?;
        if let Some(cap) = self.cfg.softcap {
            logits = ((logits / cap)?.tanh()? * cap)?;
        }
        logits.narrow(1, 0, self.cfg.vocab)
    }
}

impl Layer {
    /// One visit: attention and `MoE` with their residuals, on the F32 stream
    /// `cur` (`[seq, hidden]`). `layer` is the physical index; `messages`
    /// (`[seq, 4, hidden]`) and the controllers are given in passes after the
    /// first.
    #[allow(clippy::too_many_arguments)]
    fn visit(
        &self,
        layer: usize,
        block_size: usize,
        cur: &Tensor,
        blocks: &mut Blocks,
        messages: Option<(&Tensor, &LoopLayer)>,
        pass: &Pass<'_>,
        keep: usize,
        cache: &mut SlotCache,
    ) -> Result<Tensor> {
        let full = self.attn.dims().window.is_none();
        let [xq, xk, xv] = timed(Span::Resid, || -> Result<[Tensor; 3]> {
            let mut inputs = match &self.attn_queries_t {
                Some(q) => {
                    let mixed = mix(blocks, cur, q)?;
                    let j = |j: usize| pick(&mixed, if full { j } else { 0 });
                    [j(0)?, j(1)?, j(2)?]
                },
                None => [cur.clone(), cur.clone(), cur.clone()],
            };
            if let Some((msgs, lp)) = messages {
                for (j, input) in inputs.iter_mut().enumerate() {
                    *input = lp.ctrls[j].blend(input, &pick(msgs, j)?)?;
                }
            }
            Ok([
                inputs[0].to_dtype(pass.dtype)?,
                inputs[1].to_dtype(pass.dtype)?,
                inputs[2].to_dtype(pass.dtype)?,
            ])
        })?;
        let input = if full || messages.is_some() {
            AttnInput::Split([&xq, &xk, &xv])
        } else {
            AttnInput::Shared(&xq)
        };
        let pos = if full { pass.full } else { pass.sliding };
        let attn = timed(Span::Attn, || {
            self.attn
                .forward_keep(input, pos, &mut cache.attn, keep)?
                .to_dtype(DType::F32)
        })?;

        // The first layer of a block banks the stream and starts a new one.
        let (cur, x) = timed(Span::Resid, || -> Result<(Tensor, Tensor)> {
            let cur = if layer.is_multiple_of(block_size) {
                blocks.push(cur)?;
                attn
            } else {
                (cur + attn)?
            };
            let mut x = pick(&mix(blocks, &cur, &self.ffn_queries_t)?, 0)?;
            if let Some((msgs, lp)) = messages {
                x = lp.ctrls[3].blend(&x, &pick(msgs, 3)?)?;
            }
            let x = self.ffn_norm.forward(&x)?.to_dtype(pass.dtype)?;
            Ok((cur, x))
        })?;
        let y = timed(Span::Mlp, || self.moe.forward(&x))?;
        timed(Span::Resid, || {
            cur + self
                .ffn_conv
                .forward_keep(&y, None, &mut cache.ffn_conv, keep)?
        })
    }
}

fn prefill_chunk() -> usize {
    match std::env::var("CRANE_PREFILL_CHUNK") {
        Ok(v) => v.trim().parse().unwrap_or(0),
        Err(_) => DEFAULT_PREFILL_CHUNK,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(v: &[f32], shape: (usize, usize)) -> Result<Tensor> {
        Tensor::from_slice(v, shape, &Device::Cpu)
    }

    fn close(got: &Tensor, want: &[f32]) -> Result<()> {
        let got = got.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() < 1e-5, "[{i}] {g} != {w}");
        }
        Ok(())
    }

    /// `mix` by hand: hidden 2, one token, a banked block and the stream.
    #[test]
    fn mix_by_hand() -> Result<()> {
        // b = [1, -1] is unit-RMS already; rms([3, 3]) = [1, 1].
        let mut blocks = Blocks::default();
        blocks.push(&t(&[1.0, -1.0], (1, 2))?)?;
        let cur = t(&[3.0, 3.0], (1, 2))?;
        // Queries (columns): q0 = [2, 0], q1 = [0, 0].
        let q = t(&[2.0, 0.0, 0.0, 0.0], (2, 2))?;
        let got = mix(&blocks, &cur, &q)?;
        assert_eq!(got.dims(), [2, 1, 2]);
        // Both queries score the two states equally: the mean, [1, 0].
        close(&got, &[1.0, 0.0, 1.0, 0.0])?;

        let q = t(&[0.0, 1.0], (2, 1))?; // scores -1/sqrt2 (b), 1/sqrt2 (cur)
        let s = 2f32.sqrt();
        let (pb, pc) = {
            let (eb, ec) = ((-1.0 / s).exp(), (1.0 / s).exp());
            (eb / (eb + ec), ec / (eb + ec))
        };
        close(&mix(&blocks, &cur, &q)?, &[pb + pc, pc - pb])?;
        // No banked blocks: the stream alone.
        close(&mix(&Blocks::default(), &cur, &q)?, &[1.0, 1.0])
    }

    /// The fused SYCL mix and controller against the candle chains on the CPU:
    /// several tokens, three queries, a narrowed block view (as the loop's
    /// message bank), and no blocks at all.
    #[cfg(feature = "sycl")]
    #[test]
    fn sycl_mix_and_controller_match_cpu() -> Result<()> {
        if !candle_core::utils::sycl_is_available() {
            return Ok(());
        }
        let gpu = Device::new_sycl(0)?;
        let (seq, hidden, rank) = (5, 300, 8);
        let randn = |shape: (usize, usize)| Tensor::randn(0f32, 1.5, shape, &Device::Cpu);
        let mut host_blocks = Blocks::default();
        let mut dev_blocks = Blocks::default();
        for _ in 0..3 {
            let b = randn((seq, hidden))?;
            host_blocks.push(&b)?;
            dev_blocks.push(&b.to_device(&gpu)?)?;
        }
        let cur = randn((seq, hidden))?;
        let q = randn((hidden, 3))?;
        let cases = [
            (host_blocks.clone(), dev_blocks.clone()),
            (host_blocks.from(1)?, dev_blocks.from(1)?),
            (Blocks::default(), Blocks::default()),
        ];
        for (c, g) in &cases {
            let want = mix(c, &cur, &q)?;
            let got = mix(g, &cur.to_device(&gpu)?, &q.to_device(&gpu)?)?;
            let err = (want - got.to_device(&Device::Cpu)?)?.abs()?.max_all()?;
            assert!(err.to_scalar::<f32>()? < 1e-4, "mix differs by {err}");
        }

        let ctrl = |dev: &Device| -> Result<Controller> {
            let w = |shape| Tensor::randn(0f32, 0.1, shape, &Device::Cpu)?.to_device(dev);
            Ok(Controller {
                down: Linear::new(w((rank, 2 * hidden))?, None),
                gain_forget: Linear::new(w((2 * hidden, rank))?, None),
            })
        };
        let (dest, msg) = (randn((seq, hidden))?, randn((seq, hidden))?);
        let c = ctrl(&Device::Cpu)?;
        let g = Controller {
            down: Linear::new(c.down.weight().to_device(&gpu)?, None),
            gain_forget: Linear::new(c.gain_forget.weight().to_device(&gpu)?, None),
        };
        let want = c.blend(&dest, &msg)?;
        let got = g.blend(&dest.to_device(&gpu)?, &msg.to_device(&gpu)?)?;
        let err = (want - got.to_device(&Device::Cpu)?)?.abs()?.max_all()?;
        assert!(
            err.to_scalar::<f32>()? < 1e-4,
            "controller differs by {err}"
        );
        Ok(())
    }

    /// The controller by hand: rank 1, hidden 2.
    #[test]
    fn controller_by_hand() -> Result<()> {
        // h = down . [rms(dest), rms(msg)] = rms(dest)[0] = 1 for dest [2, 2].
        let ctrl = Controller {
            down: Linear::new(t(&[1.0, 0.0, 0.0, 0.0], (1, 4))?, None),
            // gain [0.5, -0.5], forget [1, 0]
            gain_forget: Linear::new(t(&[0.5, -0.5, 1.0, 0.0], (4, 1))?, None),
        };
        let dest = t(&[2.0, 2.0], (1, 2))?;
        let msg = t(&[4.0, -8.0], (1, 2))?;
        let got = ctrl.blend(&dest, &msg)?;
        let (g0, g1, f0) = (0.5f32.tanh(), (-0.5f32).tanh(), 1f32.tanh());
        close(&got, &[(1.0 - f0) * 2.0 + g0 * 4.0, 2.0 + g1 * -8.0])
    }
}
