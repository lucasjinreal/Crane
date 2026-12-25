// SPDX-License-Identifier: MIT

//! The Qwen4-Exp text model: embedding, decoder layers over the
//! hyper-connection streams, final mixer and `lm_head`, with per-sequence
//! caches for one sequence at a time (like the Qwen 3.5 backend).
//!
//! One decoder layer (HF `Qwen4ExpTextDecoderLayer`):
//!
//! ```text
//! streams += PLE(streams, token n-grams)          (the PLE layer only)
//! x, w = attn_mixer.mix(streams)
//! streams = combine(streams, GDN(x) | indexed attention(x), w)
//! x, w = ffn_mixer.mix(streams)
//! streams = combine(streams, MoE(x), w)   (in the next mixer's first kernel)
//! ```

use std::io::{Read, Seek};
use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Module, Result, Tensor, bail};
use candle_nn::{Linear, VarBuilder, embedding};

use super::config::{LayerType, TextConfig};
use super::hyper_connection::{GatedResidual, GroupedRmsNorm, Injection, Residual, expand_streams};
use super::indexer::{IndexerCache, QsaIndexer};
use super::ple::{NgramTable, PleLayer, PleState, Residency};
use crate::models::modules::embedding::EmbeddingLayer;
use crate::models::modules::moe::SparseMoeBlock;
use crate::models::qwen3_5::{
    AttentionDims, FullAttention, KvCache, KvCacheKind, MRotaryEmbedding, RopeSlice,
    attn_query_slice,
};
use crate::ops::gdn::{GatedDeltaNet, GdnDims, GdnInputProjectionKind, GdnLayerCache};
use crate::ops::linear::LinearLayer;
use crate::quantized::gguf_file::Gguf;
use crate::utils::prof::{Span, timed};

/// Default prefill chunk. The packed `MoE` decodes every routed expert once
/// per chunk, so larger chunks amortize that (see `ops::quant_iq`), but a
/// chunk's temporaries must fit beside the weights: on a 32 GB Arc Pro B70
/// running Qwen3.8-Flash-Next ~2.7 GiB is left, which a 2048-token chunk
/// overruns and a 1024-token one fits (0.2 GiB to spare at 4k context).
/// `CRANE_PREFILL_CHUNK` overrides it (`0` disables chunking).
const DEFAULT_PREFILL_CHUNK: usize = 1024;

enum TokenMixer {
    Linear {
        gdn: GatedDeltaNet,
        dims: GdnDims,
    },
    Attention {
        attn: FullAttention,
        indexer: QsaIndexer,
    },
}

/// One decoder layer.
pub struct DecoderLayer {
    ple: Option<PleLayer>,
    attn_mixer: GatedResidual,
    mixer: TokenMixer,
    ffn_mixer: GatedResidual,
    moe: SparseMoeBlock,
}

/// Per-sequence state of one layer.
enum LayerCache {
    Linear {
        gdn: GdnLayerCache,
        ple: Option<PleState>,
    },
    Attention {
        kv: KvCache,
        indexer: IndexerCache,
    },
}

/// The multi-token-prediction (`nextn`) head: one indexed-attention decoder
/// layer reading the target's streams before its final mixer, `h` of
/// position `p - 1`, and the embedding of token `p` (llama.cpp
/// `qwen4exp::graph_mtp`):
///
/// ```text
/// streams[s] = eh_proj([enorm(embed(token)) ; hnorm(h)[s]])   per stream s
/// streams = layer(streams)          (its own K/V and indexer cache)
/// logits = lm_head(head_mixer(streams))
/// ```
///
/// The resulting streams are the `h` of the next draft step.
struct MtpHead {
    enorm: GroupedRmsNorm,
    hnorm: GroupedRmsNorm,
    eh_proj: LinearLayer,
    layer: DecoderLayer,
    head_mixer: GatedResidual,
}

impl MtpHead {
    /// `blk.{idx}` of a GGUF whose `nextn_predict_layers` is 1; `None` when it
    /// has no MTP block.
    fn load_gguf<R: Read + Seek>(
        cfg: &TextConfig,
        gg: &mut Gguf<R>,
        device: &Device,
    ) -> Result<Option<Self>> {
        let idx = cfg.num_hidden_layers;
        let p = format!("blk.{idx}.nextn");
        if !gg.contains_tensor(&format!("{p}.eh_proj.weight")) {
            return Ok(None);
        }
        let (hidden, hc, eps) = (cfg.hidden_size, cfg.hc_count, cfg.rms_norm_eps);
        let norm = |gg: &mut Gguf<R>, name: &str, groups: usize| -> Result<GroupedRmsNorm> {
            GroupedRmsNorm::from_folded(
                &gg.dequant_tensor(&format!("{p}.{name}.weight"))?,
                groups,
                hidden,
                eps,
            )
        };
        Ok(Some(Self {
            enorm: norm(gg, "enorm", 1)?,
            hnorm: norm(gg, "hnorm", hc)?,
            eh_proj: gg.linear(&format!("{p}.eh_proj.weight"))?,
            layer: DecoderLayer::load_gguf(
                cfg,
                idx,
                LayerType::IndexedAttention,
                gg,
                &mut None,
                device,
            )?,
            head_mixer: GatedResidual::from_gguf(
                gg,
                &format!("{p}.hc_head"),
                hidden,
                hc,
                eps,
                false,
            )?,
        }))
    }
}

/// Rotary tables for the cells a forward call can see.
struct Rope<'a> {
    rotary: &'a MRotaryEmbedding,
    /// `[cells, rot_dim / 2]` for cells `0..start + seq`.
    cos: Tensor,
    sin: Tensor,
}

impl DecoderLayer {
    fn load_hf(cfg: &TextConfig, idx: usize, vb: &VarBuilder) -> Result<Self> {
        let mixer_hf = |name: &str| {
            GatedResidual::load(
                cfg.hidden_size,
                cfg.hc_count,
                cfg.hc_lowrank,
                cfg.rms_norm_eps,
                true,
                &vb.pp(name),
            )
        };
        let mixer = match cfg.layer_types[idx] {
            LayerType::LinearAttention => TokenMixer::Linear {
                gdn: GatedDeltaNet::load(vb, cfg, GdnInputProjectionKind::Split, None)?,
                dims: GdnDims::new(cfg),
            },
            LayerType::IndexedAttention => {
                let vb = vb.pp("self_attn");
                TokenMixer::Attention {
                    attn: FullAttention::load_dims(
                        attention_dims(cfg),
                        cfg.hidden_size,
                        &vb,
                        None,
                    )?,
                    indexer: QsaIndexer::load(
                        cfg.indexer()?,
                        cfg.hidden_size,
                        cfg.rms_norm_eps,
                        &vb.pp("indexer"),
                    )?,
                }
            },
        };
        let ple = (cfg.ple_layer() == Some(idx))
            .then(|| PleLayer::load(cfg, 0, &vb.pp("ple")))
            .transpose()?;
        Ok(Self {
            ple,
            attn_mixer: mixer_hf("attn_hyper_connection")?,
            mixer,
            ffn_mixer: mixer_hf("mlp_hyper_connection")?,
            moe: SparseMoeBlock::new(
                &cfg.moe_config(),
                idx,
                cfg.hidden_size,
                vb.pp("mlp"),
                vb.device(),
            )?,
        })
    }

    fn load_gguf<R: Read + Seek>(
        cfg: &TextConfig,
        idx: usize,
        kind: LayerType,
        gg: &mut Gguf<R>,
        ple_table: &mut Option<NgramTable>,
        device: &Device,
    ) -> Result<Self> {
        let mixer_gguf = |gg: &mut Gguf<R>, name: &str| {
            GatedResidual::from_gguf(
                gg,
                &format!("blk.{idx}.{name}"),
                cfg.hidden_size,
                cfg.hc_count,
                cfg.rms_norm_eps,
                true,
            )
        };
        let attn_mixer = mixer_gguf(gg, "hc_attn")?;
        let ffn_mixer = mixer_gguf(gg, "hc_ffn")?;
        let mixer = match kind {
            LayerType::LinearAttention => {
                let (gdn, dims) = GatedDeltaNet::from_gguf(gg, idx, cfg)?;
                TokenMixer::Linear { gdn, dims }
            },
            LayerType::IndexedAttention => TokenMixer::Attention {
                attn: FullAttention::from_gguf_dims(attention_dims(cfg), gg, idx)?,
                indexer: QsaIndexer::from_gguf(cfg.indexer()?, cfg.rms_norm_eps, gg, idx)?,
            },
        };
        let ple = if cfg.ple_layer() == Some(idx) {
            let Some(table) = ple_table.take() else {
                bail!("layer {idx} has a PLE module but no n-gram table was found")
            };
            Some(PleLayer::from_gguf(cfg, gg, idx, table)?)
        } else {
            None
        };
        Ok(Self {
            ple,
            attn_mixer,
            mixer,
            ffn_mixer,
            moe: SparseMoeBlock::new_from_gguf(&cfg.moe_config(), gg, idx, device)?,
        })
    }

    fn new_cache(&self, cfg: &TextConfig, dtype: DType, device: &Device) -> Result<LayerCache> {
        Ok(match &self.mixer {
            TokenMixer::Linear { .. } => LayerCache::Linear {
                gdn: GdnLayerCache::new(cfg, dtype, device)?,
                ple: self.ple.as_ref().map(|p| PleState::new(p.hash())),
            },
            TokenMixer::Attention { .. } => LayerCache::Attention {
                kv: KvCache::new(KvCacheKind::from_env()),
                indexer: IndexerCache::default(),
            },
        })
    }

    /// `residual`'s streams are `[1, seq, hc * hidden]` for cache positions
    /// `start..start + seq`; `tokens` are those positions' ids. The result
    /// leaves this layer's `MoE` output pending, for the next mixer to combine.
    /// With `tap`, the token mixer's input (`[seq, hidden]`) is pushed to it.
    fn forward(
        &self,
        residual: Residual,
        tokens: &[u32],
        start: usize,
        rope: &Rope<'_>,
        cache: &mut LayerCache,
        tap: Option<&mut Vec<Tensor>>,
    ) -> Result<Residual> {
        let emb = self.ple_embed(tokens, residual.device(), cache)?;
        self.forward_embedded(residual, emb.as_ref(), start, rope, cache, tap)
    }

    #[cfg(any(feature = "cuda", feature = "sycl"))]
    fn is_linear(&self) -> bool {
        matches!(self.mixer, TokenMixer::Linear { .. })
    }

    /// The host side of the layer: its PLE n-gram embeddings for `tokens`
    /// (advancing the hash window), `None` without PLE.
    fn ple_embed(
        &self,
        tokens: &[u32],
        device: &Device,
        cache: &mut LayerCache,
    ) -> Result<Option<Tensor>> {
        match (&self.ple, cache) {
            (
                Some(ple),
                LayerCache::Linear {
                    ple: Some(state), ..
                },
            ) => timed(Span::Ple, || ple.embed(state, tokens, device)).map(Some),
            _ => Ok(None),
        }
    }

    /// [`Self::forward`] after [`Self::ple_embed`]: device work only, so a
    /// single-token linear layer can be captured in a CUDA graph.
    fn forward_embedded(
        &self,
        residual: Residual,
        emb: Option<&Tensor>,
        start: usize,
        rope: &Rope<'_>,
        cache: &mut LayerCache,
        tap: Option<&mut Vec<Tensor>>,
    ) -> Result<Residual> {
        let (streams, x, inject) = if let (
            Some(ple),
            Some(emb),
            LayerCache::Linear {
                ple: Some(state), ..
            },
        ) = (&self.ple, emb, &mut *cache)
        {
            // The PLE reads the streams themselves: combine first.
            let streams = timed(Span::Resid, || residual.resolve())?;
            let streams = timed(Span::Ple, || -> Result<Tensor> {
                let delta = ple.forward_state(&streams.squeeze(0)?, emb, state)?;
                streams + delta.unsqueeze(0)?
            })?;
            let (x, inject) = timed(Span::Resid, || self.attn_mixer.mix(&streams))?;
            (streams, x, inject)
        } else {
            timed(Span::Resid, || self.attn_mixer.mix_residual(residual))?
        };
        if let Some(tap) = tap {
            tap.push(x.squeeze(0)?);
        }
        let out = match (&self.mixer, cache) {
            (TokenMixer::Linear { gdn, dims }, LayerCache::Linear { gdn: gdn_cache, .. }) => {
                timed(Span::Gdn, || gdn.forward(&x, dims, gdn_cache))?
            },
            (
                TokenMixer::Attention { attn, indexer },
                LayerCache::Attention { kv, indexer: ic },
            ) => timed(Span::Attn, || {
                indexed_attention(attn, indexer, &x, start, rope, kv, ic)
            })?,
            _ => bail!("layer cache does not match the layer type"),
        };
        let (streams, x, inject) = timed(Span::Resid, || {
            self.ffn_mixer
                .combine_mix(&streams, &out, &injection(inject)?)
        })?;
        let out = timed(Span::Mlp, || self.moe.forward(&x))?;
        Ok(Residual::pending(streams, out, injection(inject)?))
    }
}

/// Softmax attention restricted by the QSA indexer, over `x` `[1, seq,
/// hidden]` in slices of [`attn_query_slice`] queries (each slice sees the
/// ones before it through the caches): the indexer builds each slice's mask.
fn indexed_attention(
    attn: &FullAttention,
    indexer: &QsaIndexer,
    x: &Tensor,
    start: usize,
    rope: &Rope<'_>,
    kv: &mut KvCache,
    idx_cache: &mut IndexerCache,
) -> Result<Tensor> {
    let seq = x.dim(1)?;
    let rot_dim = rope.rotary.rot_dim();
    #[cfg(all(feature = "sycl", not(any(feature = "cuda", feature = "rocm"))))]
    if seq == 1 && x.device().is_sycl() {
        // One token: the mask (only past the budget) and two fused kernels.
        let mask = indexer.select_one(&x.squeeze(0)?, &rope.cos, &rope.sin, rot_dim, idx_cache)?;
        let cos = rope.cos.narrow(0, start, 1)?;
        let sin = rope.sin.narrow(0, start, 1)?;
        let slice = RopeSlice {
            cos: &cos,
            sin: &sin,
            rot_dim,
        };
        let masks = [mask];
        if let Some(out) = attn.forward_decode_sycl(x, slice, &masks, kv)? {
            return Ok(out);
        }
        let [mask] = masks;
        let mask = match mask {
            Some(m) => m,
            None => Tensor::zeros((1, start + 1), DType::F32, x.device())?,
        };
        let mask = mask.to_dtype(x.dtype())?.unsqueeze(0)?.unsqueeze(0)?;
        return attn.forward(x, slice, Some(&mask), Some(kv));
    }
    // A speculative verify's few tokens: each token's mask and attention as
    // its own decode step would have them, the work batched.
    #[cfg(all(feature = "sycl", not(any(feature = "cuda", feature = "rocm"))))]
    if seq <= crate::models::qwen3_5::MAX_DECODE_TOKENS && attn.decode_sycl_applies(x) {
        let idx_len = idx_cache.len();
        let masks =
            indexer.select_rows(&x.squeeze(0)?, &rope.cos, &rope.sin, rot_dim, idx_cache)?;
        let cos = rope.cos.narrow(0, start, seq)?;
        let sin = rope.sin.narrow(0, start, seq)?;
        let slice = RopeSlice {
            cos: &cos,
            sin: &sin,
            rot_dim,
        };
        if let Some(out) = attn.forward_decode_sycl(x, slice, &masks, kv)? {
            return Ok(out);
        }
        // The general path below indexes the block itself.
        idx_cache.truncate(idx_len);
    }
    let slice = attn_query_slice(attn.num_heads(), start + seq);
    let mut outs = Vec::with_capacity(seq.div_ceil(slice));
    let mut offset = 0;
    while offset < seq {
        let len = slice.min(seq - offset);
        let xs = x.narrow(1, offset, len)?;
        let pos = start + offset;
        let mask = indexer
            .select(&xs.squeeze(0)?, &rope.cos, &rope.sin, rot_dim, idx_cache)?
            .to_dtype(x.dtype())?
            .unsqueeze(0)?
            .unsqueeze(0)?;
        let cos = rope.cos.narrow(0, pos, len)?;
        let sin = rope.sin.narrow(0, pos, len)?;
        let slice = RopeSlice {
            cos: &cos,
            sin: &sin,
            rot_dim,
        };
        outs.push(attn.forward(&xs, slice, Some(&mask), Some(kv))?);
        offset += len;
        // Each slice's scores grow with the cache, so the backend's exact-size
        // cache cannot reuse them (see `release_cached_memory`).
        if seq > DRAIN_ABOVE {
            crate::device::release_cached_memory(x.device());
        }
    }
    Tensor::cat(&outs, 1)
}

/// Longest forward that skips the per-layer pool drains (each a device sync):
/// a speculative verify's block, whose temporaries are decode-sized, runs
/// like decode. Prefill chunks, much longer, still drain.
const DRAIN_ABOVE: usize = 8;

/// Block mixers are always loaded with injection weights.
fn injection(injection: Option<Injection>) -> Result<Injection> {
    injection.ok_or_else(|| candle_core::Error::Msg("block mixer has no injection weights".into()))
}

fn attention_dims(cfg: &TextConfig) -> AttentionDims {
    AttentionDims {
        num_heads: cfg.num_attention_heads,
        num_kv_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        rms_norm_eps: cfg.rms_norm_eps,
        // Qwen4-Exp always gates the attention output (sigmoid, per head).
        output_gate: true,
    }
}

/// Text-only Qwen4-Exp with the caches of one sequence.
pub struct Qwen4ExpTextModel {
    cfg: TextConfig,
    embed: EmbeddingLayer,
    layers: Vec<DecoderLayer>,
    final_mixer: GatedResidual,
    lm_head: LinearLayer,
    rotary: MRotaryEmbedding,
    caches: Vec<LayerCache>,
    /// Tokens already in the caches.
    seen: usize,
    /// The MTP draft head, when loaded ([`Self::load_gguf_with_mtp`]), and
    /// its cache.
    mtp: Option<(MtpHead, LayerCache)>,
    /// The last [`Self::forward_verify`]: its first position and tokens,
    /// until [`Self::rewind`].
    verify: Option<(usize, Vec<u32>)>,
    /// Layers whose token-mixer input every forward records (see
    /// [`Self::set_taps`]), and the records since [`Self::take_taps`].
    taps: Vec<usize>,
    tapped: Vec<Tensor>,
    device: Device,
    dtype: DType,
    /// Single-token CUDA graph per run of linear layers, keyed by the run's
    /// first layer (`CRANE_QWEN4_CUDA_GRAPH=1` / `CRANE_QWEN4_SYCL_GRAPH=1`);
    /// `None` once capture failed.
    /// Graphs hold no sequence state (see [`replay_linear_run`]), so resets
    /// keep them. GDN env flags are read at capture, so they are frozen.
    #[cfg(any(feature = "cuda", feature = "sycl"))]
    decode_graphs: std::collections::HashMap<usize, Option<DecodeGraph>>,
}

impl Qwen4ExpTextModel {
    /// Load from a HF checkpoint (`model.*` + root `lm_head.weight`). Meant
    /// for small checkpoints: the n-gram table is read densely.
    ///
    /// # Errors
    ///
    /// Returns an error if a weight is missing or has the wrong shape.
    pub fn load_hf(cfg: TextConfig, vb: &VarBuilder) -> Result<Self> {
        let device = vb.device().clone();
        // Single-stream model: see `disable_cuda_event_tracking`.
        crate::utils::disable_cuda_event_tracking(&device);
        let dtype = vb.dtype();
        let lm = vb.pp("model");
        let embed = EmbeddingLayer::Dense(embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            lm.pp("embed_tokens"),
        )?);
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| DecoderLayer::load_hf(&cfg, i, &lm.pp(format!("layers.{i}"))))
            .collect::<Result<Vec<_>>>()?;
        let final_mixer = GatedResidual::load(
            cfg.hidden_size,
            cfg.hc_count,
            cfg.hc_lowrank,
            cfg.rms_norm_eps,
            false,
            &lm.pp("hyper_connection_mixer"),
        )?;
        let lm_head = if cfg.tie_word_embeddings {
            lm.pp("embed_tokens")
                .get((cfg.vocab_size, cfg.hidden_size), "weight")?
        } else {
            vb.get((cfg.vocab_size, cfg.hidden_size), "lm_head.weight")?
        };
        Self::assemble(
            cfg,
            embed,
            layers,
            final_mixer,
            LinearLayer::Standard(Linear::new(lm_head, None)),
            device,
            dtype,
        )
    }

    /// Load from the first shard of a llama.cpp `qwen4exp` GGUF. The PLE
    /// n-gram table (`per_layer_token_embd.weight`) is memory-mapped from
    /// whichever shard holds it and never uploaded.
    ///
    /// # Errors
    ///
    /// Returns an error if a shard, tensor or metadata key is missing.
    pub fn load_gguf(first_shard: &Path, device: &Device) -> Result<Self> {
        Self::load_gguf_with_mtp(first_shard, device, false)
    }

    /// [`Self::load_gguf`], with the MTP draft head too when `mtp` is set and
    /// the GGUF has one (see [`Self::has_mtp`]).
    ///
    /// # Errors
    ///
    /// Returns an error if a shard, tensor or metadata key is missing.
    pub fn load_gguf_with_mtp(first_shard: &Path, device: &Device, mtp: bool) -> Result<Self> {
        // Single-stream model: see `disable_cuda_event_tracking`.
        crate::utils::disable_cuda_event_tracking(device);
        let mmap = crate::quantized::gguf_file::mmap_gguf_file(first_shard)?;
        let (ct, extended) = crate::quantized::extended_gguf::read_content(mmap.as_ref())?;
        let cfg = TextConfig::from_gguf(&ct.metadata)?;
        let mut ple_table = if cfg.ple_layer().is_some() {
            Some(open_ple_table(first_shard, &ct)?)
        } else {
            None
        };
        // Same compute dtypes as the Qwen 3.5 GGUF path; F16 on CUDA GPUs
        // without BF16 kernels (pre-sm_80, e.g. V100).
        let dtype = if crate::utils::cuda_has_bf16(device) {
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
        let embed = gg.quantized_embedding("token_embd.weight", cfg.hidden_size)?;
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| {
                DecoderLayer::load_gguf(
                    &cfg,
                    i,
                    cfg.layer_types[i],
                    &mut gg,
                    &mut ple_table,
                    device,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let final_mixer = GatedResidual::from_gguf(
            &mut gg,
            "output_hc",
            cfg.hidden_size,
            cfg.hc_count,
            cfg.rms_norm_eps,
            false,
        )?;
        let lm_head = gg.linear("output.weight")?;
        let mtp = if mtp {
            MtpHead::load_gguf(&cfg, &mut gg, device)?
        } else {
            None
        };
        let mut model = Self::assemble(
            cfg,
            embed,
            layers,
            final_mixer,
            lm_head,
            device.clone(),
            dtype,
        )?;
        if let Some(head) = mtp {
            let cache = head.layer.new_cache(&model.cfg, dtype, device)?;
            model.mtp = Some((head, cache));
        }
        Ok(model)
    }

    fn assemble(
        cfg: TextConfig,
        embed: EmbeddingLayer,
        layers: Vec<DecoderLayer>,
        final_mixer: GatedResidual,
        lm_head: LinearLayer,
        device: Device,
        dtype: DType,
    ) -> Result<Self> {
        let rotary = MRotaryEmbedding::from_params(
            cfg.rot_dim(),
            cfg.rope_parameters.rope_theta,
            cfg.max_position_embeddings,
            &cfg.rope_parameters.mrope_section,
            &device,
        )?;
        let caches = layers
            .iter()
            .map(|l| l.new_cache(&cfg, dtype, &device))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            cfg,
            embed,
            layers,
            final_mixer,
            lm_head,
            rotary,
            caches,
            seen: 0,
            mtp: None,
            verify: None,
            taps: Vec::new(),
            tapped: Vec::new(),
            device,
            dtype,
            #[cfg(any(feature = "cuda", feature = "sycl"))]
            decode_graphs: std::collections::HashMap::new(),
        })
    }

    #[must_use]
    pub fn config(&self) -> &TextConfig {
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

    /// Drop every cache, starting a new sequence.
    ///
    /// # Errors
    ///
    /// Returns an error if a cache cannot be allocated.
    pub fn reset(&mut self) -> Result<()> {
        self.caches = self
            .layers
            .iter()
            .map(|l| l.new_cache(&self.cfg, self.dtype, &self.device))
            .collect::<Result<Vec<_>>>()?;
        self.seen = 0;
        self.verify = None;
        // Recording is per sequence: a drafter turns it on after the reset.
        self.taps.clear();
        self.tapped.clear();
        if let Some((head, cache)) = &mut self.mtp {
            *cache = head.layer.new_cache(&self.cfg, self.dtype, &self.device)?;
        }
        Ok(())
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
        let chunk = prefill_chunk();
        let step = if chunk == 0 { tokens.len() } else { chunk };
        let mut logits = None;
        for part in tokens.chunks(step) {
            logits = Some(self.forward_chunk(part, true, false)?.0);
        }
        logits.ok_or_else(|| candle_core::Error::Msg("forward needs at least one token".into()))
    }

    /// [`Self::forward`], also returning every position's streams before the
    /// final mixer (`[tokens.len(), hc * hidden]`): the `h` the MTP head reads.
    ///
    /// # Errors
    ///
    /// Returns an error if `tokens` is empty or a forward step fails.
    pub fn forward_with_streams(&mut self, tokens: &[u32]) -> Result<(Tensor, Tensor)> {
        if tokens.is_empty() {
            bail!("forward needs at least one token")
        }
        let chunk = prefill_chunk();
        let step = if chunk == 0 { tokens.len() } else { chunk };
        let mut logits = None;
        let mut streams = Vec::new();
        for part in tokens.chunks(step) {
            let (l, h) = self.forward_chunk(part, true, true)?;
            logits = Some(l);
            streams.extend(h);
        }
        let logits = logits.ok_or_else(|| candle_core::Error::Msg("no tokens".into()))?;
        Ok((logits, Tensor::cat(&streams, 0)?))
    }

    /// Speculative verify: [`Self::forward_all`] over `tokens` (`[T, vocab]`
    /// logits, each row bit-identical to feeding the tokens one at a time),
    /// with every position's streams (`[T, hc * hidden]`), keeping what
    /// [`Self::rewind`] needs to drop any suffix of `tokens` again.
    ///
    /// # Errors
    ///
    /// Returns an error if `tokens` is empty or a forward step fails.
    pub fn forward_verify(&mut self, tokens: &[u32]) -> Result<(Tensor, Tensor)> {
        if tokens.is_empty() {
            bail!("forward_verify needs at least one token")
        }
        for cache in &mut self.caches {
            if let LayerCache::Linear { gdn, ple } = cache {
                gdn.record_history = true;
                if let Some(ple) = ple {
                    ple.record();
                }
            }
        }
        let start = self.seen;
        let out = self.forward_chunk(tokens, false, true);
        for cache in &mut self.caches {
            if let LayerCache::Linear { gdn, .. } = cache {
                gdn.record_history = false;
            }
        }
        let (logits, streams) = out?;
        self.verify = Some((start, tokens.to_vec()));
        let streams = streams.ok_or_else(|| candle_core::Error::Msg("no streams".into()))?;
        Ok((logits, streams))
    }

    /// Keep the first `keep` (`1..=T`) tokens of the last
    /// [`Self::forward_verify`], as if only they had been fed.
    ///
    /// # Errors
    ///
    /// Returns an error without a verify to rewind, or with `keep` outside
    /// `1..=T`.
    pub fn rewind(&mut self, keep: usize) -> Result<()> {
        let Some((start, tokens)) = self.verify.take() else {
            bail!("rewind without a forward_verify")
        };
        if keep == 0 || keep > tokens.len() {
            bail!("rewind to {keep} of {} tokens", tokens.len())
        }
        for cache in &mut self.caches {
            match cache {
                LayerCache::Linear { gdn, ple } => {
                    gdn.rewind(keep)?;
                    if let Some(ple) = ple {
                        ple.rewind(&tokens[..keep])?;
                    }
                },
                LayerCache::Attention { kv, indexer } => {
                    kv.truncate(start + keep);
                    indexer.truncate(start + keep);
                },
            }
        }
        self.seen = start + keep;
        Ok(())
    }

    /// Record, in every following forward, the input of these layers' token
    /// mixers (attention or GDN, after the hyper-connection read): the
    /// hidden states a DFlash drafter reads, until [`Self::reset`]. Empty
    /// stops recording.
    ///
    /// # Errors
    ///
    /// Returns an error for a layer out of range or named twice.
    pub fn set_taps(&mut self, layers: &[usize]) -> Result<()> {
        let mut sorted = layers.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.len() != layers.len() || sorted.last().is_some_and(|&l| l >= self.layers.len()) {
            bail!(
                "taps {layers:?}: each layer once, below {}",
                self.layers.len()
            )
        }
        self.taps = layers.to_vec();
        self.tapped.clear();
        Ok(())
    }

    /// The records of the forwards since the last call, `[positions,
    /// taps * hidden]` in position order, the taps side by side in
    /// [`Self::set_taps`] order; `None` without any.
    ///
    /// # Errors
    ///
    /// Returns an error if the concatenation fails.
    pub fn take_taps(&mut self) -> Result<Option<Tensor>> {
        if self.tapped.is_empty() {
            return Ok(None);
        }
        let rows = std::mem::take(&mut self.tapped);
        Tensor::cat(&rows, 0).map(Some)
    }

    /// The token embeddings `[tokens.len(), hidden]` of `tokens`, in the
    /// model's dtype.
    ///
    /// # Errors
    ///
    /// Returns an error if the lookup fails.
    pub fn embed_tokens(&self, tokens: &[u32]) -> Result<Tensor> {
        let ids = Tensor::from_slice(tokens, (1, tokens.len()), &self.device)?;
        self.embed.forward(&ids)?.to_dtype(self.dtype)?.squeeze(0)
    }

    /// The `lm_head` over hidden states `[rows, hidden]`: F32 logits.
    ///
    /// # Errors
    ///
    /// Returns an error if the projection fails.
    pub fn head_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        self.lm_head
            .forward_logits(&hidden.to_dtype(self.dtype)?)?
            .to_dtype(DType::F32)
    }

    /// Whether the MTP draft head is loaded.
    #[must_use]
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Tokens in the MTP head's cache.
    #[must_use]
    pub fn mtp_seen(&self) -> usize {
        match &self.mtp {
            Some((_, LayerCache::Attention { kv, .. })) => kv.len(),
            _ => 0,
        }
    }

    /// Drop the MTP head's cache past `len` positions.
    pub fn mtp_truncate(&mut self, len: usize) {
        if let Some((_, LayerCache::Attention { kv, indexer })) = &mut self.mtp {
            kv.truncate(len);
            indexer.truncate(len);
        }
    }

    /// The MTP head over `tokens` at positions `mtp_seen()..`, each with `h`
    /// (`[tokens.len(), hc * hidden]`), the streams of the position before
    /// it: the target's (from [`Self::forward_with_streams`] /
    /// [`Self::forward_verify`]), or the previous draft step's. Returns, with
    /// `logits`, the logits predicting the token after the last one (`[1,
    /// vocab]`, F32; without, the steps only fill the head's cache), and this
    /// head's streams (`[tokens.len(), hc * hidden]`), the last row the `h`
    /// of a following draft step.
    ///
    /// # Errors
    ///
    /// Returns an error without the MTP head, or if a step fails.
    pub fn mtp_forward(
        &mut self,
        tokens: &[u32],
        h: &Tensor,
        logits: bool,
    ) -> Result<(Option<Tensor>, Tensor)> {
        let start = self.mtp_seen();
        let Some((head, cache)) = &mut self.mtp else {
            bail!("the MTP head is not loaded")
        };
        let n = tokens.len();
        let (hidden, hc) = (self.cfg.hidden_size, self.cfg.hc_count);
        let ids = Tensor::from_slice(tokens, (1, n), &self.device)?;
        let e = head
            .enorm
            .forward(&self.embed.forward(&ids)?.to_dtype(self.dtype)?)?
            .reshape((n, 1, hidden))?
            .broadcast_as((n, hc, hidden))?;
        let h = head
            .hnorm
            .forward(&h.to_dtype(self.dtype)?)?
            .reshape((n, hc, hidden))?;
        let streams = head
            .eh_proj
            .forward(&Tensor::cat(&[&e, &h], 2)?.reshape((1, n * hc, 2 * hidden))?)?
            .reshape((1, n, hc * hidden))?;
        let (cos, sin) = self.rotary.cos_sin(0, start + n)?;
        let rope = Rope {
            rotary: &self.rotary,
            cos,
            sin,
        };
        let residual =
            head.layer
                .forward(Residual::new(streams), tokens, start, &rope, cache, None)?;
        let streams = residual.clone().resolve()?.squeeze(0)?;
        if !logits {
            return Ok((None, streams));
        }
        let (_, x, _) = head.head_mixer.mix_residual(residual.narrow(n - 1, 1)?)?;
        let logits = self
            .lm_head
            .forward_logits(&x.reshape((1, hidden))?)?
            .to_dtype(DType::F32)?;
        Ok((Some(logits), streams))
    }

    /// Logits for every position of `tokens` (`[tokens.len(), vocab]`), in one
    /// pass. For tests and scoring; generation uses [`Self::forward`].
    ///
    /// # Errors
    ///
    /// Returns an error if a forward step fails.
    pub fn forward_all(&mut self, tokens: &[u32]) -> Result<Tensor> {
        Ok(self.forward_chunk(tokens, false, false)?.0)
    }

    /// The logits (the last position's with `last_only`) and, with
    /// `streams`, every position's streams before the final mixer.
    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        last_only: bool,
        streams: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let timer = crate::utils::prof::pass(tokens.len(), &self.device);
        let out = self.forward_chunk_inner(tokens, last_only, streams);
        if let Some(timer) = timer {
            timer.finish(&self.device);
        }
        out
    }

    fn forward_chunk_inner(
        &mut self,
        tokens: &[u32],
        last_only: bool,
        want_streams: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let start = self.seen;
        let seq = tokens.len();
        let streams = timed(Span::Embed, || -> Result<Tensor> {
            let ids = Tensor::from_slice(tokens, (1, seq), &self.device)?;
            let embedded = self.embed.forward(&ids)?.to_dtype(self.dtype)?;
            expand_streams(&embedded, self.cfg.hc_count)
        })?;

        let (cos, sin) = self.rotary.cos_sin(0, start + seq)?;
        let rope = Rope {
            rotary: &self.rotary,
            cos,
            sin,
        };
        // Decode is bound by kernel launches (~2.5k per token on CUDA, ~1.1k
        // on SYCL), so each run of linear layers replays as one graph;
        // attention layers, whose caches grow every token, stay eager. The
        // profiler times spans on the host, which a graph hides, so it turns
        // graphs off.
        #[cfg(any(feature = "cuda", feature = "sycl"))]
        let graphs = seq == 1
            && self.taps.is_empty()
            && !crate::utils::prof::enabled()
            && decode_graphs_on(&self.device);
        let mut residual = Residual::new(streams);
        let mut taps = Vec::with_capacity(self.taps.len());
        let mut i = 0;
        while i < self.layers.len() {
            #[cfg(any(feature = "cuda", feature = "sycl"))]
            if graphs && self.layers[i].is_linear() {
                // A graph takes plain streams in and out.
                let streams = residual.resolve()?;
                if let Some((end, out)) = replay_linear_run(
                    &self.layers,
                    &mut self.caches,
                    &mut self.decode_graphs,
                    i,
                    &streams,
                    tokens,
                    start,
                    &rope,
                )? {
                    residual = Residual::new(out);
                    i = end;
                    continue;
                }
                residual = Residual::new(streams);
            }
            let tap = self.taps.contains(&i).then_some(&mut taps);
            residual =
                self.layers[i].forward(residual, tokens, start, &rope, &mut self.caches[i], tap)?;
            // A prefill layer frees hundreds of MB of temporaries; on SYCL they
            // would otherwise sit in the backend's caches while the ~2 GB left
            // beside the weights runs out (see `release_cached_memory`).
            if seq > DRAIN_ABOVE {
                crate::device::release_cached_memory(&self.device);
            }
            i += 1;
        }
        self.seen += seq;
        if !self.taps.is_empty() {
            // `taps` is in layer order; the records go in `set_taps` order.
            let mut order: Vec<usize> = self.taps.clone();
            order.sort_unstable();
            let rows = self
                .taps
                .iter()
                .map(|l| order.binary_search(l).map(|i| &taps[i]))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|_| candle_core::Error::Msg("tap layer out of range".into()))?;
            self.tapped.push(Tensor::cat(&rows, 1)?);
        }

        let streams = want_streams
            .then(|| residual.clone().resolve()?.squeeze(0))
            .transpose()?;
        let logits = timed(Span::Head, || {
            let residual = if last_only {
                residual.narrow(seq - 1, 1)?
            } else {
                residual
            };
            let (_, hidden, _) = self.final_mixer.mix_residual(residual)?;
            let rows = hidden.dim(1)?;
            let logits = self
                .lm_head
                .forward_logits(&hidden.reshape((rows, self.cfg.hidden_size))?)?
                .to_dtype(DType::F32)?;
            if last_only {
                logits.squeeze(0)
            } else {
                Ok(logits)
            }
        })?;
        Ok((logits, streams))
    }
}

/// Run the linear layers `start..end` (up to the next attention layer) for one
/// token, as a CUDA graph captured on first use. The graph's inputs are the
/// streams, each layer's GDN conv/recurrent state and, for a PLE layer, its
/// n-gram embeddings (looked up on the host first) and conv history; its
/// outputs are the new streams and states. `None` to run the layers eagerly:
/// not the start of a linear run, a speculative checkpoint or serial pass
/// pending, the prefill-to-decode conv-state cast still due, or no PLE history
/// yet. Once the embeddings are looked up the run is done here, eagerly if
/// capture failed, so the hash windows advance exactly once.
#[cfg(any(feature = "cuda", feature = "sycl"))]
#[allow(clippy::too_many_arguments)]
fn replay_linear_run(
    layers: &[DecoderLayer],
    caches: &mut [LayerCache],
    graphs: &mut std::collections::HashMap<usize, Option<DecodeGraph>>,
    start: usize,
    streams: &Tensor,
    tokens: &[u32],
    pos: usize,
    rope: &Rope<'_>,
) -> Result<Option<(usize, Tensor)>> {
    if !layers[start].is_linear() || (start > 0 && layers[start - 1].is_linear()) {
        return Ok(None);
    }
    let end = (start..layers.len())
        .find(|&j| !layers[j].is_linear())
        .unwrap_or(layers.len());
    for cache in &caches[start..end] {
        let LayerCache::Linear { gdn, ple } = cache else {
            return Ok(None);
        };
        if gdn.checkpoint_at.is_some()
            || gdn.prefer_serial
            || gdn.conv_state.dtype() != streams.dtype()
            || ple.as_ref().is_some_and(|p| p.conv.is_none())
        {
            return Ok(None);
        }
    }
    let embs = (start..end)
        .map(|j| layers[j].ple_embed(tokens, streams.device(), &mut caches[j]))
        .collect::<Result<Vec<_>>>()?;

    let mut inputs = vec![streams];
    for (cache, emb) in caches[start..end].iter().zip(&embs) {
        let LayerCache::Linear { gdn, ple } = cache else {
            unreachable!("checked above")
        };
        inputs.extend([&gdn.conv_state, &gdn.recurrent_state]);
        if let (Some(emb), Some(conv)) = (emb, ple.as_ref().and_then(|p| p.conv.as_ref())) {
            inputs.extend([emb, conv]);
        }
    }
    if let Some(Some(g)) = graphs.get(&start)
        && !g.matches(&inputs)
    {
        graphs.remove(&start);
    }
    if !graphs.contains_key(&start) {
        let run = &layers[start..end];
        let templates = &caches[start..end];
        // Safety: the captured layers' weights live as long as the model, and
        // their single-token path reads no host values (the PLE lookup, the
        // only one, is an input).
        let plan = unsafe {
            DecodeGraph::capture(&inputs, |v| {
                let mut xs = Residual::new(v[0].clone());
                let mut out = vec![];
                let mut k = 1;
                for (layer, template) in run.iter().zip(templates) {
                    let LayerCache::Linear { gdn, ple } = template else {
                        unreachable!("checked above")
                    };
                    let gdn = GdnLayerCache {
                        conv_state: v[k].clone(),
                        recurrent_state: v[k + 1].clone(),
                        ..gdn.clone()
                    };
                    k += 2;
                    let (emb, ple) = match ple {
                        Some(state) => {
                            let mut state = state.clone();
                            state.conv = Some(v[k + 1].clone());
                            k += 2;
                            (Some(&v[k - 2]), Some(state))
                        },
                        None => (None, None),
                    };
                    let mut cache = LayerCache::Linear { gdn, ple };
                    xs = layer.forward_embedded(xs, emb, pos, rope, &mut cache, None)?;
                    let LayerCache::Linear { gdn, ple } = cache else {
                        unreachable!()
                    };
                    out.extend([gdn.conv_state, gdn.recurrent_state]);
                    if let Some(conv) = ple.and_then(|p| p.conv) {
                        out.push(conv);
                    }
                }
                out.insert(0, xs.resolve()?);
                Ok(out)
            })
        };
        if let Err(e) = &plan {
            eprintln!(
                "[qwen4_exp] decode graph for layers {start}..{end} failed, running them eagerly: {e}"
            );
        }
        graphs.insert(start, plan.ok());
    }
    let Some(Some(plan)) = graphs.get_mut(&start) else {
        let mut xs = Residual::new(streams.clone());
        for (j, emb) in (start..end).zip(&embs) {
            xs = layers[j].forward_embedded(xs, emb.as_ref(), pos, rope, &mut caches[j], None)?;
        }
        return Ok(Some((end, xs.resolve()?)));
    };
    let mut out = plan.replay(&inputs)?.into_iter();
    let xs = out.next().expect("graph returns the streams");
    for cache in &mut caches[start..end] {
        let LayerCache::Linear { gdn, ple } = cache else {
            unreachable!("checked above")
        };
        gdn.conv_state = out.next().expect("graph returns the conv state");
        gdn.recurrent_state = out.next().expect("graph returns the recurrent state");
        if let Some(state) = ple {
            state.conv = out.next();
        }
    }
    Ok(Some((end, xs)))
}

/// The graph type [`replay_linear_run`] records: CUDA's where built, else
/// SYCL's.
#[cfg(feature = "cuda")]
type DecodeGraph = crate::ops::cuda_graph::GraphPlan;
#[cfg(all(feature = "sycl", not(feature = "cuda")))]
type DecodeGraph = crate::ops::sycl_graph::GraphPlan;

/// Whether single-token runs of linear layers replay as graphs on `device`
/// (`CRANE_QWEN4_CUDA_GRAPH=1` / `CRANE_QWEN4_SYCL_GRAPH=1`). Opt-in on SYCL
/// too: on a B70 it cuts host submission time per token from ~12.6 ms to
/// ~4.9 ms, but decode is GPU-bound (~20 ms of device time per token), and
/// each replay's input and output copies add device work, so it currently
/// costs ~3% throughput.
#[cfg(any(feature = "cuda", feature = "sycl"))]
fn decode_graphs_on(device: &Device) -> bool {
    // `is_sycl` without the SYCL candle fork.
    #[allow(unused_imports)]
    use crate::utils::DeviceExt as _;
    let var = if device.is_cuda() {
        "CRANE_QWEN4_CUDA_GRAPH"
    } else if device.is_sycl() {
        "CRANE_QWEN4_SYCL_GRAPH"
    } else {
        return false;
    };
    std::env::var(var).is_ok_and(|v| v == "1")
}

pub(super) fn prefill_chunk() -> usize {
    match std::env::var("CRANE_PREFILL_CHUNK") {
        Ok(v) => v.trim().parse().unwrap_or(0),
        Err(_) => DEFAULT_PREFILL_CHUNK,
    }
}

/// The shard holding `per_layer_token_embd.weight`: the first shard itself,
/// or a sibling `-0000K-of-0000N` shard (llama.cpp split naming).
fn open_ple_table(
    first_shard: &Path,
    ct: &candle_core::quantized::gguf_file::Content,
) -> Result<NgramTable> {
    const NAME: &str = "per_layer_token_embd.weight";
    let residency = Residency::from_env()?;
    if ct.tensor_infos.contains_key(NAME) {
        return NgramTable::open_gguf(first_shard, NAME, residency);
    }
    for shard in sibling_shards(first_shard, ct)? {
        if !shard.exists() {
            bail!("GGUF shard {} is missing", shard.display())
        }
        let map = crate::quantized::gguf_file::mmap_gguf_file(&shard)?;
        let (shard_ct, _) = crate::quantized::extended_gguf::read_content(map.as_ref())?;
        if shard_ct.tensor_infos.contains_key(NAME) {
            return NgramTable::open_gguf(&shard, NAME, residency);
        }
    }
    bail!("no shard of {} holds {NAME}", first_shard.display())
}

/// Paths of the other shards of a split GGUF, from `split.count` and the
/// `-00001-of-0000N.gguf` file name.
fn sibling_shards(
    first_shard: &Path,
    ct: &candle_core::quantized::gguf_file::Content,
) -> Result<Vec<PathBuf>> {
    let count = match ct.metadata.get("split.count") {
        Some(v) => u32::from(v.to_u16()?),
        None => 1,
    };
    let name = first_shard
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    let suffix = format!("-00001-of-{count:05}.gguf");
    let Some(stem) = name.strip_suffix(&suffix) else {
        bail!("{name} is not the first shard of a {count}-way split GGUF")
    };
    Ok((2..=count)
        .map(|k| first_shard.with_file_name(format!("{stem}-{k:05}-of-{count:05}.gguf")))
        .collect())
}

/// [`Qwen4ExpTextModel`] with its tokenizer and stop tokens, loaded from a
/// GGUF; the unit the serving backend and examples drive.
pub struct Model {
    pub tokenizer: crate::utils::token_output_stream::TokenOutputStream,
    eos_token_ids: Vec<u32>,
    pub inner: Qwen4ExpTextModel,
}

impl Model {
    /// Load from the first shard of a `qwen4exp` GGUF; tokenizer and chat
    /// template come from its metadata.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or the model fails to load.
    pub fn from_gguf_file(first_shard: &Path, device: &Device) -> anyhow::Result<Self> {
        Self::from_gguf_file_with_mtp(first_shard, device, false)
    }

    /// [`Self::from_gguf_file`], with the MTP draft head when `mtp` is set
    /// and the GGUF has one (for [`super::spec::MtpSpec`]).
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be read or the model fails to load.
    pub fn from_gguf_file_with_mtp(
        first_shard: &Path,
        device: &Device,
        mtp: bool,
    ) -> anyhow::Result<Self> {
        use crate::models::qwen3_5::model::{merge_canonical_eos_ids, read_eos_token_ids};
        use crate::utils::tokenizer_utils::resolve_gguf_tokenizer;

        let mmap = crate::quantized::gguf_file::mmap_gguf_file(first_shard)?;
        let (ct, _) = crate::quantized::extended_gguf::read_content(mmap.as_ref())?;
        let tokenizer = resolve_gguf_tokenizer(&ct, first_shard)?;
        let parent = first_shard.parent().unwrap_or(first_shard);
        let mut eos_token_ids = read_eos_token_ids(&parent.to_string_lossy());
        if eos_token_ids.is_empty()
            && let Some(id) = ct
                .metadata
                .get("tokenizer.ggml.eos_token_id")
                .and_then(|v| v.to_u32().ok())
        {
            eos_token_ids.push(id);
        }
        merge_canonical_eos_ids(&mut eos_token_ids, &tokenizer.get_vocab(true));
        drop(mmap);

        let inner = Qwen4ExpTextModel::load_gguf_with_mtp(first_shard, device, mtp)?;
        Ok(Self {
            tokenizer: crate::utils::token_output_stream::TokenOutputStream::new(tokenizer),
            eos_token_ids,
            inner,
        })
    }

    #[must_use]
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Next-token logits `[1, vocab]` after feeding `input_ids` at
    /// `start_pos`. The caches hold one sequence: `start_pos` must continue
    /// it, or be `0` to start a new one.
    ///
    /// # Errors
    ///
    /// Returns an error if `start_pos` neither continues the cached sequence
    /// nor restarts it, or the forward pass fails.
    pub fn forward_step(&mut self, input_ids: &[u32], start_pos: usize) -> anyhow::Result<Tensor> {
        if start_pos == 0 && self.inner.seen_tokens() > 0 {
            self.inner.reset()?;
        } else if start_pos != self.inner.seen_tokens() {
            anyhow::bail!(
                "qwen4_exp: start_pos {start_pos} does not continue the {} cached tokens",
                self.inner.seen_tokens()
            );
        }
        Ok(self.inner.forward(input_ids)?.unsqueeze(0)?)
    }

    /// # Errors
    ///
    /// Returns an error if the caches cannot be reallocated.
    pub fn clear_kv_cache(&mut self) -> anyhow::Result<()> {
        Ok(self.inner.reset()?)
    }

    /// Native maximum context length this checkpoint was trained/configured for.
    pub fn max_position_embeddings(&self) -> usize {
        self.inner.config().max_position_embeddings
    }

    /// One short forward so kernels are compiled before the first request.
    pub fn warmup(&mut self) {
        if let Err(e) = self.inner.forward(&[45]) {
            eprintln!("[qwen4_exp] warmup failed (non-fatal): {e}");
        }
        if let Err(e) = self.inner.reset() {
            eprintln!("[qwen4_exp] warmup cache reset failed (non-fatal): {e}");
        }
    }
}
