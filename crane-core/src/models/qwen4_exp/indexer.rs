// SPDX-License-Identifier: MIT

//! QSA indexer: picks which cached tokens each query of an indexed-attention
//! layer may attend to. Keys are mean-pooled over blocks of `compress_ratio`
//! tokens, scored against the query with a `ReLU`'d multi-head dot product, and
//! the best `budget / compress_ratio` complete blocks are kept together with
//! the incomplete tail block. Reference: `Qwen4ExpTextQSAIndexer` in
//! transformers `modeling_qwen4_exp.py`.

use candle_core::{DType, Module, Result, Tensor, bail};
use candle_nn::VarBuilder;

use super::config::IndexerConfig;
use crate::models::qwen3_5::{Qwen35RmsNorm, apply_mrope};
use crate::ops::fused_ops::qsa_mask::qsa_block_mask;
use crate::ops::linear::LinearLayer;
use crate::quantized::gguf_file::Gguf;

/// Headroom (in tokens) added when the key store grows.
const ROOM: usize = 256;

/// Per-sequence indexer cache: the raw (un-normalized, un-rotated) key of
/// every token seen so far, rows `0..len` of a `[capacity, head_dim]` store
/// that grows with headroom, so a decode step writes one row instead of
/// copying them all. Also the scoring keys of the complete blocks (pooled,
/// normed, rotated, F32), rows `0..pooled_len` of their own store: a block's
/// never changes once complete, so each is made once.
#[derive(Default)]
pub struct IndexerCache {
    store: Option<Tensor>,
    len: usize,
    pooled: Option<Tensor>,
    pooled_len: usize,
    /// Tokens per pooled block (set by the indexer that pools them).
    ratio: usize,
}

impl IndexerCache {
    /// Cached tokens.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Append `new` `[tokens, head_dim]` and return every cached key.
    fn append(&mut self, new: &Tensor) -> Result<Tensor> {
        let (add, width) = new.dims2()?;
        let total = self.len + add;
        let store = match self.store.take() {
            Some(store) if store.dim(0)? >= total => store,
            old => {
                let grown = Tensor::zeros((total + ROOM, width), new.dtype(), new.device())?;
                if let Some(old) = old.filter(|_| self.len > 0) {
                    grown.slice_set(&old.narrow(0, 0, self.len)?, 0, 0)?;
                }
                grown
            },
        };
        store.slice_set(&new.contiguous()?, 0, self.len)?;
        self.len = total;
        let keys = store.narrow(0, 0, total)?;
        self.store = Some(store);
        Ok(keys)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Forget every token from `len` on (a rejected speculation, or a block
    /// handed back to another path). The store keeps its room.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
        if self.ratio > 0 {
            self.pooled_len = self.pooled_len.min(self.len / self.ratio);
        }
    }

    /// The cached blocks' scoring keys `[blocks, head_dim]`.
    fn pooled_keys(&self) -> Result<Tensor> {
        match &self.pooled {
            Some(store) => store.narrow(0, 0, self.pooled_len),
            None => bail!("no pooled indexer keys cached"),
        }
    }

    /// Append `new` `[blocks, head_dim]` scoring keys.
    fn append_pooled(&mut self, new: &Tensor) -> Result<()> {
        let (add, width) = new.dims2()?;
        let total = self.pooled_len + add;
        let store = match self.pooled.take() {
            Some(store) if store.dim(0)? >= total => store,
            old => {
                let grown = Tensor::zeros((total + ROOM, width), new.dtype(), new.device())?;
                if let Some(old) = old.filter(|_| self.pooled_len > 0) {
                    grown.slice_set(&old.narrow(0, 0, self.pooled_len)?, 0, 0)?;
                }
                grown
            },
        };
        store.slice_set(&new.contiguous()?, 0, self.pooled_len)?;
        self.pooled_len = total;
        self.pooled = Some(store);
        Ok(())
    }
}

pub struct QsaIndexer {
    q_proj: LinearLayer,
    k_proj: LinearLayer,
    q_norm: Qwen35RmsNorm,
    k_norm: Qwen35RmsNorm,
    cfg: IndexerConfig,
}

impl QsaIndexer {
    /// Load from a HF checkpoint (`vb` scoped to `layers.N.self_attn.indexer`),
    /// splitting the fused `index_qk_proj` into its query and key halves.
    ///
    /// # Errors
    ///
    /// Returns an error if a weight is missing or has the wrong shape.
    pub fn load(cfg: IndexerConfig, hidden: usize, eps: f64, vb: &VarBuilder) -> Result<Self> {
        let q_width = cfg.n_heads * cfg.head_dim;
        let qk = vb.get((q_width + cfg.head_dim, hidden), "index_qk_proj.weight")?;
        let linear = |w: Tensor| LinearLayer::Standard(candle_nn::Linear::new(w, None));
        Ok(Self {
            q_proj: linear(qk.narrow(0, 0, q_width)?),
            k_proj: linear(qk.narrow(0, q_width, cfg.head_dim)?),
            q_norm: Qwen35RmsNorm::load(cfg.head_dim, eps, &vb.pp("q_layernorm"))?,
            k_norm: Qwen35RmsNorm::load(cfg.head_dim, eps, &vb.pp("k_layernorm"))?,
            cfg,
        })
    }

    /// Load layer `layer_idx`'s indexer from GGUF (`blk.N.indexer.{q,k}_proj`
    /// and the `+1`-folded `{q,k}_norm`).
    ///
    /// # Errors
    ///
    /// Returns an error if a tensor is missing.
    pub fn from_gguf<R: std::io::Read + std::io::Seek>(
        cfg: IndexerConfig,
        eps: f64,
        gg: &mut Gguf<R>,
        layer_idx: usize,
    ) -> Result<Self> {
        let name = |t: &str| format!("blk.{layer_idx}.indexer.{t}.weight");
        Ok(Self::new(
            cfg,
            gg.linear_compact(&name("q_proj"))?,
            gg.linear_compact(&name("k_proj"))?,
            Qwen35RmsNorm::from_folded(gg.dequant_tensor(&name("q_norm"))?, eps),
            Qwen35RmsNorm::from_folded(gg.dequant_tensor(&name("k_norm"))?, eps),
        ))
    }

    /// Assemble from separately loaded projections (GGUF keeps them apart).
    #[must_use]
    pub fn new(
        cfg: IndexerConfig,
        q_proj: LinearLayer,
        k_proj: LinearLayer,
        q_norm: Qwen35RmsNorm,
        k_norm: Qwen35RmsNorm,
    ) -> Self {
        Self {
            q_proj,
            k_proj,
            q_norm,
            k_norm,
            cfg,
        }
    }

    /// Select, for each of the `seq` new queries of one sequence, the cells of
    /// the attention cache it may attend to.
    ///
    /// `x` is the block input `[seq, hidden]` for cache positions
    /// `cache.len()..cache.len() + seq`. `cos`/`sin` are the rotary tables of
    /// every cell up to and including the new ones (`[cells, rot_dim / 2]`,
    /// as [`crate::models::qwen3_5::MRotaryEmbedding`] produces them).
    ///
    /// Returns an additive mask `[seq, cells]`: `0` where attention is
    /// allowed, `-inf` elsewhere. It is already causal.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes disagree or a tensor op fails.
    pub fn select(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        rot_dim: usize,
        cache: &mut IndexerCache,
    ) -> Result<Tensor> {
        let start = cache.len();
        let scores = self.scores(x, cos, sin, rot_dim, cache)?;
        let IndexerConfig {
            budget,
            compress_ratio: ratio,
            ..
        } = self.cfg;
        // Top-k over the scores stays on the device where a kernel exists.
        qsa_block_mask(
            scores.as_ref(),
            x.dim(0)?,
            start,
            ratio,
            budget / ratio,
            x.device(),
        )
    }

    /// [`Self::select`] for a single query (`x` is `[1, hidden]`), whose
    /// mask has no causal part: `None` while every cached cell is within the
    /// budget, so the caller can attend to all of them unmasked.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes disagree or a tensor op fails.
    pub fn select_one(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        rot_dim: usize,
        cache: &mut IndexerCache,
    ) -> Result<Option<Tensor>> {
        if x.dim(0)? != 1 {
            bail!("select_one takes one query, got {}", x.dim(0)?)
        }
        let start = cache.len();
        let IndexerConfig {
            budget,
            compress_ratio: ratio,
            ..
        } = self.cfg;
        self.scores(x, cos, sin, rot_dim, cache)?
            .map(|s| qsa_block_mask(Some(&s), 1, start, ratio, budget / ratio, x.device()))
            .transpose()
    }

    /// [`Self::select_one`] for each of the `seq` queries in `x`, scored
    /// together: query `t`'s mask covers its `start + t + 1` cells, `None`
    /// while it sees no more than the budget's blocks.
    ///
    /// # Errors
    ///
    /// Returns an error if the shapes disagree or a tensor op fails.
    pub fn select_rows(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        rot_dim: usize,
        cache: &mut IndexerCache,
    ) -> Result<Vec<Option<Tensor>>> {
        let seq = x.dim(0)?;
        let start = cache.len();
        let IndexerConfig {
            budget,
            compress_ratio: ratio,
            ..
        } = self.cfg;
        let keep = budget / ratio;
        let Some(scores) = self.scores(x, cos, sin, rot_dim, cache)? else {
            return Ok(vec![None; seq]);
        };
        let mask = qsa_block_mask(Some(&scores), seq, start, ratio, keep, x.device())?;
        (0..seq)
            .map(|t| {
                let cells = start + t + 1;
                (cells / ratio > keep)
                    .then(|| mask.get(t)?.narrow(0, 0, cells))
                    .transpose()
            })
            .collect()
    }

    /// Cache `x`'s keys and score the complete blocks for each query
    /// (`[seq, blocks]` F32), or `None` while they all fit the budget.
    fn scores(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        rot_dim: usize,
        cache: &mut IndexerCache,
    ) -> Result<Option<Tensor>> {
        let IndexerConfig {
            n_heads,
            head_dim,
            budget,
            compress_ratio: ratio,
        } = self.cfg;
        let (seq, _) = x.dims2()?;
        let start = cache.len();
        let cells = start + seq;
        if cos.dim(0)? < cells {
            bail!("rotary tables cover {} cells, need {cells}", cos.dim(0)?)
        }

        let keys = cache.append(&self.k_proj.forward(x)?)?;

        // Every query sees a prefix of the cache, so the complete blocks it
        // sees are a prefix of the blocks complete over the whole cache. While
        // they fit the budget, every query keeps every visible cell and the
        // scores are not needed.
        let blocks = cells / ratio;
        let keep_blocks = budget / ratio;
        Ok(if blocks <= keep_blocks {
            None
        } else {
            // Queries: per-head norm, then rotary at their own positions.
            let q = self
                .q_norm
                .forward(&self.q_proj.forward(x)?.reshape((seq, n_heads, head_dim))?)?
                .transpose(0, 1)?
                .unsqueeze(0)?;
            let q = apply_mrope(
                &q,
                &cos.narrow(0, start, seq)?,
                &sin.narrow(0, start, seq)?,
                rot_dim,
            )?
            .squeeze(0)?; // [heads, seq, head_dim]

            // Complete blocks past the cached ones: pooled, normed, and
            // rotated at the position of their first token.
            cache.ratio = ratio;
            let done = cache.pooled_len;
            let fresh = blocks - done;
            if fresh > 0 {
                let pooled = keys
                    .narrow(0, done * ratio, fresh * ratio)?
                    .to_dtype(DType::F32)?
                    .reshape((fresh, ratio, head_dim))?
                    .mean(1)?
                    .to_dtype(keys.dtype())?;
                let pooled = self.k_norm.forward(&pooled)?;
                let starts: Vec<u32> = (done..blocks)
                    .map(|b| u32::try_from(b * ratio))
                    .collect::<std::result::Result<_, _>>()
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                let starts = Tensor::from_vec(starts, fresh, cos.device())?;
                let pooled = apply_mrope(
                    &pooled.unsqueeze(0)?.unsqueeze(0)?,
                    &cos.index_select(&starts, 0)?,
                    &sin.index_select(&starts, 0)?,
                    rot_dim,
                )?
                .squeeze(0)?
                .squeeze(0)?
                .to_dtype(DType::F32)?; // [fresh, head_dim]
                cache.append_pooled(&pooled)?;
            }
            let pooled = cache.pooled_keys()?;

            let scale = 1.0 / (head_dim as f64).sqrt();
            let per_head = q.to_dtype(DType::F32)?.broadcast_matmul(&pooled.t()?)?; // [heads, seq, blocks]
            Some((per_head.relu()?.sum(0)? * scale)?.contiguous()?)
        })
    }
}

#[cfg(test)]
mod tests {
    use candle_core::{Device, Tensor};

    use super::*;

    /// Masks of one token at a time, from a cache that took (and gave back)
    /// tokens mid-block past the budget, against one that never saw them:
    /// the pooled blocks of the given-back tokens must not survive.
    #[test]
    fn truncated_cache_masks_match_a_fresh_one() -> Result<()> {
        let dev = Device::Cpu;
        let (hidden, heads, hd, rot) = (32usize, 2usize, 16usize, 8usize);
        let cfg = IndexerConfig {
            n_heads: heads,
            head_dim: hd,
            budget: 8,
            compress_ratio: 4,
        };
        let linear = |rows: usize| -> Result<LinearLayer> {
            let w = Tensor::randn(0f32, 0.5, (rows, hidden), &dev)?;
            Ok(LinearLayer::Standard(candle_nn::Linear::new(w, None)))
        };
        let norm = || -> Result<Qwen35RmsNorm> {
            Ok(Qwen35RmsNorm::from_folded(
                Tensor::rand(0.5f32, 1.5, hd, &dev)?,
                1e-6,
            ))
        };
        let idx = QsaIndexer::new(cfg, linear(heads * hd)?, linear(hd)?, norm()?, norm()?);
        let cells = 40;
        let cos = Tensor::rand(-1f32, 1.0, (cells, rot / 2), &dev)?;
        let sin = Tensor::rand(-1f32, 1.0, (cells, rot / 2), &dev)?;
        let xs = Tensor::randn(0f32, 1.0, (cells, hidden), &dev)?;
        let other = Tensor::randn(0f32, 1.0, (cells, hidden), &dev)?;

        let step = |c: &mut IndexerCache, x: &Tensor, t: usize| -> Result<Option<Vec<f32>>> {
            idx.select_one(&x.narrow(0, t, 1)?, &cos, &sin, rot, c)?
                .map(|m| m.flatten_all()?.to_vec1::<f32>())
                .transpose()
        };
        let (mut fresh, mut rewound) = (IndexerCache::default(), IndexerCache::default());
        // Past the budget (8 cells = 2 blocks) before the rewind, so the
        // rewound cache has pooled blocks to drop.
        for t in 0..22 {
            step(&mut fresh, &xs, t)?;
            step(&mut rewound, &xs, t)?;
        }
        // Six rejected tokens from position 22 on: blocks 5-6 change.
        for t in 22..28 {
            step(&mut rewound, &other, t)?;
        }
        rewound.truncate(22);
        for t in 22..cells {
            assert_eq!(
                step(&mut rewound, &xs, t)?,
                step(&mut fresh, &xs, t)?,
                "token {t}"
            );
        }
        Ok(())
    }
}
