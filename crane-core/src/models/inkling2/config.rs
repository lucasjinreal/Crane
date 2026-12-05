// SPDX-License-Identifier: MIT

//! Inkling 2 hyperparameters from GGUF metadata (`inkling2_loop.*`, as
//! llama.cpp's converter writes them), and the loop's layer-visit schedule.

use std::collections::HashMap;

use candle_core::quantized::gguf_file::Value;
use candle_core::{Result, bail};

use super::attention::{AttnDims, LogScale};
use crate::models::modules::moe::{MoeActivation, MoeConfig, MoeGating};

const ARCH: &str = "inkling2_loop";

/// The looped core: layers `start..end` run `passes` times.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopSpec {
    pub start: usize,
    pub end: usize,
    pub passes: usize,
    pub gate_rank: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub hidden: usize,
    pub num_layers: usize,
    pub num_heads: Vec<usize>,
    pub num_kv_heads: Vec<usize>,
    pub head_dim: usize,
    /// Per layer: sliding-window (true) or full attention.
    pub sliding: Vec<bool>,
    pub window: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub qk_clip: f64,
    pub rel_clip: f64,
    pub rms_eps: f64,
    pub log_scale: LogScale,
    /// Layers per block-attention-residual block.
    pub block_size: usize,
    pub num_experts: usize,
    pub experts_used: usize,
    pub expert_ff: usize,
    pub route_scale: f64,
    pub situ_beta: f64,
    pub situ_linear_beta: f64,
    pub softcap: Option<f64>,
    /// Rows of the embedding and output tensors.
    pub vocab_padded: usize,
    /// Real tokens; the padded logits are dropped.
    pub vocab: usize,
    pub context_length: usize,
    pub loop_spec: LoopSpec,
}

fn get<'a>(md: &'a HashMap<String, Value>, name: &str) -> Result<&'a Value> {
    md.get(&format!("{ARCH}.{name}"))
        .ok_or_else(|| candle_core::Error::Msg(format!("inkling2: missing {ARCH}.{name}")))
}

/// Any non-negative integer value (the converter mixes U32 and I32).
fn as_usize(v: &Value) -> Result<usize> {
    let n: i128 = match v {
        Value::U8(x) => (*x).into(),
        Value::U16(x) => (*x).into(),
        Value::U32(x) => (*x).into(),
        Value::U64(x) => (*x).into(),
        Value::I8(x) => (*x).into(),
        Value::I16(x) => (*x).into(),
        Value::I32(x) => (*x).into(),
        Value::I64(x) => (*x).into(),
        other => bail!("inkling2: {other:?} is not an integer"),
    };
    usize::try_from(n).map_err(|_| candle_core::Error::Msg(format!("inkling2: bad size {n}")))
}

fn uint(md: &HashMap<String, Value>, name: &str) -> Result<usize> {
    as_usize(get(md, name)?)
}

fn float(md: &HashMap<String, Value>, name: &str) -> Result<f64> {
    Ok(f64::from(get(md, name)?.to_f32()?))
}

/// A per-layer integer: an array of `layers` values, or one for all.
fn per_layer(md: &HashMap<String, Value>, name: &str, layers: usize) -> Result<Vec<usize>> {
    match get(md, name)? {
        Value::Array(vs) if vs.len() == layers => vs.iter().map(as_usize).collect(),
        Value::Array(vs) => bail!(
            "inkling2: {name} has {} values for {layers} layers",
            vs.len()
        ),
        v => Ok(vec![as_usize(v)?; layers]),
    }
}

impl Config {
    /// # Errors
    ///
    /// Returns an error if a key is missing or the values are inconsistent.
    pub fn from_gguf(md: &HashMap<String, Value>) -> Result<Self> {
        let num_layers = uint(md, "block_count")?;
        let sliding = match get(md, "attention.sliding_window_pattern")? {
            Value::Array(vs) => vs.iter().map(Value::to_bool).collect::<Result<Vec<_>>>()?,
            v => bail!("inkling2: sliding_window_pattern is {v:?}"),
        };
        let softcap = match md.get(&format!("{ARCH}.final_logit_softcapping")) {
            Some(v) => Some(f64::from(v.to_f32()?)).filter(|c| *c != 0.0),
            None => None,
        };
        let varying = match md.get(&format!("{ARCH}.loop.varying")) {
            Some(v) => v.to_bool()?,
            None => false,
        };
        if varying {
            bail!("inkling2: variable-depth loops are not supported")
        }
        let cfg = Self {
            hidden: uint(md, "embedding_length")?,
            num_layers,
            num_heads: per_layer(md, "attention.head_count", num_layers)?,
            num_kv_heads: per_layer(md, "attention.head_count_kv", num_layers)?,
            head_dim: uint(md, "attention.key_length")?,
            sliding,
            window: uint(md, "attention.sliding_window")?,
            d_rel: uint(md, "attention.relative_length")?,
            rel_extent: uint(md, "attention.relative_extent")?,
            qk_clip: float(md, "attention.qk_clip")?,
            rel_clip: float(md, "attention.relative_clip")?,
            rms_eps: float(md, "attention.layer_norm_rms_epsilon")?,
            log_scale: LogScale {
                floor: uint(md, "attention.log_scale_floor")? as f64,
                alpha: float(md, "attention.log_scale_alpha")?,
            },
            block_size: uint(md, "attn_res.block_size")?,
            num_experts: uint(md, "expert_count")?,
            experts_used: uint(md, "expert_used_count")?,
            expert_ff: uint(md, "expert_feed_forward_length")?,
            route_scale: md
                .get(&format!("{ARCH}.expert_weights_scale"))
                .map_or(Ok(1.0), |v| v.to_f32().map(f64::from))?,
            situ_beta: float(md, "activation.situ_beta")?,
            situ_linear_beta: float(md, "activation.situ_linear_beta")?,
            softcap,
            vocab_padded: uint(md, "vocab_size")?,
            vocab: uint(md, "vocab_size_unpadded")?,
            context_length: uint(md, "context_length")?,
            loop_spec: LoopSpec {
                start: uint(md, "loop.start")?,
                end: uint(md, "loop.end")?,
                passes: uint(md, "loop.count")?,
                gate_rank: uint(md, "loop.gate_rank")?,
            },
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        let l = self.loop_spec;
        if self.sliding.len() != self.num_layers
            || self.num_layers == 0
            || self.block_size == 0
            || self.window == 0
            || self.rel_extent == 0
            || self.vocab == 0
            || self.vocab > self.vocab_padded
        {
            bail!("inkling2: invalid dimensions, vocabulary or layer pattern")
        }
        if l.passes < 2
            || l.gate_rank == 0
            || l.start == 0
            || l.start >= l.end
            || l.end > self.num_layers
            || !l.start.is_multiple_of(self.block_size)
            || !l.end.is_multiple_of(self.block_size)
        {
            bail!(
                "inkling2: invalid loop core [{}, {}) with block size {}, {} passes or gate rank {}",
                l.start,
                l.end,
                self.block_size,
                l.passes,
                l.gate_rank
            )
        }
        for (i, (&h, &kv)) in self.num_heads.iter().zip(&self.num_kv_heads).enumerate() {
            if kv == 0 || h % kv != 0 {
                bail!("inkling2: layer {i} has {h} heads over {kv} KV heads")
            }
        }
        Ok(())
    }

    /// The attention shape of physical layer `layer`.
    #[must_use]
    pub fn attn_dims(&self, layer: usize) -> AttnDims {
        let sliding = self.sliding[layer];
        AttnDims {
            hidden: self.hidden,
            num_heads: self.num_heads[layer],
            num_kv_heads: self.num_kv_heads[layer],
            head_dim: self.head_dim,
            d_rel: self.d_rel,
            // A sliding layer's bias spans its window.
            rel_extent: if sliding {
                self.window
            } else {
                self.rel_extent
            },
            window: sliding.then_some(self.window),
            qk_clip: self.qk_clip,
            rel_clip: self.rel_clip,
            rms_eps: self.rms_eps,
        }
    }

    #[must_use]
    pub fn moe_config(&self) -> MoeConfig {
        MoeConfig {
            num_experts: self.num_experts,
            num_experts_per_tok: self.experts_used,
            moe_intermediate_size: self.expert_ff,
            norm_topk_prob: true,
            decoder_sparse_step: None,
            gating: MoeGating::SigmoidBiased {
                scale: self.route_scale,
            },
            activation: MoeActivation::Situ {
                gate_cap: self.situ_beta,
                up_cap: self.situ_linear_beta,
            },
        }
    }

    /// Cache slots: one per layer visit (each core layer once per pass).
    #[must_use]
    pub fn num_slots(&self) -> usize {
        let l = self.loop_spec;
        self.num_layers + (l.passes - 1) * (l.end - l.start)
    }

    /// The layer visits in order, as `(physical layer, pass, cache slot)`;
    /// the prelude and coda run as pass 0. Slots follow llama.cpp: pass 0
    /// uses the physical index, pass `p > 0` of core layer `i` slot
    /// `layers + (p - 1) * core + (i - start)`.
    #[must_use]
    pub fn visits(&self) -> Vec<(usize, usize, usize)> {
        let l = self.loop_spec;
        let core = l.end - l.start;
        let mut out: Vec<_> = (0..l.start).map(|i| (i, 0, i)).collect();
        for pass in 0..l.passes {
            for i in l.start..l.end {
                let slot = if pass == 0 {
                    i
                } else {
                    self.num_layers + (pass - 1) * core + (i - l.start)
                };
                out.push((i, pass, slot));
            }
        }
        out.extend((l.end..self.num_layers).map(|i| (i, 0, i)));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The released checkpoint's schedule: 6 prelude, 3 x 12 core, 6 coda
    /// visits over 48 slots, each slot used once.
    #[test]
    fn released_schedule() {
        let cfg = Config {
            hidden: 8,
            num_layers: 24,
            num_heads: vec![2; 24],
            num_kv_heads: vec![1; 24],
            head_dim: 4,
            sliding: (0..24).map(|i| i % 6 != 5).collect(),
            window: 4,
            d_rel: 2,
            rel_extent: 8,
            qk_clip: 1.0,
            rel_clip: 1.0,
            rms_eps: 1e-6,
            log_scale: LogScale {
                floor: 8.0,
                alpha: 0.1,
            },
            block_size: 6,
            num_experts: 4,
            experts_used: 2,
            expert_ff: 8,
            route_scale: 8.0,
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            softcap: Some(30.0),
            vocab_padded: 16,
            vocab: 10,
            context_length: 64,
            loop_spec: LoopSpec {
                start: 6,
                end: 18,
                passes: 3,
                gate_rank: 4,
            },
        };
        cfg.validate().expect("valid");
        assert_eq!(cfg.num_slots(), 48);
        let visits = cfg.visits();
        assert_eq!(visits.len(), 48);
        let mut slots: Vec<_> = visits.iter().map(|v| v.2).collect();
        slots.sort_unstable();
        assert_eq!(slots, (0..48).collect::<Vec<_>>());
        assert_eq!(visits[6], (6, 0, 6));
        assert_eq!(visits[18], (6, 1, 24));
        assert_eq!(visits[41], (17, 2, 47));
        assert_eq!(visits[42], (18, 0, 18));
        assert_eq!(cfg.attn_dims(5).window, None);
        assert_eq!(cfg.attn_dims(5).rel_extent, 8);
        assert_eq!(cfg.attn_dims(4).rel_extent, 4);

        let mut bad = cfg;
        bad.loop_spec.start = 5;
        assert!(bad.validate().is_err());
    }
}
