// SPDX-License-Identifier: MIT
#![allow(dead_code)]

//! The NeuTTS Mini backbone (`minitts` GGUF architecture): a transformer with
//! a looped layer schedule, RoPE, and a final `zproj` readout, plus the
//! per-branch KV cache (`minitts::Branch`).
//!
//! Reproduced from `vendor/neutts/runtime/src/runtime/models/minitts/minitts.cpp`
//! (`minitts::Model`, `minitts::Branch::append/build`).

use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::{D, DType, Device, IndexOp, Module, Tensor};
use candle_nn::LayerNorm;

use super::q8::Q8Linear;

/// Load a q8_0 GGUF tensor as a [`Q8Linear`] — the ggml-exact replacement for
/// candle's `QMatMul`. The reference engine quantizes activations to Q8_0 for
/// every q8_0-weight matmul (ggml `vec_dot_type = Q8_0` converts src1 with
/// `quantize_row_q8_0`); candle's repack path instead quantizes to Q8_K, a
/// different scheme whose ~1% per-matmul divergence derails the trajectory
/// through the 12-app schedule. `Q8Linear` reproduces ggml's scheme exactly
/// (see `q8.rs`).
pub(crate) fn qlinear<R: std::io::Read + std::io::Seek>(
    gg: &mut crate::quantized::gguf_file::Gguf<R>,
    name: &str,
    device: &Device,
) -> Result<Q8Linear> {
    let qt = gg.tensor(name)?;
    Ok(Q8Linear::from_qtensor(&qt, device)?)
}

use super::flow::FlowHead;
use super::tokenizer::{Bpe, Spm};
use candle_core::quantized::gguf_file;

/// Event vocabulary size: FRAME, EOS, START0..3, END0..3, DUR0..100.
pub const NE: usize = 111;
pub const FRAME: i32 = 0;
pub const EOS: i32 = 1;
pub const START0: i32 = 2;
pub const END0: i32 = 6;
pub const DUR0: i32 = 10;
pub const DUR_MAX: i32 = 100;
/// Seconds per frame and per sub-slot of the grammar.
pub const F: f64 = 0.08;
pub const RES: f64 = 0.02;

/// Element markers inside a segment's id list.
pub const FRAME_IN: i32 = -1;
pub const BOS_IN: i32 = -2;

#[derive(Clone, Copy, Debug)]
pub struct BlockApp {
    pub block: usize,
    /// Loop pass id; -1 = outside the looped range.
    pub pass: i32,
}

#[derive(Clone, Debug)]
pub struct HParams {
    pub tok_vocab: usize,
    pub xdim: usize,
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub ffn: usize,
    pub head_depth: usize,
    pub head_width: usize,
    pub z_dim: usize,
    pub table: usize,
    pub lang0: i32,
    pub text_unit: i32,
    pub timestamps: i32,
    pub ev0: i32,
    pub n_ipa: i32,
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub steps: usize,
    pub temp: f64,
    pub text: f64,
    pub voice: f64,
    pub ref_gap: bool,
    pub dur_floor: i32,
    pub event_temp: f64,
    pub max_frames_cap: usize,
    pub r50: Vec<f64>,
}

#[derive(Clone)]
pub struct Block {
    pub ln1: LayerNorm,
    pub qkv: Q8Linear, // [3d, d] q8_0
    pub o: Q8Linear,   // [d, d] q8_0
    pub ln2: LayerNorm,
    pub w1: Q8Linear, // [ffn, d] q8_0
    pub w2: Q8Linear, // [d, ffn] q8_0
}

fn meta_f64(md: &std::collections::HashMap<String, gguf_file::Value>, key: &str) -> Result<f64> {
    match md.get(key) {
        Some(gguf_file::Value::F64(v)) => Ok(*v),
        Some(gguf_file::Value::F32(v)) => Ok(*v as f64),
        _ => bail!("metadata {key}: expected f64"),
    }
}

fn meta_bool(md: &std::collections::HashMap<String, gguf_file::Value>, key: &str) -> Result<bool> {
    match md.get(key) {
        Some(gguf_file::Value::Bool(b)) => Ok(*b),
        Some(gguf_file::Value::U32(v)) => Ok(*v != 0),
        _ => bail!("metadata {key}: expected bool"),
    }
}

/// The loaded backbone: weights, hyper-parameters, tokenizers, RoPE tables.
pub struct Backbone {
    pub hp: HParams,
    pub settings: Settings,
    pub languages: Vec<String>,
    pub device: Device,
    pub frames_scale: f32,

    pub emb: Tensor, // [table, d]
    pub inp: Tensor, // [d, xdim]
    pub bos: Tensor, // [d]
    pub bos_host: Vec<f32>,
    /// Flat host copies of the small per-step matrices (CPU only: populated
    /// at load; empty on accelerators). They let the decode executor build
    /// inputs and `zproj` readouts without Tensor allocations or candle op
    /// dispatch, using the same `gemm` microkernel as candle (bit-identical).
    emb_f: Vec<f32>,
    inp_f: Vec<f32>,
    zproj_f: Vec<f32>,
    loop_emb_f: Vec<f32>,
    pub ln: LayerNorm,
    pub zproj: Tensor, // [z_dim, d]
    pub ev_w: Tensor,  // [NE, z_dim]
    pub ev_b: Tensor,  // [NE]
    pub blocks: Vec<Block>,
    pub schedule: Vec<BlockApp>,
    pub loop_gate: Vec<f32>,
    pub loop_emb: Option<Tensor>, // [n_gates, d]

    pub post_tag: String,
    pub post_a: Vec<f32>,
    pub post_b: Vec<f32>,

    pub fr_mean: Tensor,   // [512]
    pub fr_down_t: Tensor, // [xdim, 512]
    pub fr_up_t: Tensor,   // [512, xdim]

    /// The denoiser / event head.
    pub head: FlowHead,

    // RoPE tables: [rope_n_pos, dh/2]
    rope_cos: Tensor,
    rope_sin: Tensor,
    /// Flat f32 caches of the RoPE tables for the workspace executor (avoids
    /// per-step 256 KB copies).
    rope_cos_f: Vec<f32>,
    rope_sin_f: Vec<f32>,
    rope_n_pos: usize,

    pub spm: Spm,
    pub qwen: Bpe,
}

impl Backbone {
    pub fn from_gguf(path: &Path, device: &Device) -> Result<Self> {
        use crate::quantized::gguf_file::Gguf;
        use crate::quantized::gguf_metadata::GgufMetadata;

        let mmap = crate::quantized::gguf_file::mmap_gguf_file(path)
            .with_context(|| format!("mmap {}", path.display()))?;
        let mut cursor = std::io::Cursor::new(mmap.as_ref());
        let ct = gguf_file::Content::read(&mut cursor).context("parse GGUF")?;
        {
            let md0 = GgufMetadata::new(&ct.metadata);
            if md0.string("general.architecture")? != "minitts" {
                bail!("{}: not a NeuTTS Mini backbone", path.display());
            }
        }
        let has_loop_a = ct.metadata.contains_key("minitts.loop.a");
        let has_loop_emb = ct.tensor_infos.contains_key("loop_emb");
        let mut gg = Gguf::new(ct, cursor, device.clone(), DType::F32);
        let metag = gg.metadata().clone();
        let md = GgufMetadata::new(&metag);

        let hp = HParams {
            tok_vocab: md.usize("minitts.tok_vocab")? as _,
            xdim: md.usize("minitts.xdim")? as _,
            d: md.usize("minitts.d")? as _,
            layers: md.usize("minitts.layers")? as _,
            heads: md.usize("minitts.heads")? as _,
            ffn: md.usize("minitts.ffn")? as _,
            head_depth: md.usize("minitts.head_depth")? as _,
            head_width: md.usize("minitts.head_width")? as _,
            z_dim: md.usize("minitts.z_dim")? as _,
            table: md.usize("minitts.table_size")? as _,
            lang0: md.u32("minitts.ids.lang0")? as i32,
            text_unit: md.u32("minitts.ids.text_unit")? as i32,
            timestamps: md.u32("minitts.ids.timestamps")? as i32,
            ev0: md.u32("minitts.ids.ev0")? as i32,
            n_ipa: md.opt_u32("minitts.ids.n_ipa").map(|v| v as i32).unwrap_or(0),
        };
        if (hp.ev0 + NE as i32 + hp.n_ipa) as usize != hp.table {
            bail!("unexpected table layout: ev0 {} + NE + n_ipa != table {}", hp.ev0, hp.table);
        }
        let languages = super::tokenizer::meta_str_array(&metag, "minitts.languages")?;
        let frames_scale = md.f32("minitts.frames.scale")?;

        let settings = Settings {
            steps: md.usize("minitts.settings.steps")? as _,
            temp: meta_f64(&metag, "minitts.settings.temp")?,
            text: meta_f64(&metag, "minitts.settings.text")?,
            voice: meta_f64(&metag, "minitts.settings.voice")?,
            ref_gap: meta_bool(&metag, "minitts.settings.ref_gap")?,
            dur_floor: md.opt_u32("minitts.settings.dur_floor").map(|v| v as i32).unwrap_or(0),
            event_temp: meta_f64(&metag, "minitts.settings.event_temp")?,
            max_frames_cap: md.usize("minitts.settings.max_frames_cap")? as _,
            r50: super::tokenizer::meta_f64_array(&metag, "minitts.settings.r50")?,
        };
        if settings.r50.len() != languages.len() {
            bail!("settings.r50 doesn't match languages");
        }

        // q8_0 weights load as Q8Linear (ggml-exact activation quantization,
        // dequantized f32 weights — see q8.rs). Loaded before the `t` closure
        // so the two mutable borrows of `gg` don't overlap.
        let mut q: std::collections::HashMap<String, Q8Linear> =
            std::collections::HashMap::new();
        for i in 0..hp.layers {
            for w in ["qkv", "o", "w1", "w2"] {
                let n = format!("blocks.{i}.{w}.weight");
                q.insert(n.clone(), qlinear(&mut gg, &n, device)?);
            }
        }
        for i in 0..4 {
            for w in ["ada.1", "mlp.0", "mlp.2"] {
                let n = format!("head.blocks.{i}.{w}.weight");
                q.insert(n.clone(), qlinear(&mut gg, &n, device)?);
            }
        }
        q.insert(
            "head.fada.1.weight".to_string(),
            qlinear(&mut gg, "head.fada.1.weight", device)?,
        );
        let mut t = |name: &str| -> Result<Tensor> {
            gg.dequant_tensor(name).with_context(|| format!("tensor {name}"))
        };

        let mut blocks = Vec::with_capacity(hp.layers);
        for i in 0..hp.layers {
            blocks.push(Block {
                ln1: LayerNorm::new(
                    t(&format!("blocks.{i}.ln1.weight"))?,
                    t(&format!("blocks.{i}.ln1.bias"))?,
                    1e-5,
                ),
                qkv: q.remove(&format!("blocks.{i}.qkv.weight")).expect("preloaded"),
                o: q.remove(&format!("blocks.{i}.o.weight")).expect("preloaded"),
                ln2: LayerNorm::new(
                    t(&format!("blocks.{i}.ln2.weight"))?,
                    t(&format!("blocks.{i}.ln2.bias"))?,
                    1e-5,
                ),
                w1: q.remove(&format!("blocks.{i}.w1.weight")).expect("preloaded"),
                w2: q.remove(&format!("blocks.{i}.w2.weight")).expect("preloaded"),
            });
        }

        // Loop schedule. This checkpoint uses range mode: layers [a, b) are
        // replayed `use` times with a per-pass residual gate.
        let mut schedule = Vec::new();
        let mut loop_gate = Vec::new();
        let mut loop_emb = None;
        if has_loop_a {
            let a = md.usize("minitts.loop.a")? as i32;
            let b = md.usize("minitts.loop.b")? as i32;
            let n = md.usize("minitts.loop.n")? as i32;
            let use_ = md.usize("minitts.loop.use")? as i32;
            let mode = md.string("minitts.loop.mode")?;
            if mode != "range" {
                bail!("only loop.mode=range is supported, got {mode}");
            }
            for i in 0..b {
                schedule.push(BlockApp { block: i as usize, pass: -1 });
            }
            for p in 0..use_ {
                for i in a..b {
                    schedule.push(BlockApp { block: i as usize, pass: p });
                }
            }
            for i in b..hp.layers as i32 {
                schedule.push(BlockApp { block: i as usize, pass: -1 });
            }
            let lg = t("loop_gate")?.flatten_all()?.to_vec1::<f32>()?;
            if lg.len() != n as usize {
                bail!("loop_gate doesn't fit the loop");
            }
            loop_gate = lg;
            if has_loop_emb {
                loop_emb = Some(t("loop_emb")?);
            }
        } else {
            for i in 0..hp.layers {
                schedule.push(BlockApp { block: i, pass: -1 });
            }
        }

        if std::env::var_os("CRANE_NEUTTS_DUMP").is_some() {
            eprint!("DUMP schedule:");
            for app in &schedule {
                eprint!(" ({},{})", app.block, app.pass);
            }
            eprintln!();
            eprint!("DUMP loop_gate:");
            for g in &loop_gate {
                eprint!(" {g:.6}");
            }
            eprintln!();
        }
        let post_tag = md.opt_string("minitts.post.tag").unwrap_or_default();
        let (post_a, post_b) = if post_tag.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            (
                super::tokenizer::meta_f64_array(&metag, "minitts.post.a")?
                    .into_iter()
                    .map(|v| v as f32)
                    .collect(),
                super::tokenizer::meta_f64_array(&metag, "minitts.post.b")?
                    .into_iter()
                    .map(|v| v as f32)
                    .collect(),
            )
        };

        let spm = Spm::load(&metag, "minitts.spm.")?;
        let qwen = Bpe::load(&metag, "minitts.qwen.")?;

        let bos = t("bos")?;
        let bos_host = bos.flatten_all()?.to_vec1::<f32>()?;

        // RoPE tables (base 10000, split-half rotation).
        let dh = hp.d / hp.heads;
        let half = dh / 2;
        let rope_n_pos = 4096usize;
        let mut inv = Vec::with_capacity(half);
        for i in 0..half {
            let e = (2 * i) as f32 / dh as f32;
            inv.push(1.0f32 / 10000.0f32.powf(e));
        }
        let pos = Tensor::arange(0i64, rope_n_pos as i64, device)?.to_dtype(DType::F32)?;
        let inv_t = Tensor::from_vec(inv, (1, half), device)?;
        let ang = pos.reshape((rope_n_pos, 1))?.broadcast_mul(&inv_t)?;
        let rope_cos = ang.cos()?.contiguous()?;
        let rope_sin = ang.sin()?.contiguous()?;
        let rope_cos_f = rope_cos.flatten_all()?.to_vec1::<f32>()?;
        let rope_sin_f = rope_sin.flatten_all()?.to_vec1::<f32>()?;

        let head = FlowHead::new(device, settings.steps, hp.head_width, &mut |n| t(n), &mut q)?;
        let emb = t("emb.weight")?;
        let inp = t("inp.weight")?;
        let zproj = t("zproj.weight")?;
        let is_cpu = matches!(device, Device::Cpu);
        let emb_f = if is_cpu { emb.flatten_all()?.to_vec1::<f32>()? } else { Vec::new() };
        let inp_f = if is_cpu { inp.flatten_all()?.to_vec1::<f32>()? } else { Vec::new() };
        let zproj_f = if is_cpu { zproj.flatten_all()?.to_vec1::<f32>()? } else { Vec::new() };
        let loop_emb_f = if is_cpu {
            match &loop_emb {
                Some(le) => le.flatten_all()?.to_vec1::<f32>()?,
                None => Vec::new(),
            }
        } else {
            Vec::new()
        };

        Ok(Self {
            hp,
            settings,
            languages,
            device: device.clone(),
            frames_scale,
            emb,
            inp,
            bos,
            bos_host,
            emb_f,
            inp_f,
            zproj_f,
            loop_emb_f,
            ln: LayerNorm::new(t("ln.weight")?, t("ln.bias")?, 1e-5),
            zproj,
            ev_w: t("ev.weight")?,
            ev_b: t("ev.bias")?,
            blocks,
            schedule,
            loop_gate,
            loop_emb,
            post_tag,
            post_a,
            post_b,
            fr_mean: t("frames.mean")?,
            fr_down_t: t("frames.down_t")?,
            fr_up_t: t("frames.up_t")?,
            head,
            rope_cos,
            rope_sin,
            rope_cos_f,
            rope_sin_f,
            rope_n_pos,
            spm,
            qwen,
        })
    }



    pub fn lang_index(&self, iso: &str) -> i32 {
        self.languages
            .iter()
            .position(|l| l == iso)
            .map(|i| i as i32)
            .unwrap_or(-1)
    }

    /// `FlowHead::logits`: event logits for one guide/context embedding.
    pub fn event_logits(&self, z: &Tensor) -> Result<Tensor> {
        Ok(z.matmul(&self.ev_w.t()?)?.broadcast_add(&self.ev_b)?)
    }

    /// Apply RoPE (split-half) to a `[n, heads, dh]` tensor at positions `pos`
    /// (U32).
    pub fn rope(&self, x: &Tensor, pos: &Tensor) -> Result<Tensor> {
        let dh = x.dim(2)?;
        let half = dh / 2;
        #[cfg(feature = "cuda")]
        if x.device().is_cuda() && x.dtype() == DType::F32 && pos.dtype() == DType::U32 {
            // Fused single-launch kernel; bit-identical to the chain below.
            return Ok(super::cukern::rope_split_half(x, &self.rope_cos, &self.rope_sin, pos)?);
        }
        let c = self.rope_cos.index_select(pos, 0)?.unsqueeze(1)?; // [n, 1, half]
        let s = self.rope_sin.index_select(pos, 0)?.unsqueeze(1)?;
        let x1 = x.narrow(2, 0, half)?;
        let x2 = x.narrow(2, half, half)?;
        let o1 = x1.broadcast_mul(&c)?.broadcast_sub(&x2.broadcast_mul(&s)?)?;
        let o2 = x1.broadcast_mul(&s)?.broadcast_add(&x2.broadcast_mul(&c)?)?;
        Ok(Tensor::cat(&[&o1, &o2], 2)?)
    }

    /// Flat CPU replacement for [`build_input`]: fills `out` (`[n, d]`) and
    /// `pos` (`[n]`) directly from the cached host weights. Same arithmetic
    /// as the candle chain (`emb + inp·f16(frames) + badd`), bit-for-bit
    /// (`inp` uses the `gemm` crate kernel candle calls).
    pub(crate) fn build_input_flat(
        &self,
        n_past: usize,
        ids: &[i32],
        frames: &[f32],
        out: &mut [f32],
        pos: &mut [u32],
    ) -> Result<()> {
        let n = ids.len();
        let d = self.hp.d;
        let xdim = self.hp.xdim;
        debug_assert_eq!(out.len(), n * d);
        debug_assert_eq!(pos.len(), n);
        debug_assert_eq!(frames.len(), n * xdim);
        if self.emb_f.is_empty() {
            bail!("build_input_flat requires CPU host weights");
        }
        // Round the frame inputs through f16, like the reference's append.
        let mut fr = frames.to_vec();
        super::exec::f16rt_rows(&mut fr);
        let mut tmp = vec![0f32; n * d];
        super::exec::gemm_f32_nt(&fr, n, xdim, &self.inp_f, d, &mut tmp, false);
        for i in 0..n {
            let id = ids[i];
            let idx = if id >= 0 { id as usize } else { 0 };
            let erow = &self.emb_f[idx * d..(idx + 1) * d];
            let trow = &tmp[i * d..(i + 1) * d];
            let orow = &mut out[i * d..(i + 1) * d];
            if id == BOS_IN {
                for j in 0..d {
                    orow[j] = (erow[j] + trow[j]) + self.bos_host[j];
                }
            } else {
                for j in 0..d {
                    orow[j] = erow[j] + trow[j];
                }
            }
            pos[i] = (n_past + i) as u32;
        }
        Ok(())
    }

    /// x (512-d voice frames) → model latents (xdim-d).
    pub fn x_of_y(&self, y: &[f32], n: usize) -> Result<Vec<f32>> {
        let y = Tensor::from_slice(y, (n, 512), &self.device)?;
        let c = y.broadcast_sub(&self.fr_mean)?;
        let x = c.matmul(&self.fr_down_t.t()?)?;
        let x = (x / (self.frames_scale as f64))?;
        Ok(x.flatten_all()?.to_vec1::<f32>()?)
    }

    /// Model latents → x (512-d voice frames).
    pub fn y_of_x(&self, x: &[f32], n: usize) -> Result<Vec<f32>> {
        let x = Tensor::from_slice(x, (n, self.hp.xdim), &self.device)?;
        let s = (x * (self.frames_scale as f64))?;
        let y = s.matmul(&self.fr_up_t.t()?)?;
        let y = y.broadcast_add(&self.fr_mean)?;
        Ok(y.flatten_all()?.to_vec1::<f32>()?)
    }

    /// `Generator::output_y`: latents → 512-d voice frames + the `affH`
    /// output rescale.
    pub fn output_y(&self, x: &[f32], n: usize) -> Result<Vec<f32>> {
        let y = self.y_of_x(x, n)?;
        if self.post_tag.is_empty() {
            return Ok(y);
        }
        // dx = a * xp + b - xp in latent space, pushed back through up_t.
        let xs = {
            let yt = Tensor::from_slice(&y, (n, 512), &self.device)?;
            let c = yt.broadcast_sub(&self.fr_mean)?;
            c.matmul(&self.fr_down_t.t()?)?.flatten_all()?.to_vec1::<f32>()?
        };
        let mut dx = vec![0f32; n * self.hp.xdim];
        for r in 0..n {
            for k in 0..self.hp.xdim {
                let xp = xs[r * self.hp.xdim + k];
                dx[r * self.hp.xdim + k] = self.post_a[k] * xp + self.post_b[k] - xp;
            }
        }
        let dxt = Tensor::from_slice(&dx, (n, self.hp.xdim), &self.device)?;
        let up = dxt.matmul(&self.fr_up_t.t()?)?;
        let yt = Tensor::from_slice(&y, (n, 512), &self.device)?;
        let out = yt.broadcast_add(&up)?;
        Ok(out.flatten_all()?.to_vec1::<f32>()?)
    }
}

/// The denoiser's per-step time embeddings (`Model::compute_time_emb`):
/// `[steps, head_width]`.
pub(crate) fn compute_time_emb_table(
    device: &Device,
    s_steps: usize,
    w: usize,
    load: &mut impl FnMut(&str) -> Result<Tensor>,
) -> Result<Tensor> {
    let freq = load("head.times.0.freq")?.flatten_all()?.to_vec1::<f32>()?;
    let nf = freq.len();
    let w0 = load("head.times.0.mlp.0.weight")?; // [W, 2nf]
    let b0 = load("head.times.0.mlp.0.bias")?;
    let w2 = load("head.times.0.mlp.2.weight")?; // [W, W]
    let b2 = load("head.times.0.mlp.2.bias")?;
    let alpha = load("head.times.0.mlp.3.alpha")?;
    let mut ts: Vec<f32> = Vec::with_capacity(s_steps * 2 * nf);
    for s in 0..s_steps {
        let tt = (s as f64 / s_steps as f64) as f32;
        for j in 0..nf {
            let a = tt * freq[j];
            ts.push(a.cos());
        }
        for j in 0..nf {
            let a = tt * freq[j];
            ts.push(a.sin());
        }
    }
    let inp = Tensor::from_slice(&ts, (s_steps, 2 * nf), device)?;
    let h1 = inp.matmul(&w0.t()?)?.broadcast_add(&b0)?.silu()?; // [S, W]
    let h2 = h1.matmul(&w2.t()?)?.broadcast_add(&b2)?;
    let mean = h2.mean_keepdim(D::Minus1)?;
    let diff = h2.broadcast_sub(&mean)?;
    let var = diff.broadcast_mul(&diff)?.mean_keepdim(D::Minus1)?;
    // unbiased variance: var * W / (W - 1)
    let var_u = (var * (w as f64 / (w as f64 - 1.0)))?;
    let den = (var_u + 1e-5)?.sqrt()?;
    let out = (h2.broadcast_mul(&alpha)?).broadcast_div(&den)?;
    Ok(out.contiguous()?)
}

/// Layer norm as `ggml_norm`: (x - mean) / sqrt(var + eps) * w + b, biased var.
pub fn layernorm(x: &Tensor, w: &Tensor, b: &Tensor, eps: f64) -> Result<Tensor> {
    let mean = x.mean_keepdim(D::Minus1)?;
    let diff = x.broadcast_sub(&mean)?;
    let var = diff.broadcast_mul(&diff)?.mean_keepdim(D::Minus1)?;
    let rstd = (var + eps)?.powf(-0.5)?;
    let y = diff.broadcast_mul(&rstd)?;
    Ok(y.broadcast_mul(w)?.broadcast_add(b)?)
}

/// RMS norm as `ggml_rms_norm`: x * rsqrt(mean(x²) + eps) * w.
pub fn rmsnorm(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let sq = x.broadcast_mul(x)?;
    let mean = sq.mean_keepdim(D::Minus1)?;
    let rstd = (mean + eps)?.powf(-0.5)?;
    Ok(x.broadcast_mul(&rstd)?.broadcast_mul(w)?)
}

/// The reference's fast tanh-GELU (quantized models use the sigmoid form):
/// `v / (1 + exp(-2 * beta * (v + kappa v³)))`.
pub(crate) fn gelu_fast(x: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if x.device().is_cuda() && x.dtype() == DType::F32 {
        // Fused single-launch kernel; bit-identical to the chain below.
        return Ok(super::cukern::gelu_fast(x)?);
    }
    const BETA: f64 = 1.41421356237309504880f64 * 1.12837916709551257390f64 * 0.5;
    const KAPPA: f64 = 0.044715;
    let cube = x.broadcast_mul(x)?.broadcast_mul(x)?;
    let inner = (x.broadcast_add(&(cube * KAPPA)?)? * BETA)?;
    let e = (inner * -2.0)?.exp()?;
    let den = (e + 1.0)?;
    Ok(x.broadcast_div(&den)?)
}

/// Numerically-stable softmax over the last dimension.
pub(crate) fn softmax_last(x: &Tensor) -> Result<Tensor> {
    let max = x.max_keepdim(D::Minus1)?;
    let e = x.broadcast_sub(&max)?.exp()?;
    let sum = e.sum_keepdim(D::Minus1)?;
    Ok(e.broadcast_div(&sum)?)
}

// NOTE: the q8_0 activation round-trip that used to live here (`q8_act` +
// `CRANE_NEUTTS_F32_ACT`) is gone: every q8_0 weight now goes through candle's
// `QMatMul`/`LinearLayer` (the same path the other GGUF models use), which
// quantizes the activation per row and runs an integer q8_0 dot product on CPU
// (matching ggml's `vec_dot_type = Q8_0` scheme) and dequantizes to f16 for
// tensor-core gemm on CUDA. No manual activation quantization is needed.

/// Env-gated stage accumulators for `CRANE_NEUTTS_PROF`: where a
/// [`forward_pair`] call spends its time — quantized matmuls, the attention
/// chain (narrow/scatter/attend/cat), or everything else (norms, rope, f16
/// round trips, gating, build_input).
pub static ST_GEMV_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ST_ATTN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ST_OTHER_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ST_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static STAGES_PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// `CRANE_NEUTTS_FUSED_ATTN=0` disables the fused CPU attention (default on,
/// x86_64+AVX2 only — the kernel replicates candle's AVX2 `vec_sum` order).
static FUSED_ATTN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn fused_attn_enabled() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        *FUSED_ATTN.get_or_init(|| {
            if std::env::var("CRANE_NEUTTS_FUSED_ATTN").as_deref() == Ok("0") {
                return false;
            }
            std::arch::is_x86_feature_detected!("avx2")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// One branch's attention for a segment: the fused CPU kernel when enabled
/// (reads the KV cache storages in place, no narrow/permute/contiguous
/// copies), else the candle op chain.
#[allow(clippy::too_many_arguments)]
fn branch_attn(
    device: &Device,
    q_r: &Tensor,
    q_row0: usize,
    n: usize,
    br: &Branch,
    layer: usize,
    n_kv: usize,
    scale: f64,
    mask: &Tensor,
    bb: &Backbone,
    heads: usize,
    dh: usize,
    d: usize,
) -> Result<Tensor> {
    #[cfg(target_arch = "x86_64")]
    // Use the fused kernel for prefill as well as decode: it reads the raw
    // caches directly (no narrow/permute/contiguous/scatter Tensor chain) and
    // is parallel over (head, query row) items. Bit-identical to the candle
    // chain (unit-tested in `attn`), so alignment is preserved.
    if fused_attn_enabled() && matches!(device, Device::Cpu) && br.raw {
        // Fused kernel straight onto the raw caches; `n_past = n_kv - n`
        // (build_input: n_kv = past + n).
        crate::cpu_f32_slice!(_q_g, _q_l, q_flat, q_r);
        let mut out = vec![0.0f32; n * d];
        super::attn::fused_attn(
            q_flat,
            q_row0,
            n,
            &br.k_raw[layer],
            &br.v_raw[layer],
            heads,
            dh,
            br.cap,
            n_kv,
            n_kv - n,
            scale as f32,
            &mut out,
        );
        let t = Tensor::from_slice(&out, (n, d), device)?;
        return Ok(t);
    }
    let q = q_r
        .narrow(0, q_row0, n)?
        .permute((1, 0, 2))?
        .contiguous()?;
    attend_one(br, layer, &q, mask, n_kv, scale, bb, device)
}

pub fn stages_reset() {
    use std::sync::atomic::Ordering::Relaxed;
    ST_GEMV_NS.store(0, Relaxed);
    ST_ATTN_NS.store(0, Relaxed);
    ST_OTHER_NS.store(0, Relaxed);
    ST_CALLS.store(0, Relaxed);
}

pub fn stages_print(tag: &str) {
    use std::sync::atomic::Ordering::Relaxed;
    let g = ST_GEMV_NS.load(Relaxed) as f64 / 1e6;
    let a = ST_ATTN_NS.load(Relaxed) as f64 / 1e6;
    let o = ST_OTHER_NS.load(Relaxed) as f64 / 1e6;
    let n = ST_CALLS.load(Relaxed).max(1);
    eprintln!(
        "neutts_mini stages [{tag}]: gemv {g:.1} ms, attn {a:.1} ms, other {o:.1} ms ({n} calls)"
    );
}

/// One KV-cached branch of the backbone (the reference's `minitts::Branch`).
///
/// K and V are stored position-major as `[cap, heads, dh]`; new columns are
/// written in place with `scatter_set`.
pub struct Branch {
    /// One K/V cache **per schedule app** (the reference keeps `k_[l]`/`v_[l]`
    /// per app — revisited blocks must not see each other's K/V). K is stored
    /// `[heads, dh, cap]`, V `[heads, cap, dh]`, both fully contiguous so the
    /// CUDA matmul path accepts them; attention masks columns ≥ n_kv instead
    /// of slicing.
    k: Vec<Tensor>,
    v: Vec<Tensor>,
    /// CPU raw caches (per app): K `[H*dh*cap]` laid out `[H, dh, cap]`,
    /// V `[H*cap*dh]` laid out `[H, cap, dh]`. The decode executor writes
    /// these with plain copies and the fused attention kernel reads them
    /// directly — the candle scatter chain (`from_slice` + permute/contiguous
    /// + idx builds + `scatter_set`) measured ~35-37 µs/branch against ~1-2 µs
    /// here. Prefill-sized segments (n > 4) also write the Tensor caches,
    /// which the candle attention chain reads; decode-only writes touch the
    /// raw caches, and the next sentence builds fresh Branches, so the two
    /// never desynchronise within a generation.
    k_raw: Vec<Vec<f32>>,
    v_raw: Vec<Vec<f32>>,
    raw: bool,
    pub cap: usize,
    pub n_past: usize,
    d: usize,
    heads: usize,
    dh: usize,
}

impl Branch {
    pub fn new(device: &Device, d: usize, heads: usize, cap: usize, na: usize) -> Result<Self> {
        let dh = d / heads;
        let cap = (cap.max(256) + 63) / 64 * 64;
        let mut k = Vec::with_capacity(na);
        for _ in 0..na {
            k.push(Tensor::zeros((heads, dh, cap), DType::F32, device)?);
        }
        let mut v = Vec::with_capacity(na);
        for _ in 0..na {
            v.push(Tensor::zeros((heads, cap, dh), DType::F32, device)?);
        }
        let raw = matches!(device, Device::Cpu);
        let (mut k_raw, mut v_raw) = (Vec::with_capacity(na), Vec::with_capacity(na));
        if raw {
            for _ in 0..na {
                k_raw.push(vec![0.0f32; heads * dh * cap]);
                v_raw.push(vec![0.0f32; heads * cap * dh]);
            }
        }
        Ok(Self {
            k,
            v,
            k_raw,
            v_raw,
            raw,
            cap,
            n_past: 0,
            d,
            heads,
            dh,
        })
    }

    pub fn reset(&mut self) {
        self.n_past = 0;
    }

    /// Share the first `n` cached positions of `src` (the c-branch prompt
    /// prefix is identical to the v-branch prompt head). Copies raw CPU
    /// caches; Tensor caches are copied too when present so the fallback
    /// candle attention path stays consistent.
    pub(crate) fn share_prefix_from(&mut self, src: &Branch, n: usize) -> Result<()> {
        if self.raw && src.raw {
            let (heads, dh, cap) = (self.heads, self.dh, self.cap);
            for l in 0..self.k_raw.len() {
                for h in 0..heads {
                    for dd in 0..dh {
                        let s = h * dh * cap + dd * cap;
                        self.k_raw[l][s..s + n].copy_from_slice(&src.k_raw[l][s..s + n]);
                    }
                    let s = h * cap * dh;
                    self.v_raw[l][s..s + n * dh].copy_from_slice(&src.v_raw[l][s..s + n * dh]);
                }
            }
        }
        if !matches!(self.k[0].device(), Device::Cpu) || !self.raw {
            // Non-raw devices keep only the Tensor caches; copy the same
            // column prefix for each app.
            for l in 0..self.k.len() {
                let k_src = src.k[l].narrow(2, 0, n)?.contiguous()?;
                let v_src = src.v[l].narrow(1, 0, n)?.contiguous()?;
                // scatter_set with position indices 0..n
                let (heads, dh) = (self.heads, self.dh);
                let mut idxk = vec![0u32; heads * dh * n];
                for i in 0..n {
                    for j in 0..heads * dh {
                        idxk[j * n + i] = i as u32;
                    }
                }
                let idxk = Tensor::from_vec(idxk, (heads, dh, n), &self.k[l].device())?;
                // source layout is [H, dh, n]; scatter expects that shape
                self.k[l].scatter_set(&idxk, &k_src, 2)?;
                let mut idxv = vec![0u32; heads * n * dh];
                for h in 0..heads {
                    for i in 0..n {
                        for dd in 0..dh {
                            idxv[h * n * dh + i * dh + dd] = i as u32;
                        }
                    }
                }
                let idxv = Tensor::from_vec(idxv, (heads, n, dh), &self.k[l].device())?;
                self.v[l].scatter_set(&idxv, &v_src, 1)?;
            }
        }
        self.n_past = n;
        Ok(())
    }

    fn ensure(&mut self, need: usize) -> Result<()> {
        if need <= self.cap {
            return Ok(());
        }
        let device = self.k[0].device().clone();
        let mut cap = self.cap;
        while cap < need {
            cap += cap / 2;
        }
        cap = (cap + 63) / 64 * 64;
        let grow = cap - self.cap;
        if self.raw {
            let (heads, dh, old_cap) = (self.heads, self.dh, self.cap);
            for l in 0..self.k_raw.len() {
                let mut nk = vec![0.0f32; heads * dh * cap];
                for hd in 0..heads * dh {
                    let s = &self.k_raw[l][hd * old_cap..(hd + 1) * old_cap];
                    let d = &mut nk[hd * cap..hd * cap + old_cap];
                    d.copy_from_slice(s);
                }
                self.k_raw[l] = nk;
                let mut nv = vec![0.0f32; heads * cap * dh];
                for h in 0..heads {
                    let s = &self.v_raw[l][h * old_cap * dh..h * old_cap * dh + old_cap * dh];
                    let d = &mut nv[h * cap * dh..h * cap * dh + old_cap * dh];
                    d.copy_from_slice(s);
                }
                self.v_raw[l] = nv;
            }
            self.cap = cap;
            return Ok(());
        }
        for l in 0..self.k.len() {
            let zk = Tensor::zeros((self.heads, self.dh, grow), DType::F32, &device)?;
            let zv = Tensor::zeros((self.heads, grow, self.dh), DType::F32, &device)?;
            let nk = Tensor::cat(&[&self.k[l], &zk], 2)?;
            let nv = Tensor::cat(&[&self.v[l], &zv], 1)?;
            self.k[l] = nk;
            self.v[l] = nv;
        }
        self.cap = cap;
        Ok(())
    }

    /// Run one segment through the whole schedule and return the readout `z`
    /// (`[z_dim]`) for its last position.
    ///
    /// `ids` carries model ids (≥ 0), [`FRAME_IN`] (-1) and [`BOS_IN`] (-2);
    /// `frames` is `[n * xdim]` (zeros except at [`FRAME_IN`] rows).
    pub fn forward(&mut self, bb: &Backbone, ids: &[i32], frames: &[f32]) -> Result<Tensor> {
        // Single-branch pass through the same stacked machinery as
        // `forward_pair` (no voice branch): refit/pause/bench use this.
        // Routing through `forward_pair` keeps the cache writes in one place
        // — the raw caches (read by the fused decode attention) and the
        // Tensor caches (read by the candle prefill attention) stay
        // consistent; a separate inline path would silently write only one
        // of them.
        let (z, _) = forward_pair(bb, self, None, ids, frames, None, None)?;
        Ok(z)
    }
}

/// Run one segment through the whole schedule on TWO branches at once (the
/// c-branch and the voice branch), returning both readouts.
///
/// The two branches share every weight but keep separate KV caches, so the
/// linear layers run on the stacked activations `[m_c + m_v, ·]` — one pass
/// over the weights instead of two. The decode step is weight-traffic bound
/// (~35 MB/step/branch), so this halves gemv traffic and halves the number
/// of pool-dispatched matmuls (measured: dropping the v branch entirely cut
/// steps 3.26 → 1.48 ms). Per-row ops (ln/gelu/rope/matvec) are row-wise, so
/// stacking changes nothing numerically on CPU — the q8_0 dot products are
/// per-(row, column) and stream-level alignment is preserved (verified).
///
/// `ids_v`/`frames_v` are `Some` when the voice branch runs; the two
/// segments may have different lengths (prefill: c = head+voice, v = head).
/// ggml-style decode-step executor: the [`forward_pair`] schedule loop over
/// preallocated flat-f32 workspace buffers, with every elementwise kernel
/// replicated bit-for-bit from its candle chain ([`super::exec`] — each has
/// a unit test) and the q8_0 matmuls on the spin pool
/// ([`super::q8pool::matmul_packed`], also bit-identical).
///
/// Why: the candle op chain pays ~1-3 µs of per-op overhead (allocation,
/// layout bookkeeping, storage locks) plus ~15 µs/call barrier-pool dispatch
/// inside `k_quants` — measured at ~0.6 ms/step of pure dispatch across the
/// ~360 ops of a decode step. The official ggml engine runs the same
/// schedule in ~0.6 ms/step *total* by executing whole graphs over
/// preallocated buffers. This executor is that structure for the decode step
/// (v1 scope: m_c = m_v = 1, both branches; build_input, the KV scatter and
/// the f32 zproj readout stay on candle ops).
///
/// Alignment: every replaced op is unit-tested bit-identical, so the
/// reference-engine stream alignment is preserved by construction (verified
/// end-to-end on en 'The'/fox afterwards).
pub fn decode_step_exec(
    bb: &Backbone,
    c: &mut Branch,
    v: &mut Branch,
    ids: &[i32],
    frames: &[f32],
    ws: &mut super::exec::ExecWs,
) -> Result<(Tensor, Tensor)> {
    use super::exec::{self, ExecWs};
    use std::sync::atomic::Ordering::Relaxed;
    let prof = STAGES_PROF.get_or_init(|| std::env::var_os("CRANE_NEUTTS_PROF").is_some());
    let t_all = std::time::Instant::now();
    let mut g_ns: u128 = 0;
    let mut a_ns: u128 = 0;
    let _ = ws.max_m;
    let device = &bb.device;
    let d = bb.hp.d;
    let heads = bb.hp.heads;
    let dh = d / heads;
    let ffn = bb.hp.ffn;
    let scale = 1.0f64 / (dh as f64).sqrt();
    let m_c = ids.len();
    let m_v = m_c; // decode feeds the same segment to both branches
    let m = m_c + m_v;
    debug_assert!(m <= ws.max_m);

    c.ensure(c.n_past + m_c)?;
    v.ensure(v.n_past + m_v)?;
    let n_kv_c = c.n_past + m_c;
    let n_kv_v = v.n_past + m_v;
    let mut pos = vec![0u32; m];
    bb.build_input_flat(
        c.n_past,
        ids,
        frames,
        &mut ws.x[..m_c * d],
        &mut pos[..m_c],
    )?;
    bb.build_input_flat(
        v.n_past,
        ids,
        frames,
        &mut ws.x[m_c * d..m * d],
        &mut pos[m_c..m],
    )?;

    // RoPE tables: flat caches built at load time (no per-step copies).
    let cos = bb.rope_cos_f.as_slice();
    let sin = bb.rope_sin_f.as_slice();

    let apps = &bb.schedule;
    let na = apps.len();

    for (l, app) in apps.iter().enumerate() {
        let t_pre0 = std::time::Instant::now();
        let p = app.pass;
        if p >= 0 && (l == 0 || apps[l - 1].pass != p) {
            // Pass entry: remember x, add the loop embedding, remember u.
            ws.x0[..m * d].copy_from_slice(&ws.x[..m * d]);
            if !bb.loop_emb_f.is_empty() {
                let ler = &bb.loop_emb_f[p as usize * d..(p as usize + 1) * d];
                for i in 0..m {
                    let row = &mut ws.x[i * d..(i + 1) * d];
                    for j in 0..d {
                        row[j] += ler[j];
                    }
                }
            }
            ws.u[..m * d].copy_from_slice(&ws.x[..m * d]);
        }
        let b = &bb.blocks[app.block];

        // ln1 → h (candle-nn's fused CPU layer_norm, replicated).
        crate::cpu_f32_slice!(_lg1, _ll1g, _ll1, b.ln1.weight());
        crate::cpu_f32_slice!(_bg1, _bl1g, _bl1, b.ln1.bias().expect("ln1 bias"));
        exec::ln_rows(
            &ws.x[..m * d],
            &mut ws.h[..m * d],
            m,
            d,
            _ll1,
            _bl1,
            b.ln1.eps() as f32,
        );

        // qkv → [m, 3d]; split q/k/v into contiguous [m, d] each.
        let tq = std::time::Instant::now();
        exec::q8_exec(&b.qkv, &ws.h[..m * d], m, d, &mut ws.qkv[..m * 3 * d], &mut ws.lhs)?;
        if *prof {
            g_ns += tq.elapsed().as_nanos();
        }
        for i in 0..m {
            ws.q_all[i * d..(i + 1) * d]
                .copy_from_slice(&ws.qkv[i * 3 * d..i * 3 * d + d]);
            ws.k_all[i * d..(i + 1) * d]
                .copy_from_slice(&ws.qkv[i * 3 * d + d..i * 3 * d + 2 * d]);
            ws.v_all[i * d..(i + 1) * d]
                .copy_from_slice(&ws.qkv[i * 3 * d + 2 * d..(i + 1) * 3 * d]);
        }

        // RoPE q/k; the reference stores K/V through f16.
        exec::rope_rows(
            &ws.q_all[..m * d],
            &mut ws.q_r[..m * d],
            m,
            heads,
            dh,
            &pos,
            &cos,
            &sin,
        );
        exec::rope_rows(
            &ws.k_all[..m * d],
            &mut ws.k_r[..m * d],
            m,
            heads,
            dh,
            &pos,
            &cos,
            &sin,
        );
        exec::f16rt_rows(&mut ws.k_r[..m * d]);
        exec::f16rt_rows(&mut ws.v_all[..m * d]);

        // Per-branch raw scatter + fused attention into the stacked `a`
        // (decode segments: plain copies onto the raw caches, no Tensors).
        let ta = std::time::Instant::now();
        {
            scatter_kv_raw(c, l, &ws.k_r[..m_c * d], &ws.v_all[..m_c * d], m_c, heads, dh);
            fused_attn_exec(bb, c, l, &ws.q_r, 0, m_c, n_kv_c, scale, d, &mut ws.a[..m_c * d])?;
        }
        {
            scatter_kv_raw(v, l, &ws.k_r[m_c * d..m * d], &ws.v_all[m_c * d..m * d], m_v, heads, dh);
            fused_attn_exec(bb, v, l, &ws.q_r, m_c, m_v, n_kv_v, scale, d, &mut ws.a[m_c * d..m * d])?;
        }
        if *prof {
            a_ns += ta.elapsed().as_nanos();
        }

        // o → residual.
        let to = std::time::Instant::now();
        exec::q8_exec(&b.o, &ws.a[..m * d], m, d, &mut ws.o[..m * d], &mut ws.lhs)?;
        if *prof {
            g_ns += to.elapsed().as_nanos();
        }
        exec::add_rows(&mut ws.x[..m * d], &ws.o[..m * d]);

        // ln2 → w1 → gelu → w2 → residual.
        crate::cpu_f32_slice!(_lg2, _ll2g, _ll2, b.ln2.weight());
        crate::cpu_f32_slice!(_bg2, _bl2g, _bl2, b.ln2.bias().expect("ln2 bias"));
        exec::ln_rows(
            &ws.x[..m * d],
            &mut ws.h2[..m * d],
            m,
            d,
            _ll2,
            _bl2,
            b.ln2.eps() as f32,
        );
        let tw = std::time::Instant::now();
        exec::q8_exec(&b.w1, &ws.h2[..m * d], m, d, &mut ws.w1f[..m * ffn], &mut ws.lhs)?;
        if *prof {
            g_ns += tw.elapsed().as_nanos();
        }
        exec::gelu_fast_rows(&mut ws.w1f[..m * ffn]);
        let tw2 = std::time::Instant::now();
        exec::q8_exec(&b.w2, &ws.w1f[..m * ffn], m, ffn, &mut ws.w2o[..m * d], &mut ws.lhs)?;
        if *prof {
            g_ns += tw2.elapsed().as_nanos();
        }
        exec::add_rows(&mut ws.x[..m * d], &ws.w2o[..m * d]);

        // Pass-end gate: x = x0 + (x - u) * gate (f32 cast pinned
        // bit-identical to candle's f64-scalar mul by `gate_scalar_semantics`).
        if p >= 0 && (l + 1 == na || apps[l + 1].pass != p) {
            let gate = bb.loop_gate[p as usize];
            for i in 0..m * d {
                ws.x[i] = ws.x0[i] + (ws.x[i] - ws.u[i]) * (gate as f32);
            }
        }
    }

    // Readout: last row of each branch → ln → zproj (flat gemm, bit-identical
    // to the candle matmul).
    crate::cpu_f32_slice!(_lg, _llg, _ll, bb.ln.weight());
    crate::cpu_f32_slice!(_bg, _blg, _bl, bb.ln.bias().expect("ln bias"));
    let eps = bb.ln.eps() as f32;
    let z_dim = bb.zproj.dim(0)?;
    let mut lnbuf = vec![0.0f32; d];
    let mut zc_out = vec![0.0f32; z_dim];
    exec::ln_rows(&ws.x[(m_c - 1) * d..m_c * d], &mut lnbuf, 1, d, _ll, _bl, eps);
    exec::gemm_f32_nt(&lnbuf, 1, d, &bb.zproj_f, z_dim, &mut zc_out, false);
    let z_c = Tensor::from_slice(&zc_out, (1, z_dim), device)?;
    c.n_past += m_c;
    let mut lnbuf_v = vec![0.0f32; d];
    let mut zv_out = vec![0.0f32; z_dim];
    exec::ln_rows(&ws.x[(m - 1) * d..m * d], &mut lnbuf_v, 1, d, _ll, _bl, eps);
    exec::gemm_f32_nt(&lnbuf_v, 1, d, &bb.zproj_f, z_dim, &mut zv_out, false);
    let z_v = Tensor::from_slice(&zv_out, (1, z_dim), device)?;
    v.n_past += m_v;
    if *prof {
        ST_GEMV_NS.fetch_add(g_ns as u64, Relaxed);
        ST_ATTN_NS.fetch_add(a_ns as u64, Relaxed);
        ST_OTHER_NS.fetch_add(
            t_all.elapsed().as_nanos().saturating_sub(g_ns + a_ns) as u64,
            Relaxed,
        );
        ST_CALLS.fetch_add(1, Relaxed);
    }
    Ok((z_c, z_v))
}

/// Fused attention for one branch straight onto the cache storages, writing
/// into a caller-owned workspace slice (no per-call allocation).
fn fused_attn_exec(
    bb: &Backbone,
    br: &Branch,
    l: usize,
    q: &[f32],
    q_off: usize,
    n: usize,
    n_kv: usize,
    scale: f64,
    d: usize,
    out: &mut [f32],
) -> Result<()> {
    let heads = bb.hp.heads;
    let dh = bb.hp.d / heads;
    super::attn::fused_attn(
        q,
        q_off,
        n,
        &br.k_raw[l],
        &br.v_raw[l],
        heads,
        dh,
        br.cap,
        n_kv,
        n_kv - n,
        scale as f32,
        out,
    );
    Ok(())
}

/// ggml-style prefill-pair executor (CPU): the same stacked-branch schedule
/// as [`forward_pair`] and [`decode_step_exec`], but with the same flat-f32
/// workspace and fused kernels — no per-op candle dispatch, no per-op
/// Tensor allocation. Attention itself stays on the candle chain (the tiled
/// matmuls are the right shape at these sizes); the KV scatter writes the
/// raw caches the same way `scatter_kv` does.
///
/// Falls back to an error if the segment exceeds `ws.max_m` (callers check
/// this before dispatching).
pub fn forward_pair_exec(
    bb: &Backbone,
    c: &mut Branch,
    mut v: Option<&mut Branch>,
    ids_c: &[i32],
    frames_c: &[f32],
    ids_v: Option<&[i32]>,
    frames_v: Option<&[f32]>,
    extra_c_row: Option<usize>,
    ws: &mut super::exec::ExecWs,
) -> Result<(Tensor, Option<Tensor>, Option<Tensor>)> {
    use super::exec::{self, ExecWs};
    use std::sync::atomic::Ordering::Relaxed;
    let prof = STAGES_PROF.get_or_init(|| std::env::var_os("CRANE_NEUTTS_PROF").is_some());
    let t_all = std::time::Instant::now();
    let mut g_ns: u128 = 0;
    let mut a_ns: u128 = 0;
    let d = bb.hp.d;
    let heads = bb.hp.heads;
    let dh = d / heads;
    let ffn = bb.hp.ffn;
    let scale = 1.0f64 / (dh as f64).sqrt();
    let m_c = ids_c.len();
    if m_c == 0 {
        bail!("empty segment");
    }
    let has_v = v.is_some() && ids_v.is_some() && frames_v.is_some();
    let m_v = if has_v { ids_v.unwrap().len() } else { 0 };
    let m = m_c + m_v;
    if m > ws.max_m {
        bail!("prefill segment exceeds workspace");
    }
    c.ensure(c.n_past + m_c)?;
    let n_kv_c = c.n_past + m_c;
    let n_kv_vv;
    let mut pos = vec![0u32; m];
    bb.build_input_flat(
        c.n_past,
        ids_c,
        frames_c,
        &mut ws.x[..m_c * d],
        &mut pos[..m_c],
    )?;
    if has_v {
        let vb = v.as_mut().expect("voice ids without voice branch");
        vb.ensure(vb.n_past + m_v)?;
        n_kv_vv = vb.n_past + m_v;
        bb.build_input_flat(
            vb.n_past,
            ids_v.unwrap(),
            frames_v.unwrap(),
            &mut ws.x[m_c * d..m * d],
            &mut pos[m_c..m],
        )?;
    } else {
        n_kv_vv = 0;
    }

    let apps = &bb.schedule;
    let na = apps.len();
    let cos = bb.rope_cos_f.as_slice();
    let sin = bb.rope_sin_f.as_slice();

    for (l, app) in apps.iter().enumerate() {
        let p = app.pass;
        if p >= 0 && (l == 0 || apps[l - 1].pass != p) {
            ws.x0[..m * d].copy_from_slice(&ws.x[..m * d]);
            if !bb.loop_emb_f.is_empty() {
                let ler = &bb.loop_emb_f[p as usize * d..(p as usize + 1) * d];
                for i in 0..m {
                    let row = &mut ws.x[i * d..(i + 1) * d];
                    for j in 0..d {
                        row[j] += ler[j];
                    }
                }
            }
            ws.u[..m * d].copy_from_slice(&ws.x[..m * d]);
        }
        let b = &bb.blocks[app.block];

        // ln1 → flat.
        crate::cpu_f32_slice!(_lg1, _ll1g, _ll1, b.ln1.weight());
        crate::cpu_f32_slice!(_bg1, _bl1g, _bl1, b.ln1.bias().expect("ln1 bias"));
        exec::ln_rows(&ws.x[..m * d], &mut ws.h[..m * d], m, d, _ll1, _bl1, b.ln1.eps() as f32);

        // qkv → split.
        let tq = std::time::Instant::now();
        exec::q8_exec(&b.qkv, &ws.h[..m * d], m, d, &mut ws.qkv[..m * 3 * d], &mut ws.lhs)?;
        if *prof {
            g_ns += tq.elapsed().as_nanos();
        }
        for i in 0..m {
            ws.q_all[i * d..(i + 1) * d]
                .copy_from_slice(&ws.qkv[i * 3 * d..i * 3 * d + d]);
            ws.k_all[i * d..(i + 1) * d]
                .copy_from_slice(&ws.qkv[i * 3 * d + d..i * 3 * d + 2 * d]);
            ws.v_all[i * d..(i + 1) * d]
                .copy_from_slice(&ws.qkv[i * 3 * d + 2 * d..i * 3 * d + 3 * d]);
        }

        // RoPE + f16 round trip (flat).
        exec::rope_rows(&ws.q_all[..m * d], &mut ws.q_r[..m * d], m, heads, dh, &pos, &cos, &sin);
        exec::rope_rows(&ws.k_all[..m * d], &mut ws.k_r[..m * d], m, heads, dh, &pos, &cos, &sin);
        exec::f16rt_rows(&mut ws.k_r[..m * d]);
        exec::f16rt_rows(&mut ws.v_all[..m * d]);

        // Per-branch scatter + fused attention straight onto the raw caches
        // (no per-call Tensor construction, no candle scatter/attention chain).
        let ta = std::time::Instant::now();
        {
            scatter_kv_raw(
                c,
                l,
                &ws.k_r[..m_c * d],
                &ws.v_all[..m_c * d],
                m_c,
                heads,
                dh,
            );
            fused_attn_exec(bb, c, l, &ws.q_r, 0, m_c, n_kv_c, scale, d, &mut ws.a[..m_c * d])?;
        }
        if has_v {
            let vb = v.as_mut().expect("voice ids without voice branch");
            scatter_kv_raw(
                vb,
                l,
                &ws.k_r[m_c * d..m * d],
                &ws.v_all[m_c * d..m * d],
                m_v,
                heads,
                dh,
            );
            fused_attn_exec(
                bb,
                vb,
                l,
                &ws.q_r,
                m_c,
                m_v,
                n_kv_vv,
                scale,
                d,
                &mut ws.a[m_c * d..m * d],
            )?;
        }
        if *prof {
            a_ns += ta.elapsed().as_nanos();
        }

        // o → residual.
        let to = std::time::Instant::now();
        exec::q8_exec(&b.o, &ws.a[..m * d], m, d, &mut ws.o[..m * d], &mut ws.lhs)?;
        if *prof {
            g_ns += to.elapsed().as_nanos();
        }
        exec::add_rows(&mut ws.x[..m * d], &ws.o[..m * d]);

        // ln2 → w1 → gelu → w2 → residual (flat).
        crate::cpu_f32_slice!(_lg2, _ll2g, _ll2, b.ln2.weight());
        crate::cpu_f32_slice!(_bg2, _bl2g, _bl2, b.ln2.bias().expect("ln2 bias"));
        exec::ln_rows(&ws.x[..m * d], &mut ws.h2[..m * d], m, d, _ll2, _bl2, b.ln2.eps() as f32);
        let tw = std::time::Instant::now();
        exec::q8_exec(&b.w1, &ws.h2[..m * d], m, d, &mut ws.w1f[..m * ffn], &mut ws.lhs)?;
        if *prof {
            g_ns += tw.elapsed().as_nanos();
        }
        exec::gelu_fast_rows(&mut ws.w1f[..m * ffn]);
        let tw2 = std::time::Instant::now();
        exec::q8_exec(&b.w2, &ws.w1f[..m * ffn], m, ffn, &mut ws.w2o[..m * d], &mut ws.lhs)?;
        if *prof {
            g_ns += tw2.elapsed().as_nanos();
        }
        exec::add_rows(&mut ws.x[..m * d], &ws.w2o[..m * d]);

        // Pass-end gate.
        if p >= 0 && (l + 1 == na || apps[l + 1].pass != p) {
            let gate = bb.loop_gate[p as usize];
            for i in 0..m * d {
                ws.x[i] = ws.x0[i] + (ws.x[i] - ws.u[i]) * (gate as f32);
            }
        }
    }

    // Readout: last row of each branch → ln → zproj (candle unchanged).
    crate::cpu_f32_slice!(_lg, _llg, _ll, bb.ln.weight());
    crate::cpu_f32_slice!(_bg, _blg, _bl, bb.ln.bias().expect("ln bias"));
    let eps = bb.ln.eps() as f32;
    let z_dim = bb.zproj.dim(0)?;
    if m_c > 0 {
        let mut lnbuf = vec![0.0f32; d];
        let mut zc_out = vec![0.0f32; z_dim];
        exec::ln_rows(&ws.x[(m_c - 1) * d..m_c * d], &mut lnbuf, 1, d, _ll, _bl, eps);
        exec::gemm_f32_nt(&lnbuf, 1, d, &bb.zproj_f, z_dim, &mut zc_out, false);
        let z_c = Tensor::from_slice(&zc_out, (1, z_dim), &bb.device)?;
        let z_extra = match extra_c_row {
            Some(r) if r < m_c => {
                let mut b = vec![0.0f32; d];
                let mut zo = vec![0.0f32; z_dim];
                exec::ln_rows(&ws.x[r * d..(r + 1) * d], &mut b, 1, d, _ll, _bl, eps);
                exec::gemm_f32_nt(&b, 1, d, &bb.zproj_f, z_dim, &mut zo, false);
                Some(Tensor::from_slice(&zo, (1, z_dim), &bb.device)?)
            }
            _ => None,
        };
        c.n_past += m_c;
        let m_v_actual = m - m_c;
        let z_v = match (m_v_actual, v) {
            (0, _) | (_, None) => None,
            (_, Some(mut vb)) => {
                let mut lnbuf_v = vec![0.0f32; d];
                let mut zo = vec![0.0f32; z_dim];
                exec::ln_rows(&ws.x[(m - 1) * d..m * d], &mut lnbuf_v, 1, d, _ll, _bl, eps);
                exec::gemm_f32_nt(&lnbuf_v, 1, d, &bb.zproj_f, z_dim, &mut zo, false);
                let z = Tensor::from_slice(&zo, (1, z_dim), &bb.device)?;
                vb.n_past += m_v_actual;
                Some(z)
            }
        };
        if *prof {
            ST_GEMV_NS.fetch_add(g_ns as u64, Relaxed);
            ST_ATTN_NS.fetch_add(a_ns as u64, Relaxed);
            ST_OTHER_NS.fetch_add(
                t_all.elapsed().as_nanos().saturating_sub(g_ns + a_ns) as u64,
                Relaxed,
            );
            ST_CALLS.fetch_add(1, Relaxed);
        }
        Ok((z_c, z_v, z_extra))
    } else {
        bail!("empty segment");
    }
}

pub fn forward_pair(
    bb: &Backbone,
    c: &mut Branch,
    mut v: Option<&mut Branch>,
    ids_c: &[i32],
    frames_c: &[f32],
    ids_v: Option<&[i32]>,
    frames_v: Option<&[f32]>,
) -> Result<(Tensor, Option<Tensor>)> {
    let m_c = ids_c.len();
    if m_c == 0 {
        bail!("empty segment");
    }
    let device = &bb.device;
    let d = bb.hp.d;
    let heads = bb.hp.heads;
    let dh = d / heads;
    let scale = 1.0f64 / (dh as f64).sqrt();
    let prof = STAGES_PROF.get_or_init(|| std::env::var_os("CRANE_NEUTTS_PROF").is_some());
    let t_all = std::time::Instant::now();
    let mut g_ns: u128 = 0;
    let mut a_ns: u128 = 0;

    c.ensure(c.n_past + m_c)?;
    let (x_c, pos_c, mask_c, n_kv_c) = build_input(bb, c, ids_c, frames_c)?;
    let (x_v, pos_v, mask_v, n_kv_v, m_v) = match (ids_v, frames_v) {
        (Some(iv), Some(fv)) => {
            let vb: &mut Branch = v.as_mut().expect("voice ids without voice branch");
            let m_v = iv.len();
            vb.ensure(vb.n_past + m_v)?;
            let (x, p, m, nkv) = build_input(bb, vb, iv, fv)?;
            (Some(x), Some(p), Some(m), nkv, m_v)
        }
        _ => (None, None, None, 0, 0),
    };
    let m = m_c + m_v;

    let apps = &bb.schedule;
    let na = apps.len();
    let mut x_c = x_c;
    let mut x_v = x_v;
    let mut x0_c: Option<Tensor> = None;
    let mut u_c: Option<Tensor> = None;
    let mut x0_v: Option<Tensor> = None;
    let mut u_v: Option<Tensor> = None;

    for (l, app) in apps.iter().enumerate() {
        let p = app.pass;
        if p >= 0 && (l == 0 || apps[l - 1].pass != p) {
            x0_c = Some(x_c.clone());
            if let Some(le) = &bb.loop_emb {
                x_c = x_c.broadcast_add(&le.i(p as usize)?)?;
            }
            u_c = Some(x_c.clone());
            if let Some(xv) = &mut x_v {
                x0_v = Some(xv.clone());
                if let Some(le) = &bb.loop_emb {
                    *xv = xv.broadcast_add(&le.i(p as usize)?)?;
                }
                u_v = Some(xv.clone());
            }
        }
        let b = &bb.blocks[app.block];

        // Stacked activations: [m, ·] — one weight pass for both branches.
        let xs = match &x_v {
            Some(xv) => Tensor::cat(&[&x_c, xv], 0)?,
            None => x_c.clone(),
        };
        let h = crate::ops::float_math::layer_norm::forward(&b.ln1, &xs)?; // [m, d]
        let tq = std::time::Instant::now();
        let qkv = b.qkv.forward(&h)?; // [m, 3d]
        if *prof {
            g_ns += tq.elapsed().as_nanos();
        }
        let q_all = qkv.narrow(1, 0, d)?.reshape((m, heads, dh))?;
        let k_all = qkv.narrow(1, d, d)?.reshape((m, heads, dh))?;
        let v_all = qkv.narrow(1, 2 * d, d)?.reshape((m, heads, dh))?;
        // RoPE over the stacked rows (per-row positions; row-wise op).
        let pos_all = match &pos_v {
            Some(pv) => Tensor::cat(&[&pos_c, pv], 0)?,
            None => pos_c.clone(),
        };
        let q_r = bb.rope(&q_all, &pos_all)?; // [m, H, dh]
        let k_r = bb.rope(&k_all, &pos_all)?;
        // The reference stores the KV cache as f16 for quantized models.
        let k_r = k_r.to_dtype(DType::F16)?.to_dtype(DType::F32)?;
        let v_r = v_all.to_dtype(DType::F16)?.to_dtype(DType::F32)?;

        // Per-branch KV scatter + attention (separate caches/masks).
        let ta = std::time::Instant::now();
        let a_c = {
            let k = k_r.narrow(0, 0, m_c)?;
            let vv = v_r.narrow(0, 0, m_c)?;
            scatter_kv(c, l, &k, &vv, m_c, device)?;
            branch_attn(device, &q_r, 0, m_c, c, l, n_kv_c, scale, &mask_c, bb, heads, dh, d)?
        };
        let a = match (&x_v, &pos_v, &mask_v) {
            (Some(_), Some(_pv), Some(mv)) => {
                let k = k_r.narrow(0, m_c, m_v)?;
                let vv = v_r.narrow(0, m_c, m_v)?;
                let vb: &mut Branch = v.as_mut().unwrap();
                scatter_kv(vb, l, &k, &vv, m_v, device)?;
                let a_v =
                    branch_attn(device, &q_r, m_c, m_v, vb, l, n_kv_v, scale, mv, bb, heads, dh, d)?;
                Tensor::cat(&[&a_c, &a_v], 0)?
            }
            _ => a_c,
        }; // [m, d]
        if *prof {
            a_ns += ta.elapsed().as_nanos();
        }

        let to = std::time::Instant::now();
        let o = b.o.forward(&a)?;
        if *prof {
            g_ns += to.elapsed().as_nanos();
        }
        x_c = x_c.broadcast_add(&o.narrow(0, 0, m_c)?)?;
        if let Some(xv) = &mut x_v {
            *xv = xv.broadcast_add(&o.narrow(0, m_c, m_v)?)?;
        }

        let xs2 = match &x_v {
            Some(xv) => Tensor::cat(&[&x_c, xv], 0)?,
            None => x_c.clone(),
        };
        let h2 = crate::ops::float_math::layer_norm::forward(&b.ln2, &xs2)?;
        let tw = std::time::Instant::now();
        let w1o = b.w1.forward(&h2)?;
        if *prof {
            g_ns += tw.elapsed().as_nanos();
        }
        let f = gelu_fast(&w1o)?; // [m, ffn]
        let tw2 = std::time::Instant::now();
        let w2o = b.w2.forward(&f)?;
        if *prof {
            g_ns += tw2.elapsed().as_nanos();
        }
        x_c = x_c.broadcast_add(&w2o.narrow(0, 0, m_c)?)?;
        if let Some(xv) = &mut x_v {
            *xv = xv.broadcast_add(&w2o.narrow(0, m_c, m_v)?)?;
        }

        if p >= 0 && (l + 1 == na || apps[l + 1].pass != p) {
            let gate = bb.loop_gate[p as usize];
            let x0 = x0_c.take().unwrap();
            let u = u_c.take().unwrap();
            x_c = x0.broadcast_add(&((x_c.broadcast_sub(&u)?) * (gate as f64))?)?;
            if let (Some(xv), Some(x0v), Some(uv)) = (&mut x_v, x0_v.take(), u_v.take()) {
                *xv = x0v.broadcast_add(&((xv.broadcast_sub(&uv)?) * (gate as f64))?)?;
            }
        }
    }

    let last_c = x_c.i(m_c - 1)?.unsqueeze(0)?;
    let ln = crate::ops::float_math::layer_norm::forward(&bb.ln, &last_c)?;
    let tz = std::time::Instant::now();
    let z_c = ln.matmul(&bb.zproj.t()?)?;
    if *prof {
        g_ns += tz.elapsed().as_nanos();
    }
    c.n_past += m_c;
    let z_v = match (&mut x_v, v) {
        (Some(xv), Some(mut vb)) => {
            let last = xv.i(m_v - 1)?.unsqueeze(0)?;
            let ln = crate::ops::float_math::layer_norm::forward(&bb.ln, &last)?;
            let tz2 = std::time::Instant::now();
            let z = ln.matmul(&bb.zproj.t()?)?;
            if *prof {
                g_ns += tz2.elapsed().as_nanos();
            }
            vb.n_past += m_v;
            Some(z)
        }
        _ => None,
    };
    if *prof {
        use std::sync::atomic::Ordering::Relaxed;
        ST_GEMV_NS.fetch_add(g_ns as u64, Relaxed);
        ST_ATTN_NS.fetch_add(a_ns as u64, Relaxed);
        ST_OTHER_NS.fetch_add(
            t_all.elapsed().as_nanos().saturating_sub(g_ns + a_ns) as u64,
            Relaxed,
        );
        ST_CALLS.fetch_add(1, Relaxed);
    }
    Ok((z_c, z_v))
}

/// `x = emb[ids] + inp·f16(frames) + badd`, plus the position and causal-mask
/// tensors for one segment on one branch. Shared by [`Branch::forward`] and
/// [`forward_pair`].
fn build_input(
    bb: &Backbone,
    br: &Branch,
    ids: &[i32],
    frames: &[f32],
) -> Result<(Tensor, Tensor, Tensor, usize)> {
    let n = ids.len();
    let device = &bb.device;
    let d = bb.hp.d;
    let ids_u: Vec<u32> = ids.iter().map(|&id| if id >= 0 { id as u32 } else { 0 }).collect();
    let ids_t = Tensor::from_vec(ids_u, (n,), device)?;
    let mut x = bb.emb.index_select(&ids_t, 0)?; // [n, d]
    let xin = Tensor::from_slice(frames, (n, bb.hp.xdim), device)?;
    // The reference rounds frame inputs through f16 on append.
    let xin = xin.to_dtype(DType::F16)?.to_dtype(DType::F32)?;
    x = x.broadcast_add(&xin.matmul(&bb.inp.t()?)?)?;
    let mut badd = vec![0f32; n * d];
    for (i, &id) in ids.iter().enumerate() {
        if id == BOS_IN {
            badd[i * d..(i + 1) * d].copy_from_slice(&bb.bos_host);
        }
    }
    let badd = Tensor::from_slice(&badd, (n, d), device)?;
    x = x.broadcast_add(&badd)?;

    let pos: Vec<u32> = (0..n).map(|i| (br.n_past + i) as u32).collect();
    let pos_t = Tensor::from_vec(pos, (n,), device)?;

    let n_kv = br.n_past + n;
    let mut maskv = vec![f32::NEG_INFINITY; n * n_kv];
    for i in 0..n {
        for j in 0..=br.n_past + i {
            maskv[i * n_kv + j] = 0.0;
        }
    }
    let mask = Tensor::from_slice(&maskv, (n, n_kv), device)?.unsqueeze(0)?; // [1, n, n_kv]
    Ok((x, pos_t, mask, n_kv))
}

/// Write one segment's K/V columns into a branch's caches (f16-rounded
/// values), ggml's kv_store equivalent. `scatter_set` mutates the storage
/// in place, so an immutable branch borrow suffices.
/// Raw cache write from flat `[n, H, dh]` values — plain copies, no candle
/// ops. K `[H, dh, cap]`: `K[h, d, n_past+i] = kv[i, h, d]`; V `[H, cap, dh]`:
/// `V[h, n_past+i, d] = vv[i, h, d]`.
fn scatter_kv_raw(
    br: &mut Branch,
    l: usize,
    kv: &[f32],
    vv: &[f32],
    n: usize,
    heads: usize,
    dh: usize,
) {
    let cap = br.cap;
    let np = br.n_past;
    let kr = &mut br.k_raw[l];
    for h in 0..heads {
        for dd in 0..dh {
            let dst = &mut kr[h * dh * cap + dd * cap + np..][..n];
            let src = h * dh + dd;
            for i in 0..n {
                dst[i] = kv[i * heads * dh + src];
            }
        }
    }
    let vr = &mut br.v_raw[l];
    for i in 0..n {
        let p = br.n_past + i;
        for h in 0..heads {
            let s = i * heads * dh + h * dh;
            let dst = &mut vr[h * cap * dh + p * dh..h * cap * dh + (p + 1) * dh];
            dst.copy_from_slice(&vv[s..s + dh]);
        }
    }
}

fn scatter_kv(
    br: &mut Branch,
    l: usize,
    k: &Tensor,
    v: &Tensor,
    n: usize,
    device: &Device,
) -> Result<()> {
    let heads = k.dim(1)?;
    let dh = k.dim(2)?;
    if br.raw {
        crate::cpu_f32_slice!(_kg, _kl, kf, k);
        crate::cpu_f32_slice!(_vg, _vl, vf, v);
        scatter_kv_raw(br, l, kf, vf, n, heads, dh);
        if fused_attn_enabled() {
            // The fused attention reads the raw caches, so the candle chain
            // never sees these columns — skip the Tensor scatter_set chain
            // (and its per-call index tensors) entirely.
            return Ok(());
        }
    }
    let k_t = k.permute((1, 2, 0))?.contiguous()?; // [H, dh, n]
    let v_t = v.permute((1, 0, 2))?.contiguous()?; // [H, n, dh]
    let mut idxk = vec![0u32; heads * dh * n];
    for i in 0..n {
        for j in 0..heads * dh {
            idxk[j * n + i] = (br.n_past + i) as u32;
        }
    }
    // Tensor caches: prefill-sized segments (the candle attention chain
    // reads them) and non-raw devices.
    {
    let idxk = Tensor::from_vec(idxk, (heads, dh, n), device)?;
    br.k[l].scatter_set(&idxk, &k_t, 2)?;
    let idxv2 = Tensor::from_vec({
        // (heads, n, dh) layout: element (h, i, d) lives at flat
        // h*n*dh + i*dh + d and must carry target position n_past+i.
        let mut v = vec![0u32; heads * n * dh];
        for h in 0..heads {
            for i in 0..n {
                let p = (br.n_past + i) as u32;
                for d in 0..dh {
                    v[h * n * dh + i * dh + d] = p;
                }
            }
        }
        v
    }, (heads, n, dh), device)?;
    br.v[l].scatter_set(&idxv2, &v_t, 1)?;
    }
    Ok(())
}

/// One branch's attention over its own KV cache: `q [H, n, dh]` against the
/// `n_kv` valid cache columns, causal `mask [1, n, n_kv]`.
fn attend_one(
    br: &Branch,
    l: usize,
    q: &Tensor,
    mask: &Tensor,
    n_kv: usize,
    scale: f64,
    bb: &Backbone,
    device: &Device,
) -> Result<Tensor> {
    let n = q.dim(1)?;
    let k_cache = br.k[l].narrow(2, 0, n_kv)?; // [H, dh, n_kv] view
    let v_cache = br.v[l].narrow(1, 0, n_kv)?; // [H, n_kv, dh] view
    // candle's matmul on non-CPU devices requires contiguous operands; the
    // narrowed views are strided. CPU handles strides natively.
    let (k_cache, v_cache) = if matches!(device, Device::Cpu) {
        (k_cache, v_cache)
    } else {
        (k_cache.contiguous()?, v_cache.contiguous()?)
    };
    let scores = (q.matmul(&k_cache)? * scale)?;
    let scores = scores.broadcast_add(mask)?;
    let pr = softmax_last(&scores)?;
    let out = pr.matmul(&v_cache)?;
    let d = bb.hp.d;
    Ok(out.permute((1, 0, 2))?.contiguous()?.reshape((n, d))?)
}