// SPDX-License-Identifier: MIT
#![allow(dead_code)]

//! The NeuTTS Mini audio decoder (`minidec` GGUF): a streaming vocoder made
//! of a window-attention transformer running at 2× the frame rate, feeding a
//! SEANet transposed-conv upsampler stack (ratios 8/6/5/4) with snake
//! activations. 1920 samples (80 ms) per frame at 24 kHz.
//!
//! Reproduced from `vendor/neutts/runtime/src/runtime/models/minitts/minidec.cpp`.
//! Streaming state (transformer K/V window, conv histories, overlap tails)
//! lives in [`State`]; [`Decoder::decode_frames`] mirrors the reference's
//! `decode_more` chunking (1 frame at a time until the 95-position window is
//! full, then batches of up to 72 frames).

use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::{D, DType, Device, IndexOp, Module, Tensor};

use crate::ops::float_math::rms_norm;
use super::q8::Q8Linear;

const TF_FRAMES: usize = 72;

#[derive(Clone)]
struct Conv {
    w: Tensor, // [k, cout, cin]
    b: Tensor, // [cout]
    dil: usize,
    /// `[k*cin, cout]` — `w` permuted to `(j, c), co` and flattened, computed
    /// once at load so `conv1d` is a single matmul over an im2col'd input
    /// instead of `k` matmul+add dispatches. The decoder sits downstream of
    /// the token stream, so its float accumulation order is not alignment-
    /// bound — only the audio has to stay correct.
    wmat: Tensor,
}

fn conv_wmat(w: &Tensor) -> Result<Tensor> {
    let k = w.dim(0)?;
    let cout = w.dim(1)?;
    let cin = w.dim(2)?;
    Ok(w.permute((0, 2, 1))?.reshape((k * cin, cout))?)
}

#[derive(Clone)]
struct Snake {
    alpha: Tensor,
    inv: Tensor,
}

#[derive(Clone)]
struct Res {
    a1: Snake,
    c1: Conv,
    a2: Snake,
    w2: Tensor, // [cout, cin1]
    b2: Tensor, // [cout]
}

#[derive(Clone)]
struct Stage {
    act: Snake,
    w: Tensor, // [2r*cout, cin]
    b: Tensor, // [cout]
    r: usize,
    cout: usize,
    res: Vec<Res>,
}

#[derive(Clone)]
struct TFLayer {
    n1: Tensor,
    n2: Tensor,
    qkv: Q8Linear, // [3*dim, dim] q8_0
    o: Q8Linear,   // [dim, dim] q8_0
    w1g: Q8Linear, // [ff, dim] q8_0
    w1u: Q8Linear, // [ff, dim] q8_0
    w2: Q8Linear,  // [dim, ff] q8_0
    ls1: Tensor,
    ls2: Tensor,
}

/// Streaming decoder state.
pub struct State {
    /// Sub-frame positions consumed so far.
    pub pos: usize,
    /// Overlap tail of the input upsampler: [2, dim].
    pub up_tail: Tensor,
    /// Per-layer transformer K/V window: [m, dim] each.
    pub k: Vec<Tensor>,
    pub v: Vec<Tensor>,
    /// Per-conv left histories, in `seanet` consumption order:
    /// conv0, stage0 res0..2, stage1 res0..2, ..., out.
    pub hist: Vec<Tensor>,
    /// Per-stage transposed-conv overlap tails: [r, cout].
    pub tail: Vec<Tensor>,
}

pub struct Decoder {
    pub d: usize,
    pub dim: usize,
    pub heads: usize,
    pub ff: usize,
    pub window: usize,
    pub spf: usize,
    pub sr: usize,
    device: Device,

    winv: Tensor, // [512, 512]
    w_rvq: Tensor, // [d, 512]
    nmean: Tensor,
    nstd: Tensor,
    inp: Q8Linear, // [dim, d] q8_0
    inp_b: Tensor,
    up_w: Tensor, // [4, dim]
    up_b: Tensor,
    tf_norm: Tensor,
    layers: Vec<TFLayer>,
    conv0: Conv,
    out_conv: Conv,
    out_act: Snake,
    stages: Vec<Stage>,

    rope_cos: Tensor, // [n_pos, dh/2]
    rope_sin: Tensor,
    rope_n_pos: usize,
}

fn snake(x: &Tensor, alpha: &Tensor, inv: &Tensor) -> Result<Tensor> {
    let s = x.broadcast_mul(alpha)?.sin()?;
    let s2 = s.broadcast_mul(&s)?;
    Ok((x + s2.broadcast_mul(inv)?)?)
}

/// Causal-ish 1D conv with a left history: `y[t] = Σ_j W[j]·e[t + j·dil]`,
/// `e = [hist; x]`. Returns the output and the new history (last `(k-1)·dil`
/// rows of `x`).
fn conv1d(hist: &Tensor, x: &Tensor, conv: &Conv) -> Result<(Tensor, Tensor)> {
    let k = conv.w.dim(0)?;
    let hr = (k - 1) * conv.dil;
    let e = if hr > 0 {
        Tensor::cat(&[hist, x], 0)?
    } else {
        x.clone()
    };
    let t = x.dim(0)?;
    // im2col: row i = [e[i·dil, :], e[(i+1)·dil, :], ...] gathered per j,
    // then ONE matmul against the load-time-permuted weights.
    let mut parts = Vec::with_capacity(k);
    for j in 0..k {
        parts.push(e.narrow(0, j * conv.dil, t)?);
    }
    let cols = Tensor::cat(&parts, 1)?; // [t, k*cin]
    let y = cols.matmul(&conv.wmat)?.broadcast_add(&conv.b)?;
    // New history = last `(k-1)·dil` rows of the concatenated input `e`
    // (which may be longer than `x` when `x` is shorter than the history).
    let new_hist = if hr > 0 {
        e.narrow(0, t, hr)?.contiguous()?
    } else {
        hist.clone()
    };
    Ok((y, new_hist))
}

impl Decoder {
    pub fn from_gguf(path: &Path, device: &Device) -> Result<Self> {
        use crate::quantized::gguf_file::Gguf;
        use crate::quantized::gguf_metadata::GgufMetadata;
        use candle_core::quantized::gguf_file;

        let mmap = crate::quantized::gguf_file::mmap_gguf_file(path)
            .with_context(|| format!("mmap {}", path.display()))?;
        let mut cursor = std::io::Cursor::new(mmap.as_ref());
        let ct = gguf_file::Content::read(&mut cursor).context("parse GGUF")?;
        {
            let md0 = GgufMetadata::new(&ct.metadata);
            if md0.string("general.architecture")? != "minidec" {
                bail!("{}: not a NeuTTS Mini decoder", path.display());
            }
        }
        let mut gg = Gguf::new(ct, cursor, device.clone(), DType::F32);
        let metag = gg.metadata().clone();
        let md = GgufMetadata::new(&metag);

        let d = md.usize("minidec.d")?;
        let dim = md.usize("minidec.dim")?;
        let heads = md.usize("minidec.heads")?;
        let ff = md.usize("minidec.ff")?;
        let window = md.usize("minidec.window")?;
        let spf = md.usize("minidec.samples_per_frame")?;
        let sr = md.usize("minidec.sample_rate")?;
        let n_layers = md.usize("minidec.layers")?;
        let c0 = md.usize("minidec.c0")?;
        let ratios = super::tokenizer::meta_i32_array(&metag, "minidec.ratios")?;
        let widths = super::tokenizer::meta_i32_array(&metag, "minidec.widths")?;
        let extra = super::tokenizer::meta_i32_array(&metag, "minidec.extra_res")?;
        if ratios.len() != widths.len() || ratios.len() != extra.len() {
            bail!("bad stage lists");
        }

        // q8_0 weights load as Q8Linear (ggml-exact activation quantization —
        // see backbone::qlinear / q8.rs). Loaded before the `t` closure so the
        // two mutable borrows of `gg` don't overlap.
        let mut q: std::collections::HashMap<String, Q8Linear> =
            std::collections::HashMap::new();
        for l in 0..n_layers {
            for w in ["qkv", "o", "w1g", "w1u", "w2"] {
                let n = format!("tf.{l}.{w}");
                q.insert(n.clone(), super::backbone::qlinear(&mut gg, &n, device)?);
            }
        }
        q.insert(
            "inp.weight".to_string(),
            super::backbone::qlinear(&mut gg, "inp.weight", device)?,
        );
        let mut t = |name: &str| -> Result<Tensor> {
            gg.dequant_tensor(name).with_context(|| format!("tensor {name}"))
        };

        let mut layers = Vec::new();
        for l in 0..n_layers {
            layers.push(TFLayer {
                n1: t(&format!("tf.{l}.n1"))?,
                n2: t(&format!("tf.{l}.n2"))?,
                qkv: q.remove(&format!("tf.{l}.qkv")).expect("preloaded"),
                o: q.remove(&format!("tf.{l}.o")).expect("preloaded"),
                w1g: q.remove(&format!("tf.{l}.w1g")).expect("preloaded"),
                w1u: q.remove(&format!("tf.{l}.w1u")).expect("preloaded"),
                w2: q.remove(&format!("tf.{l}.w2")).expect("preloaded"),
                ls1: t(&format!("tf.{l}.ls1"))?,
                ls2: t(&format!("tf.{l}.ls2"))?,
            });
        }

        let mut stages = Vec::new();
        let mut cin = c0;
        for s in 0..ratios.len() {
            let r = ratios[s] as usize;
            let cout = widths[s] as usize;
            let w = t(&format!("st{s}.up.weight"))?;
            if w.dim(1)? != cin || w.dim(0)? != 2 * r * cout {
                bail!("st{s}.up.weight has a bad shape");
            }
            let mut res = Vec::new();
            let mut dil = 1usize;
            for u in 0..1 + extra[s] as usize {
                let c1w = t(&format!("st{s}.res{u}.conv1.weight"))?;
                res.push(Res {
                    a1: Snake {
                        alpha: t(&format!("st{s}.res{u}.a1.alpha"))?,
                        inv: t(&format!("st{s}.res{u}.a1.inv"))?,
                    },
                    c1: Conv {
                        wmat: conv_wmat(&c1w)?,
                        w: c1w,
                        b: t(&format!("st{s}.res{u}.conv1.bias"))?,
                        dil,
                    },
                    a2: Snake {
                        alpha: t(&format!("st{s}.res{u}.a2.alpha"))?,
                        inv: t(&format!("st{s}.res{u}.a2.inv"))?,
                    },
                    w2: t(&format!("st{s}.res{u}.conv2.weight"))?,
                    b2: t(&format!("st{s}.res{u}.conv2.bias"))?,
                });
                dil *= 3;
            }
            stages.push(Stage {
                act: Snake {
                    alpha: t(&format!("st{s}.act.alpha"))?,
                    inv: t(&format!("st{s}.act.inv"))?,
                },
                w,
                b: t(&format!("st{s}.up.bias"))?,
                r,
                cout,
                res,
            });
            cin = cout;
        }

        let conv0_w = t("conv0.weight")?;
        let conv0 = Conv {
            wmat: conv_wmat(&conv0_w)?,
            w: conv0_w,
            b: t("conv0.bias")?,
            dil: 1,
        };
        let out_conv_w = t("out.conv.weight")?;
        let out_conv = Conv {
            wmat: conv_wmat(&out_conv_w)?,
            w: out_conv_w,
            b: t("out.conv.bias")?,
            dil: 1,
        };
        let out_act = Snake {
            alpha: t("out.act.alpha")?,
            inv: t("out.act.inv")?,
        };

        // RoPE table: half = dim / heads / 2, inv = 10000^(-i/half).
        let dh = dim / heads;
        let half = dh / 2;
        let rope_n_pos = 4096usize;
        let mut inv = Vec::with_capacity(half);
        for i in 0..half {
            inv.push(10000.0f32.powf(-(i as f32) / (half as f32)));
        }
        let pos = Tensor::arange(0i64, rope_n_pos as i64, device)?.to_dtype(DType::F32)?;
        let inv_t = Tensor::from_vec(inv, (1, half), device)?;
        let ang = pos.reshape((rope_n_pos, 1))?.broadcast_mul(&inv_t)?;
        let rope_cos = ang.cos()?.contiguous()?;
        let rope_sin = ang.sin()?.contiguous()?;

        Ok(Self {
            d,
            dim,
            heads,
            ff,
            window,
            spf,
            sr,
            device: device.clone(),
            winv: t("latent.winv")?,
            w_rvq: t("latent.w_rvq")?,
            nmean: t("norm.mean")?,
            nstd: t("norm.std")?,
            inp: q.remove("inp.weight").expect("preloaded"),
            inp_b: t("inp.bias")?,
            up_w: t("up.weight")?,
            up_b: t("up.bias")?,
            tf_norm: t("tf.norm")?,
            layers,
            conv0,
            out_conv,
            out_act,
            stages,
            rope_cos,
            rope_sin,
            rope_n_pos,
        })
    }

    /// Fresh streaming state (`Decoder::reset`).
    pub fn reset_state(&self) -> Result<State> {
        let empty = |rows: usize, cols: usize| -> Result<Tensor> {
            Ok(Tensor::zeros((rows, cols), DType::F32, &self.device)?)
        };
        let k0 = self.conv0.w.dim(2)?;
        let mut hist = vec![empty((self.conv0.w.dim(0)? - 1) * self.conv0.dil, k0)?];
        let mut tail = Vec::new();
        for s in &self.stages {
            tail.push(empty(s.r, s.cout)?);
            for r in &s.res {
                hist.push(empty((r.c1.w.dim(0)? - 1) * r.c1.dil, r.c1.w.dim(2)?)?);
            }
        }
        hist.push(empty((self.out_conv.w.dim(0)? - 1) * self.out_conv.dil, self.out_conv.w.dim(2)?)?);
        Ok(State {
            pos: 0,
            up_tail: empty(2, self.dim)?,
            k: vec![empty(0, self.dim)?; self.layers.len()],
            v: vec![empty(0, self.dim)?; self.layers.len()],
            hist,
            tail,
        })
    }

    /// `Decoder::latent_in`: voice frames (512-d) → decoder latents (`[n*d]`).
    pub fn latent_in(&self, y: &[f32], n: usize) -> Result<Vec<f32>> {
        let yt = Tensor::from_slice(y, (n, 512), &self.device)?;
        let z = yt.matmul(&self.winv.t()?)?;
        let l = z.matmul(&self.w_rvq.t()?)?;
        let inp = (l.broadcast_sub(&self.nmean)?).broadcast_div(&self.nstd)?;
        Ok(inp.flatten_all()?.to_vec1::<f32>()?)
    }

    fn cached(st: &State) -> usize {
        st.k.first().map(|k| k.dim(0).unwrap_or(0)).unwrap_or(0)
    }

    /// `Decoder::decode_more` without skip/last_alone (both numerically
    /// identical to the plain path): 1 frame at a time until the attention
    /// window is full, then batches of up to [`TF_FRAMES`].
    pub fn decode_frames(&self, st: &mut State, inp: &[f32], n: usize) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(n * self.spf);
        let mut off = 0usize;
        let mut remaining = n;
        while remaining > 0 {
            // Batch from the start: the transformer's window mask and the
            // overlap-add tails all handle n > 1 (the k>1 path already runs
            // for long sentences once the cache fills), and per-call candle
            // op overhead dominated at k=1 (~3-4 ms/frame).
            let k = remaining.min(TF_FRAMES);
            let x = self.transformer(st, &inp[off * self.d..(off + k) * self.d], k)?;
            let audio = self.seanet(st, &x, k)?;
            out.extend_from_slice(&audio);
            off += k;
            remaining -= k;
        }
        Ok(out)
    }

    /// The window-attention transformer at 2× frame rate (`Decoder::transformer`).
    fn transformer(&self, st: &mut State, inp: &[f32], n: usize) -> Result<Tensor> {
        let device = &self.device;
        let dim = self.dim;
        let heads = self.heads;
        let dh = dim / heads;
        let t2 = 2 * n;

        // Input projection + 2× overlap-add upsampling.
        let in_t = Tensor::from_slice(inp, (n, self.d), device)?;
        let mut x = self.inp.forward(&in_t)?.broadcast_add(&self.inp_b)?; // [n, dim]
        let z3 = x.unsqueeze(1)?.broadcast_mul(&self.up_w.unsqueeze(0)?)?; // [n, 4, dim]
        let a = z3.narrow(1, 0, 2)?;
        let b = z3.narrow(1, 2, 2)?;
        let tail_in = st.up_tail.unsqueeze(0)?; // [1, 2, dim]
        let bprev = if n > 1 {
            Tensor::cat(&[tail_in, b.narrow(0, 0, n - 1)?], 0)?
        } else {
            tail_in.clone()
        };
        st.up_tail = b.i(n - 1)?.contiguous()?;
        x = (a + bprev)?.broadcast_add(&self.up_b)?;
        x = x.reshape((t2, dim))?;

        let m = Self::cached(st);
        let l = m + t2;
        let pos: Vec<u32> = (st.pos..st.pos + t2).map(|p| p as u32).collect();
        let pos_t = Tensor::from_vec(pos, (t2,), device)?;

        // Window mask: query sub-position i sees keys j with
        // 0 <= (pos + i) - (pos - m + j) < window.
        let mut maskv = vec![f32::NEG_INFINITY; t2 * l];
        for i in 0..t2 {
            for j in 0..l {
                let diff = i as isize + m as isize - j as isize;
                if (0..self.window as isize).contains(&diff) {
                    maskv[i * l + j] = 0.0;
                }
            }
        }
        let mask = Tensor::from_slice(&maskv, (t2, l), device)?.unsqueeze(0)?;

        let scale = 1.0f64 / (dh as f64).sqrt();
        let keep = l.min(self.window - 1);
        for (li, layer) in self.layers.iter().enumerate() {
            let h = rms_norm(&x, Some(&layer.n1), 1e-6)?;
            let qkv = layer.qkv.forward(&h)?; // [t2, 3*dim]
            let q = qkv.narrow(1, 0, dim)?.reshape((t2, heads, dh))?;
            let k = qkv.narrow(1, dim, dim)?.reshape((t2, heads, dh))?;
            let v = qkv.narrow(1, 2 * dim, dim)?.reshape((t2, heads, dh))?;
            let q = self.rope(&q, &pos_t)?;
            let k = self.rope(&k, &pos_t)?;
            let k_new = k.reshape((t2, dim))?;
            let v_new = v.reshape((t2, dim))?;
            let k_all = if m > 0 {
                Tensor::cat(&[&st.k[li], &k_new], 0)?
            } else {
                k_new.contiguous()?
            };
            let v_all = if m > 0 {
                Tensor::cat(&[&st.v[li], &v_new], 0)?
            } else {
                v_new.contiguous()?
            };
            st.k[li] = k_all.narrow(0, l - keep, keep)?.contiguous()?;
            st.v[li] = v_all.narrow(0, l - keep, keep)?.contiguous()?;

            let qt = q.permute((1, 0, 2))?.contiguous()?; // [heads, t2, dh]
            let kt = k_all.reshape((l, heads, dh))?.permute((1, 2, 0))?.contiguous()?; // [heads, dh, l]
            let scores = (qt.matmul(&kt)? * scale)?;
            let scores = scores.broadcast_add(&mask)?;
            let max = scores.max_keepdim(D::Minus1)?;
            let e = scores.broadcast_sub(&max)?.exp()?;
            let sum = e.sum_keepdim(D::Minus1)?;
            let p = e.broadcast_div(&sum)?;
            let vt = v_all.reshape((l, heads, dh))?.permute((1, 0, 2))?.contiguous()?; // [heads, l, dh]
            let a = p.matmul(&vt)?.permute((1, 0, 2))?.contiguous()?.reshape((t2, dim))?;
            x = (x + layer.o.forward(&a)?.broadcast_mul(&layer.ls1)?)?;
            let h = rms_norm(&x, Some(&layer.n2), 1e-6)?;
            let gu = (layer.w1g.forward(&h)?.silu()? * &layer.w1u.forward(&h)?)?;
            x = (x + layer.w2.forward(&gu)?.broadcast_mul(&layer.ls2)?)?;
        }
        st.pos += t2;
        Ok(rms_norm(&x, Some(&self.tf_norm), 1e-6)?)
    }

    fn rope(&self, x: &Tensor, pos: &Tensor) -> Result<Tensor> {
        let dh = x.dim(2)?;
        let half = dh / 2;
        let c = self.rope_cos.index_select(pos, 0)?.unsqueeze(1)?;
        let s = self.rope_sin.index_select(pos, 0)?.unsqueeze(1)?;
        let x1 = x.narrow(2, 0, half)?;
        let x2 = x.narrow(2, half, half)?;
        let o1 = x1.broadcast_mul(&c)?.broadcast_sub(&x2.broadcast_mul(&s)?)?;
        let o2 = x1.broadcast_mul(&s)?.broadcast_add(&x2.broadcast_mul(&c)?)?;
        Ok(Tensor::cat(&[&o1, &o2], 2)?)
    }

    /// The SEANet upsampler (`Decoder::seanet`): `[2n, dim]` → `[n * spf]`
    /// samples in [-1, 1].
    fn seanet(&self, st: &mut State, x: &Tensor, _n: usize) -> Result<Vec<f32>> {
        let mut hi = 0usize;
        let (mut y, h) = conv1d(&st.hist[hi], x, &self.conv0)?;
        st.hist[hi] = h;
        hi += 1;

        for (si, stage) in self.stages.iter().enumerate() {
            y = snake(&y, &stage.act.alpha, &stage.act.inv)?;
            let t = y.dim(0)?;
            let z = y.matmul(&stage.w.t()?)?; // [T, 2r*cout]
            let z = z.reshape((t, 2 * stage.r, stage.cout))?;
            let a = z.narrow(1, 0, stage.r)?;
            let b = z.narrow(1, stage.r, stage.r)?;
            let tail_in = st.tail[si].unsqueeze(0)?; // [1, r, cout]
            let bprev = if t > 1 {
                Tensor::cat(&[tail_in, b.narrow(0, 0, t - 1)?], 0)?
            } else {
                tail_in.clone()
            };
            st.tail[si] = b.i(t - 1)?.contiguous()?;
            let y_ov = (a + bprev)?;
            let y_ov = y_ov.broadcast_add(&stage.b)?;
            y = y_ov.reshape((t * stage.r, stage.cout))?;

            for r in &stage.res {
                let yr = snake(&y, &r.a1.alpha, &r.a1.inv)?;
                let (yr, h) = conv1d(&st.hist[hi], &yr, &r.c1)?;
                st.hist[hi] = h;
                hi += 1;
                let yr = snake(&yr, &r.a2.alpha, &r.a2.inv)?;
                y = (y + yr.matmul(&r.w2.t()?)?.broadcast_add(&r.b2)?)?;
            }
        }

        y = snake(&y, &self.out_act.alpha, &self.out_act.inv)?;
        let (audio, h) = conv1d(&st.hist[hi], &y, &self.out_conv)?;
        st.hist[hi] = h;
        let audio = audio.tanh()?;
        Ok(audio.flatten_all()?.to_vec1::<f32>()?)
    }
}