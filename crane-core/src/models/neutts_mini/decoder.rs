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
    tf_flat: Option<TfFlat>,
}

struct TfFlat {
    inp_w: Vec<f32>,
    inp_b: Vec<f32>,
    up_w: Vec<f32>,
    up_b: Vec<f32>,
    tf_norm: Vec<f32>,
    layers: Vec<TfLayerFlat>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

struct TfLayerFlat {
    n1: Vec<f32>,
    n2: Vec<f32>,
    qkv: Q8Linear,
    o: Q8Linear,
    w1g: Q8Linear,
    w1u: Q8Linear,
    w2: Q8Linear,
    ls1: Vec<f32>,
    ls2: Vec<f32>,
}

/// Decoder window-attention over Q `[t2, dim]`, K/V `[l, dim]` (head-major
/// within dim), writing `out` `[t2, dim]`. Mirrors the candle chain bit-for-bit
/// (same `gemm` kernel as candle, scalar-mul via candle's f32 affine, mask
/// add, sequential softmax, PV gemm).
#[allow(clippy::too_many_arguments)]
fn dec_attn_fused(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    t2: usize,
    l: usize,
    heads: usize,
    dh: usize,
    scale_f: f32,
    mask: &[f32],
) {
    let dim = heads * dh;
    for hh in 0..heads {
        let mut qh = vec![0f32; t2 * dh];
        let mut kh = vec![0f32; l * dh];
        let mut vh = vec![0f32; l * dh];
        for t in 0..t2 {
            for d in 0..dh {
                qh[t * dh + d] = q[t * dim + hh * dh + d];
            }
        }
        for j in 0..l {
            for d in 0..dh {
                kh[j * dh + d] = k[j * dim + hh * dh + d];
                vh[j * dh + d] = v[j * dim + hh * dh + d];
            }
        }
        let mut scores = vec![0f32; t2 * l];
        super::exec::gemm_f32_nt(&qh, t2, dh, &kh, l, &mut scores, true);
        for idx in 0..scores.len() {
            scores[idx] = scores[idx] * scale_f + mask[idx];
        }
        for i in 0..t2 {
            let row = &mut scores[i * l..(i + 1) * l];
            let mut max = f32::NEG_INFINITY;
            for &v in row.iter() {
                max = max.max(v);
            }
            let mut sum = 0f32;
            for v in row.iter_mut() {
                *v = (*v - max).exp();
                sum += *v;
            }
            for v in row.iter_mut() {
                *v = *v / sum;
            }
        }
        let mut ah = vec![0f32; t2 * dh];
        super::exec::gemm_f32_nn(&scores, t2, l, &vh, dh, &mut ah, true);
        for t in 0..t2 {
            for d in 0..dh {
                out[t * dim + hh * dh + d] = ah[t * dh + d];
            }
        }
    }
}

/// Flat CPU RMS norm replicating `candle_nn::ops::rms_norm`'s per-row
/// arithmetic (`s / sqrt(sum/n + eps) * alpha`), with the same serial loop
/// for `rows <= 32` (the decode/prefill batch sizes here) and row-parallel
/// for larger batches. Avoids the candle CustomOp dispatch/allocations.
fn rms_norm_flat(x: &Tensor, alpha: &Tensor, eps: f32) -> Result<Tensor> {
    if !matches!(x.device(), Device::Cpu)
        || x.dtype() != DType::F32
        || alpha.dtype() != DType::F32
    {
        return rms_norm(x, Some(alpha), eps).map_err(|e| anyhow::anyhow!("{e}"));
    }
    crate::cpu_f32_slice!(xg, xl, xf, x);
    crate::cpu_f32_slice!(ag, al, af, alpha);
    let n = xf.len();
    if n == 0 {
        return Ok(Tensor::from_vec(Vec::<f32>::new(), x.shape().clone(), x.device())?);
    }
    let d = af.len();
    if d == 0 || n % d != 0 || !xl.is_contiguous() || !al.is_contiguous() {
        return rms_norm(x, Some(alpha), eps).map_err(|e| anyhow::anyhow!("{e}"));
    }
    let rows = n / d;
    let mut out = vec![0f32; n];
    let xa = xf.as_ptr() as usize;
    let aa = af.as_ptr() as usize;
    let oa = out.as_mut_ptr() as usize;
    let run = move |lo: usize, hi: usize| {
        for r in lo..hi {
            let base = r * d;
            unsafe {
                let xp = (xa as *const f32).add(base);
                let op = (oa as *mut f32).add(base);
                let mut sum2 = 0f32;
                for j in 0..d {
                    let v = *xp.add(j);
                    sum2 += v * v;
                }
                let m = (sum2 / d as f32 + eps).sqrt();
                for j in 0..d {
                    *op.add(j) = (*xp.add(j) / m) * *(aa as *const f32).add(j);
                }
            }
        }
    };
    if rows > 32 {
        let unit = 16usize;
        let units = rows.div_ceil(unit);
        super::pool::execute_chunked(units, move |ulo, uhi| {
            for u in ulo..uhi {
                let lo = u * unit;
                let hi = (lo + unit).min(rows);
                run(lo, hi);
            }
        });
    } else {
        run(0, rows);
    }
    Ok(Tensor::from_vec(out, x.shape().clone(), x.device())?)
}

fn snake(x: &Tensor, alpha: &Tensor, inv: &Tensor) -> Result<Tensor> {
    if matches!(x.device(), Device::Cpu) && x.dtype() == DType::F32 {
        // Flat CPU path: same per-element op order (mul, sin, mul, mul, add),
        // parallel over rows when the tensor is large. Bit-identical to the
        // candle chain; avoids per-op dispatch + tensor allocations in the
        // SEANet's many snake activations.
        crate::cpu_f32_slice!(xg, xl, xf, x);
        crate::cpu_f32_slice!(ag, al, af, alpha);
        crate::cpu_f32_slice!(ig, il, ifv, inv);
        let cout = af.len();
        let total = xf.len();
        if cout == 0 || !xl.is_contiguous() || !al.is_contiguous() || !il.is_contiguous() {
            let s = x.broadcast_mul(alpha)?.sin()?;
            let s2 = s.broadcast_mul(&s)?;
            return Ok((x + s2.broadcast_mul(inv)?)?);
        }
        let rows = total / cout;
        let mut out = vec![0f32; total];
        let xa = xf.as_ptr() as usize;
        let aa = af.as_ptr() as usize;
        let ia = ifv.as_ptr() as usize;
        let oa = out.as_mut_ptr() as usize;
        let run = move |lo: usize, hi: usize| {
            for r in lo..hi {
                let base = r * cout;
                unsafe {
                    let xp = (xa as *const f32).add(base);
                    let op = (oa as *mut f32).add(base);
                    for c in 0..cout {
                        let v = *xp.add(c);
                        let s = (v * *(aa as *const f32).add(c)).sin();
                        *op.add(c) = v + (s * s) * *(ia as *const f32).add(c);
                    }
                }
            }
        };
        if total >= 16384 {
            let per_unit = (8192 / cout.max(1)).max(1);
            let units = rows.div_ceil(per_unit);
            super::pool::execute_chunked(units, move |ulo, uhi| {
                for u in ulo..uhi {
                    let lo = u * per_unit;
                    let hi = (lo + per_unit).min(rows);
                    run(lo, hi);
                }
            });
        } else {
            run(0, rows);
        }
        return Ok(Tensor::from_vec(out, x.shape().clone(), x.device())?);
    }
    let s = x.broadcast_mul(alpha)?.sin()?;
    let s2 = s.broadcast_mul(&s)?;
    Ok((x + s2.broadcast_mul(inv)?)?)
}

/// Fused snake: `y = x + sin(x·alpha)²·inv` over a flat `[rows, cout]` buffer.
/// Bit-identical to the candle chain: same per-element op order (mul, sin,
/// mul, mul, add), same f32 math.
fn snake_flat(xs: &[f32], y: &mut [f32], alpha: &[f32], inv: &[f32], rows: usize, cout: usize) {
    if xs.len() != rows * cout || y.len() != rows * cout || alpha.len() != cout || inv.len() != cout {
        panic!("snake_flat shape mismatch: xs={} y={} alpha={} inv={} rows={} cout={}", xs.len(), y.len(), alpha.len(), inv.len(), rows, cout);
    }
    for r in 0..rows {
        let base = r * cout;
        for c in 0..cout {
            let s = (xs[base + c] * alpha[c]).sin();
            y[base + c] = xs[base + c] + (s * s) * inv[c];
        }
    }
}

/// Broadcast `[cout]` bias over a flat `[rows, cout]` buffer (in place).
fn add_bias_flat(xs: &mut [f32], b: &[f32], rows: usize, cout: usize) {
    for r in 0..rows {
        let base = r * cout;
        for c in 0..cout {
            xs[base + c] += b[c];
        }
    }
}

/// Elementwise tanh on a flat slice.
fn tanh_flat(xs: &mut [f32]) {
    for v in xs.iter_mut() {
        *v = v.tanh();
    }
}

/// New-history buffer for a conv: last `hr` rows of `[hist; x]`, as a flat copy.
/// `hist`: `[hr, cin]`; `x`: `[t, cin]`; `new_hist`: `[hr, cin]`.
fn new_hist_flat(hist: &[f32], x: &[f32], new_hist: &mut [f32], hr: usize, cin: usize) {
    let t = x.len() / cin;
    for i in 0..hr {
        let idx = t + i; // row index in the concatenated [hist; x]
        let src = if idx < hr {
            &hist[idx * cin..(idx + 1) * cin]
        } else {
            let r = (idx - hr) * cin;
            &x[r..r + cin]
        };
        new_hist[i * cin..(i + 1) * cin].copy_from_slice(src);
    }
}

/// Flat im2col into `cols` `[t, k*cin]`. `e_hist`: `[hr, cin]` prefix;
/// `e_x`: `[t, cin]`.
fn im2col_flat(e_hist: &[f32], e_x: &[f32], cols: &mut [f32], t: usize, cin: usize, k: usize, dil: usize, hr: usize) {
    for i in 0..t {
        let base = i * (k * cin);
        for j in 0..k {
            for c in 0..cin {
                let idx = i + j * dil;
                let src = if idx < hr {
                    e_hist[idx * cin + c]
                } else {
                    e_x[(idx - hr) * cin + c]
                };
                cols[base + j * cin + c] = src;
            }
        }
    }
}

/// Overlap-add of the time-axis tail: `out[i] = a[i] + (i == 0 ? tail : a[i-1])`
/// over a flat `[t, r, cout]` buffer, where the tail is `[r, cout]`.
fn overlap_add_flat(a: &mut [f32], tail: &[f32], t: usize, r: usize, cout: usize) {
    let tail_size = r * cout;
    for j in 0..tail_size {
        a[j] += tail[j]; // a[0] + tail
    }
    for i in 1..t {
        let row = i * tail_size;
        let prev = (i - 1) * tail_size;
        for j in 0..tail_size {
            a[row + j] += a[prev + j]; // a[i] + b[i-1]
        }
    }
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
    let fast_conv = std::env::var("CRANE_NEUTTS_CONV_PER_TAP").map(|v| v == "1").unwrap_or(false);
    if fast_conv && matches!(conv.w.device(), Device::Cpu) && e.dtype() == DType::F32 {
        crate::cpu_f32_slice!(eg, el, ef, e);
        if el.is_contiguous() {
            let cin = conv.w.dim(2)?;
            let cout = conv.w.dim(1)?;
            crate::cpu_f32_slice!(_wg, _wl, wf, conv.wmat);
            if _wl.is_contiguous() {
                let mut y = vec![0f32; t * cout];
                let mut tmp = vec![0f32; t * cout];
                for j in 0..k {
                    let eoff = (j * conv.dil) * cin;
                    let woff = j * cin * cout;
                    super::exec::gemm_f32_nn(
                        &ef[eoff..eoff + t * cin],
                        t,
                        cin,
                        &wf[woff..woff + cin * cout],
                        cout,
                        &mut tmp,
                        true,
                    );
                    for i in 0..tmp.len() {
                        y[i] += tmp[i];
                    }
                }
                let bias = conv.b.flatten_all()?.to_vec1::<f32>()?;
                for i in 0..t {
                    for j in 0..cout {
                        y[i * cout + j] += bias[j];
                    }
                }
                let new_hist = if hr > 0 {
                    e.narrow(0, t, hr)?.contiguous()?
                } else {
                    hist.clone()
                };
                return Ok((Tensor::from_vec(y, (t, cout), &conv.w.device())?, new_hist));
            }
        }
    }
    let (cols, cpu) = if matches!(conv.w.device(), Device::Cpu) && e.dtype() == DType::F32 {
        let cin = conv.w.dim(2)?;
        let mut cols = vec![0f32; t * k * cin];
        {
            crate::cpu_f32_slice!(eg, el, ef, e);
            if !el.is_contiguous() {
                anyhow::bail!("conv1d needs contiguous CPU input");
            }
            let dst = cols.as_mut_ptr() as usize;
            let src = ef.as_ptr() as usize;
            let row_copy = k * cin * std::mem::size_of::<f32>();
            if false {
                for i in 0..t {
                    let base = i * k * cin;
                    for j in 0..k {
                        let s = (i + j * conv.dil) * cin;
                        cols[base + j * cin..base + (j + 1) * cin]
                            .copy_from_slice(&ef[s..s + cin]);
                    }
                }
            } else {
                let dst_addr = dst;
                let src_addr = src;
                let row_bytes = cin * std::mem::size_of::<f32>();
                // split rows into contiguous chunks for the pool
                const CHUNK: usize = 4096;
                let chunks = t.div_ceil(CHUNK);
                if chunks <= 1 {
                    for i in 0..t {
                        for j in 0..k {
                            unsafe {
                                let d = (dst_addr as *mut u8).add((i * k + j) * row_bytes);
                                let s = (src_addr as *const u8)
                                    .add((i + j * conv.dil) * row_bytes);
                                std::ptr::copy_nonoverlapping(s, d, row_bytes);
                            }
                        }
                    }
                } else {
                    // bounded, disjoint rows; caller waits for all chunks.
                    let job = move |clo: usize, chi: usize| {
                        for c in clo..chi {
                            let i0 = c * CHUNK;
                            let i1 = (i0 + CHUNK).min(t);
                            for i in i0..i1 {
                                for j in 0..k {
                                    unsafe {
                                        let d = (dst_addr as *mut u8)
                                            .add((i * k + j) * row_bytes);
                                        let s = (src_addr as *const u8)
                                            .add((i + j * conv.dil) * row_bytes);
                                        std::ptr::copy_nonoverlapping(s, d, row_bytes);
                                    }
                                }
                            }
                        }
                    };
                    super::pool::execute_chunked(chunks, job);
                }
            }
        }
        (
            Tensor::from_vec(cols, (t, k * cin), &conv.w.device())?,
            true,
        )
    } else {
        let mut parts = Vec::with_capacity(k);
        for j in 0..k {
            parts.push(e.narrow(0, j * conv.dil, t)?);
        }
        (Tensor::cat(&parts, 1)?, false)
    };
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

        let winv = t("latent.winv")?;
        let w_rvq = t("latent.w_rvq")?;
        let nmean = t("norm.mean")?;
        let nstd = t("norm.std")?;
        let inp = q.remove("inp.weight").expect("preloaded");
        let inp_b = t("inp.bias")?;
        let up_w = t("up.weight")?;
        let up_b = t("up.bias")?;
        let tf_norm = t("tf.norm")?;
        let cpu = matches!(device, Device::Cpu);
        let flat = |t: &Tensor| -> Result<Vec<f32>> {
            if cpu { Ok(t.flatten_all()?.to_vec1::<f32>()?) } else { Ok(Vec::new()) }
        };
        let tf_flat = if cpu {
            let inp_w = inp
                .dequant_cpu_blocks()
                .ok_or_else(|| anyhow::anyhow!("decoder inp not packed q8_0"))?;
            let mut tfl = Vec::with_capacity(layers.len());
            for l in &layers {
                tfl.push(TfLayerFlat {
                    n1: flat(&l.n1)?,
                    n2: flat(&l.n2)?,
                    qkv: l.qkv.clone(),
                    o: l.o.clone(),
                    w1g: l.w1g.clone(),
                    w1u: l.w1u.clone(),
                    w2: l.w2.clone(),
                    ls1: flat(&l.ls1)?,
                    ls2: flat(&l.ls2)?,
                });
            }
            Some(TfFlat {
                inp_w,
                inp_b: flat(&inp_b)?,
                up_w: flat(&up_w)?,
                up_b: flat(&up_b)?,
                tf_norm: flat(&tf_norm)?,
                layers: tfl,
                rope_cos: flat(&rope_cos)?,
                rope_sin: flat(&rope_sin)?,
            })
        } else {
            None
        };
        Ok(Self {
            d,
            dim,
            heads,
            ff,
            window,
            spf,
            sr,
            device: device.clone(),
            winv,
            w_rvq,
            nmean,
            nstd,
            inp,
            inp_b,
            up_w,
            up_b,
            tf_norm,
            layers,
            conv0,
            out_conv,
            out_act,
            stages,
            rope_cos,
            rope_sin,
            rope_n_pos,
            tf_flat,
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
        let prof = std::env::var_os("CRANE_NEUTTS_PROF").is_some();
        let mut tf_ms = 0f64;
        let mut sn_ms = 0f64;
        let mut out = Vec::with_capacity(n * self.spf);
        let mut off = 0usize;
        let mut remaining = n;
        while remaining > 0 {
            // Batch from the start: the transformer's window mask and the
            // overlap-add tails all handle n > 1 (the k>1 path already runs
            // for long sentences once the cache fills), and per-call candle
            // op overhead dominated at k=1 (~3-4 ms/frame).
            let k = remaining.min(TF_FRAMES);
            let t = std::time::Instant::now();
            let flat = std::env::var("CRANE_NEUTTS_FLAT_DEC").map(|v| v == "1").unwrap_or(false);
            let x = if self.tf_flat.is_some() && flat {
                self.transformer_flat(st, &inp[off * self.d..(off + k) * self.d], k)?
            } else {
                self.transformer(st, &inp[off * self.d..(off + k) * self.d], k)?
            };
            tf_ms += t.elapsed().as_secs_f64() * 1e3;
            let t = std::time::Instant::now();
            let audio = self.seanet(st, &x, k)?;
            sn_ms += t.elapsed().as_secs_f64() * 1e3;
            out.extend_from_slice(&audio);
            off += k;
            remaining -= k;
        }
        if prof {
            eprintln!("neutts_mini decoder: transformer {tf_ms:.1} ms, seanet {sn_ms:.1} ms (n={n})");
        }
        Ok(out)
    }

    /// Flat CPU transformer: same arithmetic as [`Decoder::transformer`]
    /// (same `gemm` f32 kernels as candle, same RoPE/softmax order, same q8_0
    /// linear layers) without per-op Tensor dispatch/allocations.
    fn transformer_flat(&self, st: &mut State, inp: &[f32], n: usize) -> Result<Tensor> {
        use super::exec;
        let tf = self.tf_flat.as_ref().unwrap();
        let dim = self.dim;
        let heads = self.heads;
        let dh = dim / heads;
        let t2 = 2 * n;
        let mut x = vec![0f32; n * dim];
        // Same arithmetic as `Q8Linear::forward` on CPU: panel layout (ggml's
        // x86 gemm path) for `m >= 2` with preloaded panel weights, falling
        // back to `gemm` + q8 dequant round trip (bit-identical to candle's
        // `Q8Linear` k_quants path when no panel exists).
        if let Some(pd) = self.inp.panel() {
            if pd.blocks * 32 == self.d && x.len() == n * pd.rows {
                super::q8panel::forward_x(pd, inp, n, &mut x)?;
            } else {
                exec::q8_exec(&self.inp, inp, n, self.d, &mut x, &mut Vec::new())?;
            }
        } else {
            exec::q8_exec(&self.inp, inp, n, self.d, &mut x, &mut Vec::new())?;
        }
        for i in 0..n * dim {
            x[i] += tf.inp_b[i % dim];
        }
        let tail_old = st.up_tail.flatten_all()?.to_vec1::<f32>()?;
        let mut x_up = vec![0f32; t2 * dim];
        for i in 0..n {
            let xr = &x[i * dim..(i + 1) * dim];
            for q in 0..2 {
                let row = &mut x_up[i * 2 * dim + q * dim..i * 2 * dim + (q + 1) * dim];
                if i == 0 {
                    for j in 0..dim {
                        row[j] = xr[j] * tf.up_w[q * dim + j]
                            + tail_old[q * dim + j]
                            + tf.up_b[j];
                    }
                } else {
                    let xp = &x[(i - 1) * dim..i * dim];
                    for j in 0..dim {
                        row[j] = xr[j] * tf.up_w[q * dim + j]
                            + xp[j] * tf.up_w[(2 + q) * dim + j]
                            + tf.up_b[j];
                    }
                }
            }
        }
        let mut tail_new = vec![0f32; 2 * dim];
        for q in 0..2 {
            let xr = &x[(n - 1) * dim..n * dim];
            for j in 0..dim {
                tail_new[q * dim + j] = xr[j] * tf.up_w[(2 + q) * dim + j];
            }
        }
        st.up_tail = Tensor::from_vec(tail_new, (2, dim), &self.device)?;
        let mut x = x_up;
        let m = Self::cached(st);
        let l = m + t2;
        let keep = l.min(self.window - 1);
        let window = self.window;
        let mut mask = vec![f32::NEG_INFINITY; t2 * l];
        for i in 0..t2 {
            let diff = i as isize + m as isize;
            let lo = (diff - window as isize + 1).max(0) as usize;
            let hi = (diff as usize).min(l.saturating_sub(1));
            for j in lo..=hi {
                mask[i * l + j] = 0.0;
            }
        }
        let scale_f = (1.0f64 / (dh as f64).sqrt()) as f32;
        for (li, layer) in tf.layers.iter().enumerate() {
            let h = rms_norm_flat(
                &Tensor::from_vec(x.clone(), (t2, dim), &self.device)?,
                &self.layers[li].n1,
                1e-6,
            )?;
            let h = h.flatten_all()?.to_vec1::<f32>()?;
            let mut qkv = vec![0f32; t2 * 3 * dim];
            exec::q8_exec(&layer.qkv, &h, t2, dim, &mut qkv, &mut Vec::new())?;
            let mut q = vec![0f32; t2 * dim];
            let mut k = vec![0f32; t2 * dim];
            let mut v = vec![0f32; t2 * dim];
            for r in 0..t2 {
                let base = r * 3 * dim;
                q[r * dim..(r + 1) * dim].copy_from_slice(&qkv[base..base + dim]);
                k[r * dim..(r + 1) * dim].copy_from_slice(&qkv[base + dim..base + 2 * dim]);
                v[r * dim..(r + 1) * dim].copy_from_slice(&qkv[base + 2 * dim..base + 3 * dim]);
            }
            let pos: Vec<u32> = (st.pos..st.pos + t2).map(|p| p as u32).collect();
            let mut qr = vec![0f32; t2 * dim];
            let mut kr = vec![0f32; t2 * dim];
            exec::rope_rows(&q, &mut qr, t2, heads, dh, &pos, &tf.rope_cos, &tf.rope_sin);
            exec::rope_rows(&k, &mut kr, t2, heads, dh, &pos, &tf.rope_cos, &tf.rope_sin);
            let mut k_all = vec![0f32; l * dim];
            let mut v_all = vec![0f32; l * dim];
            if m > 0 {
                let kp = st.k[li].flatten_all()?.to_vec1::<f32>()?;
                let vp = st.v[li].flatten_all()?.to_vec1::<f32>()?;
                k_all[..m * dim].copy_from_slice(&kp);
                v_all[..m * dim].copy_from_slice(&vp);
            }
            k_all[m * dim..l * dim].copy_from_slice(&kr);
            v_all[m * dim..l * dim].copy_from_slice(&v);
            let mut kn = vec![0f32; keep * dim];
            let mut vn = vec![0f32; keep * dim];
            kn.copy_from_slice(&k_all[(l - keep) * dim..l * dim]);
            vn.copy_from_slice(&v_all[(l - keep) * dim..l * dim]);
            st.k[li] = Tensor::from_vec(kn, (keep, dim), &self.device)?;
            st.v[li] = Tensor::from_vec(vn, (keep, dim), &self.device)?;

            let mut a = vec![0f32; t2 * dim];
            dec_attn_fused(&qr, &k_all, &v_all, &mut a, t2, l, heads, dh, scale_f, &mask);
            let mut o = vec![0f32; t2 * dim];
            exec::q8_exec(&layer.o, &a, t2, dim, &mut o, &mut Vec::new())?;
            for i in 0..t2 * dim {
                x[i] += o[i] * layer.ls1[i % dim];
            }
            let h = rms_norm_flat(
                &Tensor::from_vec(x.clone(), (t2, dim), &self.device)?,
                &self.layers[li].n2,
                1e-6,
            )?;
            let h = h.flatten_all()?.to_vec1::<f32>()?;
            let mut g = vec![0f32; t2 * self.ff];
            let mut u = vec![0f32; t2 * self.ff];
            exec::q8_exec(&layer.w1g, &h, t2, dim, &mut g, &mut Vec::new())?;
            exec::q8_exec(&layer.w1u, &h, t2, dim, &mut u, &mut Vec::new())?;
            for i in 0..g.len() {
                let xv = g[i];
                g[i] = xv / (1.0 + (-xv).exp()) * u[i];
            }
            let mut o2 = vec![0f32; t2 * dim];
            exec::q8_exec(&layer.w2, &g, t2, self.ff, &mut o2, &mut Vec::new())?;
            for i in 0..t2 * dim {
                x[i] += o2[i] * layer.ls2[i % dim];
            }
        }
        let out = rms_norm_flat(
            &Tensor::from_vec(x, (t2, dim), &self.device)?,
            &self.tf_norm,
            1e-6,
        )?;
        st.pos += t2;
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
            let h = rms_norm_flat(&x, &layer.n1, 1e-6)?;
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
            let h = rms_norm_flat(&x, &layer.n2, 1e-6)?;
            let gu = (layer.w1g.forward(&h)?.silu()? * &layer.w1u.forward(&h)?)?;
            x = (x + layer.w2.forward(&gu)?.broadcast_mul(&layer.ls2)?)?;
        }
        st.pos += t2;
        Ok(rms_norm_flat(&x, &self.tf_norm, 1e-6)?)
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
        // Fused flat-f32 path (default on; CRANE_NEUTTS_FLAT_SEANET=0 reverts).
        static FLAT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let flat = *FLAT.get_or_init(|| {
            std::env::var("CRANE_NEUTTS_FLAT_SEANET").map(|v| v == "1").unwrap_or(false)
        });
        if flat && matches!(self.device, Device::Cpu) {
            return self.seanet_flat(st, x, _n);
        }
        let prof = std::env::var_os("CRANE_NEUTTS_PROF").is_some();
        let (mut t_snake, mut t_conv, mut t_up, mut t_w2, mut t_misc) = (0f64, 0f64, 0f64, 0f64, 0f64);
        let mut tt = std::time::Instant::now();
        let mut hi = 0usize;
        let (mut y, h) = conv1d(&st.hist[hi], x, &self.conv0)?;
        t_conv += tt.elapsed().as_secs_f64() * 1e3;
        st.hist[hi] = h;
        hi += 1;

        for (si, stage) in self.stages.iter().enumerate() {
            tt = std::time::Instant::now();
            y = snake(&y, &stage.act.alpha, &stage.act.inv)?;
            t_snake += tt.elapsed().as_secs_f64() * 1e3;
            tt = std::time::Instant::now();
            let t = y.dim(0)?;
            let z = y.matmul(&stage.w.t()?)?; // [T, 2r*cout]
            t_up += tt.elapsed().as_secs_f64() * 1e3;
            tt = std::time::Instant::now();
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
            t_misc += tt.elapsed().as_secs_f64() * 1e3;

            for r in &stage.res {
                tt = std::time::Instant::now();
                let yr = snake(&y, &r.a1.alpha, &r.a1.inv)?;
                t_snake += tt.elapsed().as_secs_f64() * 1e3;
                tt = std::time::Instant::now();
                let (yr, h) = conv1d(&st.hist[hi], &yr, &r.c1)?;
                t_conv += tt.elapsed().as_secs_f64() * 1e3;
                st.hist[hi] = h;
                hi += 1;
                tt = std::time::Instant::now();
                let yr = snake(&yr, &r.a2.alpha, &r.a2.inv)?;
                t_snake += tt.elapsed().as_secs_f64() * 1e3;
                tt = std::time::Instant::now();
                y = (y + yr.matmul(&r.w2.t()?)?.broadcast_add(&r.b2)?)?;
                t_w2 += tt.elapsed().as_secs_f64() * 1e3;
            }
        }

        tt = std::time::Instant::now();
        y = snake(&y, &self.out_act.alpha, &self.out_act.inv)?;
        t_snake += tt.elapsed().as_secs_f64() * 1e3;
        tt = std::time::Instant::now();
        let (audio, h) = conv1d(&st.hist[hi], &y, &self.out_conv)?;
        t_conv += tt.elapsed().as_secs_f64() * 1e3;
        st.hist[hi] = h;
        tt = std::time::Instant::now();
        let audio = audio.tanh()?;
        t_misc += tt.elapsed().as_secs_f64() * 1e3;
        Ok(audio.flatten_all()?.to_vec1::<f32>()?)
    }

    /// Fused flat-f32 SEANet upsampler: same math as [`Decoder::seanet`],
    /// without the per-op candle dispatch. Bit-identical by construction
    /// (same elementwise op order, same f32 matmuls).
    fn seanet_flat(&self, st: &mut State, x: &Tensor, _n: usize) -> Result<Vec<f32>> {
        let device = &self.device;
        let x_flat = x.flatten_all()?.to_vec1::<f32>()?;
        let t_in = x.dim(0)?;

        // ---- conv0 ----
        let cin0 = self.conv0.w.dim(2)?;
        let cout0 = self.conv0.w.dim(1)?;
        let k0 = self.conv0.w.dim(0)?;
        let hr0 = (k0 - 1) * self.conv0.dil;
        let hist0 = st.hist[0].flatten_all()?.to_vec1::<f32>()?;
        let mut cols0 = vec![0f32; t_in * k0 * cin0];
        im2col_flat(&hist0, &x_flat, &mut cols0, t_in, cin0, k0, self.conv0.dil, hr0);
        let y0 = Tensor::from_vec(cols0, (t_in, k0 * cin0), device)?.matmul(&self.conv0.wmat)?;
        let mut y_flat = y0.flatten_all()?.to_vec1::<f32>()?;
        let conv0_b = self.conv0.b.flatten_all()?.to_vec1::<f32>()?;
        add_bias_flat(&mut y_flat, &conv0_b, t_in, cout0);
        let mut new_hist0 = vec![0f32; hr0 * cin0];
        new_hist_flat(&hist0, &x_flat, &mut new_hist0, hr0, cin0);
        st.hist[0] = Tensor::from_vec(new_hist0, (hr0, cin0), device)?;

        let mut hi = 1usize; // hist[0] consumed

        // ---- workspace buffers, sized once for the largest stage ----
        let mut ys: Vec<f32> = Vec::with_capacity(t_in * 512);
        let mut y_new: Vec<f32> = Vec::with_capacity(t_in * 4096);
        let mut yr: Vec<f32> = Vec::with_capacity(t_in * 256);
        let mut y_after: Vec<f32> = Vec::with_capacity(t_in * 256);

        // ---- stages ----
        for (si, stage) in self.stages.iter().enumerate() {
            let r = stage.r;
            let cout = stage.cout;
            let cin = stage.w.dim(1)?;
            let rows = y_flat.len() / cin;

            // stage head: snake + matmul + overlap-add + bias
            let alpha = stage.act.alpha.flatten_all()?.to_vec1::<f32>()?;
            let inv = stage.act.inv.flatten_all()?.to_vec1::<f32>()?;
            ys.clear();
            ys.resize(y_flat.len(), 0.0);
            snake_flat(&y_flat, &mut ys, &alpha, &inv, rows, cin);
            let z = Tensor::from_slice(&ys, (rows, cin), device)?
                .matmul(&stage.w.t()?)?; // [rows, 2r*cout]
            let z_flat = z.flatten_all()?.to_vec1::<f32>()?;
            y_new.clear();
            y_new.resize(rows * r * cout, 0.0);
            let tail_old = st.tail[si].flatten_all()?.to_vec1::<f32>()?;
            let row_size = r * cout;
            let bias = stage.b.flatten_all()?.to_vec1::<f32>()?;
            for i in 0..rows {
                let a_base = i * 2 * row_size;
                let out_base = i * row_size;
                for j in 0..row_size {
                    let jcol = j % cout;
                    let bprev = if i == 0 {
                        tail_old[j]
                    } else {
                        z_flat[((i - 1) * 2 + 1) * row_size + j]
                    };
                    y_new[out_base + j] = z_flat[a_base + j] + bprev + bias[jcol];
                }
            }
            // tail update: b[last]
            let last_b_base = ((rows - 1) * 2 + 1) * row_size;
            let mut tail_new = vec![0f32; row_size];
            tail_new.copy_from_slice(&z_flat[last_b_base..last_b_base + row_size]);
            st.tail[si] = Tensor::from_vec(tail_new, (r, cout), device)?;

            // move the stage output into y_flat (reuse the same allocation)
            y_flat.clear();
            y_flat.append(&mut y_new);
            let rows_new = rows * r;

            // residuals
            for res in &stage.res {
                let alpha = res.a1.alpha.flatten_all()?.to_vec1::<f32>()?;
                let inv = res.a1.inv.flatten_all()?.to_vec1::<f32>()?;
                let yr_n = y_flat.len();
                if yr.len() < yr_n {
                    yr.clear();
                    yr.resize(yr_n, 0.0);
                }
                snake_flat(&y_flat, &mut yr[..yr_n], &alpha, &inv, rows_new, cout);

                // conv1d
                let c1 = &res.c1;
                let c1_k = c1.w.dim(0)?;
                let c1_hr = (c1_k - 1) * c1.dil;
                let c1_cin = c1.w.dim(2)?;
                let c1_cout = c1.w.dim(1)?;
                let hist = st.hist[hi].flatten_all()?.to_vec1::<f32>()?;
                let cols_n = rows_new * c1_k * c1_cin;
                let mut cols = vec![0f32; cols_n];
                im2col_flat(&hist, &yr[..rows_new * c1_cin], &mut cols, rows_new, c1_cin, c1_k, c1.dil, c1_hr);
                let cols_t = Tensor::from_vec(cols, (rows_new, c1_k * c1_cin), device)?;
                let y_t2 = cols_t.matmul(&c1.wmat)?;
                let mut y_after = y_t2.flatten_all()?.to_vec1::<f32>()?;
                let c1_b = c1.b.flatten_all()?.to_vec1::<f32>()?;
                add_bias_flat(&mut y_after, &c1_b, rows_new, c1_cout);
                let mut new_hist = vec![0f32; c1_hr * c1_cin];
                new_hist_flat(&hist, &yr, &mut new_hist, c1_hr, c1_cin);
                st.hist[hi] = Tensor::from_vec(new_hist, (c1_hr, c1_cin), device)?;
                hi += 1;

                // snake again
                let alpha2 = res.a2.alpha.flatten_all()?.to_vec1::<f32>()?;
                let inv2 = res.a2.inv.flatten_all()?.to_vec1::<f32>()?;
                yr.clear();
                yr.resize(rows_new * c1_cout, 0.0);
                snake_flat(&y_after, &mut yr, &alpha2, &inv2, rows_new, c1_cout);

                // residual add
                let mus = Tensor::from_slice(&yr[..rows_new * c1_cout], (rows_new, c1_cout), device)?
                    .matmul(&res.w2.t()?)?; // [rows, cout]
                let mus_flat = mus.flatten_all()?.to_vec1::<f32>()?;
                let b2 = res.b2.flatten_all()?.to_vec1::<f32>()?;
                // residual add in place — y_flat and mus have the same shape
                for i in 0..y_flat.len() {
                    y_flat[i] += mus_flat[i] + b2[i % cout];
                }
            }
        }

        // out: snake + conv1d + tanh
        let alpha = self.out_act.alpha.flatten_all()?.to_vec1::<f32>()?;
        let inv = self.out_act.inv.flatten_all()?.to_vec1::<f32>()?;
        let cout_last = self.stages.last().unwrap().cout;
        let rows_out = y_flat.len() / cout_last;
        let mut y_out: Vec<f32> = Vec::with_capacity(y_flat.len());
        y_out.resize(y_flat.len(), 0.0);
        snake_flat(&y_flat, &mut y_out, &alpha, &inv, rows_out, cout_last);

        let c = &self.out_conv;
        let c_k = c.w.dim(0)?;
        let c_hr = (c_k - 1) * c.dil;
        let c_cin = c.w.dim(2)?;
        let c_cout = c.w.dim(1)?;
        let hist = st.hist[hi].flatten_all()?.to_vec1::<f32>()?;
        let mut cols = vec![0f32; rows_out * c_k * c_cin];
        im2col_flat(&hist, &y_out, &mut cols, rows_out, c_cin, c_k, c.dil, c_hr);
        let audio_t = Tensor::from_vec(cols, (rows_out, c_k * c_cin), device)?.matmul(&c.wmat)?;
        let mut audio = audio_t.flatten_all()?.to_vec1::<f32>()?;
        let o_b = c.b.flatten_all()?.to_vec1::<f32>()?;
        add_bias_flat(&mut audio, &o_b, rows_out, c_cout);
        let mut new_hist = vec![0f32; c_hr * c_cin];
        new_hist_flat(&hist, &y_out, &mut new_hist, c_hr, c_cin);
        st.hist[hi] = Tensor::from_vec(new_hist, (c_hr, c_cin), device)?;

        tanh_flat(&mut audio);
        Ok(audio)
    }
}
