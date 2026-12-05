// SPDX-License-Identifier: MIT

//! [`Attention`] against a plain-loop reference of llama.cpp's semantics
//! (`llama_model_inkling2::graph::build_layer`), on small random layers: one
//! sliding-window layer and one full layer with dynamic conv taps and `tau`.
//! The sequence crosses the window, the bias extent and the `tau` floor, and
//! runs both in one call and in chunks (conv state, cache base and window
//! trimming).

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{Linear, RmsNorm};

use super::*;

const HIDDEN: usize = 16;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 8;
const D_REL: usize = 4;
const EXTENT: usize = 6;
const WIDTH: usize = 4;
const TOKENS: usize = 20;
const LOG_SCALE: LogScale = LogScale {
    floor: 4.0,
    alpha: 0.3,
};

struct Rng(u64);

impl Rng {
    /// Uniform in `[-1, 1)`.
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn vec(&mut self, n: usize, scale: f32, offset: f32) -> Vec<f32> {
        (0..n).map(|_| offset + scale * self.next()).collect()
    }
}

/// Row-major `[out, in]` weights of one layer, shared by the model and the
/// reference.
struct Weights {
    full: bool,
    norms: [Vec<f32>; 3],
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    wgate: Vec<f32>,
    wrel: Vec<f32>,
    wsink: Vec<f32>,
    k_taps: Vec<f32>,
    v_taps: Vec<f32>,
    /// `[heads, head_dim]`.
    q_scale: Vec<f32>,
    /// `[heads, d_rel]`.
    r_scale: Vec<f32>,
    /// `[extent, d_rel]`.
    rel_bias: Vec<f32>,
    /// `[channels, W]`, the last tap on the current input.
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    out_conv: Vec<f32>,
}

fn dims(full: bool) -> AttnDims {
    AttnDims {
        hidden: HIDDEN,
        num_heads: HEADS,
        num_kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        d_rel: D_REL,
        rel_extent: EXTENT,
        window: (!full).then_some(EXTENT),
        // Low enough that some rows clip and some do not.
        qk_clip: 1.5,
        rel_clip: 1.2,
        rms_eps: 1e-6,
    }
}

fn weights(full: bool, seed: u64) -> Weights {
    let mut g = Rng(seed);
    let (q, kv) = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    Weights {
        full,
        norms: [
            g.vec(HIDDEN, 0.3, 1.0),
            g.vec(HIDDEN, 0.3, 1.0),
            g.vec(HIDDEN, 0.3, 1.0),
        ],
        wq: g.vec(q * HIDDEN, 0.3, 0.0),
        wk: g.vec(kv * HIDDEN, 0.3, 0.0),
        wv: g.vec(kv * HIDDEN, 0.3, 0.0),
        wo: g.vec(HIDDEN * q, 0.3, 0.0),
        wgate: g.vec(q * HIDDEN, 0.5, 0.0),
        wrel: g.vec(HEADS * D_REL * HIDDEN, 0.3, 0.0),
        wsink: g.vec(HEADS * HIDDEN, 0.5, 0.0),
        k_taps: g.vec(KV_HEADS * WIDTH * HIDDEN, 0.2, 0.0),
        v_taps: g.vec(KV_HEADS * WIDTH * HIDDEN, 0.2, 0.0),
        q_scale: g.vec(HEADS * HEAD_DIM, 0.5, 1.0),
        r_scale: g.vec(HEADS * D_REL, 0.5, 1.0),
        rel_bias: g.vec(EXTENT * D_REL, 1.0, 0.0),
        k_conv: g.vec(kv * WIDTH, 0.5, 0.0),
        v_conv: g.vec(kv * WIDTH, 0.5, 0.0),
        out_conv: g.vec(HIDDEN * WIDTH, 0.5, 0.0),
    }
}

fn build(w: &Weights, dtype: DType, dev: &Device) -> Result<Attention> {
    let t = |v: &[f32], shape: (usize, usize)| Tensor::from_slice(v, shape, dev);
    let lin = |v: &[f32], out: usize, inp: usize| -> Result<LinearLayer> {
        Ok(LinearLayer::Standard(Linear::new(t(v, (out, inp))?, None)))
    };
    let norm = |v: &[f32]| -> Result<RmsNorm> {
        Ok(RmsNorm::new(
            Tensor::from_slice(v, HIDDEN, dev)?.to_dtype(dtype)?,
            1e-6,
        ))
    };
    let (q, kv) = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    let norms = if w.full {
        InputNorms::Qkv([norm(&w.norms[0])?, norm(&w.norms[1])?, norm(&w.norms[2])?])
    } else {
        InputNorms::One(norm(&w.norms[0])?)
    };
    let taps = |v: &[f32]| -> Result<Option<(LinearLayer, usize)>> {
        Ok(if w.full {
            Some((lin(v, KV_HEADS * WIDTH, HIDDEN)?, KV_HEADS))
        } else {
            None
        })
    };
    let parts = Parts {
        norms,
        wq: lin(&w.wq, q, HIDDEN)?,
        wk: lin(&w.wk, kv, HIDDEN)?,
        wv: lin(&w.wv, kv, HIDDEN)?,
        wo: lin(&w.wo, HIDDEN, q)?,
        wgate: lin(&w.wgate, q, HIDDEN)?,
        wrel: lin(&w.wrel, HEADS * D_REL, HIDDEN)?,
        wsink: lin(&w.wsink, HEADS, HIDDEN)?,
        wfused: Some(lin(
            &[&w.wq[..], &w.wgate, &w.wrel, &w.wk, &w.wv].concat(),
            2 * q + HEADS * D_REL + 2 * kv,
            HIDDEN,
        )?),
        q_clip: t(&w.q_scale, (HEADS, HEAD_DIM))?,
        rel_clip: t(&w.r_scale, (HEADS, D_REL))?,
        rel_bias: t(&w.rel_bias, (EXTENT, D_REL))?,
        k_conv: ShortConv::new(&t(&w.k_conv, (kv, WIDTH))?, taps(&w.k_taps)?)?,
        v_conv: ShortConv::new(&t(&w.v_conv, (kv, WIDTH))?, taps(&w.v_taps)?)?,
        out_conv: ShortConv::new(&t(&w.out_conv, (HIDDEN, WIDTH))?, None)?,
    };
    Attention::from_parts(dims(w.full), parts)
}

// ── Reference ─────────────────────────────────────────────────────────────

/// `x [n, inp] . w^T` with `w` `[out, inp]`.
fn matmul(x: &[f32], w: &[f32], n: usize, inp: usize, out: usize) -> Vec<f32> {
    let mut y = vec![0f32; n * out];
    for i in 0..n {
        for o in 0..out {
            y[i * out + o] = (0..inp).map(|c| x[i * inp + c] * w[o * inp + c]).sum();
        }
    }
    y
}

fn rms_rows(x: &[f32], width: usize, gain: Option<&[f32]>, eps: f32) -> Vec<f32> {
    x.chunks(width)
        .flat_map(|row| {
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / width as f32 + eps).sqrt();
            row.iter()
                .enumerate()
                .map(move |(c, v)| v * inv * gain.map_or(1.0, |g| g[c]))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// `x * t / max(|x|, t)` per `width`-row, after an optional per-channel scale
/// (`scale` `[rows_per_token * width]`, repeating per token).
fn clip_rows(x: &[f32], width: usize, scale: Option<&[f32]>, t: f32) -> Vec<f32> {
    let per_token = scale.map_or(width, <[f32]>::len);
    x.chunks(width)
        .enumerate()
        .flat_map(|(r, row)| {
            let off = (r * width) % per_token;
            let row: Vec<f32> = row
                .iter()
                .enumerate()
                .map(|(c, v)| v * scale.map_or(1.0, |s| s[off + c]))
                .collect();
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            row.into_iter()
                .map(|v| v * t / norm.max(t))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Short conv of `x` `[n, ch]` from zero history; `taps` `[n, heads * W]`.
fn conv(x: &[f32], ch: usize, w: &[f32], taps: Option<(&[f32], usize)>) -> Vec<f32> {
    let n = x.len() / ch;
    // Input `back` steps before `t`, zero before the first token.
    let at = |t: usize, back: usize, c: usize| t.checked_sub(back).map_or(0.0, |s| x[s * ch + c]);
    let terms = if taps.is_some() {
        2 * WIDTH + 1
    } else {
        WIDTH + 1
    };
    let mut y = vec![0f32; n * ch];
    for t in 0..n {
        for c in 0..ch {
            let mut acc = x[t * ch + c];
            for k in 0..WIDTH {
                acc += w[c * WIDTH + k] * at(t, WIDTH - 1 - k, c);
            }
            if let Some((taps, heads)) = taps {
                let head = c / (ch / heads);
                for lag in 0..WIDTH {
                    acc += taps[t * heads * WIDTH + head * WIDTH + lag] * at(t, lag, c);
                }
            }
            y[t * ch + c] = acc / (terms as f32).sqrt();
        }
    }
    y
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// llama.cpp's layer on `inputs` (Q, K, V rows, `[n, hidden]` each).
// q/k/v/r/w/n/d follow llama.cpp's names.
#[allow(clippy::many_single_char_names)]
fn reference(w: &Weights, inputs: [&[f32]; 3], n: usize) -> Vec<f32> {
    let d = dims(w.full);
    let (q_w, kv_w) = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    let gains = if w.full {
        [&w.norms[0], &w.norms[1], &w.norms[2]]
    } else {
        [&w.norms[0]; 3]
    };
    let xs: Vec<Vec<f32>> = (0..3)
        .map(|i| rms_rows(inputs[i], HIDDEN, Some(gains[i]), 1e-6))
        .collect();
    let (xq, xk, xv) = (&xs[0], &xs[1], &xs[2]);

    let taps = |tw: &[f32], x: &[f32]| matmul(x, tw, n, HIDDEN, KV_HEADS * WIDTH);
    let (k_taps, v_taps) = (taps(&w.k_taps, xk), taps(&w.v_taps, xv));
    let k = conv(
        &matmul(xk, &w.wk, n, HIDDEN, kv_w),
        kv_w,
        &w.k_conv,
        w.full.then_some((k_taps.as_slice(), KV_HEADS)),
    );
    let v = conv(
        &matmul(xv, &w.wv, n, HIDDEN, kv_w),
        kv_w,
        &w.v_conv,
        w.full.then_some((v_taps.as_slice(), KV_HEADS)),
    );
    let mut q = clip_rows(
        &matmul(xq, &w.wq, n, HIDDEN, q_w),
        HEAD_DIM,
        Some(&w.q_scale),
        1.5,
    );
    let mut r = clip_rows(
        &matmul(xq, &w.wrel, n, HIDDEN, HEADS * D_REL),
        D_REL,
        Some(&w.r_scale),
        1.2,
    );
    let k = clip_rows(&k, HEAD_DIM, None, 1.5);
    let v = rms_rows(&v, HEAD_DIM, None, 1e-6);
    if w.full {
        for t in 0..n {
            let tau = 1.0 + 0.3 * ((t as f32 + 1.0) / 4.0).max(1.0).ln();
            q[t * q_w..(t + 1) * q_w].iter_mut().for_each(|x| *x *= tau);
            let rw = HEADS * D_REL;
            r[t * rw..(t + 1) * rw].iter_mut().for_each(|x| *x *= tau);
        }
    }
    let sinks = matmul(xq, &w.wsink, n, HIDDEN, HEADS);
    let gate = matmul(xq, &w.wgate, n, HIDDEN, q_w);

    let mut att = vec![0f32; n * q_w];
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    for i in 0..n {
        for h in 0..HEADS {
            let kvh = h / (HEADS / KV_HEADS);
            let qi = &q[i * q_w + h * HEAD_DIM..][..HEAD_DIM];
            let ri = &r[(i * HEADS + h) * D_REL..][..D_REL];
            let mut logits = Vec::new();
            for j in 0..=i {
                let dist = i - j;
                if d.window.is_some_and(|win| dist >= win) {
                    continue;
                }
                let kj = &k[j * kv_w + kvh * HEAD_DIM..][..HEAD_DIM];
                let mut s: f32 = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
                if dist < EXTENT {
                    s += (0..D_REL)
                        .map(|e| ri[e] * w.rel_bias[dist * D_REL + e])
                        .sum::<f32>();
                }
                logits.push((j, s));
            }
            let sink = sinks[i * HEADS + h];
            let m = logits.iter().map(|&(_, s)| s).fold(sink, f32::max);
            let denom = (sink - m).exp() + logits.iter().map(|&(_, s)| (s - m).exp()).sum::<f32>();
            for &(j, s) in &logits {
                let p = (s - m).exp() / denom;
                for c in 0..HEAD_DIM {
                    att[i * q_w + h * HEAD_DIM + c] += p * v[j * kv_w + kvh * HEAD_DIM + c];
                }
            }
        }
    }
    for (a, g) in att.iter_mut().zip(&gate) {
        *a *= sigmoid(*g);
    }
    conv(
        &matmul(&att, &w.wo, n, q_w, HIDDEN),
        HIDDEN,
        &w.out_conv,
        None,
    )
}

// ── Tests ─────────────────────────────────────────────────────────────────

/// Runs the layer over `inputs` in `chunks`, returning every output row.
fn run(
    attn: &Attention,
    inputs: &[Tensor; 3],
    split: bool,
    chunks: &[usize],
) -> Result<(Vec<f32>, AttnCache)> {
    let dev = inputs[0].device();
    let ls = Some(LOG_SCALE);
    let mut cache = AttnCache::default();
    let mut outs = Vec::new();
    for &n in chunks {
        let start = cache.end();
        let pos = RelPositions::new(attn.dims(), ls, start, n, cache.base(), dev)?;
        let x: Vec<Tensor> = inputs
            .iter()
            .map(|x| x.narrow(0, start, n))
            .collect::<Result<_>>()?;
        let input = if split {
            AttnInput::Split([&x[0], &x[1], &x[2]])
        } else {
            AttnInput::Shared(&x[0])
        };
        outs.push(attn.forward(input, &pos, &mut cache)?);
    }
    let out = Tensor::cat(&outs, 0)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1()?;
    Ok((out, cache))
}

fn max_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0, f32::max)
}

/// A chunk's first row and its outputs.
type ChunkOut = (usize, Vec<f32>);

/// Like [`run`], but chunk `(n, keep)` feeds `n` rows and keeps `keep`: the
/// next chunk starts again right after the kept ones. Returns each chunk's
/// first row and outputs (all `n` rows, kept or not).
fn run_keep(
    attn: &Attention,
    inputs: &[Tensor; 3],
    split: bool,
    chunks: &[(usize, usize)],
) -> Result<(Vec<ChunkOut>, AttnCache)> {
    let dev = inputs[0].device();
    let mut cache = AttnCache::default();
    let mut outs = Vec::new();
    for &(n, keep) in chunks {
        let start = cache.end();
        let pos = RelPositions::new(attn.dims(), Some(LOG_SCALE), start, n, cache.base(), dev)?;
        let x: Vec<Tensor> = inputs
            .iter()
            .map(|x| x.narrow(0, start, n))
            .collect::<Result<_>>()?;
        let input = if split {
            AttnInput::Split([&x[0], &x[1], &x[2]])
        } else {
            AttnInput::Shared(&x[0])
        };
        let out = attn.forward_keep(input, &pos, &mut cache, keep)?;
        outs.push((start, out.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?));
        assert_eq!(cache.end(), start + keep);
    }
    Ok((outs, cache))
}

fn check_layer(dev: &Device, dtype: DType, full: bool, split: bool, tol: f32) -> Result<()> {
    let w = weights(full, if full { 7 } else { 3 });
    let attn = build(&w, dtype, dev)?;
    let mut g = Rng(11);
    let host: Vec<Vec<f32>> = (0..3).map(|_| g.vec(TOKENS * HIDDEN, 1.0, 0.0)).collect();
    let refs = if split {
        [host[0].as_slice(), host[1].as_slice(), host[2].as_slice()]
    } else {
        [host[0].as_slice(); 3]
    };
    let want = reference(&w, refs, TOKENS);
    let inputs = [0, 1, 2].map(|i| {
        Tensor::from_slice(refs[i], (TOKENS, HIDDEN), dev)
            .and_then(|t| t.to_dtype(dtype))
            .expect("input")
    });
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    for chunks in [&[TOKENS][..], &[7, 1, 5, 1, 1, 5], &[1; TOKENS]] {
        let (got, cache) = run(&attn, &inputs, split, chunks)?;
        let err = max_err(&got, &want);
        assert!(
            err <= tol * scale,
            "full={full} split={split} {dtype:?} chunks={chunks:?}: max err {err} (scale {scale})"
        );
        assert_eq!(cache.end(), TOKENS);
        if !full && chunks.len() > 1 {
            // Trimmed to the last window - 1 keys once twice that many piled up.
            assert!(cache.base() > 0, "sliding cache never trimmed");
        }
    }
    // Speculative verification: chunks that keep only some of their rows
    // (across window trims), every row still equal to the reference, and the
    // discarded rows fed again by the next chunk.
    let spec = [(7, 7), (6, 2), (5, 3), (8, 1), (1, 1), (6, 6)];
    let (chunks, cache) = run_keep(&attn, &inputs, split, &spec)?;
    for (start, got) in &chunks {
        let want = &want[start * HIDDEN..start * HIDDEN + got.len()];
        let err = max_err(got, want);
        assert!(
            err <= tol * scale,
            "full={full} split={split} {dtype:?} keep chunk at {start}: max err {err} (scale {scale})"
        );
    }
    assert_eq!(cache.end(), TOKENS);
    Ok(())
}

fn check_all(dev: &Device, dtype: DType, tol: f32) -> Result<()> {
    for (full, split) in [(false, false), (false, true), (true, false), (true, true)] {
        check_layer(dev, dtype, full, split, tol)?;
    }
    Ok(())
}

#[test]
fn attention_matches_reference_on_cpu() -> Result<()> {
    check_all(&Device::Cpu, DType::F32, 1e-5)?;
    check_all(&Device::Cpu, DType::F16, 2e-2)
}

#[cfg(feature = "sycl")]
#[test]
fn sycl_attention_matches_reference() -> Result<()> {
    if !candle_core::utils::sycl_is_available() {
        return Ok(());
    }
    let dev = Device::new_sycl(0)?;
    check_all(&dev, DType::F32, 1e-4)?;
    check_all(&dev, DType::F16, 2e-2)
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_attention_matches_reference() -> Result<()> {
    let Ok(dev) = Device::new_cuda(0) else {
        return Ok(());
    };
    check_all(&dev, DType::F32, 1e-3)?;
    check_all(&dev, DType::F16, 2e-2)
}

#[cfg(feature = "metal")]
#[test]
fn metal_attention_matches_reference() -> Result<()> {
    if !candle_core::utils::metal_is_available() {
        return Ok(());
    }
    let dev = Device::new_metal(0)?;
    check_all(&dev, DType::F32, 1e-4)?;
    check_all(&dev, DType::F16, 2e-2)
}

/// Bias index by hand: extent 3, window 3 vs full, base 1, queries at 3..5.
#[test]
fn rel_positions_by_hand() -> Result<()> {
    let mut d = dims(false);
    d.rel_extent = 3;
    d.window = Some(3);
    let (zero, masked) = (3u32, 4u32);
    let pos = RelPositions::new(&d, Some(LOG_SCALE), 3, 2, 1, &Device::Cpu)?;
    // Keys at 1..=4; query 3 sees distances 2, 1, 0, -; query 4: 3, 2, 1, 0.
    let want = [[2, 1, 0, masked], [masked, 2, 1, 0]];
    assert_eq!(
        pos.index.to_vec2::<u32>()?,
        want.map(|r| r.to_vec()).to_vec()
    );
    assert!(pos.tau.is_none(), "sliding layers take no tau");

    d.window = None;
    let pos = RelPositions::new(&d, Some(LOG_SCALE), 3, 2, 1, &Device::Cpu)?;
    let want = [[2, 1, 0, masked], [zero, 2, 1, 0]];
    assert_eq!(
        pos.index.to_vec2::<u32>()?,
        want.map(|r| r.to_vec()).to_vec()
    );
    // tau = 1 + 0.3 ln(max(1, (pos + 1) / 4)): 1 at pos 3, 1 + 0.3 ln(1.25) at 4.
    let tau = pos
        .tau
        .expect("full layers take tau")
        .flatten_all()?
        .to_vec1::<f32>()?;
    assert!((tau[0] - 1.0).abs() < 1e-6 && (tau[1] - (1.0 + 0.3 * 1.25f32.ln())).abs() < 1e-6);
    Ok(())
}

#[test]
fn positions_must_match_the_cache() -> Result<()> {
    let w = weights(false, 3);
    let attn = build(&w, DType::F32, &Device::Cpu)?;
    let x = Tensor::zeros((2, HIDDEN), DType::F32, &Device::Cpu)?;
    let pos = RelPositions::new(attn.dims(), None, 5, 2, 0, &Device::Cpu)?;
    let err = attn
        .forward(AttnInput::Shared(&x), &pos, &mut AttnCache::default())
        .expect_err("stale positions must be refused");
    assert!(err.to_string().contains("do not match the cache"), "{err}");
    Ok(())
}
