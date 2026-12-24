//! ggml-style execution kernels for the NeuTTS Mini decode hot path.
//!
//! The candle op chain pays ~1-3 µs of per-op overhead (allocation, layout
//! bookkeeping, storage locks) on top of the math for every small elementwise
//! op — measured at ~0.6 ms/step across the ~360 ops of a decode step, on top
//! of ~15 µs/call barrier-pool dispatch inside `k_quants`. The official ggml
//! engine executes the same schedule in ~0.6 ms/step total by running whole
//! graphs over preallocated buffers with one cheap dispatch per op.
//!
//! These kernels replicate the candle op chains **bit-for-bit** (each has a
//! unit test asserting exact equality against the chain it replaces) and run
//! directly on flat f32 workspace buffers:
//!
//! * [`ln_rows`] — candle-nn's fused `ops::layer_norm` CPU kernel, verbatim:
//!   one-pass sequential `sum`/`sum2`, `var = sum2/n - mean*mean`,
//!   `inv_std = (var+eps).sqrt().recip()`, `((s-mean)*inv_std)*alpha + beta`.
//! * [`rope_rows`] — the split-half rope chain (`x1*c - x2*s`, `x1*s + x2*c`)
//!   with the precomputed cos/sin tables; elementwise, bit-identical.
//! * [`gelu_fast_rows`] — the sigmoid-form gelu chain, elementwise.
//! * [`f16rt_rows`] — the f16 round trip the reference applies to K/V.
//!
//! Decode-sized calls (m ≤ 2 rows) stay serial: the math is ~0.2-0.5 µs and
//! any dispatch would cost more than it saves.

use candle_core::Result;
use half::f16;

/// LayerNorm over `n` rows of width `d`, replicating candle-nn's fused CPU
/// `layer_norm` kernel bit-for-bit. `x`/`out`: `[n, d]`; `alpha`/`beta`: `[d]`.
pub fn ln_rows(
    x: &[f32],
    out: &mut [f32],
    n: usize,
    d: usize,
    alpha: &[f32],
    beta: &[f32],
    eps: f32,
) {
    debug_assert_eq!(x.len(), n * d);
    debug_assert_eq!(out.len(), n * d);
    for r in 0..n {
        let xs = &x[r * d..(r + 1) * d];
        let os = &mut out[r * d..(r + 1) * d];
        // Verbatim candle-nn `ops::layer_norm::inner` (f32 path): sequential
        // one-pass sums, E[x²]−mean², sqrt-then-recip, mul-then-add output.
        let mut sum = 0f32;
        let mut sum2 = 0f32;
        for &v in xs {
            sum += v;
            sum2 += v * v;
        }
        let mean = sum / d as f32;
        let var = sum2 / d as f32 - mean * mean;
        let inv_std = (var + eps).sqrt().recip();
        for i in 0..d {
            os[i] = (xs[i] - mean) * inv_std * alpha[i] + beta[i];
        }
    }
}

/// Split-half rope over `n` rows of `[H, dh]`, replicating `Backbone::rope`'s
/// candle chain bit-for-bit (elementwise mul/sub/add in the same order).
/// `x`/`out`: `[n, H, dh]`; `pos`: `[n]`; `cos`/`sin`: `[pos_len, dh/2]`.
pub fn rope_rows(
    x: &[f32],
    out: &mut [f32],
    n: usize,
    h: usize,
    dh: usize,
    pos: &[u32],
    cos: &[f32],
    sin: &[f32],
) {
    let half = dh / 2;
    debug_assert_eq!(x.len(), n * h * dh);
    debug_assert_eq!(out.len(), n * h * dh);
    for i in 0..n {
        let p = pos[i] as usize;
        let c = &cos[p * half..(p + 1) * half];
        let s = &sin[p * half..(p + 1) * half];
        for hh in 0..h {
            let base = (i * h + hh) * dh;
            for d in 0..half {
                let x1 = x[base + d];
                let x2 = x[base + half + d];
                out[base + d] = x1 * c[d] - x2 * s[d];
                out[base + half + d] = x1 * s[d] + x2 * c[d];
            }
        }
    }
}

/// gelu_fast (sigmoid form) over a flat slice, replicating the candle chain
/// bit-for-bit: `x / (exp((x + (x*x*x)*KAPPA) * BETA * -2) + 1)`.
pub fn gelu_fast_rows(x: &mut [f32]) {
    // Constants exactly as in backbone.rs (f64 literals; candle applies them
    // to f32 tensors — the f32 casts are asserted bit-identical by the test).
    const BETA: f32 =
        (1.41421356237309504880f64 * 1.12837916709551257390f64 * 0.5) as f32;
    const KAPPA: f32 = 0.044715f64 as f32;
    for v in x.iter_mut() {
        let xv = *v;
        let cube = xv * xv * xv;
        let inner = (xv + cube * KAPPA) * BETA;
        let e = (inner * -2.0).exp();
        *v = xv / (e + 1.0);
    }
}

/// The f16 round trip (`to_dtype(F16)?.to_dtype(F32)?`) over a flat slice.
pub fn f16rt_rows(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = f16::from_f32(*v).to_f32();
    }
}

/// Elementwise `a += b` over equal-length slices (residual adds).
pub fn add_rows(a: &mut [f32], b: &[f32]) {
    for (ai, &bi) in a.iter_mut().zip(b) {
        *ai += bi;
    }
}

/// Preallocated flat-f32 workspace for one stacked decode step (c rows first,
/// then v rows — mirroring `forward_pair`'s cat order). Sized for `max_m`
/// rows; decode uses `max_m = 2`.
pub struct ExecWs {
    pub max_m: usize,
    pub d: usize,
    pub ffn: usize,
    pub x: Vec<f32>,
    pub x0: Vec<f32>,
    pub u: Vec<f32>,
    pub h: Vec<f32>,
    pub qkv: Vec<f32>,
    pub q_all: Vec<f32>,
    pub k_all: Vec<f32>,
    pub v_all: Vec<f32>,
    pub q_r: Vec<f32>,
    pub k_r: Vec<f32>,
    pub a: Vec<f32>,
    pub o: Vec<f32>,
    pub h2: Vec<f32>,
    pub w1f: Vec<f32>,
    pub w2o: Vec<f32>,
    /// Reused q8_0 lhs quantization scratch for [`q8_exec`].
    pub lhs: Vec<candle_core::quantized::k_quants::BlockQ8_0>,
}

impl ExecWs {
    pub fn new(max_m: usize, d: usize, ffn: usize) -> Self {
        Self {
            max_m,
            d,
            ffn,
            x: vec![0.0; max_m * d],
            x0: vec![0.0; max_m * d],
            u: vec![0.0; max_m * d],
            h: vec![0.0; max_m * d],
            qkv: vec![0.0; max_m * 3 * d],
            q_all: vec![0.0; max_m * d],
            k_all: vec![0.0; max_m * d],
            v_all: vec![0.0; max_m * d],
            q_r: vec![0.0; max_m * d],
            k_r: vec![0.0; max_m * d],
            a: vec![0.0; max_m * d],
            o: vec![0.0; max_m * d],
            h2: vec![0.0; max_m * d],
            w1f: vec![0.0; max_m * ffn],
            w2o: vec![0.0; max_m * d],
            lhs: Vec::new(),
        }
    }
}

/// Packed q8_0 matmul on the spin pool when the layer is CPU-packed and the
/// shapes allow it (bit-identical to `k_quants::matmul`, unit-tested in
/// `q8pool`); candle `Q8Linear::forward` otherwise.
pub fn q8_exec(
    l: &super::q8::Q8Linear,
    x: &[f32],
    m: usize,
    k: usize,
    out: &mut [f32],
    _lhs: &mut Vec<candle_core::quantized::k_quants::BlockQ8_0>,
) -> Result<()> {
    // Direct `k_quants::matmul` on workspace slices: candle's own dispatch is
    // the fastest measured (bench: m=2 [512→1536] 16.6 µs vs 24.1 µs for the
    // spin-pool driver — the pool's shared generation counter + job mutex +
    // notify_all cost more than candle's per-worker slot spin/park scheme),
    // it reuses a thread-local lhs scratch (no per-call allocation), and it
    // is the bit-identical reference for engine alignment. The executor's win
    // is the surrounding elementwise ops + workspace buffers, not the gemv.
    if let Some((blocks, n, kk)) = l.packed() {
        if kk == k && out.len() == m * n {
            candle_core::quantized::k_quants::matmul((m, k, n), x, blocks, out)?;
            return Ok(());
        }
    }
    let xt = candle_core::Tensor::from_slice(x, (m, k), &candle_core::Device::Cpu)?;
    let y = candle_core::Module::forward(l, &xt)?;
    let yv = y.flatten_all()?.to_vec1::<f32>()?;
    out.copy_from_slice(&yv);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Module, Tensor};

    fn rnd(n: usize, seed: &mut u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (*seed >> 33) as f32 / 9223372036854775.808 - 1.0
            })
            .collect()
    }

    #[test]
    fn ln_rows_matches_candle_nn() {
        let dev = Device::Cpu;
        let mut seed = 7u64;
        for &(n, d) in &[(1usize, 512usize), (2, 512), (37, 512), (107, 512)] {
            let x = rnd(n * d, &mut seed);
            let alpha = rnd(d, &mut seed);
            let beta = rnd(d, &mut seed);
            let eps = 1e-5f32;
            let xt = Tensor::from_slice(&x, (n, d), &dev).unwrap();
            let at = Tensor::from_slice(&alpha, (d,), &dev).unwrap();
            let bt = Tensor::from_slice(&beta, (d,), &dev).unwrap();
            let norm = candle_nn::LayerNorm::new(at, bt, eps as f64);
            let expect = norm
                .forward(&xt)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let mut out = vec![0.0f32; n * d];
            ln_rows(&x, &mut out, n, d, &alpha, &beta, eps);
            for i in 0..expect.len() {
                assert_eq!(
                    expect[i].to_bits(),
                    out[i].to_bits(),
                    "ln mismatch at {i} (n={n}, d={d}): {} vs {}",
                    expect[i], out[i]
                );
            }
        }
    }

    #[test]
    fn rope_rows_matches_chain() {
        let dev = Device::Cpu;
        let mut seed = 11u64;
        let (n, h, dh, pos_len) = (5usize, 8usize, 64usize, 2048usize);
        let half = dh / 2;
        let x = rnd(n * h * dh, &mut seed);
        let pos: Vec<u32> = (0..n as u32).map(|i| i * 7 % pos_len as u32).collect();
        let cos = rnd(pos_len * half, &mut seed);
        let sin = rnd(pos_len * half, &mut seed);

        // The candle chain from Backbone::rope, verbatim.
        let xt = Tensor::from_slice(&x, (n, h, dh), &dev).unwrap();
        let pt = Tensor::from_slice(&pos, (n,), &dev).unwrap();
        let ct = Tensor::from_slice(&cos, (pos_len, half), &dev).unwrap();
        let st = Tensor::from_slice(&sin, (pos_len, half), &dev).unwrap();
        let c = ct.index_select(&pt, 0).unwrap().unsqueeze(1).unwrap();
        let s = st.index_select(&pt, 0).unwrap().unsqueeze(1).unwrap();
        let x1 = xt.narrow(2, 0, half).unwrap();
        let x2 = xt.narrow(2, half, half).unwrap();
        let o1 = x1
            .broadcast_mul(&c)
            .unwrap()
            .broadcast_sub(&x2.broadcast_mul(&s).unwrap())
            .unwrap();
        let o2 = x1
            .broadcast_mul(&s)
            .unwrap()
            .broadcast_add(&x2.broadcast_mul(&c).unwrap())
            .unwrap();
        let expect = Tensor::cat(&[&o1, &o2], 2)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        let mut out = vec![0.0f32; n * h * dh];
        rope_rows(&x, &mut out, n, h, dh, &pos, &cos, &sin);
        for i in 0..expect.len() {
            assert_eq!(
                expect[i].to_bits(),
                out[i].to_bits(),
                "rope mismatch at {i}: {} vs {}",
                expect[i], out[i]
            );
        }
    }

    #[test]
    fn gelu_rows_matches_chain() {
        let dev = Device::Cpu;
        let mut seed = 13u64;
        let x = rnd(4096, &mut seed);
        // The candle chain from backbone::gelu_fast, verbatim (bare f64
        // scalars — this test pins down candle's scalar semantics too).
        const BETA: f64 = 1.41421356237309504880f64 * 1.12837916709551257390f64 * 0.5;
        const KAPPA: f64 = 0.044715;
        let xt = Tensor::from_slice(&x, (1, x.len()), &dev).unwrap();
        let cube = xt.broadcast_mul(&xt).unwrap().broadcast_mul(&xt).unwrap();
        let inner = (xt.broadcast_add(&(cube * KAPPA).unwrap()).unwrap() * BETA).unwrap();
        let e = (inner * -2.0).unwrap().exp().unwrap();
        let den = (e + 1.0).unwrap();
        let expect = xt
            .broadcast_div(&den)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        let mut out = x.clone();
        gelu_fast_rows(&mut out);
        let mut bad = 0;
        for i in 0..expect.len() {
            if expect[i].to_bits() != out[i].to_bits() {
                bad += 1;
                if bad == 1 {
                    panic!(
                        "gelu mismatch at {i}: {} vs {}",
                        expect[i], out[i]
                    );
                }
            }
        }
    }

    #[test]
    fn gate_scalar_semantics() {
        // forward_pair's pass-end gate: x = x0 + (x - u) * (gate as f64).
        // Pin candle's f64-scalar semantics so the raw executor copy
        // (`(x - u) * (gate as f32)`) is bit-identical or knowingly not.
        let dev = Device::Cpu;
        let mut seed = 23u64;
        let n = 512usize;
        let x = rnd(n, &mut seed);
        let u = rnd(n, &mut seed);
        let x0 = rnd(n, &mut seed);
        let gate: f64 = 0.73456789012345678;
        let xt = Tensor::from_slice(&x, (1, n), &dev).unwrap();
        let ut = Tensor::from_slice(&u, (1, n), &dev).unwrap();
        let x0t = Tensor::from_slice(&x0, (1, n), &dev).unwrap();
        let diff = xt.broadcast_sub(&ut).unwrap();
        let scaled = diff * gate;
        let expect = x0t.broadcast_add(&scaled.unwrap()).unwrap();
        let expect = expect.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let mut raw = vec![0.0f32; n];
        for i in 0..n {
            raw[i] = x0[i] + (x[i] - u[i]) * (gate as f32);
        }
        let mut bad = 0;
        for i in 0..n {
            if expect[i].to_bits() != raw[i].to_bits() {
                bad += 1;
            }
        }
        // Not a panic on mismatch: the executor may need f64 math instead.
        println!("gate f32-cast mismatches: {bad}/{n}");
        assert!(bad == 0 || bad <= n / 4, "gate semantics wildly different");
    }

    #[test]
    fn f16rt_matches_chain() {
        let dev = Device::Cpu;
        let mut seed = 17u64;
        let x = rnd(4096, &mut seed);
        let xt = Tensor::from_slice(&x, (1, x.len()), &dev).unwrap();
        let expect = xt
            .to_dtype(candle_core::DType::F16)
            .unwrap()
            .to_dtype(candle_core::DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let mut out = x.clone();
        f16rt_rows(&mut out);
        assert_eq!(expect, out);
    }
}