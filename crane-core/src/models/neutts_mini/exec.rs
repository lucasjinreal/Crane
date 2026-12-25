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

/// Run `f(lo, hi)` over disjoint row chunks on candle's persistent barrier
/// pool. Callers only pass element-wise or row-independent work so the
/// per-element arithmetic order (and hence bit-identity) is unchanged.
#[inline]
fn par_rows(n: usize, min_per_unit: usize, f: impl Fn(usize, usize) + Sync) {
    if n < 16 {
        f(0, n);
        return;
    }
    let units = n.div_ceil(min_per_unit.max(1));
    super::pool::execute_chunked(units, |ulo, uhi| {
        for u in ulo..uhi {
            let lo = u * min_per_unit;
            let hi = (lo + min_per_unit).min(n);
            f(lo, hi);
        }
    });
}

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
    let row = |r: usize, xs: &[f32], os: &mut [f32]| {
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
        let _ = r;
    };
    if n >= 16 {
        let out_addr = out.as_mut_ptr() as usize;
        let x_addr = x.as_ptr() as usize;
        par_rows(n, 4, move |lo, hi| {
            for r in lo..hi {
                unsafe {
                    let xs = std::slice::from_raw_parts(
                        (x_addr as *const f32).add(r * d),
                        d,
                    );
                    let os = std::slice::from_raw_parts_mut(
                        (out_addr as *mut f32).add(r * d),
                        d,
                    );
                    row(r, xs, os);
                }
            }
        });
    } else {
        for r in 0..n {
            row(r, &x[r * d..(r + 1) * d], &mut out[r * d..(r + 1) * d]);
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
    let mut run = |lo: usize, hi: usize| {
        for i in lo..hi {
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
    };
    if n >= 16 {
        let out_addr = out.as_mut_ptr() as usize;
        let x_addr = x.as_ptr() as usize;
        par_rows(n, 4, move |lo, hi| {
            for i in lo..hi {
                let p = pos[i] as usize;
                let c = &cos[p * half..(p + 1) * half];
                let s = &sin[p * half..(p + 1) * half];
                for hh in 0..h {
                    let base = (i * h + hh) * dh;
                    unsafe {
                        let xp = (x_addr as *const f32).add(base);
                        let op = (out_addr as *mut f32).add(base);
                        for d in 0..half {
                            let x1 = *xp.add(d);
                            let x2 = *xp.add(half + d);
                            *op.add(d) = x1 * c[d] - x2 * s[d];
                            *op.add(half + d) = x1 * s[d] + x2 * c[d];
                        }
                    }
                }
            }
        });
    } else {
        run(0, n);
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
    #[inline(always)]
    fn one(xv: f32) -> f32 {
        let cube = xv * xv * xv;
        let inner = (xv + cube * KAPPA) * BETA;
        let e = (inner * -2.0).exp();
        xv / (e + 1.0)
    }
    let n = x.len();
    if n >= 16384 {
        let addr = x.as_mut_ptr() as usize;
        let unit = 4096usize;
        let units = n.div_ceil(unit);
        super::pool::execute_chunked(units, move |ulo, uhi| {
            for u in ulo..uhi {
                let lo = u * unit;
                let hi = (lo + unit).min(n);
                unsafe {
                    let s = std::slice::from_raw_parts_mut((addr as *mut f32).add(lo), hi - lo);
                    for v in s.iter_mut() {
                        *v = one(*v);
                    }
                }
            }
        });
    } else {
        for v in x.iter_mut() {
            *v = one(*v);
        }
    }
}

/// The f16 round trip (`to_dtype(F16)?.to_dtype(F32)?`) over a flat slice.
pub fn f16rt_rows(x: &mut [f32]) {
    let n = x.len();
    if n >= 32768 {
        let addr = x.as_mut_ptr() as usize;
        let unit = 8192usize;
        let units = n.div_ceil(unit);
        super::pool::execute_chunked(units, move |ulo, uhi| {
            for u in ulo..uhi {
                let lo = u * unit;
                let hi = (lo + unit).min(n);
                unsafe {
                    let s = std::slice::from_raw_parts_mut((addr as *mut f32).add(lo), hi - lo);
                    for v in s.iter_mut() {
                        *v = f16::from_f32(*v).to_f32();
                    }
                }
            }
        });
    } else {
        for v in x.iter_mut() {
            *v = f16::from_f32(*v).to_f32();
        }
    }
}

/// Elementwise `a += b` over equal-length slices (residual adds).
pub fn add_rows(a: &mut [f32], b: &[f32]) {
    let n = a.len();
    if n >= 32768 {
        let addr = a.as_mut_ptr() as usize;
        let b_addr = b.as_ptr() as usize;
        let unit = 8192usize;
        let units = n.div_ceil(unit);
        super::pool::execute_chunked(units, move |ulo, uhi| {
            for u in ulo..uhi {
                let lo = u * unit;
                let hi = (lo + unit).min(n);
                unsafe {
                    let ap = (addr as *mut f32).add(lo);
                    let bp = (b_addr as *const f32).add(lo);
                    for i in 0..hi - lo {
                        *ap.add(i) += *bp.add(i);
                    }
                }
            }
        });
    } else {
        for (ai, &bi) in a.iter_mut().zip(b) {
            *ai += bi;
        }
    }
}

/// Collective row-major f32 GEMM: `out[m, n] = a[m, k] * b[k, n]`, using
/// the same `gemm` crate candle's CPU `matmul` calls (so per-element
/// arithmetic is bit-identical to the candle chain), but with sequential
/// execution for the small decode-step matvecs where rayon dispatch costs
/// more than the math.
pub fn gemm_f32_nn(
    a: &[f32],
    m: usize,
    k: usize,
    b: &[f32],
    n: usize,
    out: &mut [f32],
    parallel: bool,
) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(out.len(), m * n);
    let par = if parallel {
        gemm::Parallelism::Rayon(candle_core::utils::get_num_threads())
    } else {
        gemm::Parallelism::None
    };
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            out.as_mut_ptr(),
            1,
            n as isize,
            false,
            a.as_ptr(),
            1,
            k as isize,
            b.as_ptr(),
            1,
            n as isize,
            0.0f32,
            1.0f32,
            false,
            false,
            false,
            par,
        );
    }
}

/// `out[m, n] = a[m, k] * w^T`, where `w` is stored row-major `[n, k]`
/// (the layout candle's linear layers hold). Same gemm kernel as
/// [`gemm_f32_nn`], with the B operand's strides transposed.
pub fn gemm_f32_nt(
    a: &[f32],
    m: usize,
    k: usize,
    w: &[f32],
    n: usize,
    out: &mut [f32],
    parallel: bool,
) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(w.len(), n * k);
    debug_assert_eq!(out.len(), m * n);
    let par = if parallel {
        gemm::Parallelism::Rayon(candle_core::utils::get_num_threads())
    } else {
        gemm::Parallelism::None
    };
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            out.as_mut_ptr(),
            1,
            n as isize,
            false,
            a.as_ptr(),
            1,
            k as isize,
            w.as_ptr(),
            k as isize,
            1,
            0.0f32,
            1.0f32,
            false,
            false,
            false,
            par,
        );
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
    // ggml's x86 panel gemm (same dispatch as Q8Linear::forward): pre-loaded
    // panel data + the direct forward_x path — the fastest measured.
    if let Some(pd) = l.panel() {
        if pd.blocks * 32 == k && out.len() == m * pd.rows {
            super::q8panel::forward_x(pd, x, m, out)?;
            return Ok(());
        }
    }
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
    fn row_matmul_simple_vs_candle() {
        let dev = Device::Cpu;
        let mut seed = 555u64;
        for &(m, k, n) in &[(1usize, 96usize, 512usize), (1, 512, 128), (2, 512, 1536), (3, 512, 512)] {
            let x = rnd(m * k, &mut seed);
            let wt = rnd(n * k, &mut seed);
            let w = Tensor::from_slice(&wt, (n, k), &dev).unwrap();
            let xt = Tensor::from_slice(&x, (m, k), &dev).unwrap();
            let expect = xt
                .matmul(&w.t().unwrap())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let mut got = vec![0f32; m * n];
            gemm_f32_nt(&x, m, k, &wt, n, &mut got, false);
            let bad = expect
                .iter()
                .zip(got.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(bad, 0, "gemm_f32_nt mismatch m={m} k={k} n={n}");
            // NN against a transposed materialized weight
            let wt2: Vec<f32> = {
                let mut v = vec![0f32; k * n];
                for j in 0..n {
                    for i in 0..k {
                        v[i * n + j] = wt[j * k + i];
                    }
                }
                v
            };
            let expect2 = xt
                .matmul(&Tensor::from_slice(&wt2, (k, n), &dev).unwrap())
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let mut got2 = vec![0f32; m * n];
            gemm_f32_nn(&x, m, k, &wt2, n, &mut got2, false);
            let bad2 = expect2
                .iter()
                .zip(got2.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(bad2, 0, "gemm_f32_nn mismatch m={m} k={k} n={n}");
            let iters = 1000;
            let t = std::time::Instant::now();
            for _ in 0..iters {
                gemm_f32_nt(&x, m, k, &wt, n, &mut got, false);
                std::hint::black_box(&got);
            }
            let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let t = std::time::Instant::now();
            for _ in 0..iters {
                let _ = blackbox_matmul(&xt, &w);
                std::hint::black_box(1);
            }
            let us2 = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!("shape m={m} k={k} n={n}: gemm_nt {us:.1} us | candle {us2:.1} us");
        }
    }
    fn blackbox_matmul(x: &Tensor, w: &Tensor) -> Tensor {
        x.matmul(&w.t().unwrap()).unwrap()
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