//! Fused CPU attention over the raw KV-cache storage.
//!
//! Replaces the ~18-op candle chain in `attend_one` (narrow views, permute,
//! contiguous copies, two bmms, scale, mask broadcast-add, the five-op
//! softmax chain, and the output permute/reshape) with one serial pass over
//! the (head, row) items that reads the cache storages in place. The
//! surrounding op dispatch — not the math — dominated decode: the chain
//! spent ~64 µs of overhead per branch per app against ~19 µs of bmm+softmax.
//! The inner loops are hand-written AVX2 (QK vectorized over cache columns,
//! AV over head dims); the softmax stays scalar because candle's `vec_sum`
//! reduction order must be replicated exactly. Serial on purpose: a spin
//! pool measured *slower* under background load (workers fight the
//! scheduler for the same cores the dispatcher needs).
//!
//! Arithmetic order mirrors the candle chain bit-for-bit (asserted by
//! `fused_attn_matches_candle_chain`): sequential-k dot products, scalar
//! libm `exp`, sequential softmax max/sum, per-element `e / sum` division,
//! and sequential-j AV accumulation. Masked columns (j > n_past + i) are
//! skipped rather than added as zeros — `exp(-inf) = 0` and adding `+0.0`
//! never perturbs a non-negative partial sum, so the results agree exactly.
//!
//! Only the CPU device uses this path; CUDA keeps the candle op chain.

use super::pool::{self, Job};

thread_local! {
    static SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Sum in candle's `vec_sum` order (AVX2 f32): 32 partials by `m & 31`
/// over the first `np = n_kv & !31` elements, the `CurrentCpu::vec_reduce`
/// tree over the 4×8 lanes, then the tail added sequentially. `scratch`
/// holds the exp values in `[0, nj)` and zeros in `[nj, n_kv)` (adding
/// +0.0 never perturbs a partial sum). A plain sequential fold only agrees
/// on peaked distributions (tiny tails round away); at n_kv >= 256 the
/// difference is systematic.
fn vec_sum_ordered(scratch: &[f32], n_kv: usize) -> f32 {
    let np = n_kv & !31;
    let mut partial = [0.0f32; 32];
    for j in 0..np {
        partial[j & 31] += scratch[j];
    }
    // vec_reduce: stage1 x0+=x1, x2+=x3; stage2 x0+=x2; 128-fold
    // t0[l] = x0''[l] + x0''[l+4]; y = (t0_0+t0_1)+(t0_2+t0_3).
    #[inline(always)]
    fn red(l: usize, p: &[f32; 32]) -> f32 {
        let a = (p[l] + p[8 + l]) + (p[16 + l] + p[24 + l]);
        let b = (p[4 + l] + p[12 + l]) + (p[20 + l] + p[28 + l]);
        a + b
    }
    let mut sum =
        (red(0, &partial) + red(1, &partial)) + (red(2, &partial) + red(3, &partial));
    for j in np..n_kv {
        sum += scratch[j];
    }
    sum
}

/// Shared softmax tail: exp(x - max) in place (scalar libm expf), zero the
/// masked columns, `vec_sum_ordered`, then `p = e / sum` in place (single
/// rounding per element, matching `broadcast_div`). Returns nothing;
/// `scratch[0, nj)` ends up holding the probabilities.
fn softmax_shared(scratch: &mut [f32], nj: usize, n_kv: usize) {
    let mut m = f32::NEG_INFINITY;
    for j in 0..nj {
        m = m.max(scratch[j]);
    }
    for j in 0..nj {
        scratch[j] = (scratch[j] - m).exp();
    }
    for j in nj..n_kv {
        scratch[j] = 0.0;
    }
    let sum = vec_sum_ordered(scratch, n_kv);
    for j in 0..nj {
        scratch[j] = scratch[j] / sum;
    }
}

/// One (head, row) attention item, scalar reference: scores → softmax → AV.
#[allow(clippy::too_many_arguments)]
fn attn_item_scalar(
    q: &[f32],
    q_off: usize,
    i: usize,
    hh: usize,
    k: &[f32],
    v: &[f32],
    h: usize,
    dh: usize,
    cap: usize,
    n_kv: usize,
    n_past: usize,
    scale: f32,
    scratch: &mut [f32],
    out: &mut [f32],
) {
    let qrow = &q[(q_off + i) * h * dh + hh * dh..][..dh];
    let kbase = hh * dh * cap; // k storage [H, dh, cap]
    let vbase = hh * cap * dh; // v storage [H, cap, dh]
    let jmax = (n_past + i).min(n_kv.saturating_sub(1));
    let nj = jmax + 1;

    // QK^T with a sequential-d FMA accumulation (candle's gemm accumulates
    // with FMA; at AV's small partial sums the difference from mul+add flips
    // ~2% of outputs by 1 ULP — established empirically), then scaled.
    for j in 0..nj {
        let mut s = 0.0f32;
        for d in 0..dh {
            s = qrow[d].mul_add(k[kbase + d * cap + j], s);
        }
        scratch[j] = s * scale;
    }
    softmax_shared(scratch, nj, n_kv);
    // AV with a sequential-j FMA accumulation per output element.
    let obase = i * h * dh + hh * dh;
    for d in 0..dh {
        let mut acc = 0.0f32;
        for j in 0..nj {
            acc = scratch[j].mul_add(v[vbase + j * dh + d], acc);
        }
        out[obase + d] = acc;
    }
}

/// AVX2 kernel: QK vectorized over cache columns, AV over head dims.
/// Per-element accumulation order is identical to [`attn_item_scalar`]
/// (sequential-d / sequential-j fused multiply-add), so results are
/// bit-identical — asserted by `fused_attn_matches_candle_chain`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attn_item_avx2(
    q: &[f32],
    q_off: usize,
    i: usize,
    hh: usize,
    k: &[f32],
    v: &[f32],
    h: usize,
    dh: usize,
    cap: usize,
    n_kv: usize,
    n_past: usize,
    scale: f32,
    scratch: &mut [f32],
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let qrow = &q[(q_off + i) * h * dh + hh * dh..][..dh];
    let kbase = hh * dh * cap;
    let vbase = hh * cap * dh;
    let jmax = (n_past + i).min(n_kv.saturating_sub(1));
    let nj = jmax + 1;

    // QK^T: 8 columns at a time, each a sequential-d FMA chain.
    let nj8 = nj & !7;
    let scale_v = _mm256_set1_ps(scale);
    let mut jb = 0;
    while jb < nj8 {
        let mut acc = _mm256_setzero_ps();
        for d in 0..dh {
            let qd = _mm256_broadcast_ss(qrow.get_unchecked(d));
            let kd = _mm256_loadu_ps(k.get_unchecked(kbase + d * cap + jb));
            acc = _mm256_fmadd_ps(qd, kd, acc);
        }
        _mm256_storeu_ps(
            scratch.get_unchecked_mut(jb),
            _mm256_mul_ps(acc, scale_v),
        );
        jb += 8;
    }
    for j in nj8..nj {
        let mut s = 0.0f32;
        for d in 0..dh {
            s = qrow[d].mul_add(*k.get_unchecked(kbase + d * cap + j), s);
        }
        *scratch.get_unchecked_mut(j) = s * scale;
    }
    softmax_shared(scratch, nj, n_kv);

    // AV: dh is a multiple of 8 (64 for this model); 8 output dims at a
    // time, each a sequential-j FMA chain.
    debug_assert!(dh % 8 == 0);
    let obase = i * h * dh + hh * dh;
    let mut db = 0;
    while db < dh {
        let mut acc = _mm256_setzero_ps();
        for j in 0..nj {
            let pj = _mm256_broadcast_ss(scratch.get_unchecked(j));
            let vj = _mm256_loadu_ps(v.get_unchecked(vbase + j * dh + db));
            acc = _mm256_fmadd_ps(pj, vj, acc);
        }
        _mm256_storeu_ps(out.get_unchecked_mut(obase + db), acc);
        db += 8;
    }
}

/// One (head, row) attention item: dispatch scalar vs AVX2.
#[allow(clippy::too_many_arguments)]
fn attn_item(
    q: &[f32],
    q_off: usize,
    i: usize,
    hh: usize,
    k: &[f32],
    v: &[f32],
    h: usize,
    dh: usize,
    cap: usize,
    n_kv: usize,
    n_past: usize,
    scale: f32,
    scratch: &mut [f32],
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && dh % 8 == 0 {
        // SAFETY: avx2 detected above; all slices are bounds-checked via
        // get_unchecked only within their documented lengths.
        unsafe {
            attn_item_avx2(
                q, q_off, i, hh, k, v, h, dh, cap, n_kv, n_past, scale, scratch, out,
            );
        }
        return;
    }
    attn_item_scalar(
        q, q_off, i, hh, k, v, h, dh, cap, n_kv, n_past, scale, scratch, out,
    )
}

/// Fused attention for one branch segment (serial over head×row items).
///
/// * `q` — rope'd Q rows `[n_total, H, dh]` (contiguous); this branch's rows
///   start at row `q_off` and number `n`.
/// * `k` / `v` — full cache storages, contiguous `[H, dh, cap]` / `[H, cap, dh]`.
/// * `out` — `[n, H*dh]` contiguous attention output.
#[allow(clippy::too_many_arguments)]
pub fn fused_attn(
    q: &[f32],
    q_off: usize,
    n: usize,
    k: &[f32],
    v: &[f32],
    h: usize,
    dh: usize,
    cap: usize,
    n_kv: usize,
    n_past: usize,
    scale: f32,
    out: &mut [f32],
) {
    // Two paths:
    //  - serial (n >= 4): keep the tiny-loop cost, no dispatch.
    //  - parallel: decode (n = 1) — the 8 head-items are independent and
    //    exp-bound, so one parallel dispatch per call halves the per-step
    //    attn time. Dispatch cost is measured ~3-8 µs; net win for n = 1.
    static PAR: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let par_default = h * n >= 8;
    if par_default && *PAR.get_or_init(|| {
        std::env::var("CRANE_NEUTTS_ATTN_SERIAL").map(|v| v != "1").unwrap_or(true)
    }) {
        // Per-item scratch is required — the item loop is parallel now.
        struct Job<'a> {
            q: &'a [f32], q_off: usize, n: usize, k: &'a [f32], v: &'a [f32],
            h: usize, dh: usize, cap: usize, n_kv: usize, n_past: usize,
            scale: f32, out: *mut f32,
        }
        unsafe impl Sync for Job<'_> {}
        impl Job<'_> {
            fn run(&self, item: usize) {
                let i = item / self.h;
                let hh = item % self.h;
                // Full out slice: attn_item computes the global offset from
                // (i, hh) — a per-item sub-slice would index out of bounds.
                // SAFETY: the dispatcher owns the full buffer; writes are
                // disjoint per (i, hh).
                let out = unsafe {
                    std::slice::from_raw_parts_mut(self.out, self.n * self.h * self.dh)
                };
                thread_local! { static SC: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) }; }
                SC.with(|sc| {
                    let mut scratch = sc.borrow_mut();
                    if scratch.len() < self.n_kv { scratch.resize(self.n_kv, 0.0); }
                    attn_item(self.q, self.q_off, i, hh, self.k, self.v, self.h, self.dh, self.cap, self.n_kv, self.n_past, self.scale, &mut scratch, out);
                });
            }
        }
        let job = Job { q, q_off, n, k, v, h, dh, cap, n_kv, n_past, scale, out: out.as_mut_ptr() };
        super::pool::execute_chunked(h * n, |lo, hi| {
            for item in lo..hi {
                job.run(item);
            }
        });
        return;
    }
    SCRATCH.with(|sc| {
        let mut scratch = sc.borrow_mut();
        if scratch.len() < n_kv {
            scratch.resize(n_kv, 0.0);
        }
        for item in 0..h * n {
            attn_item(
                q,
                q_off,
                item / h,
                item % h,
                k,
                v,
                h,
                dh,
                cap,
                n_kv,
                n_past,
                scale,
                &mut scratch,
                out,
            );
        }
    });
}

#[macro_export]
macro_rules! cpu_f32_slice {
    ($guard:ident, $layout:ident, $slice:ident, $tensor:expr) => {
        let ($guard, $layout) = $tensor.storage_and_layout();
        let $slice: &[f32] = match &*$guard {
            candle_core::Storage::Cpu(cs) => {
                // narrow/permute views SHARE the whole storage and only
                // record their first element in `layout.start_offset` —
                // slice from there. The fused paths index the slice as
                // contiguous rows, so a strided view must fail loudly
                // instead of silently reading the wrong elements.
                let full = cs.as_slice::<f32>()?;
                if !$layout.is_contiguous() {
                    return Err(candle_core::Error::msg(format!(
                        "fused attn needs contiguous CPU views, got shape {:?} strides {:?}",
                        $layout.shape(),
                        $layout.stride()
                    ))
                    .into());
                }
                &full[$layout.start_offset()..]
            }
            other => {
                return Err(candle_core::Error::msg(format!(
                    "fused attn needs CPU storage, got {other:?}"
                ))
                .into())
            }
        };
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{D, Device, Tensor};

    /// Deterministic pseudo-random values (no rand dependency).
    pub fn rnd_vals(n: usize, seed: &mut u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (*seed >> 33) as f32 / 9223372036854775.808 - 1.0
            })
            .collect()
    }

    /// The candle op chain `attend_one` runs, verbatim, on raw vecs.
    pub fn candle_chain(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n: usize,
        h: usize,
        dh: usize,
        cap: usize,
        n_kv: usize,
        n_past: usize,
        scale: f64,
    ) -> Vec<f32> {
        let dev = Device::Cpu;
        // q arrives as [H, n, dh] (permuted + contiguous) in attend_one.
        let q_t = Tensor::from_slice(q, (n, h, dh), &dev)
            .unwrap()
            .permute((1, 0, 2))
            .unwrap()
            .contiguous()
            .unwrap();
        let k_t = Tensor::from_slice(k, (h, dh, cap), &dev).unwrap();
        let v_t = Tensor::from_slice(v, (h, cap, dh), &dev).unwrap();
        let kc = k_t.narrow(2, 0, n_kv).unwrap();
        let vc = v_t.narrow(1, 0, n_kv).unwrap();
        let scores = (q_t.matmul(&kc).unwrap() * scale).unwrap();
        let mut maskv = vec![f32::NEG_INFINITY; n * n_kv];
        for i in 0..n {
            for j in 0..=n_past.saturating_add(i).min(n_kv - 1) {
                maskv[i * n_kv + j] = 0.0;
            }
        }
        let mask = Tensor::from_slice(&maskv, (n, n_kv), &dev).unwrap();
        let scores = scores.broadcast_add(&mask).unwrap();
        let max = scores.max_keepdim(D::Minus1).unwrap();
        let e = scores.broadcast_sub(&max).unwrap().exp().unwrap();
        let sum = e.sum_keepdim(D::Minus1).unwrap();
        let pr = e.broadcast_div(&sum).unwrap();
        pr.matmul(&vc)
            .unwrap()
            .permute((1, 0, 2))
            .unwrap()
            .contiguous()
            .unwrap()
            .reshape((n, h * dh))
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    }

    fn check_shape(n: usize, h: usize, dh: usize, cap: usize, n_past: usize, seed: u64) {
        let n_kv = n_past + n;
        let mut s = seed;
        let q = rnd_vals(n * h * dh, &mut s);
        let k = rnd_vals(h * dh * cap, &mut s);
        let v = rnd_vals(h * cap * dh, &mut s);
        let scale = 1.0f64 / (dh as f64).sqrt();

        let expect = candle_chain(&q, &k, &v, n, h, dh, cap, n_kv, n_past, scale);
        let mut out = vec![0.0f32; n * h * dh];
        fused_attn(
            &q, 0, n, &k, &v, h, dh, cap, n_kv, n_past, scale as f32, &mut out,
        );
        assert_eq!(
            expect.len(),
            out.len(),
            "shape mismatch (n={n}, n_kv={n_kv})"
        );
        for (idx, (e, g)) in expect.iter().zip(out.iter()).enumerate() {
            assert_eq!(
                e.to_bits(),
                g.to_bits(),
                "bit mismatch at {idx} (n={n}, n_kv={n_kv}): {e} vs {g}"
            );
        }
    }

    #[test]
    fn fused_attn_matches_candle_chain() {
        // decode: single row over a long cache
        check_shape(1, 8, 64, 512, 149, 42);
        // stacked-pair decode rows (branch-local n=1 each)
        check_shape(1, 8, 64, 512, 299, 7);
        // prefill: causal, no history
        check_shape(37, 8, 64, 512, 0, 123);
        // prefill on top of history
        check_shape(20, 8, 64, 512, 100, 999);
        // long decode cache
        check_shape(1, 8, 64, 4096, 4095, 5);
    }
}


#[cfg(test)]
mod offset_test {
    //! q_off != 0 regression: forward_pair stacks both branches' rows into
    //! one q buffer and passes each branch a row offset.
    use super::tests::{candle_chain, rnd_vals};
    use super::*;

    #[test]
    fn fused_attn_q_offset() {
        let (h, dh, cap, n_past) = (8usize, 64usize, 512usize, 149usize);
        let n_kv = n_past + 1;
        let mut s = 42u64;
        let q_total = rnd_vals(2 * h * dh, &mut s);
        let k = rnd_vals(h * dh * cap, &mut s);
        let v = rnd_vals(h * cap * dh, &mut s);
        let scale = 1.0f64 / (dh as f64).sqrt();

        // branch rows = row 1 of the stacked buffer
        let expect = candle_chain(&q_total[h * dh..], &k, &v, 1, h, dh, cap, n_kv, n_past, scale);
        let mut out = vec![0.0f32; h * dh];
        fused_attn(
            &q_total,
            1, // row offset: branch rows start at row 1 of the stack
            1,
            &k,
            &v,
            h,
            dh,
            cap,
            n_kv,
            n_past,
            scale as f32,
            &mut out,
        );
        for (i, (e, g)) in expect.iter().zip(out.iter()).enumerate() {
            assert_eq!(e.to_bits(), g.to_bits(), "bit mismatch at {i}");
        }
    }
}
