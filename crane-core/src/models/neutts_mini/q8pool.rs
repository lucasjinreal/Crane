//! ggml-style packed q8_0 matmul on the persistent spin pool.
//!
//! Replaces candle's `k_quants::matmul` on the CPU hot path. The kernels
//! and quantization are bit-identical to it (same lhs scheme as
//! `BlockQ8_0::from_float`, same `q8avx::q8_dot4` column-quad kernel —
//! asserted by `q8pool_matches_k_quants`), but dispatch goes through the
//! process-wide spin pool (~1-2 µs) instead of a per-call pool install,
//! and the model now runs on ONE thread system: the fused attention kernel
//! ([`super::attn`]) dispatches to the same pool, so the two no longer
//! oversubscribe the machine (measured: candle-pool + rayon-pool contention
//! cost ~1 ms/step on the 14700KF).
//!
//! Work split mirrors ggml's `mul_mat_one_chunk`: columns (output quads)
//! are the parallel dimension; every worker walks its stolen quads over all
//! `m` rows, so each weight quad stays L1-resident across the row loop.

use candle_core::quantized::k_quants::BlockQ8_0;
use half::f16;

use super::q8avx::q8_dot4;

/// Quantize `m` lhs rows of `k` elements into packed q8_0 blocks —
/// bit-identical to candle's `BlockQ8_0::from_float` (ggml's
/// `quantize_row_q8_0`): per 32-element block, sequential `amax = max|x|`,
/// `d = amax / 127`, `id = d != 0 ? 1/d : 0`, `d` stored as f16,
/// `qs = roundf(x * id)`.
fn quantize_lhs(x: &[f32], m: usize, k: usize) -> Vec<BlockQ8_0> {
    let mut out = Vec::new();
    quantize_lhs_into(x, m, k, &mut out);
    out
}

fn quantize_lhs_into(x: &[f32], m: usize, k: usize, out: &mut Vec<BlockQ8_0>) {
    let kb = k / 32;
    // Build through a byte buffer: `BlockQ8_0`'s fields are pub(crate), but
    // its layout is { f16 d; [i8; 32] qs } (34 B, asserted in candle), the
    // same layout the GGUF loader reads weights with.
    let mut buf = vec![0u8; m * kb * 34];
    for r in 0..m {
        for b in 0..kb {
            let xs = &x[r * k + b * 32..r * k + (b + 1) * 32];
            let mut amax = 0f32;
            for &v in xs {
                amax = amax.max(v.abs());
            }
            let d = amax / 127.0f32;
            let id = if d != 0f32 { 1. / d } else { 0. };
            let o = (r * kb + b) * 34;
            buf[o..o + 2].copy_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
            for j in 0..32 {
                buf[o + 2 + j] = f32::round(xs[j] * id) as i8 as u8;
            }
        }
    }
    out.clear();
    out.reserve(m * kb);
    for chunk in buf.chunks_exact(34) {
        // SAFETY: `chunk` is exactly one 34-byte block; BlockQ8_0 is a plain
        // POD of that layout with no padding surprises (size asserted in
        // candle) and no Drop.
        out.push(unsafe { std::ptr::read_unaligned(chunk.as_ptr() as *const BlockQ8_0) });
    }
}

struct QJob<'a> {
    lhs: &'a [BlockQ8_0],
    w: &'a [BlockQ8_0],
    m: usize,
    kb: usize,
    n: usize,
    dst: *mut f32,
}

// SAFETY: items are disjoint column quads; each writes its own 4-float
// window per row of `dst` and reads only immutable shared inputs.
unsafe impl Sync for QJob<'_> {}

impl QJob<'_> {
    fn run(&self, start: usize, end: usize) {
        for q in start..end {
            let col = q * 4;
            let w0 = &self.w[col * self.kb..(col + 1) * self.kb];
            let w1 = &self.w[(col + 1) * self.kb..(col + 2) * self.kb];
            let w2 = &self.w[(col + 2) * self.kb..(col + 3) * self.kb];
            let w3 = &self.w[(col + 3) * self.kb..(col + 4) * self.kb];
            for r in 0..self.m {
                let xs = &self.lhs[r * self.kb..(r + 1) * self.kb];
                let (d0, d1, d2, d3) = q8_dot4(xs, [w0, w1, w2, w3], self.kb);
                let base = r * self.n + col;
                // SAFETY: disjoint per-quad windows of dst (see above).
                unsafe {
                    *self.dst.add(base) = d0;
                    *self.dst.add(base + 1) = d1;
                    *self.dst.add(base + 2) = d2;
                    *self.dst.add(base + 3) = d3;
                }
            }
        }
    }
}

/// Packed q8_0 matmul `[m, k] × [k, n]` on the spin pool. Bit-identical to
/// `k_quants::matmul`; requires `k % 32 == 0` and `n % 4 == 0` (true for
/// every projection in this model — callers check and fall back otherwise).
pub fn matmul_packed(
    m: usize,
    k: usize,
    n: usize,
    x: &[f32],
    blocks: &[BlockQ8_0],
    dst: &mut [f32],
) {
    let mut lhs = Vec::new();
    matmul_packed_into(m, k, n, x, blocks, dst, &mut lhs);
}

/// Same as [`matmul_packed`] but quantizes the lhs into a caller-owned
/// scratch buffer (reused across calls — the executor's per-step gemvs would
/// otherwise allocate ~96 Vecs per step).
pub fn matmul_packed_into(
    m: usize,
    k: usize,
    n: usize,
    x: &[f32],
    blocks: &[BlockQ8_0],
    dst: &mut [f32],
    lhs: &mut Vec<BlockQ8_0>,
) {
    debug_assert!(k % 32 == 0 && n % 4 == 0);
    let kb = k / 32;
    lhs.clear();
    quantize_lhs_into(x, m, k, lhs);
    let quads = n / 4;
    let job = QJob {
        lhs: lhs.as_slice(),
        w: blocks,
        m,
        kb,
        n,
        dst: dst.as_mut_ptr(),
    };
    // candle's persistent barrier pool (per-worker slot spin/park dispatch —
    // measured faster than the hand-rolled spin pool: the same pool
    // `k_quants` uses, so the comparison isolates the kernel). Dynamic
    // stealing beats a static thread→slice split on this host: with mixed
    // P/E cores and background load, a static split's barrier waits for the
    // slowest thread (bench: m=2 27.1 µs static vs 18.3 µs dynamic).
    candle_core::utils::barrier_pool().execute_chunked(quads, |range| job.run(range.start, range.end));
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::k_quants::{self, GgmlType};

    fn rnd_vals(n: usize, seed: &mut u64) -> Vec<f32> {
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
    fn q8pool_matches_k_quants() {
        for &(m, k, n) in &[
            (1usize, 512usize, 1536usize),
            (2, 512, 1536),
            (3, 512, 512),
            (37, 512, 2048),
            (107, 512, 1536),
            (107, 2048, 512),
        ] {
            let kb = k / 32;
            let mut seed = 0xBEEFu64 ^ (m as u64) ^ ((k as u64) << 8) ^ ((n as u64) << 16);
            let mut blocks = vec![BlockQ8_0::zeros(); n * kb];
            for c in 0..n {
                let row = rnd_vals(k, &mut seed);
                <BlockQ8_0 as GgmlType>::from_float(&row, &mut blocks[c * kb..(c + 1) * kb]);
            }
            let x = rnd_vals(m * k, &mut seed);
            let mut a = vec![0f32; m * n];
            let mut b = vec![0f32; m * n];
            k_quants::matmul((m, k, n), &x, &blocks, &mut a).unwrap();
            matmul_packed(m, k, n, &x, &blocks, &mut b);
            for i in 0..m * n {
                assert_eq!(
                    a[i].to_bits(),
                    b[i].to_bits(),
                    "mismatch at {i} (m={m}, k={k}, n={n}): {} vs {}",
                    a[i], b[i]
                );
            }
        }
    }

    #[test]
    fn quantize_lhs_matches_from_float() {
        let mut seed = 99u64;
        let x = rnd_vals(4 * 512, &mut seed);
        let mine = quantize_lhs(&x, 4, 512);
        let mut theirs = vec![BlockQ8_0::zeros(); 4 * 16];
        for r in 0..4 {
            <BlockQ8_0 as GgmlType>::from_float(
                &x[r * 512..(r + 1) * 512],
                &mut theirs[r * 16..(r + 1) * 16],
            );
        }
        // Compare through to_float (pub) — dequantized values must match.
        let mut da = vec![0f32; 4 * 512];
        let mut db = vec![0f32; 4 * 512];
        <BlockQ8_0 as GgmlType>::to_float(&mine, &mut da);
        <BlockQ8_0 as GgmlType>::to_float(&theirs, &mut db);
        assert_eq!(da, db);
    }
}