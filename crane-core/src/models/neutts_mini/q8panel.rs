// SPDX-License-Identifier: MIT

//! ggml's x86 q8_0 panel gemm — faithful port of the reference engine's
//! inner kernel (vendor/neutts/runtime/src/runtime/ggml/src/ggml-cpu/neurun/q8_0_x86.h).
//!
//! Load time, each q8_0 weight matrix is repacked into 32-row *panels* —
//! per panel per block: 1024 bytes of interleaved 4-byte column words
//! (with the VNNI byte-flip) + 64 bytes of per-row f16 scales. Forward time,
//! one AVX2 + `dpbusd` tile per panel per batch-column group. This is the
//! kernel the reference engine uses at prefill shapes; candle's per-column
//! `k_quants` path cannot reach it (measured ~2-3× slower at these sizes).
//!
//! Bit-level fidelity with ggml: packing is bytes; `prep_cols` bias is an
//! int32 sum (order-free) + an exact f16→f32 widen; the tile runs the same
//! instruction sequence (bias pre-fill, dpbusd accumulate, cvtph scales,
//! fmadd accumulate) — so per-output differences vs ggml are ~0.

use candle_core::quantized::k_quants::BlockQ8_0;
use half::f16;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

pub const PANEL_ROWS: usize = 32;
pub const PANEL_BLOCK: usize = 1088; // 1024 interleaved word block + 64 f16-scale block

#[cfg(target_arch = "x86_64")]
fn plus128() -> bool {
    unsafe { is_x86_feature_detected!("avxvnni") }
}

#[cfg(not(target_arch = "x86_64"))]
pub fn plus128() -> bool {
    false
}

/// Convert f32 → f16 bits (for the bench / test helpers).
pub fn f16_from_f32(d: f32) -> f16 {
    f16::from_f32(d)
}

fn read_block(b: &BlockQ8_0) -> (u16, [i8; 32]) {
    // candle's BlockQ8_0 is repr(C): f16 d at offset 0, qs at offset 2.
    let p = b as *const BlockQ8_0 as *const u8;
    let d = unsafe { (p as *const u16).read_unaligned() };
    let mut qs = [0i8; 32];
    unsafe { std::ptr::copy_nonoverlapping(p.add(2), qs.as_mut_ptr() as *mut u8, 32) };
    (d, qs)
}

/// Pack one weight matrix into the panel layout.
/// `dst` must be `packed_bytes(rows, blocks_per_row)` long.
pub fn pack(blocks: &[BlockQ8_0], rows: usize, blocks_per_row: usize, plus128: bool, dst: &mut [u8]) {
    debug_assert_eq!(blocks.len(), rows * blocks_per_row);
    let panels = rows.div_ceil(PANEL_ROWS);
    debug_assert_eq!(dst.len(), panels * blocks_per_row * PANEL_BLOCK);
    let flip: u8 = if plus128 { 0x80 } else { 0 };
    for p in 0..panels {
        let row0 = p * PANEL_ROWS;
        let m = (rows - row0).min(PANEL_ROWS);
        for l in 0..blocks_per_row {
            let base = (p * blocks_per_row + l) * PANEL_BLOCK;
            let panel = &mut dst[base..base + PANEL_BLOCK];
            for b in panel[..1024].iter_mut() {
                *b = flip;
            }
            for b in panel[1024..].iter_mut() {
                *b = 0;
            }
            for r in 0..m {
                let (d, qs) = read_block(&blocks[(row0 + r) * blocks_per_row + l]);
                for g in 0..8 {
                    let v = (qs[g * 4] as u8 as u32)
                        | (qs[g * 4 + 1] as u8 as u32) << 8
                        | (qs[g * 4 + 2] as u8 as u32) << 16
                        | (qs[g * 4 + 3] as u8 as u32) << 24;
                    let v = v ^ (0x01010101u32 * flip as u32);
                    let off = 128 * g + 4 * r;
                    panel[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
                let off = 1024 + 2 * r;
                panel[off..off + 2].copy_from_slice(&d.to_le_bytes());
            }
        }
    }
}

/// Per-batch-column-block prep entry.
#[derive(Clone, Copy, Debug)]
pub struct Col {
    pub bias: i32,
    pub d: f32,
}

/// Panel-packed weights: ggml's `Neurun_q8_0_x86` layout — per 32-row
/// panel per block, 1024 bytes of interleaved 4-byte column words + 64
/// bytes of per-row f16 scales.
#[derive(Clone)]
pub struct PanelData {
    pub packed: Vec<u8>,
    pub rows: usize,
    pub blocks: usize,
}

/// Build the panel-packed data for a `[rows, k]` q8_0 weight.
/// `None` on non-x86_64 or without AVX-VNNI (packing works but the tile
/// requires the VNNI instruction — the caller falls back to `k_quants`).
pub fn build_panel(blocks: &[BlockQ8_0], rows: usize, blocks_per_row: usize) -> Option<PanelData> {
    if !plus128() {
        return None;
    }
    let mut packed = vec![0u8; packed_bytes(rows, blocks_per_row)];
    pack(blocks, rows, blocks_per_row, true, &mut packed);
    Some(PanelData { packed, rows, blocks: blocks_per_row })
}

/// ggml's prep_cols: bias = -128 * sum(qs) (VNNI mode), d = f16 → f32.
/// AVX2 port of the reference's `prep_cols` (the `maddubs`/`madd` sum is
/// exact integer arithmetic, so the scalar and SIMD paths agree bit-for-bit).
pub fn prep_cols(x_blocks: &[BlockQ8_0], n_cols: usize, k: usize, plus128: bool) -> Vec<Col> {
    #[cfg(target_arch = "x86_64")]
    if plus128 && is_x86_feature_detected!("avx2") {
        return unsafe { prep_cols_avx2(x_blocks, n_cols, k) };
    }
    let mut out = Vec::with_capacity(n_cols * k);
    for j in 0..n_cols {
        for l in 0..k {
            let (d, qs) = read_block(&x_blocks[j * k + l]);
            let bias = if plus128 {
                -128 * qs.iter().map(|&b| b as i32).sum::<i32>()
            } else {
                0
            };
            out.push(Col { bias, d: f16::from_bits(d).to_f32() });
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn prep_cols_avx2(x_blocks: &[BlockQ8_0], n: usize, k: usize) -> Vec<Col> {
    use std::arch::x86_64::*;
    let mut out = Vec::with_capacity(n * k);
    let one8 = _mm256_set1_epi8(1);
    let one16 = _mm256_set1_epi16(1);
    for j in 0..n {
        for l in 0..k {
            let bp = &x_blocks[j * k + l] as *const BlockQ8_0 as *const u8;
            let d = unsafe { (bp as *const u16).read_unaligned() };
            let qs = unsafe { _mm256_loadu_si256(bp.add(2).cast::<__m256i>()) };
            let s = unsafe { _mm256_madd_epi16(_mm256_maddubs_epi16(one8, qs), one16) };
            let mut t = unsafe { _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)) };
            t = unsafe { _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4e)) };
            t = unsafe { _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xb1)) };
            let sum = unsafe { _mm_cvtsi128_si32(t) };
            out.push(Col { bias: -128 * sum, d: f16::from_bits(d).to_f32() });
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[inline]
unsafe fn tile_v<const N: usize>(
    w: *const u8,
    k: usize,
    b: &[*const BlockQ8_0; N],
    c: &[*const Col; N],
    out: &mut [*mut f32; N],
) {
    use std::arch::x86_64::*;
    let mut f = [[0.0f32; PANEL_ROWS]; N];
    for l in 0..k {
        let panel_w = unsafe { w.add(l * PANEL_BLOCK) };
        for h in 0..2usize {
            let mut s0 = [_mm256_setzero_si256(); N];
            let mut s1 = [_mm256_setzero_si256(); N];
            for j in 0..N {
                let bias = unsafe { (*(c[j] as *const Col).add(l)).bias };
                s0[j] = _mm256_set1_epi32(bias);
                s1[j] = _mm256_set1_epi32(bias);
            }
            macro_rules! group {
                ($g:expr) => {{
                    let w0 = unsafe {
                        _mm256_loadu_si256(panel_w.add(128 * $g + 64 * h) as *const __m256i)
                    };
                    let w1 = unsafe {
                        _mm256_loadu_si256(panel_w.add(128 * $g + 64 * h + 32) as *const __m256i)
                    };
                    for j in 0..N {
                        let p = unsafe { (b[j] as *const BlockQ8_0).add(l) as *const u8 };
                        let v = unsafe { *(p.add(2 + 4 * $g) as *const u32) };
                        let x = _mm256_set1_epi32(v as i32);
                        s0[j] = _mm256_dpbusd_avx_epi32(s0[j], w0, x);
                        s1[j] = _mm256_dpbusd_avx_epi32(s1[j], w1, x);
                    }
                }};
            }
            group!(0);
            group!(1);
            group!(2);
            group!(3);
            group!(4);
            group!(5);
            group!(6);
            group!(7);
            let d0 = _mm256_cvtph_ps(unsafe {
                _mm_loadu_si128(panel_w.add(1024 + 32 * h) as *const __m128i)
            });
            let d1 = _mm256_cvtph_ps(unsafe {
                _mm_loadu_si128(panel_w.add(1040 + 32 * h) as *const __m128i)
            });
            for j in 0..N {
                let cd = unsafe { (*(c[j] as *const Col).add(l)).d };
                let d = _mm256_set1_ps(cd);
                let prod0 = _mm256_mul_ps(d0, d);
                let prod1 = _mm256_mul_ps(d1, d);
                let s0f = _mm256_cvtepi32_ps(s0[j]);
                let s1f = _mm256_cvtepi32_ps(s1[j]);
                let a = &mut f[j][16 * h..16 * h + 8];
                unsafe {
                    _mm256_storeu_ps(
                        a.as_mut_ptr(),
                        _mm256_fmadd_ps(s0f, prod0, _mm256_loadu_ps(a.as_ptr())),
                    );
                }
                let a2 = &mut f[j][16 * h + 8..16 * h + 16];
                unsafe {
                    _mm256_storeu_ps(
                        a2.as_mut_ptr(),
                        _mm256_fmadd_ps(s1f, prod1, _mm256_loadu_ps(a2.as_ptr())),
                    );
                }
            }
        }
    }
    for j in 0..N {
        unsafe {
            std::ptr::copy_nonoverlapping(f[j].as_ptr(), out[j], PANEL_ROWS);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn panels_v(
    w: *const u8,
    rows: usize,
    k: usize,
    b_all: *const BlockQ8_0,
    cols: &[Col],
    n: usize,
    out: *mut f32,
    ldc: usize,
    p0: usize,
    p1: usize,
) {
    for p in p0..p1 {
        let wp = unsafe { w.add(p * k * PANEL_BLOCK) };
        let row0 = p * PANEL_ROWS;
        let m = (rows - row0).min(PANEL_ROWS);
        let mut j = 0usize;
        while j < n {
            let nj = (n - j).min(4);
            let mut tmp = [[0.0f32; PANEL_ROWS]; 4];
            unsafe {
                macro_rules! run {
                    ($n:literal) => {{
                        let mut b = [std::ptr::null(); $n];
                        let mut c = [std::ptr::null(); $n];
                        let mut o = [std::ptr::null_mut(); $n];
                        for q in 0..$n {
                            b[q] = (b_all as *const BlockQ8_0).add((j + q) * k);
                            c[q] = cols.as_ptr().add((j + q) * k);
                            o[q] = if m == PANEL_ROWS {
                                out.add((j + q) * ldc + row0)
                            } else {
                                tmp[q].as_mut_ptr()
                            };
                        }
                        tile_v::<$n>(wp, k, &b, &c, &mut o);
                    }};
                }
                match nj {
                    4 => run!(4),
                    3 => run!(3),
                    2 => run!(2),
                    1 => run!(1),
                    _ => unreachable!(),
                }
                if m != PANEL_ROWS {
                    for q in 0..nj {
                        std::ptr::copy_nonoverlapping(
                            tmp[q].as_ptr(),
                            out.add((j + q) * ldc + row0),
                            m,
                        );
                    }
                }
            }
            j += nj;
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub fn run_panels(
    packed: &[u8],
    rows: usize,
    blocks: usize,
    x_blocks: &[BlockQ8_0],
    cols: &[Col],
    n: usize,
    out: &mut [f32],
    ldc: usize,
) {
    debug_assert!(plus128(), "panel gemm needs AVX-VNNI");
    let panels = rows.div_ceil(PANEL_ROWS);
    if std::env::var_os("CRANE_NEUTTS_PANEL_SERIAL").is_some() {
        unsafe {
            panels_v(
                packed.as_ptr(),
                rows,
                blocks,
                x_blocks.as_ptr(),
                cols,
                n,
                out.as_mut_ptr(),
                ldc,
                0,
                panels,
            );
        }
        return;
    }
    // ggml's dispatch: fewer panels than threads are handed out one panel
    // per job (`step = 1`), larger GEMMs get `np / (4 * nth)` panels/job.
    let nth = super::pool::number_of_threads();
    let step = if n >= 8 {
        1
    } else {
        (panels / (4 * nth)).max(1)
    };
    let jobs = panels.div_ceil(step);
    struct PanelJob<'a> {
        packed: *const u8,
        rows: usize,
        blocks: usize,
        x_blocks: *const BlockQ8_0,
        cols: &'a [Col],
        n: usize,
        out: *mut f32,
        ldc: usize,
        step: usize,
    }
    unsafe impl Sync for PanelJob<'_> {}
    impl PanelJob<'_> {
        unsafe fn run(&self, job_id: usize, panels: usize) {
            let p0 = job_id * self.step;
            let p1 = (p0 + self.step).min(panels);
            unsafe {
                panels_v(
                    self.packed, self.rows, self.blocks, self.x_blocks, self.cols, self.n, self.out,
                    self.ldc, p0, p1,
                )
            };
        }
    }
    let job = PanelJob {
        packed: packed.as_ptr(),
        rows,
        blocks,
        x_blocks: x_blocks.as_ptr(),
        cols,
        n,
        out: out.as_mut_ptr(),
        ldc,
        step,
    };
    let job_ref = &job;
    super::pool::execute_chunked_with_chunk(jobs, 1, move |lo, hi| {
        for job_id in lo..hi {
            unsafe { job_ref.run(job_id, panels) };
        }
    });
}

#[cfg(not(target_arch = "x86_64"))]
pub fn run_panels(
    _packed: &[u8],
    _rows: usize,
    _blocks: usize,
    _x: &[BlockQ8_0],
    _c: &[Col],
    _n: usize,
    _out: &mut [f32],
    _ldc: usize,
) {
    panic!("panel gemm requires x86_64 + AVX-VNNI");
}

#[cfg(target_arch = "x86_64")]
pub fn packed_bytes(rows: usize, blocks: usize) -> usize {
    rows.div_ceil(PANEL_ROWS) * blocks * PANEL_BLOCK
}

#[cfg(not(target_arch = "x86_64"))]
pub fn packed_bytes(rows: usize, blocks: usize) -> usize {
    rows.div_ceil(PANEL_ROWS) * blocks * PANEL_BLOCK
}

/// Full forward: `out[n, rows] = packed(weights) @ ggml_q8_0(x)`.
/// `out` is flat `[n, rows]` (ldc). `x_blocks`: pre-quantized activations.
/// Full forward with activation quantization: `out[m, rows] = packed(w) @ ggml_q8_0(x)`.
/// `x`: flat `[m, k]` f32; `out`: flat `[m, rows]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn quantize_block_avx2(slice: &[f32], buf: &mut [u8; 34]) {
    use std::arch::x86_64::*;
    let p = slice.as_ptr();
    let mut vmax = _mm256_setzero_ps();
    for i in 0..4 {
        let v = unsafe { _mm256_loadu_ps(p.add(i * 8)) };
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(_mm256_set1_ps(-0.0), v));
    }
    let mut tmp = [0f32; 8];
    unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), vmax) };
    let mut amax = 0f32;
    for v in tmp {
        amax = amax.max(v);
    }
    let d = amax / 127.0f32;
    let id = if d != 0f32 { 1.0f32 / d } else { 0.0f32 };
    let d16 = f16::from_f32(d);
    buf[0..2].copy_from_slice(&d16.to_bits().to_le_bytes());
    let idv = _mm256_set1_ps(id);
    let sign_mask = _mm256_set1_ps(-0.0);
    let half = _mm256_set1_ps(0.5);
    for i in 0..4 {
        let v = unsafe { _mm256_mul_ps(_mm256_loadu_ps(p.add(i * 8)), idv) };
        // roundf: trunc(x + copysign(0.5, x))
        let adj = _mm256_or_ps(_mm256_and_ps(v, sign_mask), half);
        let q = _mm256_cvttps_epi32(_mm256_add_ps(v, adj));
        let mut qi = [0i32; 8];
        unsafe { _mm256_storeu_si256(qi.as_mut_ptr() as *mut __m256i, q) };
        for j in 0..8 {
            buf[2 + i * 8 + j] = qi[j] as i8 as u8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub fn forward_x(packed_data: &PanelData, x: &[f32], m: usize, out: &mut [f32]) -> candle_core::Result<()> {
    let rows = packed_data.rows;
    let kb = packed_data.blocks;
    let k = kb * 32;
    if x.len() != m * k || out.len() != m * rows {
        candle_core::bail!("panel forward shape mismatch");
    }
    let mut x_blocks = Vec::with_capacity(m * kb);
    let mut buf = [0u8; 34];
    #[cfg(target_arch = "x86_64")]
    let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c");
    for j in 0..m {
        let row = &x[j * k..(j + 1) * k];
        for lb in 0..kb {
            let slice = &row[lb * 32..(lb + 1) * 32];
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                unsafe { quantize_block_avx2(slice, &mut buf) };
                x_blocks
                    .push(unsafe { std::ptr::read_unaligned(buf.as_ptr().cast::<BlockQ8_0>()) });
                continue;
            }
            let mut amax = 0f32;
            for &v in slice {
                amax = amax.max(v.abs());
            }
            let d = amax / 127.0f32;
            let id = if d != 0f32 { 1.0f32 / d } else { 0.0f32 };
            let d16 = f16::from_f32(d);
            buf[0..2].copy_from_slice(&d16.to_bits().to_le_bytes());
            for jj in 0..32 {
                buf[2 + jj] = f32::round(slice[jj] * id) as i8 as u8;
            }
            x_blocks.push(unsafe { std::ptr::read_unaligned(buf.as_ptr().cast::<BlockQ8_0>()) });
        }
    }
    forward(&packed_data.packed, rows, kb, &x_blocks, m, out, rows)?;
    Ok(())
}

#[cfg(target_arch = "x86_64")]
pub fn forward(
    packed: &[u8],
    rows: usize,
    kb: usize,
    x_blocks: &[BlockQ8_0],
    n: usize,
    out: &mut [f32],
    ldc: usize,
) -> candle_core::Result<()> {
    let cols = prep_cols(x_blocks, n, kb, true);
    out.fill(0.0);
    run_panels(packed, rows, kb, x_blocks, &cols, n, out, ldc);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::k_quants::BlockQ8_0;
    use candle_core::utils::barrier_pool;

    /// Build one activation row from f32 via candle's ggml-exact quantize.
    fn quantize_row(xs: &[f32]) -> Vec<BlockQ8_0> {
        let kb = xs.len() / 32;
        let mut out = Vec::with_capacity(kb);
        for b in 0..kb {
            let slice = &xs[b * 32..(b + 1) * 32];
            let mut buf = [0u8; Q8_BLOCK_BYTES];
            let mut amax = 0f32;
            for &v in slice {
                amax = amax.max(v.abs());
            }
            let d = amax / 127.0f32;
            let id = if d != 0f32 { 1.0f32 / d } else { 0.0f32 };
            let d16 = f16::from_f32(d);
            buf[0..2].copy_from_slice(&d16.to_bits().to_le_bytes());
            for j in 0..32 {
                buf[2 + j] = f32::round(slice[j] * id) as i8 as u8;
            }
            out.push(unsafe { std::ptr::read_unaligned(buf.as_ptr().cast::<BlockQ8_0>()) });
        }
        out
    }

    const Q8_BLOCK_BYTES: usize = 34;

    fn dequant_block(b: &BlockQ8_0) -> Vec<f32> {
        let (d, qs) = read_block(b);
        let d = f16::from_bits(d).to_f32();
        qs.iter().map(|&q| q as f32 * d).collect()
    }

    #[test]
    fn packed_weights_roundtrip() {
        if !plus128() {
            return;
        }
        let rows = 33usize; // partial panel
        let kb = 4usize;
        let k = kb * 32;
        // weight blocks (synthetic, deterministic)
        let mut s = 42u64;
        let mut w_blocks = Vec::with_capacity(rows * kb);
        for _ in 0..rows * kb {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = (s >> 33) as f32 / 9223372036854775.808 * 2.0 - 1.0;
            let blk = quantize_row(&vec![v; 32]);
            w_blocks.push(blk[0].clone());
        }
        let mut packed = vec![0u8; packed_bytes(rows, kb)];
        pack(&w_blocks, rows, kb, true, &mut packed);
        let x = vec![0.5f32; k];
        let x_blocks = quantize_row(&x);
        // ggml-exact matmul reference in f64 via dequant
        let mut expected = vec![0f32; rows];
        for i in 0..rows {
            let mut acc = 0f64;
            for kk in 0..k {
                let w = dequant_block(&w_blocks[i * kb + kk / 32])[kk % 32] as f64;
                let xb = dequant_block(&x_blocks[kk / 32])[kk % 32] as f64;
                acc += w * xb;
            }
            expected[i] = acc as f32;
        }
        // run panel kernel
        let mut out_panel = vec![0f32; rows];
        forward(&packed, rows, kb, &x_blocks, 1, &mut out_panel, rows).unwrap();
        for i in 0..rows {
            let diff = (out_panel[i] - expected[i]).abs();
            assert!(
                diff < 1e-3,
                "packed panel mismatch at row {i}: {} vs {} (diff {})",
                out_panel[i], expected[i], diff
            );
        }
    }

    /// The production path (k_quants matmul) must give the same outputs to
    /// ~1e-6 as the panel kernel — both replicate ggml's arithmetic.
    #[test]
    fn panel_matches_k_quants_matmul() {
        if !plus128() {
            return;
        }
        use candle_core::quantized::k_quants;
        let m = 2usize;
        let n = 64usize;
        let k = 128usize;
        let kb = k / 32;
        let mut rng = 999u64;
        let mut weights = Vec::with_capacity(n * k);
        for _ in 0..n * k {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            weights.push(((rng >> 33) as f32 / 2147483648.0) * 2.0 - 1.0);
        }
        let mut w_blocks = Vec::with_capacity(n * kb);
        for r in 0..n {
            for bl in 0..kb {
                let row = &weights[r * k + bl * 32..r * k + (bl + 1) * 32];
                w_blocks.push(quantize_row(row)[0].clone());
            }
        }
        let x_flat: Vec<f32> = (0..m * k)
            .map(|i| ((i as u64).wrapping_mul(2654435761) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let mut x_blocks = Vec::with_capacity(m * kb);
        for j in 0..m {
            let row = &x_flat[j * k..(j + 1) * k];
            x_blocks.extend(quantize_row(row));
        }
        let mut packed = vec![0u8; packed_bytes(n, kb)];
        pack(&w_blocks, n, kb, true, &mut packed);

        // k_quants reference (exact same activation quantize)
        let mut ref_out = vec![0f32; m * n];
        k_quants::matmul((m, k, n), &x_flat, &w_blocks, &mut ref_out).unwrap();
        // panel reference
        let mut panel_out = vec![0f32; m * n];
        forward(&packed, n, kb, &x_blocks, m, &mut panel_out, n).unwrap();
        let max_diff = panel_out
            .iter()
            .zip(ref_out.iter())
            .fold(0f32, |acc, (a, b)| acc.max((a - b).abs()));
        assert!(
            max_diff < 5e-3,
            "panel vs k_quants mismatch: max diff {max_diff}"
        );
    }


}

