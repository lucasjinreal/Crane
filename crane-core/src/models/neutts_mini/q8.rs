//! ggml-exact Q8_0 linear layer, for numerical alignment with the reference
//! engine.
//!
//! The reference (ggml) quantizes activations to Q8_0 *on the fly* for every
//! matmul with Q8_0 weights: the runtime's `mul_mat_f32` fast gate requires
//! F32 weights, otherwise it falls through to `ggml_mul_mat`, whose
//! `vec_dot_type = Q8_0` converts the F32 activations (src1) with
//! `quantize_row_q8_0` — per 32-element block `d = amax/127` (f32), `d` stored
//! as f16, `qs = roundf(x * (1/d))` — and runs an integer Q8_0×Q8_0 dot
//! (`sumi = Σ qs_a·qs_b` per block, `sumf += sumi · f32(d_a) · f32(d_b)`).
//!
//! candle's `QMatMul` repack path (x86 with VNNI) instead quantizes the
//! activations to Q8_K (256-element superblocks, 16-element subblocks,
//! hierarchical int8 scales) — a *different* scheme, ~1% systematic divergence
//! per matmul. Through the 12-app backbone schedule that deterministic delta
//! derails the sampled trajectory (verbose output on every seed).
//!
//! Two backends reproduce ggml's scheme:
//!   * `Packed` (CPU): raw ggml q8_0 blocks fed to candle's
//!     [`k_quants::matmul`](candle_core::quantized::k_quants) — candle's port
//!     of ggml's own kernels (same `quantize_row_q8_0` scheme, per-block int32
//!     dot). Weights stay packed; closest candle gets to the engine's numbers.
//!   * `Dense` (CUDA/Metal/…): weights dequantized once at load through
//!     candle's ggml-exact `QTensor::dequantize` (`qs * f16_to_f32(d)`), and
//!     activations put through a bit-identical Q8_0 quantize→dequantize round
//!     trip before the f32 matmul. Differs from ggml only in summation order
//!     (~1e-7 relative).

use candle_core::quantized::k_quants::{self, BlockQ8_0, GgmlType};
use candle_core::quantized::QTensor;
use candle_core::{D, DType, Device, Module, Result, Tensor};


#[cfg(feature = "cuda")]
use super::cukern::q8_roundtrip as q8_roundtrip_cuda;

/// ggml-exact activation round trip: fused kernel on CUDA, op chain elsewhere.
fn roundtrip_act(x: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if x.device().is_cuda() && x.dtype() == DType::F32 {
        if let Ok((_, k)) = x.dims2() {
            if k % 32 == 0 {
                return q8_roundtrip_cuda(x);
            }
        }
    }
    q8_act_roundtrip(x)
}

/// ggml-exact Q8_0 quantize→dequantize round trip for activations.
///
/// Bit-identical to ggml's `quantize_row_q8_0_ref` followed by
/// `dequantize_row_q8_0`, per 32-element block:
/// `amax = max|x|`; `d = amax/127` (f32); `id = d != 0 ? 1/d : 0`;
/// `d16 = f16(d)`; `qs = roundf(x * id)`; `out = qs * f16_to_f32(d16)`.
pub fn q8_act_roundtrip(x: &Tensor) -> Result<Tensor> {
    let (m, k) = x.dims2()?;
    if k % 32 != 0 {
        // The ggml scheme needs block-aligned k; every projection in this
        // model is (d=512, ffn=2048, head width). Stay transparent otherwise.
        return Ok(x.clone());
    }
    let xb = x.reshape((m, k / 32, 32))?;
    let amax = xb.abs()?.max_keepdim(D::Minus1)?; // [m, k/32, 1]
    let c127 = Tensor::new(127.0f32, amax.device())?;
    let d = amax.broadcast_div(&c127)?; // ggml: amax / 127.f
    // ggml: id = d ? 1/d : 0. Clamping to MIN_POSITIVE keeps `x * id` finite
    // for all-zero blocks (there x == 0, so qs = 0 and deq = 0 — same result
    // as ggml's id = 0 branch) and leaves every real d bit-identical.
    let id = d.clamp(f32::MIN_POSITIVE, f32::MAX)?.recip()?;
    let d16 = d.to_dtype(DType::F16)?.to_dtype(DType::F32)?; // ggml stores d as f16
    let qs = (xb.broadcast_mul(&id)?).round()?; // ggml: roundf(x * id)
    Ok((qs.broadcast_mul(&d16)?).reshape((m, k))?) // ggml dequant: qs * f16_to_f32(d)
}

/// Panel-packed weights: the ggml `neurun_q8_0_x86` layout — per 32-row
/// panel per block, 1024 bytes of interleaved 4-byte column words + 64
/// bytes of f16 scales (byte-flipped for VNNI). Built once at load; the
/// prefill matmul goes through [`super::q8panel::forward`] at `m >= 5`
/// instead of candle's per-column `k_quants` (measured ~2-3× faster).
#[cfg(target_arch = "x86_64")]
#[derive(Clone)]
struct PanelData {
    packed: Vec<u8>,
    rows: usize,
    blocks: usize,
}

#[derive(Clone)]
enum Q8Backend {
    /// CPU: raw ggml q8_0 blocks (`[n][k/32]`, 34 B each) + candle's ggml-port
    /// kernels. Weights stay packed.
    Packed { blocks: Vec<BlockQ8_0>, n: usize, k: usize, panel: Option<super::q8panel::PanelData> },
    /// Dequantized f32 weights `[k, n]` + activation round trip.
    Dense { w: Tensor },
}

/// Dense-or-packed f32 linear layer with ggml-exact Q8_0 activation
/// quantization. Drop-in replacement for
/// `LinearLayer::quantized(QMatMul::from_arc(..))` on the forward path.
#[derive(Clone)]
pub struct Q8Linear {
    backend: Q8Backend,
}

/// Serial ggml-scheme q8_0 gemv for `m == 1`: quantize the activation row
/// once (candle's port of `quantize_row_q8_0`), then walk the output columns
/// in quads with the same `BlockQ8_0::vec_dot_4` kernel `k_quants::matmul`
/// uses — same kernels, same per-column block order ⇒ bit-identical results,
/// so engine alignment is preserved.
///
/// Strictly single-threaded on purpose: measured on the 14700KF host, thread
/// sync costs more than it saves at this size (31 µs serial vs 44 µs at 6
/// threads vs 59 µs at 8) — the gemv is latency-bound, not compute-bound.
fn packed_gemv_serial(blocks: &[BlockQ8_0], n: usize, k: usize, x: &[f32], dst: &mut [f32]) {
    let kb = k / 32;
    let zero = || unsafe { std::mem::MaybeUninit::<BlockQ8_0>::zeroed().assume_init() };
    let mut lq: Vec<BlockQ8_0> = Vec::with_capacity(kb);
    for _ in 0..kb {
        lq.push(zero());
    }
    BlockQ8_0::from_float(x, &mut lq);
    let mut c = 0;
    while c + 4 <= n {
        // 4-column interleaved AVX2 kernel (q8avx.rs): four independent
        // accumulator chains hide the block-chain latency; bit-identical to
        // four sequential candle vec_dot calls (unit-tested).
        let (d0, d1, d2, d3) = super::q8avx::q8_dot4(
            &lq,
            [
                &blocks[c * kb..(c + 1) * kb],
                &blocks[(c + 1) * kb..(c + 2) * kb],
                &blocks[(c + 2) * kb..(c + 3) * kb],
                &blocks[(c + 3) * kb..(c + 4) * kb],
            ],
            kb,
        );
        dst[c] = d0;
        dst[c + 1] = d1;
        dst[c + 2] = d2;
        dst[c + 3] = d3;
        c += 4;
    }
    while c < n {
        dst[c] = BlockQ8_0::vec_dot(k, &lq, &blocks[c * kb..(c + 1) * kb]);
        c += 1;
    }
}

impl Q8Linear {
    /// Packed q8_0 weight view for the exec path: `(blocks, n, k)` on CPU,
    /// `None` for dense/other-device backends.
    pub fn packed(&self) -> Option<(&[BlockQ8_0], usize, usize)> {
        match &self.backend {
            Q8Backend::Packed { blocks, n, k, .. } => Some((blocks.as_slice(), *n, *k)),
            Q8Backend::Dense { .. } => None,
        }
    }

    /// Dequantize a CPU-packed q8_0 layer to row-major f32 `[n, k]`
    /// (ggml-exact `qs * f16(d)`). Returns `None` for dense/other backends;
    /// used by the flat decoder transformer, which needs the f32 weight
    /// slice for the same `gemm` kernel candle uses.
    pub fn dequant_cpu_blocks(&self) -> Option<Vec<f32>> {
        match &self.backend {
            Q8Backend::Packed { blocks, n, k, .. } => {
                let kb = *k / 32;
                let mut out = vec![0f32; *n * *k];
                for c in 0..*n {
                    for b in 0..kb {
                        let p = &blocks[c * kb + b] as *const BlockQ8_0 as *const u8;
                        let d = half::f16::from_bits(unsafe { (p as *const u16).read_unaligned() }).to_f32();
                        let qs = unsafe { p.add(2) };
                        for j in 0..32 {
                            let q = unsafe { *qs.add(j) as i8 };
                            out[c * *k + b * 32 + j] = d * q as f32;
                        }
                    }
                }
                Some(out)
            }
            Q8Backend::Dense { .. } => None,
        }
    }

    /// Panel-packed weights (ggml's x86 layout) — `None` for dense
    /// backends or off x86_64/no-AVX-VNNI.
    pub fn panel(&self) -> Option<&super::q8panel::PanelData> {
        match &self.backend {
            Q8Backend::Packed { panel, .. } => panel.as_ref(),
            Q8Backend::Dense { .. } => None,
        }
    }

    /// Build from a GGUF q8_0 tensor. CPU keeps the packed blocks (ggml's own
    /// dot-product scheme via `k_quants`); other devices dequantize to f32
    /// (ggml-exact `qs * f16_to_f32(d)`) and round-trip activations instead.
    pub fn from_qtensor(qt: &QTensor, device: &Device) -> Result<Self> {
        let (n, k) = qt.shape().dims2()?;
        match device {
            Device::Cpu => {
                let bytes = qt.data()?;
                let nb = n * k / 32;
                if bytes.len() != nb * 34 {
                    candle_core::bail!(
                        "q8_0 tensor {n}x{k}: expected {} bytes, got {}",
                        nb * 34,
                        bytes.len()
                    );
                }
                // repr(C) + size_of == 34 makes the GGUF block layout
                // (f16 d, i8 qs[32]) identical to candle's BlockQ8_0; copy
                // out (read_unaligned: source alignment is not guaranteed).
                let mut blocks: Vec<BlockQ8_0> = Vec::with_capacity(nb);
                for chunk in bytes.chunks_exact(34) {
                    blocks.push(unsafe {
                        std::ptr::read_unaligned(chunk.as_ptr().cast::<BlockQ8_0>())
                    });
                }
                let kb = k / 32;
                let panel = super::q8panel::build_panel(blocks.as_slice(), n, kb);
                Ok(Self {
                    backend: Q8Backend::Packed { blocks, n, k, panel },
                })
            }
            _ => {
                let w = qt.dequantize(device)?; // [n, k] f32, ggml-exact
                let w = w.t()?.contiguous()?; // [k, n]
                Ok(Self {
                    backend: Q8Backend::Dense { w },
                })
            }
        }
    }
}

impl Module for Q8Linear {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match &self.backend {
            Q8Backend::Packed { blocks, n, k, panel } => {
                let (m, kk) = xs.dims2()?;
                if kk != *k {
                    candle_core::bail!("q8_0 k mismatch: {kk} vs {k}");
                }
                let x = xs.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
                let mut dst = vec![0f32; m * n];
                // A/B: CRANE_NEUTTS_GEMV_SERIAL=1 routes decode gemvs
                // (m == 1) through the serial 4-way-interleaved AVX2 kernel
                // instead of k_quants' pool dispatch.
                static GEMV_SERIAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let serial = *GEMV_SERIAL.get_or_init(|| {
                    std::env::var_os("CRANE_NEUTTS_GEMV_SERIAL").is_some()
                });
                // A/B: CRANE_NEUTTS_GEMV_POOL=1 routes through the spin-pool
                // driver (bit-identical, cheaper dispatch, single thread
                // system with the fused attention).
                static GEMV_POOL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let pool_on = *GEMV_POOL.get_or_init(|| {
                    std::env::var("CRANE_NEUTTS_GEMV_POOL")
                        .map(|v| v != "0")
                        .unwrap_or(false)
                });
                #[cfg(target_arch = "x86_64")]
                let pool_ok = pool_on && *k % 32 == 0 && *n % 4 == 0;
                #[cfg(not(target_arch = "x86_64"))]
                let pool_ok = false;
                // ggml's x86 panel gemm — the kernel the reference engine
                // itself uses at prefill shapes. m >= 5, CPU + AVX-VNNI.
                static PANEL_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let panel_on = *PANEL_ON.get_or_init(|| {
                    std::env::var("CRANE_NEUTTS_PANEL").map(|v| v != "0").unwrap_or(true)
                });
                let panel_ok = panel_on && panel.is_some();
                if panel_ok {
                    super::q8panel::forward_x(panel.as_ref().unwrap(), &x, m, &mut dst)?;
                } else if m == 1 && serial {
                    packed_gemv_serial(blocks.as_slice(), *n, *k, &x, &mut dst);
                } else if pool_ok {
                    super::q8pool::matmul_packed(m, *k, *n, &x, blocks.as_slice(), &mut dst);
                } else {
                    k_quants::matmul((m, *k, *n), &x, blocks.as_slice(), &mut dst)?;
                }
                Ok(Tensor::from_vec(dst, (m, *n), &Device::Cpu)?)
            }
            Q8Backend::Dense { w } => {
                let xr = roundtrip_act(xs)?;
                xr.matmul(w)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    /// Plain-Rust ggml `quantize_row_q8_0_ref` + `dequantize_row_q8_0`.
    fn ggml_roundtrip(x: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; x.len()];
        for (bi, chunk) in x.chunks(32).enumerate() {
            let mut amax = 0f32;
            for &v in chunk {
                amax = amax.max(v.abs());
            }
            let d = amax / 127.0f32;
            let id = if d != 0.0f32 { 1.0f32 / d } else { 0.0f32 };
            let d16 = f16::from_f32(d).to_f32();
            for (j, &v) in chunk.iter().enumerate() {
                let qs = (v * id).round() as i8;
                out[bi * 32 + j] = qs as f32 * d16;
            }
        }
        out
    }

    #[test]
    fn packed_gemv_serial_matches_k_quants() {
        use candle_core::quantized::k_quants::matmul as kq_matmul;
        let zero = unsafe { std::mem::MaybeUninit::<BlockQ8_0>::zeroed().assume_init() };
        let mut seed: u32 = 777;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32) / 8388608.0 - 1.0
        };
        for &(k, n) in &[(512usize, 1536usize), (512, 512), (2048, 512), (512, 1534)] {
            let kb = k / 32;
            let x: Vec<f32> = (0..k).map(|_| rnd() * 2.0).collect();
            let mut blocks: Vec<BlockQ8_0> = vec![zero.clone(); n * kb];
            for r in 0..n {
                let row: Vec<f32> = (0..k).map(|_| rnd() * 2.0).collect();
                BlockQ8_0::from_float(&row, &mut blocks[r * kb..(r + 1) * kb]);
            }
            let mut want = vec![0f32; n];
            kq_matmul((1, k, n), &x, blocks.as_slice(), &mut want).unwrap();
            let mut got = vec![0f32; n];
            packed_gemv_serial(&blocks, n, k, &x, &mut got);
            for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                assert_eq!(g, w, "k={k} n={n}: mismatch at {i}: {g} vs {w}");
            }
        }
    }

    #[test]
    fn q8_roundtrip_matches_ggml() {
        // Deterministic pseudo-random activations spanning realistic ranges,
        // plus edge blocks (all-zero, single spike, mixed magnitudes).
        let mut x: Vec<f32> = Vec::new();
        let mut s: u32 = 12345;
        for _ in 0..32 * 16 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let u = ((s >> 8) as f32) / 8388608.0 - 1.0; // [-1, 1)
            x.push(u * 4.0);
        }
        x.extend(std::iter::repeat(0.0f32).take(32)); // all-zero block
        let mut spike = [0.0f32; 32];
        spike[7] = 3.5e-30; // d underflows f16 -> deq all zero
        x.extend(spike);
        let mut mixed = [0.0f32; 32];
        mixed[0] = 12.25;
        mixed[31] = -0.0039;
        x.extend(mixed);

        let t = Tensor::from_slice(&x, (1, x.len()), &Device::Cpu).unwrap();
        let got = q8_act_roundtrip(&t).unwrap();
        let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let want = ggml_roundtrip(&x);
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            // `==` treats -0.0 == 0.0; ggml's i8 round trip canonicalizes the
            // zero sign, the tensor path can keep it — numerically identical.
            assert_eq!(g, w, "mismatch at element {i}: {g} vs {w}");
        }
    }
}