//! SYCL launcher for decode softmax attention (`kernels/sycl/attention.cpp`).
//!
//! Replaces, for one decoded token (or a speculative verify's few, each as
//! its own decode step would compute it), the candle op chain between a gated
//! attention layer's projections and its `o_proj`: q/k RMS norm, partial
//! `RoPE`, the K/V cache write, grouped SDPA and the sigmoid output gate. On
//! SYCL decode is bound by submitting ops, and that chain is ~30 of them per
//! layer; this is two.

use std::ffi::c_void;

use candle_core::op::BackpropOp;
use candle_core::{DType, Result, Storage, SyclStorage, Tensor};

use super::gdn::sycl_ptr;

unsafe extern "C" {
    fn crane_attn_decode_prep_sycl(
        queue: *mut c_void,
        dtype: i32,
        q_proj: *const c_void,
        k_proj: *const c_void,
        v_proj: *const c_void,
        q_alpha: *const f32,
        k_alpha: *const f32,
        cos_row: *const f32,
        sin_row: *const f32,
        eps: f32,
        q_out: *mut c_void,
        k_store: *mut c_void,
        v_store: *mut c_void,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        rot: i32,
        cap: i32,
        pos: i32,
        n: i32,
    ) -> i32;
    fn crane_attn_scratch_floats(n: i32, heads: i32, head_dim: i32, cells: i32) -> i64;

    fn crane_attn_decode_sycl(
        queue: *mut c_void,
        dtype: i32,
        q: *const c_void,
        gate: *const c_void,
        k_store: *const c_void,
        v_store: *const c_void,
        masks: *const *const f32,
        y: *mut c_void,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        cap: i32,
        cells: i32,
        n: i32,
        scratch: *mut f32,
        scale: f32,
    ) -> i32;
}

/// Operands of [`attn_decode_sycl`] for `n` tokens (at most
/// [`MAX_TOKENS`]) at cache positions `pos..pos + n`.
pub struct DecodeAttn<'a> {
    /// `q_proj` output, `[query | gate]` per head: `n * heads * 2 * head_dim` F16.
    pub q_proj: &'a Tensor,
    /// `k_proj` / `v_proj` outputs, `n * kv_heads * head_dim` F16 each.
    pub k_proj: &'a Tensor,
    pub v_proj: &'a Tensor,
    /// q/k RMS-norm scales, `head_dim` F32 each.
    pub q_alpha: &'a Tensor,
    pub k_alpha: &'a Tensor,
    pub eps: f32,
    /// The positions' rotary tables, `n * rot_dim / 2` F32 each.
    pub cos: &'a Tensor,
    pub sin: &'a Tensor,
    pub rot_dim: usize,
    /// The cache's `[1, kv_heads, capacity, head_dim]` F16 stores, already
    /// holding positions `0..pos`; token `t` is written at `pos + t`.
    pub k_store: &'a Tensor,
    pub v_store: &'a Tensor,
    pub pos: usize,
    /// Per token, an additive F32 mask over its `pos + t + 1` cells, or
    /// `None` for all visible.
    pub masks: &'a [Option<Tensor>],
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

/// Most tokens per call.
pub const MAX_TOKENS: usize = 8;

/// The tokens' gated attention output `[1, n, heads * head_dim]` (before
/// `o_proj`), row `t` bit-identical to a one-token call at `pos + t`, or
/// `None` when the dtype or shapes are outside what the kernels cover (the
/// caller then takes the op chain). Writes the tokens' K/V into `k_store` /
/// `v_store` at `pos..pos + n`.
///
/// # Errors
///
/// Returns an error if an operand is not a SYCL tensor or a launch fails.
pub fn attn_decode_sycl(a: &DecodeAttn<'_>) -> Result<Option<Tensor>> {
    let (h, kvh, d) = (a.heads, a.kv_heads, a.head_dim);
    let n = a.masks.len();
    let cap = a.k_store.dim(2)?;
    let cells = a.pos + 1;
    if a.q_proj.dtype() != DType::F16
        || [a.k_proj, a.v_proj, a.k_store, a.v_store]
            .iter()
            .any(|t| t.dtype() != DType::F16)
        || [a.q_alpha, a.k_alpha, a.cos, a.sin]
            .iter()
            .any(|t| t.dtype() != DType::F32)
        || !matches!(d, 64 | 128 | 256)
        || !(1..=MAX_TOKENS).contains(&n)
        || kvh == 0
        || h % kvh != 0
        || a.q_proj.elem_count() != n * h * 2 * d
        || a.k_proj.elem_count() != n * kvh * d
        || a.v_proj.elem_count() != n * kvh * d
        || a.q_alpha.elem_count() != d
        || a.k_alpha.elem_count() != d
        || a.cos.elem_count() != n * a.rot_dim / 2
        || a.sin.elem_count() != n * a.rot_dim / 2
        || a.k_store.dims() != [1, kvh, cap, d]
        || a.v_store.dims() != [1, kvh, cap, d]
        || !a.k_store.is_contiguous()
        || !a.v_store.is_contiguous()
        || cells + n - 1 > cap
        || a.masks.iter().enumerate().any(|(t, m)| {
            m.as_ref()
                .is_some_and(|m| m.dtype() != DType::F32 || m.elem_count() != cells + t)
        })
    {
        return Ok(None);
    }
    let q_proj = a.q_proj.contiguous()?;
    let k_proj = a.k_proj.contiguous()?;
    let v_proj = a.v_proj.contiguous()?;
    let q_alpha = a.q_alpha.contiguous()?;
    let k_alpha = a.k_alpha.contiguous()?;
    let cos = a.cos.contiguous()?;
    let sin = a.sin.contiguous()?;
    let masks = a
        .masks
        .iter()
        .map(|m| m.as_ref().map(Tensor::contiguous).transpose())
        .collect::<Result<Vec<_>>>()?;

    let dev = q_proj.device().as_sycl_device()?.clone();
    let queue = dev.queue().native_ptr();
    let to_i32 = |n: usize| {
        i32::try_from(n).map_err(|_| candle_core::Error::Msg(format!("attn: {n} exceeds i32")))
    };
    let (qp_s, qp_l) = q_proj.storage_and_layout();
    let (kp_s, kp_l) = k_proj.storage_and_layout();
    let (vp_s, vp_l) = v_proj.storage_and_layout();
    let (qa_s, qa_l) = q_alpha.storage_and_layout();
    let (ka_s, ka_l) = k_alpha.storage_and_layout();
    let (c_s, c_l) = cos.storage_and_layout();
    let (s_s, s_l) = sin.storage_and_layout();
    let (ks_s, ks_l) = a.k_store.storage_and_layout();
    let (vs_s, vs_l) = a.v_store.storage_and_layout();
    let f16 = DType::F16;
    let k_store = sycl_ptr(&ks_s, ks_l.start_offset(), f16, "k_store")?;
    let v_store = sycl_ptr(&vs_s, vs_l.start_offset(), f16, "v_store")?;
    let q_buf = dev.alloc_bytes(n * h * d * f16.size_in_bytes())?;
    let y_buf = dev.alloc_bytes(n * h * d * f16.size_in_bytes())?;

    let status = unsafe {
        crane_attn_decode_prep_sycl(
            queue,
            1,
            sycl_ptr(&qp_s, qp_l.start_offset(), f16, "q_proj")?,
            sycl_ptr(&kp_s, kp_l.start_offset(), f16, "k_proj")?,
            sycl_ptr(&vp_s, vp_l.start_offset(), f16, "v_proj")?,
            sycl_ptr(&qa_s, qa_l.start_offset(), DType::F32, "q_alpha")?.cast(),
            sycl_ptr(&ka_s, ka_l.start_offset(), DType::F32, "k_alpha")?.cast(),
            sycl_ptr(&c_s, c_l.start_offset(), DType::F32, "cos")?.cast(),
            sycl_ptr(&s_s, s_l.start_offset(), DType::F32, "sin")?.cast(),
            a.eps,
            q_buf.as_mut_ptr(),
            k_store.cast_mut(),
            v_store.cast_mut(),
            to_i32(h)?,
            to_i32(kvh)?,
            to_i32(d)?,
            to_i32(a.rot_dim)?,
            to_i32(cap)?,
            to_i32(a.pos)?,
            to_i32(n)?,
        )
    };
    match status {
        0 => {},
        2 => return Ok(None),
        _ => candle_core::bail!("crane_attn_decode_prep_sycl failed (status {status})"),
    }

    let mask_guards: Vec<_> = masks
        .iter()
        .map(|m| m.as_ref().map(Tensor::storage_and_layout))
        .collect();
    let mask_ptrs = mask_guards
        .iter()
        .map(|g| match g {
            Some((m_s, m_l)) => Ok(sycl_ptr(m_s, m_l.start_offset(), DType::F32, "mask")?.cast()),
            None => Ok(std::ptr::null()),
        })
        .collect::<Result<Vec<*const f32>>>()?;
    let scratch_floats =
        unsafe { crane_attn_scratch_floats(to_i32(n)?, to_i32(h)?, to_i32(d)?, to_i32(cells)?) };
    let scratch = (scratch_floats > 0)
        .then(|| {
            usize::try_from(scratch_floats)
                .map_err(|_| candle_core::Error::Msg("attn: scratch size".into()))
                .and_then(|f| dev.alloc_bytes(f * std::mem::size_of::<f32>()))
        })
        .transpose()?;
    #[allow(clippy::cast_precision_loss)]
    let scale = 1.0 / (d as f32).sqrt();
    let status = unsafe {
        crane_attn_decode_sycl(
            queue,
            1,
            q_buf.as_ptr(),
            // The gate is the second half of each head's q_proj row.
            sycl_ptr(&qp_s, qp_l.start_offset() + d, f16, "gate")?,
            k_store,
            v_store,
            mask_ptrs.as_ptr(),
            y_buf.as_mut_ptr(),
            to_i32(h)?,
            to_i32(kvh)?,
            to_i32(d)?,
            to_i32(cap)?,
            to_i32(cells)?,
            to_i32(n)?,
            scratch
                .as_ref()
                .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr().cast()),
            scale,
        )
    };
    // Shapes were checked above, so `2` cannot happen after a good prep.
    if status != 0 {
        candle_core::bail!("crane_attn_decode_sycl failed (status {status})");
    }
    Ok(Some(Tensor::from_storage(
        Storage::Sycl(SyclStorage::from_buffer(&dev, y_buf, f16, n * h * d)),
        (1, n, h * d),
        BackpropOp::none(),
        false,
    )))
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Result, Tensor};

    use super::{DecodeAttn, attn_decode_sycl};

    /// Blocks of `n` tokens against one token at a time, over several
    /// spans, masked and unmasked tokens mixed: bit-identical outputs.
    #[test]
    fn sycl_attention_blocks_match_steps() -> Result<()> {
        let Ok(dev) = Device::new_sycl(0) else {
            return Ok(());
        };
        let (h, kvh, d, rot, steps) = (16usize, 2usize, 256usize, 64usize, 600usize);
        let f16 =
            |shape: (usize, usize)| Tensor::randn(0f32, 1.0, shape, &dev)?.to_dtype(DType::F16);
        let qp = f16((steps, h * 2 * d))?;
        let kp = f16((steps, kvh * d))?;
        let vp = f16((steps, kvh * d))?;
        let qa = Tensor::rand(0.5f32, 1.5, d, &dev)?;
        let ka = Tensor::rand(0.5f32, 1.5, d, &dev)?;
        let cos = Tensor::rand(-1f32, 1.0, (steps, rot / 2), &dev)?;
        let sin = Tensor::rand(-1f32, 1.0, (steps, rot / 2), &dev)?;
        // Every third token unmasked; the others hide about half the cells
        // before them, never their own.
        let masks = (0..steps)
            .map(|pos| {
                if pos % 3 == 0 {
                    return Ok(None);
                }
                let mut m: Vec<f32> = Tensor::rand(0f32, 1.0, pos + 1, &Device::Cpu)?
                    .to_vec1::<f32>()?
                    .into_iter()
                    .map(|r| if r < 0.5 { f32::NEG_INFINITY } else { 0.0 })
                    .collect();
                m[pos] = 0.0;
                Ok(Some(Tensor::from_vec(m, pos + 1, &dev)?))
            })
            .collect::<Result<Vec<_>>>()?;
        let run = |n: usize| -> Result<Vec<u16>> {
            let store = || Tensor::zeros((1, kvh, steps, d), DType::F16, &dev);
            let (ks, vs) = (store()?, store()?);
            let mut out = Vec::new();
            for pos in (0..steps).step_by(n) {
                let m = n.min(steps - pos);
                let y = attn_decode_sycl(&DecodeAttn {
                    q_proj: &qp.narrow(0, pos, m)?,
                    k_proj: &kp.narrow(0, pos, m)?,
                    v_proj: &vp.narrow(0, pos, m)?,
                    q_alpha: &qa,
                    k_alpha: &ka,
                    eps: 1e-6,
                    cos: &cos.narrow(0, pos, m)?,
                    sin: &sin.narrow(0, pos, m)?,
                    rot_dim: rot,
                    k_store: &ks,
                    v_store: &vs,
                    pos,
                    masks: &masks[pos..pos + m],
                    heads: h,
                    kv_heads: kvh,
                    head_dim: d,
                })?
                .expect("shapes the kernels cover");
                out.extend(
                    y.flatten_all()?
                        .to_dtype(DType::F32)?
                        .to_vec1::<f32>()?
                        .iter()
                        .map(|v| half::f16::from_f32(*v).to_bits()),
                );
            }
            Ok(out)
        };
        let steps_out = run(1)?;
        for n in [2, 3, 4, 5, 8] {
            let got = run(n)?;
            let first = got.iter().zip(&steps_out).position(|(a, b)| a != b);
            assert!(
                first.is_none(),
                "n={n}: first differing value {first:?} (token {:?})",
                first.map(|i| i / (h * d))
            );
        }
        Ok(())
    }
}
