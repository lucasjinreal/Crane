//! SYCL launcher for single-token softmax attention (`kernels/sycl/attention.cpp`).
//!
//! Replaces, for one decoded token, the candle op chain between a gated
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
    ) -> i32;

    fn crane_attn_decode_sycl(
        queue: *mut c_void,
        dtype: i32,
        q: *const c_void,
        gate: *const c_void,
        k_store: *const c_void,
        v_store: *const c_void,
        mask: *const f32,
        y: *mut c_void,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        cap: i32,
        cells: i32,
        scale: f32,
    ) -> i32;
}

/// Operands of [`attn_decode_sycl`] for one token at cache position `pos`.
pub struct DecodeAttn<'a> {
    /// `q_proj` output, `[query | gate]` per head: `heads * 2 * head_dim` F16.
    pub q_proj: &'a Tensor,
    /// `k_proj` / `v_proj` outputs, `kv_heads * head_dim` F16 each.
    pub k_proj: &'a Tensor,
    pub v_proj: &'a Tensor,
    /// q/k RMS-norm scales, `head_dim` F32 each.
    pub q_alpha: &'a Tensor,
    pub k_alpha: &'a Tensor,
    pub eps: f32,
    /// This position's rotary tables, `rot_dim / 2` F32 each.
    pub cos: &'a Tensor,
    pub sin: &'a Tensor,
    pub rot_dim: usize,
    /// The cache's `[1, kv_heads, capacity, head_dim]` F16 stores, already
    /// holding positions `0..pos`; this token is written at `pos`.
    pub k_store: &'a Tensor,
    pub v_store: &'a Tensor,
    pub pos: usize,
    /// Additive F32 mask over the `pos + 1` cells, or `None` for all visible.
    pub mask: Option<&'a Tensor>,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

/// One token's gated attention output `[1, 1, heads * head_dim]` (before
/// `o_proj`), or `None` when the dtype or shapes are outside what the kernels
/// cover (the caller then takes the op chain). Writes this token's K/V into
/// `k_store` / `v_store` at `pos`.
///
/// # Errors
///
/// Returns an error if an operand is not a SYCL tensor or a launch fails.
pub fn attn_decode_sycl(a: &DecodeAttn<'_>) -> Result<Option<Tensor>> {
    let (h, kvh, d) = (a.heads, a.kv_heads, a.head_dim);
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
        || kvh == 0
        || h % kvh != 0
        || a.q_proj.elem_count() != h * 2 * d
        || a.k_proj.elem_count() != kvh * d
        || a.v_proj.elem_count() != kvh * d
        || a.q_alpha.elem_count() != d
        || a.k_alpha.elem_count() != d
        || a.cos.elem_count() != a.rot_dim / 2
        || a.sin.elem_count() != a.rot_dim / 2
        || a.k_store.dims() != [1, kvh, cap, d]
        || a.v_store.dims() != [1, kvh, cap, d]
        || !a.k_store.is_contiguous()
        || !a.v_store.is_contiguous()
        || cells > cap
        || a.mask
            .is_some_and(|m| m.dtype() != DType::F32 || m.elem_count() != cells)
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
    let mask = a.mask.map(Tensor::contiguous).transpose()?;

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
    let q_buf = dev.alloc_bytes(h * d * f16.size_in_bytes())?;
    let y_buf = dev.alloc_bytes(h * d * f16.size_in_bytes())?;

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
        )
    };
    match status {
        0 => {},
        2 => return Ok(None),
        _ => candle_core::bail!("crane_attn_decode_prep_sycl failed (status {status})"),
    }

    let mask_guard = mask.as_ref().map(Tensor::storage_and_layout);
    let mask_ptr = match &mask_guard {
        Some((m_s, m_l)) => sycl_ptr(m_s, m_l.start_offset(), DType::F32, "mask")?.cast::<f32>(),
        None => std::ptr::null(),
    };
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
            mask_ptr,
            y_buf.as_mut_ptr(),
            to_i32(h)?,
            to_i32(kvh)?,
            to_i32(d)?,
            to_i32(cap)?,
            to_i32(cells)?,
            scale,
        )
    };
    // Shapes were checked above, so `2` cannot happen after a good prep.
    if status != 0 {
        candle_core::bail!("crane_attn_decode_sycl failed (status {status})");
    }
    Ok(Some(Tensor::from_storage(
        Storage::Sycl(SyclStorage::from_buffer(&dev, y_buf, f16, h * d)),
        (1, 1, h * d),
        BackpropOp::none(),
        false,
    )))
}
