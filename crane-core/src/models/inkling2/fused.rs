// SPDX-License-Identifier: MIT

//! Fused kernels for Inkling 2's per-visit op chains (`kernels/sycl/
//! inkling.cpp`). Decode runs 48 layer visits per token, and as candle op
//! chains these pieces cost thousands of kernel launches per token, so decode
//! was bound by submitting them. Each function here returns `None` where no
//! kernel applies (not on SYCL, or `CRANE_INKLING_PORTABLE=1`), and the
//! caller runs its candle op chain, which stays the reference.

use candle_core::{Result, Tensor};

/// `CRANE_INKLING_PORTABLE=1` forces the candle op chains (A/B checks).
fn portable() -> bool {
    static PORTABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PORTABLE.get_or_init(|| std::env::var("CRANE_INKLING_PORTABLE").is_ok_and(|v| v == "1"))
}

/// Whether the fused path applies to tensors on `x`'s device.
#[cfg_attr(not(feature = "sycl"), allow(unused_variables))]
fn applies(x: &Tensor) -> bool {
    #[cfg(feature = "sycl")]
    if x.device().is_sycl() && !portable() {
        return true;
    }
    let _ = portable;
    false
}

/// Short conv: see [`super::sconv::ShortConv::forward`]. `x` `[seq, C]`
/// (F32 or F16), `past` `[W - 1, C]` F32 (none = zeros), `weight` `[W, C]`
/// F32, `taps` `[seq, heads * W]` with its head count. Returns F32 `y`
/// `[seq, C]` and the state after the first `keep` inputs.
///
/// # Errors
///
/// Returns an error if a shape is unexpected or a kernel fails.
pub fn sconv(
    x: &Tensor,
    past: Option<&Tensor>,
    weight: &Tensor,
    taps: Option<(&Tensor, usize)>,
    scale: f64,
    keep: usize,
) -> Result<Option<(Tensor, Tensor)>> {
    if !applies(x) {
        return Ok(None);
    }
    #[cfg(feature = "sycl")]
    return sycl::sconv(x, past, weight, taps, scale, keep).map(Some);
    #[cfg(not(feature = "sycl"))]
    {
        let _ = (past, weight, taps, scale, keep);
        unreachable!("applies() is false without sycl")
    }
}

/// Block attention residual: see [`super::model`]'s `mix`. `stack` `[seq,
/// sources, hidden]` F32 (normed; may be a narrowed view), `cur` `[seq,
/// hidden]` F32, `queries_t` `[hidden, n]` F32. Returns `[n, seq, hidden]`.
///
/// # Errors
///
/// Returns an error if a shape is unexpected or a kernel fails.
pub fn mix(stack: Option<&Tensor>, cur: &Tensor, queries_t: &Tensor) -> Result<Option<Tensor>> {
    if !applies(cur) {
        return Ok(None);
    }
    #[cfg(feature = "sycl")]
    return sycl::mix(stack, cur, queries_t).map(Some);
    #[cfg(not(feature = "sycl"))]
    {
        let _ = (stack, queries_t);
        unreachable!("applies() is false without sycl")
    }
}

/// `[rms(dest), rms(message)]`, `[seq, 2 hidden]` F32.
///
/// # Errors
///
/// Returns an error if a shape is unexpected or a kernel fails.
pub fn pair_rms(dest: &Tensor, message: &Tensor) -> Result<Option<Tensor>> {
    if !applies(dest) {
        return Ok(None);
    }
    #[cfg(feature = "sycl")]
    return sycl::pair_rms(dest, message).map(Some);
    #[cfg(not(feature = "sycl"))]
    {
        let _ = message;
        unreachable!("applies() is false without sycl")
    }
}

/// `(1 - tanh(forget)) dest + tanh(gain) message`, `gain_forget` `[seq, 2
/// hidden]` = `[gain, forget]`. All F32.
///
/// # Errors
///
/// Returns an error if a shape is unexpected or a kernel fails.
pub fn blend(dest: &Tensor, message: &Tensor, gain_forget: &Tensor) -> Result<Option<Tensor>> {
    if !applies(dest) {
        return Ok(None);
    }
    #[cfg(feature = "sycl")]
    return sycl::blend(dest, message, gain_forget).map(Some);
    #[cfg(not(feature = "sycl"))]
    {
        let _ = (message, gain_forget);
        unreachable!("applies() is false without sycl")
    }
}

/// Shapes and constants of one-token attention.
#[derive(Debug, Clone, Copy)]
pub struct DecodeDims {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub extent: usize,
    /// 0 = no window.
    pub window: usize,
    pub qk_clip: f64,
    pub rel_clip: f64,
    pub rms_eps: f64,
}

/// Attention prologue of `seq` tokens. `q` `[seq, H D]` and `r` `[seq, H
/// dr]` in the model dtype, `k`/`v` `[seq, Hkv D]` F32 (conv outputs),
/// `q_scale` `[H, D]`, `r_scale` `[H, dr]` F32, `tau` `[seq]` F32 (none on
/// sliding layers). Returns q, r (F32 `[seq, H, D]`, `[seq, H, dr]`, times
/// `tau`) and the cache rows k, v (`[seq, Hkv, D]` in the model dtype).
///
/// # Errors
///
/// Returns an error if a shape is unexpected or a kernel fails.
#[allow(clippy::too_many_arguments)]
pub fn attn_prep(
    dims: &DecodeDims,
    q: &Tensor,
    r: &Tensor,
    k: &Tensor,
    v: &Tensor,
    q_scale: &Tensor,
    r_scale: &Tensor,
    tau: Option<&Tensor>,
) -> Result<Option<[Tensor; 4]>> {
    if !applies(q) {
        return Ok(None);
    }
    #[cfg(feature = "sycl")]
    return sycl::attn_prep(dims, q, r, k, v, q_scale, r_scale, tau).map(Some);
    #[cfg(not(feature = "sycl"))]
    {
        let _ = (dims, r, k, v, q_scale, r_scale, tau);
        unreachable!("applies() is false without sycl")
    }
}

/// Attention of the `nq` newest cached tokens over the cache (each query
/// sees the keys up to its own position): `q`, `r` from [`attn_prep`],
/// `k`/`v` `[1, Hkv, len, D]` (may be strided views), `table` `[dr, extent]`
/// F32, `sinks` `[nq, H]` and `gate` `[nq, H D]` in the model dtype. Returns
/// the gated output `[nq, H D]` in the model dtype.
///
/// # Errors
///
/// Returns an error if a shape is unexpected or a kernel fails.
#[allow(clippy::too_many_arguments)]
pub fn attn_decode(
    dims: &DecodeDims,
    q: &Tensor,
    r: &Tensor,
    k: &Tensor,
    v: &Tensor,
    table: &Tensor,
    sinks: &Tensor,
    gate: &Tensor,
) -> Result<Option<Tensor>> {
    if !applies(q) {
        return Ok(None);
    }
    #[cfg(feature = "sycl")]
    return sycl::attn_decode(dims, q, r, k, v, table, sinks, gate).map(Some);
    #[cfg(not(feature = "sycl"))]
    {
        let _ = (dims, r, k, v, table, sinks, gate);
        unreachable!("applies() is false without sycl")
    }
}

#[cfg(feature = "sycl")]
mod sycl {
    use std::ffi::c_void;

    use candle_core::{D, DType, Result, Tensor, bail};

    use super::DecodeDims;
    use crate::ops::sycl_util::{Output, check, int, ptr, queue};

    // libcrane_gdn_sycl.so — linked by build.rs when `--features sycl`.
    unsafe extern "C" {
        fn crane_ink_sconv_sycl(
            q: *mut c_void,
            dtype: i32,
            x: *const c_void,
            past: *const c_void,
            w: *const c_void,
            taps: *const c_void,
            y: *mut c_void,
            state: *mut c_void,
            seq: i32,
            keep: i32,
            channels: i32,
            width: i32,
            heads: i32,
            scale: f32,
        ) -> i32;
        fn crane_ink_mix_sycl(
            q: *mut c_void,
            stack: *const c_void,
            tok_stride: usize,
            n_src: i32,
            cur: *const c_void,
            qt: *const c_void,
            out: *mut c_void,
            seq: i32,
            hidden: i32,
            nq: i32,
            eps: f32,
        ) -> i32;
        fn crane_ink_pair_rms_sycl(
            q: *mut c_void,
            dest: *const c_void,
            msg: *const c_void,
            out: *mut c_void,
            seq: i32,
            hidden: i32,
            eps: f32,
        ) -> i32;
        fn crane_ink_blend_sycl(
            q: *mut c_void,
            dest: *const c_void,
            msg: *const c_void,
            gf: *const c_void,
            out: *mut c_void,
            seq: i32,
            hidden: i32,
        ) -> i32;
        fn crane_ink_attn_prep_sycl(
            q: *mut c_void,
            dtype: i32,
            q_in: *const c_void,
            r_in: *const c_void,
            k_in: *const c_void,
            v_in: *const c_void,
            q_scale: *const c_void,
            r_scale: *const c_void,
            tau: *const c_void,
            q_out: *mut c_void,
            r_out: *mut c_void,
            k_out: *mut c_void,
            v_out: *mut c_void,
            seq: i32,
            heads: i32,
            kv_heads: i32,
            d: i32,
            dr: i32,
            qk_clip: f32,
            rel_clip: f32,
            eps: f32,
        ) -> i32;
        fn crane_ink_attn_decode_sycl(
            q: *mut c_void,
            dtype: i32,
            qv: *const c_void,
            rv: *const c_void,
            kc: *const c_void,
            k_head_stride: usize,
            vc: *const c_void,
            v_head_stride: usize,
            table: *const c_void,
            sinks: *const c_void,
            gate: *const c_void,
            scores: *mut c_void,
            out: *mut c_void,
            heads: i32,
            kv_heads: i32,
            nq: i32,
            len: i32,
            d: i32,
            dr: i32,
            extent: i32,
            window: i32,
            scale: f32,
        ) -> i32;
    }

    /// The model-dtype tag of the kernels.
    fn dtype_tag(t: &Tensor) -> Result<i32> {
        match t.dtype() {
            DType::F32 => Ok(0),
            DType::F16 => Ok(1),
            other => bail!("inkling2 SYCL kernels: unsupported dtype {other:?}"),
        }
    }

    fn f32c(t: &Tensor) -> Result<Tensor> {
        t.to_dtype(DType::F32)?.contiguous()
    }

    /// Head stride (elements) of a `[1, heads, len, d]` cache view whose rows
    /// are contiguous.
    fn head_stride(t: &Tensor, d: usize) -> Result<usize> {
        let stride = t.layout().stride();
        // A size-1 dim's stride is meaningless (candle may report 1).
        if stride.len() != 4 || stride[3] != 1 || (t.dims()[2] > 1 && stride[2] != d) {
            bail!(
                "inkling2 attention: cache view {:?} / {stride:?} has strided rows",
                t.dims()
            );
        }
        Ok(stride[1])
    }

    pub fn sconv(
        x: &Tensor,
        past: Option<&Tensor>,
        weight: &Tensor,
        taps: Option<(&Tensor, usize)>,
        scale: f64,
        keep: usize,
    ) -> Result<(Tensor, Tensor)> {
        let x = x.contiguous()?;
        let tag = dtype_tag(&x)?;
        let (seq, channels) = x.dims2()?;
        let width = weight.dim(0)?;
        let past = past.map(f32c).transpose()?;
        let weight = f32c(weight)?;
        let (taps, heads) = match taps {
            Some((t, h)) => (Some(t.to_dtype(x.dtype())?.contiguous()?), h),
            None => (None, 1),
        };
        let y = Output::new(&x, (seq, channels), DType::F32)?;
        let state = Output::new(&x, (width - 1, channels), DType::F32)?;
        let status = unsafe {
            crane_ink_sconv_sycl(
                queue(&x)?,
                tag,
                ptr(&x)?,
                past.as_ref().map_or(Ok(std::ptr::null()), ptr)?,
                ptr(&weight)?,
                taps.as_ref().map_or(Ok(std::ptr::null()), ptr)?,
                y.ptr(),
                state.ptr(),
                int(seq)?,
                int(keep)?,
                int(channels)?,
                int(width)?,
                int(heads)?,
                scale as f32,
            )
        };
        check("inkling2 short conv", status)?;
        Ok((y.into_tensor(&x)?, state.into_tensor(&x)?))
    }

    pub fn mix(stack: Option<&Tensor>, cur: &Tensor, queries_t: &Tensor) -> Result<Tensor> {
        let cur = f32c(cur)?;
        let qt = f32c(queries_t)?;
        let (seq, hidden) = cur.dims2()?;
        let nq = qt.dim(1)?;
        let (stack_ptr, tok_stride, n_src) = match stack {
            Some(s) if s.dim(1)? > 0 => {
                let stride = s.layout().stride();
                if s.dtype() != DType::F32
                    || s.dims() != [seq, s.dim(1)?, hidden]
                    || stride[2] != 1
                    || (s.dim(1)? > 1 && stride[1] != hidden)
                {
                    bail!("inkling2 mix: unexpected stack {:?} / {stride:?}", s.dims());
                }
                (ptr(s)?, stride[0], s.dim(1)?)
            },
            _ => (std::ptr::null(), 0, 0),
        };
        let out = Output::new(&cur, (nq, seq, hidden), DType::F32)?;
        let status = unsafe {
            crane_ink_mix_sycl(
                queue(&cur)?,
                stack_ptr,
                tok_stride,
                int(n_src)?,
                ptr(&cur)?,
                ptr(&qt)?,
                out.ptr(),
                int(seq)?,
                int(hidden)?,
                int(nq)?,
                super::super::model::MIX_EPS as f32,
            )
        };
        check("inkling2 mix", status)?;
        out.into_tensor(&cur)
    }

    pub fn pair_rms(dest: &Tensor, message: &Tensor) -> Result<Tensor> {
        let (dest, msg) = (f32c(dest)?, f32c(message)?);
        let (seq, hidden) = dest.dims2()?;
        let out = Output::new(&dest, (seq, 2 * hidden), DType::F32)?;
        let status = unsafe {
            crane_ink_pair_rms_sycl(
                queue(&dest)?,
                ptr(&dest)?,
                ptr(&msg)?,
                out.ptr(),
                int(seq)?,
                int(hidden)?,
                super::super::model::MIX_EPS as f32,
            )
        };
        check("inkling2 pair rms", status)?;
        out.into_tensor(&dest)
    }

    pub fn blend(dest: &Tensor, message: &Tensor, gain_forget: &Tensor) -> Result<Tensor> {
        let (dest, msg, gf) = (f32c(dest)?, f32c(message)?, f32c(gain_forget)?);
        let (seq, hidden) = dest.dims2()?;
        if gf.dims() != [seq, 2 * hidden] {
            bail!(
                "inkling2 blend: gain/forget {:?} for {:?}",
                gf.dims(),
                dest.dims()
            );
        }
        let out = Output::new(&dest, (seq, hidden), DType::F32)?;
        let status = unsafe {
            crane_ink_blend_sycl(
                queue(&dest)?,
                ptr(&dest)?,
                ptr(&msg)?,
                ptr(&gf)?,
                out.ptr(),
                int(seq)?,
                int(hidden)?,
            )
        };
        check("inkling2 blend", status)?;
        out.into_tensor(&dest)
    }

    #[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
    pub fn attn_prep(
        dims: &DecodeDims,
        q: &Tensor,
        r: &Tensor,
        k: &Tensor,
        v: &Tensor,
        q_scale: &Tensor,
        r_scale: &Tensor,
        tau: Option<&Tensor>,
    ) -> Result<[Tensor; 4]> {
        let dtype = q.dtype();
        let seq = q.dim(0)?;
        let tau = tau.map(|t| f32c(&t.flatten_all()?)).transpose()?;
        let tag = dtype_tag(q)?;
        let (q, r) = (q.contiguous()?, r.to_dtype(dtype)?.contiguous()?);
        let (k, v) = (f32c(k)?, f32c(v)?);
        let (qs, rs) = (f32c(q_scale)?, f32c(r_scale)?);
        let &DecodeDims {
            heads: h,
            kv_heads: hkv,
            head_dim: d,
            d_rel: dr,
            ..
        } = dims;
        let q_out = Output::new(&q, (seq, h, d), DType::F32)?;
        let r_out = Output::new(&q, (seq, h, dr), DType::F32)?;
        let k_out = Output::new(&q, (seq, hkv, d), dtype)?;
        let v_out = Output::new(&q, (seq, hkv, d), dtype)?;
        let status = unsafe {
            crane_ink_attn_prep_sycl(
                queue(&q)?,
                tag,
                ptr(&q)?,
                ptr(&r)?,
                ptr(&k)?,
                ptr(&v)?,
                ptr(&qs)?,
                ptr(&rs)?,
                tau.as_ref().map_or(Ok(std::ptr::null()), ptr)?,
                q_out.ptr(),
                r_out.ptr(),
                k_out.ptr(),
                v_out.ptr(),
                int(seq)?,
                int(h)?,
                int(hkv)?,
                int(d)?,
                int(dr)?,
                dims.qk_clip as f32,
                dims.rel_clip as f32,
                dims.rms_eps as f32,
            )
        };
        check("inkling2 attention prologue", status)?;
        Ok([
            q_out.into_tensor(&q)?,
            r_out.into_tensor(&q)?,
            k_out.into_tensor(&q)?,
            v_out.into_tensor(&q)?,
        ])
    }

    #[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
    pub fn attn_decode(
        dims: &DecodeDims,
        q: &Tensor,
        r: &Tensor,
        k: &Tensor,
        v: &Tensor,
        table: &Tensor,
        sinks: &Tensor,
        gate: &Tensor,
    ) -> Result<Tensor> {
        let dtype = k.dtype();
        let tag = dtype_tag(k)?;
        let &DecodeDims {
            heads: h,
            kv_heads: hkv,
            head_dim: d,
            d_rel: dr,
            ..
        } = dims;
        let len = k.dim(D::Minus2)?;
        let nq = q.dim(0)?;
        if nq == 0 || nq > len {
            bail!("inkling2 attention: {nq} queries over {len} keys");
        }
        let (ks, vs) = (head_stride(k, d)?, head_stride(v, d)?);
        let (q, r, table) = (f32c(q)?, f32c(r)?, f32c(table)?);
        let sinks = sinks.to_dtype(dtype)?.contiguous()?;
        let gate = gate.to_dtype(dtype)?.contiguous()?;
        let scores = Output::new(&q, (h, nq, len), DType::F32)?;
        let out = Output::new(&q, (nq, h * d), dtype)?;
        let status = unsafe {
            crane_ink_attn_decode_sycl(
                queue(&q)?,
                tag,
                ptr(&q)?,
                ptr(&r)?,
                ptr(k)?,
                ks,
                ptr(v)?,
                vs,
                ptr(&table)?,
                ptr(&sinks)?,
                ptr(&gate)?,
                scores.ptr(),
                out.ptr(),
                int(h)?,
                int(hkv)?,
                int(nq)?,
                int(len)?,
                int(d)?,
                int(dr)?,
                int(dims.extent)?,
                int(dims.window)?,
                (1.0 / (d as f64).sqrt()) as f32,
            )
        };
        check("inkling2 decode attention", status)?;
        // Dropping the scratch is safe while the kernels are queued: the
        // buffer goes back to the queue's pool, and the in-order queue runs
        // any later reuse after them.
        drop(scores);
        out.into_tensor(&q)
    }
}
