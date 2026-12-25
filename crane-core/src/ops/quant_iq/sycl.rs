// SPDX-License-Identifier: MIT

//! Launchers for `kernels/sycl/quant_iq.cpp`.
//!
//! Unlike the CUDA path ([`super::cuda`]), there is no int8-activation fast
//! path (no portable `dp4a` equivalent across Intel GPU generations) — both
//! entry points decode weights on the fly and accumulate a plain float dot
//! product. Every [`IQuantType`] has a SYCL kernel, including the lower-bit
//! types that CUDA/Metal still re-quantize. Only F32/F16 outputs are
//! supported, matching the rest of the SYCL fused-op surface
//! (`ops/fused_ops/sycl_impl.rs`); a BF16 request falls back to
//! [`crate::quantized::iquant::IQuantLinear`]'s generic CPU dequantize path.

use std::ffi::c_void;

use candle_core::op::BackpropOp;
use candle_core::{DType, Result, Storage, SyclStorage, Tensor};

use crate::quantized::iquant::IQuantType;

// libcrane_gdn_sycl.so — linked by build.rs when `--features sycl`.
unsafe extern "C" {
    fn crane_iq_matvec_sycl(
        queue: *mut c_void,
        ty: i32,
        dtype: i32,
        in_dtype: i32,
        packed: *const c_void,
        expert_stride: usize,
        ids: *const c_void,
        x_div: i32,
        input: *const c_void,
        output: *mut c_void,
        pairs: i32,
        out_rows: i32,
        cols: i32,
    ) -> i32;

    fn crane_moe_up_sycl(
        queue: *mut c_void,
        ty: i32,
        x_dtype: i32,
        gate: *const c_void,
        up: *const c_void,
        expert_stride: usize,
        ids: *const u32,
        n_tok: i32,
        top_k: i32,
        rows: i32,
        cols: i32,
        shared: *const c_void,
        s_rows: i32,
        x: *const c_void,
        x_scratch: *mut c_void,
        hidden: *mut f32,
    ) -> i32;

    fn crane_moe_down_sycl(
        queue: *mut c_void,
        ty: i32,
        dtype: i32,
        down: *const c_void,
        expert_stride: usize,
        ids: *const u32,
        wts: *const f32,
        n_tok: i32,
        top_k: i32,
        out_rows: i32,
        cols: i32,
        shared: *const c_void,
        logit: *const f32,
        logit_stride: usize,
        hidden: *const f32,
        h_scratch: *mut c_void,
        out: *mut c_void,
    ) -> i32;

    fn crane_iq_dequant_sycl(
        queue: *mut c_void,
        ty: i32,
        dtype: i32,
        packed: *const c_void,
        expert_stride: usize,
        ids: *const c_void,
        n_mats: i32,
        output: *mut c_void,
        n_rows: i32,
        cols: i32,
    ) -> i32;
}

/// The kernels' type tag (`enum Ty` in `quant_iq.cpp`).
fn type_tag(ty: IQuantType) -> i32 {
    match ty {
        IQuantType::Iq4Nl => 0,
        IQuantType::Iq4Xs => 1,
        IQuantType::Iq2S => 2,
        IQuantType::Iq3Xxs => 3,
        IQuantType::Iq3S => 4,
        IQuantType::Q2_0 => 5,
        IQuantType::Q4K => 6,
        IQuantType::Q5K => 7,
        IQuantType::Q6K => 8,
    }
}

fn dtype_tag(dtype: DType) -> Result<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        other => candle_core::bail!("i-quant SYCL kernels do not support {other:?} output"),
    }
}

fn byte_ptr(storage: &Storage, byte_offset: usize, name: &str) -> Result<*const c_void> {
    match storage {
        Storage::Sycl(st) => {
            Ok(unsafe { (st.buf().as_ptr() as *const u8).add(byte_offset) as *const c_void })
        },
        _ => candle_core::bail!("i-quant SYCL kernel: {name} must be a sycl tensor"),
    }
}

fn to_i32(n: usize, what: &str) -> Result<i32> {
    i32::try_from(n).map_err(|_| candle_core::Error::Msg(format!("{what} {n} exceeds i32")))
}

/// `input` (`[rows, cols]`, SYCL, any float dtype) times the transposed
/// packed weight (`[output_rows, cols]`), returning `[rows, output_rows]` in
/// `out_dtype`.
///
/// Meant for decode-sized `rows`; prefill should use [`dequantize`] and a
/// regular matmul instead (see `IQuantLinear::forward_chunked`).
///
/// # Errors
///
/// Returns an error if the tensors are not on a SYCL device, `out_dtype`
/// isn't F32/F16, or the kernel launch fails.
pub fn matvec(
    input: &Tensor,
    packed: &Tensor,
    ty: IQuantType,
    output_rows: usize,
    cols: usize,
    out_dtype: DType,
) -> Result<Tensor> {
    let rows = input.elem_count() / cols;
    let out = launch_matvec(
        input,
        packed,
        ty,
        None,
        1,
        rows,
        output_rows,
        cols,
        out_dtype,
    )?;
    let mut dims = input.dims().to_vec();
    *dims.last_mut().unwrap() = output_rows;
    out.reshape(dims)
}

/// `MoE` matmul by expert id: for each of the `ids.len()` pairs `p`, row `p`
/// of the result is expert `ids[p]`'s `[output_rows, cols]` matrix (from the
/// packed `[experts, output_rows, cols]` tensor) times activation row
/// `p / x_div` of `input` (`[_, cols]`). Returns `[ids.len(), output_rows]`.
///
/// `ids` is `U32` on the same device and never read on the host. Prefill-sized
/// routings take [`super::GemmPlan`] instead (see `IQuantExperts`).
///
/// # Errors
///
/// Returns an error if the tensors are not on a SYCL device, `ids` is not
/// `U32`, `out_dtype` isn't F32/F16, or the kernel launch fails.
#[allow(clippy::too_many_arguments)]
pub fn matvec_indexed(
    input: &Tensor,
    packed: &Tensor,
    ty: IQuantType,
    ids: &Tensor,
    x_div: usize,
    output_rows: usize,
    cols: usize,
    out_dtype: DType,
) -> Result<Tensor> {
    if ids.dtype() != DType::U32 {
        candle_core::bail!("expert ids must be U32, got {:?}", ids.dtype())
    }
    let ids = ids.flatten_all()?.contiguous()?;
    let pairs = ids.elem_count();
    launch_matvec(
        input,
        packed,
        ty,
        Some(&ids),
        x_div,
        pairs,
        output_rows,
        cols,
        out_dtype,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_matvec(
    input: &Tensor,
    packed: &Tensor,
    ty: IQuantType,
    ids: Option<&Tensor>,
    x_div: usize,
    pairs: usize,
    output_rows: usize,
    cols: usize,
    out_dtype: DType,
) -> Result<Tensor> {
    let dev = input.device().as_sycl_device()?.clone();
    let queue = dev.queue().native_ptr();
    let dtype = dtype_tag(out_dtype)?;
    // F16 activations go in as they are; anything else is widened to F32.
    let in_dtype = if input.dtype() == DType::F16 {
        DType::F16
    } else {
        DType::F32
    };
    let input = input.to_dtype(in_dtype)?.contiguous()?;
    let expert_stride = output_rows * (cols / ty.block_size()) * ty.block_bytes();

    let (input_storage, input_layout) = input.storage_and_layout();
    let input_ptr = byte_ptr(
        &input_storage,
        input_layout.start_offset() * in_dtype.size_in_bytes(),
        "matvec input",
    )?;
    let (packed_storage, packed_layout) = packed.storage_and_layout();
    let packed_ptr = byte_ptr(
        &packed_storage,
        packed_layout.start_offset(),
        "matvec weight",
    )?;
    let ids_storage = ids.map(Tensor::storage_and_layout);
    let ids_ptr = match &ids_storage {
        Some((storage, layout)) => byte_ptr(
            storage,
            layout.start_offset() * DType::U32.size_in_bytes(),
            "expert ids",
        )?,
        None => std::ptr::null(),
    };

    let out_el = pairs * output_rows;
    let out_buf = dev.alloc_bytes(out_el * out_dtype.size_in_bytes())?;

    let status = unsafe {
        crane_iq_matvec_sycl(
            queue,
            type_tag(ty),
            dtype,
            dtype_tag(in_dtype)?,
            packed_ptr,
            expert_stride,
            ids_ptr,
            to_i32(x_div.max(1), "x_div")?,
            input_ptr,
            out_buf.as_mut_ptr(),
            to_i32(pairs, "matvec rows")?,
            to_i32(output_rows, "matvec output rows")?,
            to_i32(cols, "matvec cols")?,
        )
    };
    drop(input_storage);
    drop(packed_storage);
    drop(ids_storage);
    if status != 0 {
        candle_core::bail!("crane_iq_matvec_sycl failed (status {status})");
    }

    Ok(Tensor::from_storage(
        Storage::Sycl(SyclStorage::from_buffer(&dev, out_buf, out_dtype, out_el)),
        (pairs, output_rows),
        BackpropOp::none(),
        false,
    ))
}

/// A device pointer to `t`'s first element.
fn tensor_ptr(t: &Tensor, name: &str) -> Result<*const c_void> {
    let (storage, layout) = t.storage_and_layout();
    byte_ptr(
        &storage,
        layout.start_offset() * t.dtype().size_in_bytes(),
        name,
    )
}

/// The `MoE` feed-forward of `n_tok` tokens (one decode token, or a
/// speculative verify's block) in two launches, replacing the routed gate /
/// up / down mat-vecs, their `SwiGLU` and the combine, and a shared expert's
/// mat-vecs. `x` is the tokens' `[n_tok, cols]` activations (F32 or F16),
/// `ids` / `wts` their `[n_tok, top_k]` routing; `gate` / `up` / `down` are
/// packed `[experts, rows, cols]` / `[experts, cols, rows]` tensors (of types
/// `gate_up_ty` and `down_ty`). `shared` is a shared expert of the same
/// width: its `[2 * rows, cols]` gate-up and `[cols, rows]` down `Q8_0`
/// device buffers and the `[n_tok, 1]` F32 gate logits (rows may be strided,
/// as a column of the router's logits). Each token's output equals its own
/// one-token result. Returns `[n_tok, cols]` in `out_dtype` (F32 or F16), or
/// `None` where the kernels do not apply.
///
/// Experts of a K-quant type (and the shared expert with them) are dotted
/// with the activations rounded to int8 per 32 values, as llama.cpp's
/// mat-vecs are; `CRANE_MOE_FLOAT=1` keeps float activations, for A/B checks.
///
/// # Errors
///
/// Returns an error if a launch fails.
#[allow(clippy::too_many_arguments)]
pub fn moe_decode(
    x: &Tensor,
    ids: &Tensor,
    wts: &Tensor,
    gate_up: (&Tensor, &Tensor, IQuantType),
    down: (&Tensor, IQuantType),
    rows_cols: [usize; 2],
    shared: Option<(*const c_void, *const c_void, &Tensor)>,
    out_dtype: DType,
) -> Result<Option<Tensor>> {
    static FLOAT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let float = *FLOAT.get_or_init(|| std::env::var("CRANE_MOE_FLOAT").is_ok_and(|v| v == "1"));
    moe_decode_with(
        x, ids, wts, gate_up, down, rows_cols, shared, out_dtype, !float,
    )
}

/// [`moe_decode`], with int8 activations (where the expert type has an int8
/// dot) or not.
#[allow(clippy::too_many_arguments)]
fn moe_decode_with(
    x: &Tensor,
    ids: &Tensor,
    wts: &Tensor,
    gate_up: (&Tensor, &Tensor, IQuantType),
    down: (&Tensor, IQuantType),
    [rows, cols]: [usize; 2],
    shared: Option<(*const c_void, *const c_void, &Tensor)>,
    out_dtype: DType,
    int8: bool,
) -> Result<Option<Tensor>> {
    let (gate, up, gu_ty) = gate_up;
    let (down, down_ty) = down;
    let x_dtype = match x.dtype() {
        DType::F32 | DType::F16 => x.dtype(),
        _ => return Ok(None),
    };
    let n_tok = ids.dims().first().copied().unwrap_or(0);
    // Both kernels must accept the layer, or the first would have run alone.
    if n_tok == 0
        || ids.dims2().is_err()
        || x.elem_count() != n_tok * cols
        || wts.dims() != ids.dims()
        || !cols.is_multiple_of(32)
        || !rows.is_multiple_of(32)
        || !matches!(out_dtype, DType::F32 | DType::F16)
        || ids.dtype() != DType::U32
        || wts.dtype() != DType::F32
    {
        return Ok(None);
    }
    let dev = x.device().as_sycl_device()?.clone();
    let queue = dev.queue().native_ptr();
    let x = x.contiguous()?;
    let ids = ids.contiguous()?;
    let wts = wts.contiguous()?;
    let top_k = ids.dim(1)?;
    let n_hidden = n_tok * (top_k * rows + if shared.is_some() { rows } else { 0 });
    let hidden = dev.alloc_bytes(n_hidden * DType::F32.size_in_bytes())?;
    let out = dev.alloc_bytes(n_tok * cols * out_dtype.size_in_bytes())?;
    // The int8 activations: 32 quants, a scale and a sum per 32 values.
    let x_scratch = int8
        .then(|| dev.alloc_bytes(n_tok * cols / 32 * 40))
        .transpose()?;
    let h_scratch = int8
        .then(|| dev.alloc_bytes(n_hidden / 32 * 40))
        .transpose()?;
    let (sh_gu, sh_down, sh_logit, logit_stride) = match shared {
        Some((gu, d, logit)) if logit.dtype() == DType::F32 && logit.elem_count() == n_tok => {
            // Token `t`'s logit sits `t * stride` floats on.
            let stride = if n_tok == 1 {
                1
            } else {
                match logit.dims() {
                    [n, 1] if *n == n_tok => logit.stride()[0],
                    [n] if *n == n_tok => logit.stride()[0],
                    _ => return Ok(None),
                }
            };
            (gu, d, tensor_ptr(logit, "shared logit")?, stride)
        },
        Some(_) => return Ok(None),
        None => (std::ptr::null(), std::ptr::null(), std::ptr::null(), 1),
    };
    let gu_stride = rows * (cols / gu_ty.block_size()) * gu_ty.block_bytes();
    let down_stride = cols * (rows / down_ty.block_size()) * down_ty.block_bytes();
    let status = unsafe {
        crane_moe_up_sycl(
            queue,
            type_tag(gu_ty),
            dtype_tag(x_dtype)?,
            tensor_ptr(gate, "gate experts")?,
            tensor_ptr(up, "up experts")?,
            gu_stride,
            tensor_ptr(&ids, "expert ids")?.cast(),
            to_i32(n_tok, "tokens")?,
            to_i32(top_k, "top_k")?,
            to_i32(rows, "expert rows")?,
            to_i32(cols, "expert cols")?,
            sh_gu,
            to_i32(rows, "shared rows")?,
            tensor_ptr(&x, "moe input")?,
            x_scratch
                .as_ref()
                .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr().cast()),
            hidden.as_mut_ptr().cast(),
        )
    };
    match status {
        0 => {},
        2 => return Ok(None),
        _ => candle_core::bail!("crane_moe_up_sycl failed (status {status})"),
    }
    let status = unsafe {
        crane_moe_down_sycl(
            queue,
            type_tag(down_ty),
            dtype_tag(out_dtype)?,
            tensor_ptr(down, "down experts")?,
            down_stride,
            tensor_ptr(&ids, "expert ids")?.cast(),
            tensor_ptr(&wts, "expert weights")?.cast(),
            to_i32(n_tok, "tokens")?,
            to_i32(top_k, "top_k")?,
            to_i32(cols, "down rows")?,
            to_i32(rows, "down cols")?,
            sh_down,
            sh_logit.cast(),
            logit_stride,
            hidden.as_ptr().cast(),
            h_scratch
                .as_ref()
                .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr().cast()),
            out.as_mut_ptr(),
        )
    };
    if status != 0 {
        candle_core::bail!("crane_moe_down_sycl failed (status {status})");
    }
    Ok(Some(Tensor::from_storage(
        Storage::Sycl(SyclStorage::from_buffer(&dev, out, out_dtype, n_tok * cols)),
        (n_tok, cols),
        BackpropOp::none(),
        false,
    )))
}

/// Expand weight rows `row_start..row_start + n_rows` of a packed `[_, cols]`
/// tensor into a dense `[n_rows, cols]` tensor of `dtype`.
///
/// # Errors
///
/// Returns an error if `packed` is not on a SYCL device, `dtype` isn't
/// F32/F16, or the kernel launch fails.
pub fn dequantize(
    packed: &Tensor,
    ty: IQuantType,
    row_start: usize,
    n_rows: usize,
    cols: usize,
    dtype: DType,
) -> Result<Tensor> {
    let row_bytes = cols / ty.block_size() * ty.block_bytes();
    launch_dequant(
        packed,
        row_start * row_bytes,
        ty,
        None,
        1,
        n_rows,
        cols,
        dtype,
    )?
    .reshape((n_rows, cols))
}

/// Decode experts `ids` (`U32`, on the device) of a packed `[experts, rows,
/// cols]` tensor into a dense `[ids.len(), rows, cols]` tensor of `dtype`,
/// in one launch.
///
/// # Errors
///
/// Returns an error if the tensors are not on a SYCL device, `dtype` isn't
/// F32/F16, or the kernel launch fails.
pub fn dequantize_experts(
    packed: &Tensor,
    ty: IQuantType,
    ids: &Tensor,
    rows: usize,
    cols: usize,
    dtype: DType,
) -> Result<Tensor> {
    let n = ids.elem_count();
    launch_dequant(packed, 0, ty, Some(ids), n, rows, cols, dtype)?.reshape((n, rows, cols))
}

#[allow(clippy::too_many_arguments)]
fn launch_dequant(
    packed: &Tensor,
    byte_offset: usize,
    ty: IQuantType,
    ids: Option<&Tensor>,
    n_mats: usize,
    n_rows: usize,
    cols: usize,
    dtype: DType,
) -> Result<Tensor> {
    let dev = packed.device().as_sycl_device()?.clone();
    let queue = dev.queue().native_ptr();
    let dtype_i = dtype_tag(dtype)?;
    let expert_stride = n_rows * (cols / ty.block_size()) * ty.block_bytes();

    let (packed_storage, packed_layout) = packed.storage_and_layout();
    let packed_ptr = byte_ptr(
        &packed_storage,
        packed_layout.start_offset() + byte_offset,
        "dequantize weight",
    )?;
    let ids = ids.map(|t| t.flatten_all()?.contiguous()).transpose()?;
    let ids_storage = ids.as_ref().map(Tensor::storage_and_layout);
    let ids_ptr = match &ids_storage {
        Some((storage, layout)) => byte_ptr(
            storage,
            layout.start_offset() * DType::U32.size_in_bytes(),
            "expert ids",
        )?,
        None => std::ptr::null(),
    };

    let out_el = n_mats * n_rows * cols;
    let out_buf = dev.alloc_bytes(out_el * dtype.size_in_bytes())?;
    let status = unsafe {
        crane_iq_dequant_sycl(
            queue,
            type_tag(ty),
            dtype_i,
            packed_ptr,
            expert_stride,
            ids_ptr,
            to_i32(n_mats, "dequantize matrices")?,
            out_buf.as_mut_ptr(),
            to_i32(n_rows, "dequantize rows")?,
            to_i32(cols, "dequantize cols")?,
        )
    };
    drop(packed_storage);
    drop(ids_storage);
    if status != 0 {
        candle_core::bail!("crane_iq_dequant_sycl failed (status {status})");
    }
    Ok(Tensor::from_storage(
        Storage::Sycl(SyclStorage::from_buffer(&dev, out_buf, dtype, out_el)),
        out_el,
        BackpropOp::none(),
        false,
    ))
}

#[cfg(test)]
mod tests {
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::{DType, Device, Result, Tensor};

    use crate::ops::fused_ops::moe_combine::moe_combine;
    use crate::ops::fused_ops::swiglu::swiglu;
    use crate::ops::fused_ops::topk_moe::{route_decode_sycl, topk_moe_routing};
    use crate::quantized::iquant::{IQuantExperts, IQuantType};

    const EXPERTS: usize = 16;
    const ROWS: usize = 256;
    const HIDDEN: usize = 512;

    /// On `dev` itself: each `Device::new_sycl` has its own queue, unordered
    /// with the others, so an upload through another would race the kernels.
    fn experts(
        ty: IQuantType,
        dt: GgmlDType,
        rows: usize,
        cols: usize,
        dev: &Device,
    ) -> Result<IQuantExperts> {
        let w = Tensor::randn(0f32, 0.05, (EXPERTS * rows, cols), &Device::Cpu)?;
        let bytes = QTensor::quantize(&w, dt)?.data()?.to_vec();
        IQuantExperts::new(ty, bytes, [EXPERTS, rows, cols], dev)
    }

    fn bits(t: &Tensor) -> Result<Vec<f32>> {
        t.flatten_all()?.to_dtype(DType::F32)?.to_vec1()
    }

    /// The fused decode `MoE` kernels against the op chain they replace: the
    /// routed experts bit for bit, the shared expert (float activations, where
    /// the chain's Q8_0 mat-vec quantizes them) and the router to rounding.
    #[test]
    fn moe_decode_matches_op_chain() -> Result<()> {
        if !candle_core::utils::sycl_is_available() {
            return Ok(());
        }
        let dev = Device::new_sycl(0)?;
        let x = Tensor::randn(0f32, 1.0, (1, HIDDEN), &dev)?.to_dtype(DType::F16)?;
        let xf = x.to_dtype(DType::F32)?;
        let ids = Tensor::new(&[[3u32, 0, 7, 12]], &dev)?;
        let wts = Tensor::new(&[[0.4f32, 0.3, 0.2, 0.1]], &dev)?;
        let top_k = 4;
        for ((gu_ty, gu_dt), (d_ty, d_dt)) in [
            (
                (IQuantType::Q4K, GgmlDType::Q4K),
                (IQuantType::Q6K, GgmlDType::Q6K),
            ),
            (
                (IQuantType::Q5K, GgmlDType::Q5K),
                (IQuantType::Q5K, GgmlDType::Q5K),
            ),
        ] {
            let (gate, up) = (
                experts(gu_ty, gu_dt, ROWS, HIDDEN, &dev)?,
                experts(gu_ty, gu_dt, ROWS, HIDDEN, &dev)?,
            );
            let down = experts(d_ty, d_dt, HIDDEN, ROWS, &dev)?;
            let g = super::matvec_indexed(
                &xf,
                gate.packed(),
                gu_ty,
                &ids,
                top_k,
                ROWS,
                HIDDEN,
                DType::F32,
            )?;
            let u = super::matvec_indexed(
                &xf,
                up.packed(),
                gu_ty,
                &ids,
                top_k,
                ROWS,
                HIDDEN,
                DType::F32,
            )?;
            let h = swiglu(&g, &u)?;
            let d =
                super::matvec_indexed(&h, down.packed(), d_ty, &ids, 1, HIDDEN, ROWS, DType::F32)?;
            let fused_with = |shared, int8| {
                super::moe_decode_with(
                    &x,
                    &ids,
                    &wts,
                    (gate.packed(), up.packed(), gu_ty),
                    (down.packed(), d_ty),
                    [ROWS, HIDDEN],
                    shared,
                    DType::F16,
                    int8,
                )
                .map(|o| o.expect("fused MoE should apply"))
            };
            let fused = |shared| fused_with(shared, false);
            let want = moe_combine(&d, None, &wts, DType::F16)?;
            assert_eq!(
                bits(&fused(None)?)?,
                bits(&want)?,
                "routed {gu_ty:?}/{d_ty:?}"
            );
            // Int8 activations: the activation's int8 rounding, about 1% of
            // its largest value per 32, on top of the float result.
            let rel = |got: &Tensor, want: &Tensor| -> Result<f32> {
                let (got, want) = (bits(got)?, bits(want)?);
                let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
                let diff = got
                    .iter()
                    .zip(&want)
                    .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                Ok(diff / scale)
            };
            let r = rel(&fused_with(None, true)?, &want)?;
            assert!(r < 2e-2, "int8 routed {gu_ty:?}/{d_ty:?}: rel diff {r}");

            // A shared expert, against dequantized float matmuls.
            let cpu = Device::Cpu;
            let sgu = QTensor::quantize_onto(
                &Tensor::randn(0f32, 0.05, (2 * ROWS, HIDDEN), &cpu)?,
                GgmlDType::Q8_0,
                &dev,
            )?;
            let sdown = QTensor::quantize_onto(
                &Tensor::randn(0f32, 0.05, (HIDDEN, ROWS), &cpu)?,
                GgmlDType::Q8_0,
                &dev,
            )?;
            let logit = Tensor::new(&[0.7f32], &dev)?;
            let sh = || {
                (
                    sgu.device_ptr().unwrap().cast(),
                    sdown.device_ptr().unwrap().cast(),
                    &logit,
                )
            };
            let got = fused(Some(sh()))?;
            let got8 = fused_with(Some(sh()), true)?;
            let gu = xf.matmul(&sgu.dequantize(&dev)?.t()?)?;
            let sh = swiglu(&gu.narrow(1, 0, ROWS)?, &gu.narrow(1, ROWS, ROWS)?)?
                .matmul(&sdown.dequantize(&dev)?.t()?)?;
            let gate_w = 1.0 / (1.0 + (-0.7f64).exp());
            let want = (moe_combine(&d, None, &wts, DType::F32)? + (sh * gate_w)?)?;
            let (got, want) = (bits(&got)?, bits(&want)?);
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            let diff = got
                .iter()
                .zip(&want)
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(
                diff / scale < 3e-3,
                "shared {gu_ty:?}/{d_ty:?}: rel diff {}",
                diff / scale
            );
            let r = rel(&got8, &Tensor::from_vec(want, got8.dims(), &Device::Cpu)?)?;
            assert!(r < 2e-2, "int8 shared {gu_ty:?}/{d_ty:?}: rel diff {r}");
        }

        // The router: logits to rounding, the same routing; twice per weight
        // type, so the kernel's work-group counter must have reset itself. The
        // F32 weight holds BF16 values, as GGUF routers do, so its BF16 copy
        // gives the same products.
        // Rows 3 and 10 are the same (scaled by 16, which keeps them BF16), so
        // both are picked with equal logits: the lower index must come first.
        let w = Tensor::randn(0f32, 0.05, (EXPERTS + 1, HIDDEN), &dev)?
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?;
        let dup = (w.narrow(0, 3, 1)? * 16.0)?;
        let w = w
            .slice_assign(&[3..4, 0..HIDDEN], &dup)?
            .slice_assign(&[10..11, 0..HIDDEN], &dup)?;
        let logits = xf.matmul(&w.t()?)?;
        let (want_ids, want_wts) = topk_moe_routing(&logits.narrow(1, 0, EXPERTS)?, top_k, true)?;
        for w in [&w, &w.to_dtype(DType::BF16)?, &w, &w.to_dtype(DType::BF16)?] {
            let (ids, wts, got) =
                route_decode_sycl(&x, w, EXPERTS, top_k, true)?.expect("router should apply");
            let (got, want) = (bits(&got)?, bits(&logits)?);
            let diff = got
                .iter()
                .zip(&want)
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(diff < 1e-4, "router logits differ by {diff}");
            assert_eq!(ids.to_vec2::<u32>()?, want_ids.to_vec2::<u32>()?);
            let ids = ids.to_vec2::<u32>()?;
            let at = |e: u32| ids[0].iter().position(|&i| i == e);
            assert!(
                matches!((at(3), at(10)), (Some(a), Some(b)) if a < b),
                "tie order {ids:?}"
            );
            let dw = bits(&wts)?
                .iter()
                .zip(&bits(&want_wts)?)
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(dw < 1e-5, "routing weights differ by {dw}");
        }
        Ok(())
    }

    /// A speculative verify's block: the router and the fused `MoE` over
    /// `n` = 2..8 tokens at once give every token exactly its one-token
    /// result (logits, ids, weights, output), with experts repeated across
    /// tokens and a shared expert whose per-token logit is a strided column.
    #[test]
    fn moe_decode_rows_match_one_token() -> Result<()> {
        if !candle_core::utils::sycl_is_available() {
            return Ok(());
        }
        let dev = Device::new_sycl(0)?;
        let cpu = Device::Cpu;
        let top_k = 4;
        let (gu_ty, gu_dt, d_ty, d_dt) = (
            IQuantType::Q4K,
            GgmlDType::Q4K,
            IQuantType::Q6K,
            GgmlDType::Q6K,
        );
        let (gate, up) = (
            experts(gu_ty, gu_dt, ROWS, HIDDEN, &dev)?,
            experts(gu_ty, gu_dt, ROWS, HIDDEN, &dev)?,
        );
        let down = experts(d_ty, d_dt, HIDDEN, ROWS, &dev)?;
        let sgu = QTensor::quantize_onto(
            &Tensor::randn(0f32, 0.05, (2 * ROWS, HIDDEN), &cpu)?,
            GgmlDType::Q8_0,
            &dev,
        )?;
        let sdown = QTensor::quantize_onto(
            &Tensor::randn(0f32, 0.05, (HIDDEN, ROWS), &cpu)?,
            GgmlDType::Q8_0,
            &dev,
        )?;
        let shared = |l: &Tensor| {
            (
                sgu.device_ptr().unwrap().cast(),
                sdown.device_ptr().unwrap().cast(),
                l.clone(),
            )
        };
        let router = Tensor::randn(0f32, 0.05, (EXPERTS + 1, HIDDEN), &dev)?
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?;
        let x = Tensor::randn(0f32, 1.0, (8, HIDDEN), &dev)?.to_dtype(DType::F16)?;
        // Expert ids with repeats across tokens, and the shared-expert logits.
        let ids: Vec<u32> = (0..8 * top_k as u32)
            .map(|i| (i * 5 + i / 7) % EXPERTS as u32)
            .collect();
        let ids = Tensor::from_vec(ids, (8, top_k), &dev)?;
        let wts = Tensor::rand(0f32, 1.0, (8, top_k), &dev)?;
        let logits = Tensor::randn(0f32, 1.0, (8, EXPERTS + 1), &dev)?;
        for (w, int8) in [
            (&router, false),
            (&router.to_dtype(DType::BF16)?, false),
            (&router, true),
        ] {
            let run = |x: &Tensor, ids: &Tensor, wts: &Tensor, logit: &Tensor| -> Result<Tensor> {
                let (gu, d, l) = shared(logit);
                Ok(super::moe_decode_with(
                    x,
                    ids,
                    wts,
                    (gate.packed(), up.packed(), gu_ty),
                    (down.packed(), d_ty),
                    [ROWS, HIDDEN],
                    Some((gu, d, &l)),
                    DType::F16,
                    int8,
                )?
                .expect("fused MoE should apply"))
            };
            for n in 2..=8usize {
                let xs = x.narrow(0, 0, n)?;
                let (r_ids, r_wts, r_logits) =
                    route_decode_sycl(&xs, w, EXPERTS, top_k, true)?.expect("router should apply");
                assert_eq!(r_ids.dims(), &[n, top_k]);
                let got = run(
                    &xs,
                    &ids.narrow(0, 0, n)?,
                    &wts.narrow(0, 0, n)?,
                    &logits.narrow(0, 0, n)?.narrow(1, EXPERTS, 1)?,
                )?;
                assert_eq!(got.dims(), &[n, HIDDEN]);
                for t in 0..n {
                    let xt = x.narrow(0, t, 1)?;
                    let (a_ids, a_wts, a_logits) = route_decode_sycl(&xt, w, EXPERTS, top_k, true)?
                        .expect("router should apply");
                    assert_eq!(
                        bits(&r_logits.narrow(0, t, 1)?)?,
                        bits(&a_logits)?,
                        "n={n} t={t} logits"
                    );
                    assert_eq!(
                        r_ids.narrow(0, t, 1)?.to_vec2::<u32>()?,
                        a_ids.to_vec2::<u32>()?,
                        "n={n} t={t} ids"
                    );
                    assert_eq!(
                        bits(&r_wts.narrow(0, t, 1)?)?,
                        bits(&a_wts)?,
                        "n={n} t={t} weights"
                    );
                    let alone = run(
                        &xt,
                        &ids.narrow(0, t, 1)?,
                        &wts.narrow(0, t, 1)?,
                        &logits.narrow(0, t, 1)?.narrow(1, EXPERTS, 1)?,
                    )?;
                    assert_eq!(
                        bits(&got.narrow(0, t, 1)?)?,
                        bits(&alone)?,
                        "n={n} t={t} moe output"
                    );
                }
            }
        }
        Ok(())
    }
}
