// SPDX-License-Identifier: MIT

//! Element-wise pieces of the hyper-connection mixer
//! ([`crate::models::qwen4_exp::hyper_connection`]).
//!
//! The residual is `groups` parallel streams of `group` values in the last
//! dimension. Decode runs the mixer 97 times per token on Qwen3.8-Flash-Next,
//! so each op chain here is one kernel on SYCL (`kernels/sycl/
//! hyper_connection.cpp`), Metal (`kernels/metal/hyper_connection.metal`) and
//! CUDA (`kernels/cuda/hyper_connection.cu`); elsewhere it is the equivalent
//! candle op chain.

#[cfg(feature = "sycl")]
use candle_core::DType;
use candle_core::{D, Result, Tensor};

/// `RMSNorm` over each `group`-wide slice of the last dimension, scaled by
/// that slice's gain (`alpha`: `[groups, group]`).
///
/// # Errors
///
/// Returns an error if the shapes disagree or a kernel fails.
pub fn grouped_rms_norm(x: &Tensor, alpha: &Tensor, eps: f32) -> Result<Tensor> {
    let (groups, group) = alpha.dims2()?;
    #[cfg(feature = "sycl")]
    if let Some(dtype) = sycl_dtype(x) {
        let rows = rows_of(x, groups * group)?;
        let x = x.contiguous()?;
        // The kernel rounds the f32 gain through the activation dtype itself:
        // no cast launch per call.
        let alpha = alpha.to_dtype(DType::F32)?.contiguous()?;
        return sycl::launch(&x, x.shape().clone(), |q, out| unsafe {
            Ok(sycl::crane_hc_norm_sycl(
                q,
                dtype,
                sycl::ptr(&x)?,
                sycl::ptr(&alpha)?.cast(),
                out,
                rows,
                sycl::int(groups)?,
                sycl::int(group)?,
                eps,
                std::ptr::null(),
                std::ptr::null(),
                0.0,
                std::ptr::null_mut(),
            ))
        });
    }
    #[cfg(feature = "cuda")]
    if cuda::supports(x) {
        let x = x.contiguous()?;
        let alpha = alpha.to_dtype(x.dtype())?.contiguous()?;
        return cuda::norm(&x, &alpha, groups, group, eps);
    }
    #[cfg(feature = "metal")]
    if metal::supports(x) {
        let rows = x.elem_count() / (groups * group);
        let x = x.contiguous()?;
        let alpha = alpha.to_dtype(x.dtype())?.contiguous()?;
        let params = metal::HcParams {
            rows: metal::uint(rows)?,
            groups: metal::uint(groups)?,
            group: metal::uint(group)?,
            eps,
            ..metal::HcParams::default()
        };
        return metal::launch(
            "hc_norm",
            &[&x, &alpha],
            x.shape().clone(),
            &params,
            metal::Grid::Groups(rows * groups, metal::NORM_TG),
        );
    }
    let mut grouped = x.dims()[..x.rank() - 1].to_vec();
    grouped.extend([groups, group]);
    let ones = Tensor::ones(group, x.dtype(), x.device())?;
    // candle's fused `rms_norm` accumulates in f32 whatever the dtype.
    candle_nn::ops::rms_norm(&x.reshape(grouped)?.contiguous()?, &ones, eps)?
        .broadcast_mul(&alpha.to_dtype(x.dtype())?)?
        .reshape(x.shape())
}

/// `silu(x * scale)`.
///
/// # Errors
///
/// Returns an error if a kernel fails.
pub fn scaled_silu(x: &Tensor, scale: f64) -> Result<Tensor> {
    #[cfg(feature = "sycl")]
    if let Some(dtype) = sycl_dtype(x) {
        let x = x.contiguous()?;
        #[allow(clippy::cast_possible_truncation)]
        return sycl::launch(&x, x.shape().clone(), |q, out| unsafe {
            Ok(sycl::crane_hc_low_sycl(
                q,
                dtype,
                sycl::ptr(&x)?,
                out,
                x.elem_count(),
                scale as f32,
            ))
        });
    }
    #[cfg(feature = "cuda")]
    if cuda::supports(x) {
        return cuda::low(&x.contiguous()?, scale);
    }
    #[cfg(feature = "metal")]
    if metal::supports(x) {
        let x = x.contiguous()?;
        let n = x.elem_count();
        #[allow(clippy::cast_possible_truncation)]
        let params = metal::HcParams {
            n: metal::uint(n)?,
            scale: scale as f32,
            ..metal::HcParams::default()
        };
        return metal::launch(
            "hc_low",
            &[&x],
            x.shape().clone(),
            &params,
            metal::Grid::Threads([n, 1, 1]),
        );
    }
    candle_nn::ops::silu(&(x * scale)?)
}

/// Collapse the streams: `mean over g of sigmoid(gate[.., g, :]) *
/// normed[.., g, :]`, from `[.., groups * group]` to `[.., group]`.
///
/// # Errors
///
/// Returns an error if the shapes disagree or a kernel fails.
pub fn gated_stream_mean(gate: &Tensor, normed: &Tensor, groups: usize) -> Result<Tensor> {
    let wide = *gate.dims().last().unwrap_or(&0);
    let group = wide / groups;
    let mut out_dims = gate.dims().to_vec();
    if let Some(last) = out_dims.last_mut() {
        *last = group;
    }
    #[cfg(feature = "sycl")]
    if let Some(dtype) = sycl_dtype(gate) {
        let rows = rows_of(gate, wide)?;
        let gate = gate.contiguous()?;
        let normed = normed.to_dtype(gate.dtype())?.contiguous()?;
        return sycl::launch(&gate, out_dims.into(), |q, out| unsafe {
            Ok(sycl::crane_hc_mix_sycl(
                q,
                dtype,
                sycl::ptr(&gate)?,
                sycl::ptr(&normed)?,
                out,
                rows,
                sycl::int(groups)?,
                sycl::int(group)?,
            ))
        });
    }
    #[cfg(feature = "cuda")]
    if cuda::supports(gate) {
        let gate = gate.contiguous()?;
        let normed = normed.to_dtype(gate.dtype())?.contiguous()?;
        return cuda::mix(&gate, &normed, groups, group);
    }
    #[cfg(feature = "metal")]
    if metal::supports(gate) {
        let rows = gate.elem_count() / wide.max(1);
        let gate = gate.contiguous()?;
        let normed = normed.to_dtype(gate.dtype())?.contiguous()?;
        let params = metal::HcParams {
            rows: metal::uint(rows)?,
            groups: metal::uint(groups)?,
            group: metal::uint(group)?,
            ..metal::HcParams::default()
        };
        return metal::launch(
            "hc_mix",
            &[&gate, &normed],
            out_dims.into(),
            &params,
            metal::Grid::Threads([group, rows, 1]),
        );
    }
    let mut split = gate.dims()[..gate.rank() - 1].to_vec();
    split.extend([groups, group]);
    (candle_nn::ops::sigmoid(gate)? * normed)?
        .reshape(split)?
        .mean(D::Minus2)
}

/// Scatter a block output back into the streams: `streams[.., g, :] +
/// block * 2 * sigmoid(logits[.., g] * scale)`, with `streams` `[..,
/// groups * group]`, `block` `[.., group]` and `logits` `[.., groups]`.
///
/// # Errors
///
/// Returns an error if the shapes disagree or a kernel fails.
pub fn gated_combine(
    streams: &Tensor,
    block: &Tensor,
    logits: &Tensor,
    scale: f64,
) -> Result<Tensor> {
    #[cfg(feature = "sycl")]
    if let Some(dtype) = sycl_dtype(streams) {
        let groups = *logits.dims().last().unwrap_or(&0);
        let group = *block.dims().last().unwrap_or(&0);
        let rows = rows_of(streams, groups * group)?;
        let streams = streams.contiguous()?;
        let block = block.to_dtype(streams.dtype())?.contiguous()?;
        let logits = logits.to_dtype(streams.dtype())?.contiguous()?;
        #[allow(clippy::cast_possible_truncation)]
        return sycl::launch(&streams, streams.shape().clone(), |q, out| unsafe {
            Ok(sycl::crane_hc_combine_sycl(
                q,
                dtype,
                sycl::ptr(&streams)?,
                sycl::ptr(&block)?,
                sycl::ptr(&logits)?,
                out,
                rows,
                sycl::int(groups)?,
                sycl::int(group)?,
                scale as f32,
            ))
        });
    }
    #[cfg(feature = "cuda")]
    if cuda::supports(streams) {
        let groups = *logits.dims().last().unwrap_or(&0);
        let group = *block.dims().last().unwrap_or(&0);
        let streams = streams.contiguous()?;
        let block = block.to_dtype(streams.dtype())?.contiguous()?;
        let logits = logits.to_dtype(streams.dtype())?.contiguous()?;
        return cuda::combine(&streams, &block, &logits, groups, group, scale);
    }
    #[cfg(feature = "metal")]
    if metal::supports(streams) {
        let groups = *logits.dims().last().unwrap_or(&0);
        let group = *block.dims().last().unwrap_or(&0);
        let rows = streams.elem_count() / (groups * group).max(1);
        let streams = streams.contiguous()?;
        let block = block.to_dtype(streams.dtype())?.contiguous()?;
        let logits = logits.to_dtype(streams.dtype())?.contiguous()?;
        #[allow(clippy::cast_possible_truncation)]
        let params = metal::HcParams {
            rows: metal::uint(rows)?,
            groups: metal::uint(groups)?,
            group: metal::uint(group)?,
            scale: scale as f32,
            ..metal::HcParams::default()
        };
        return metal::launch(
            "hc_combine",
            &[&streams, &block, &logits],
            streams.shape().clone(),
            &params,
            metal::Grid::Threads([group, groups, rows]),
        );
    }
    let weights = (candle_nn::ops::sigmoid(&(logits * scale)?)? * 2.0)?;
    let injected = block
        .unsqueeze(D::Minus2)?
        .broadcast_mul(&weights.to_dtype(block.dtype())?.unsqueeze(D::Minus1)?)?
        .flatten_from(D::Minus2)?;
    streams + injected.to_dtype(streams.dtype())?
}

/// [`gated_combine`] then [`grouped_rms_norm`] of its result, returning
/// `(streams, normed)`: one kernel on SYCL, which a decoded token runs
/// between every block and the next mixer.
///
/// # Errors
///
/// Returns an error if the shapes disagree or a kernel fails.
pub fn combine_norm(
    streams: &Tensor,
    block: &Tensor,
    logits: &Tensor,
    scale: f64,
    alpha: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "sycl")]
    if let Some(dtype) = sycl_dtype(streams) {
        let (groups, group) = alpha.dims2()?;
        if logits.dims().last() == Some(&groups) && block.dims().last() == Some(&group) {
            let rows = rows_of(streams, groups * group)?;
            let streams = streams.contiguous()?;
            let block = block.to_dtype(streams.dtype())?.contiguous()?;
            let logits = logits.to_dtype(streams.dtype())?.contiguous()?;
            let alpha = alpha.to_dtype(DType::F32)?.contiguous()?;
            let combined = sycl::alloc_like(&streams, streams.shape().clone())?;
            #[allow(clippy::cast_possible_truncation)]
            let normed = sycl::launch(&streams, streams.shape().clone(), |q, out| unsafe {
                Ok(sycl::crane_hc_norm_sycl(
                    q,
                    dtype,
                    sycl::ptr(&streams)?,
                    sycl::ptr(&alpha)?.cast(),
                    out,
                    rows,
                    sycl::int(groups)?,
                    sycl::int(group)?,
                    eps,
                    sycl::ptr(&block)?,
                    sycl::ptr(&logits)?,
                    scale as f32,
                    sycl::ptr(&combined)?.cast_mut(),
                ))
            })?;
            return Ok((combined, normed));
        }
    }
    let combined = gated_combine(streams, block, logits, scale)?;
    let normed = grouped_rms_norm(&combined, alpha, eps)?;
    Ok((combined, normed))
}

/// One token's mixer projections on SYCL, each fused with the ops around it
/// (see `kernels/sycl/hyper_connection.cpp`). The weights must be `Q8_0`, as
/// released GGUFs store them; `None` otherwise, and the caller takes the op
/// chain. The projections read float activations, where the chain's `Q8_0`
/// mat-vecs quantize them to int8, so they agree with it to rounding.
#[cfg(feature = "sycl")]
pub mod sycl_decode {
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::{Result, Shape, Tensor};

    use super::{sycl, sycl_dtype};

    /// Most rows [`norm_down`] and [`up_mix`] take: a speculative verify's
    /// block. More rows go through the op chain, whose matmuls amortize the
    /// weights better.
    pub const MAX_ROWS: usize = 8;

    fn q8_rows(w: &QTensor, k: usize) -> Option<usize> {
        let (rows, cols) = w.shape().dims2().ok()?;
        (w.dtype() == GgmlDType::Q8_0 && cols == k && w.device().is_sycl()).then_some(rows)
    }

    /// The mixer of up to [`MAX_ROWS`] rows (one decode token, or a
    /// speculative verify's block, each row as alone) from its streams to the
    /// up projection's inputs: `streams` `[.., groups * group]`, with
    /// `combine = (block, logits,
    /// scale)` first combined in as [`super::gated_combine`]; then
    /// [`super::grouped_rms_norm`] with `alpha` `[groups, group]`; then
    /// `silu(scale * down . normed)` (`down` `[low_rank, k]`) and `inject .
    /// normed` (`inject` `[hc, k]`). Returns `(combined streams (when
    /// combining), normed, low, injection logits)`, or `None` where the kernel
    /// does not apply.
    ///
    /// # Errors
    ///
    /// Returns an error if the kernel fails.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub fn norm_down(
        streams: &Tensor,
        combine: Option<(&Tensor, &Tensor, f64)>,
        alpha: &Tensor,
        eps: f32,
        down: &QTensor,
        inject: Option<&QTensor>,
        scale: f64,
    ) -> Result<Option<(Option<Tensor>, Tensor, Tensor, Option<Tensor>)>> {
        let Some(dtype) = sycl_dtype(streams) else {
            return Ok(None);
        };
        let k = *streams.dims().last().unwrap_or(&0);
        let (groups, group) = alpha.dims2()?;
        let (Some(n_down), n_inj) = (q8_rows(down, k), inject.map(|w| q8_rows(w, k))) else {
            return Ok(None);
        };
        let n_tok = streams.elem_count() / k.max(1);
        if n_tok == 0
            || n_tok > MAX_ROWS
            || streams.elem_count() != n_tok * k
            || groups * group != k
            || n_inj == Some(None)
        {
            return Ok(None);
        }
        if let Some((block, logits, _)) = combine
            && (block.elem_count() != n_tok * group || logits.elem_count() != n_tok * groups)
        {
            return Ok(None);
        }
        let n_inj = n_inj.flatten();
        let lead = &streams.dims()[..streams.rank() - 1];
        let shape = |n: usize| Shape::from([lead, &[n]].concat());
        let streams = streams.contiguous()?;
        // Read in the activations' dtype, which the kernel rounds it to anyway.
        let alpha = alpha.to_dtype(streams.dtype())?.contiguous()?;
        let combine = combine
            .map(|(block, logits, scale)| {
                Ok::<_, candle_core::Error>((
                    block.to_dtype(streams.dtype())?.contiguous()?,
                    logits.to_dtype(streams.dtype())?.contiguous()?,
                    scale,
                ))
            })
            .transpose()?;
        let combined = combine
            .as_ref()
            .map(|_| sycl::alloc_like(&streams, streams.shape().clone()))
            .transpose()?;
        let normed = sycl::alloc_like(&streams, streams.shape().clone())?;
        let low = sycl::alloc_like(&streams, shape(n_down))?;
        let logits = n_inj
            .map(|n| sycl::alloc_like(&streams, shape(n)))
            .transpose()?;
        let w_inj = inject.map(QTensor::device_ptr).transpose()?;
        let out_ptr = |t: &Option<Tensor>| {
            t.as_ref().map_or(Ok(std::ptr::null_mut()), |t| {
                sycl::ptr(t).map(<*const _>::cast_mut)
            })
        };
        let (block_ptr, blk_logits_ptr, blk_scale) = match &combine {
            Some((b, l, s)) => (sycl::ptr(b)?, sycl::ptr(l)?, *s),
            None => (std::ptr::null(), std::ptr::null(), 0.0),
        };
        #[allow(clippy::cast_possible_truncation)]
        let status = unsafe {
            sycl::crane_hc_norm_down_sycl(
                sycl::queue(&streams)?,
                dtype,
                sycl::int(n_tok)?,
                sycl::ptr(&streams)?,
                block_ptr,
                blk_logits_ptr,
                blk_scale as f32,
                out_ptr(&combined)?,
                sycl::ptr(&alpha)?,
                sycl::int(groups)?,
                sycl::int(group)?,
                eps,
                sycl::ptr(&normed)?.cast_mut(),
                down.device_ptr()?.cast(),
                sycl::int(n_down)?,
                w_inj.map_or(std::ptr::null(), <*const u8>::cast),
                sycl::int(n_inj.unwrap_or(0))?,
                scale as f32,
                sycl::ptr(&low)?.cast_mut(),
                out_ptr(&logits)?,
            )
        };
        match status {
            0 => Ok(Some((combined, normed, low, logits))),
            2 => Ok(None),
            _ => candle_core::bail!("crane_hc_norm_down_sycl failed (status {status})"),
        }
    }

    /// `mean_g sigmoid(up . low)[g] * normed[g]` for up to [`MAX_ROWS`]
    /// rows, each as alone: `low` `[.., k]`, `up` `[groups * group, k]`,
    /// `normed` `[.., groups * group]`.
    ///
    /// # Errors
    ///
    /// Returns an error if a kernel fails.
    pub fn up_mix(
        low: &Tensor,
        up: &QTensor,
        normed: &Tensor,
        groups: usize,
    ) -> Result<Option<Tensor>> {
        let Some(dtype) = sycl_dtype(low) else {
            return Ok(None);
        };
        let k = *low.dims().last().unwrap_or(&0);
        let width = *normed.dims().last().unwrap_or(&0);
        let n_tok = low.elem_count() / k.max(1);
        if q8_rows(up, k) != Some(width)
            || groups == 0
            || width % groups != 0
            || n_tok == 0
            || n_tok > MAX_ROWS
            || low.elem_count() != n_tok * k
            || normed.elem_count() != n_tok * width
            || normed.dtype() != low.dtype()
        {
            return Ok(None);
        }
        let group = width / groups;
        let lead = &normed.dims()[..normed.rank() - 1];
        let low = low.contiguous()?;
        let normed = normed.contiguous()?;
        let out = sycl::alloc_like(&normed, Shape::from([lead, &[group]].concat()))?;
        let status = unsafe {
            sycl::crane_hc_up_mix_sycl(
                sycl::queue(&normed)?,
                dtype,
                sycl::int(n_tok)?,
                sycl::ptr(&low)?,
                up.device_ptr()?.cast(),
                sycl::int(k)?,
                sycl::ptr(&normed)?,
                sycl::int(groups)?,
                sycl::int(group)?,
                sycl::ptr(&out)?.cast_mut(),
            )
        };
        match status {
            0 => Ok(Some(out)),
            2 => Ok(None),
            _ => candle_core::bail!("crane_hc_up_mix_sycl failed (status {status})"),
        }
    }
}

/// The kernels' dtype tag, if `x` can take the SYCL path.
#[cfg(feature = "sycl")]
fn sycl_dtype(x: &Tensor) -> Option<i32> {
    if !x.device().is_sycl() {
        return None;
    }
    match x.dtype() {
        DType::F32 => Some(0),
        DType::F16 => Some(1),
        _ => None,
    }
}

#[cfg(feature = "sycl")]
fn rows_of(x: &Tensor, width: usize) -> Result<i32> {
    if width == 0 || x.dims().last() != Some(&width) {
        candle_core::bail!(
            "hyper-connection op: expected width {width}, got {:?}",
            x.dims()
        )
    }
    sycl::int(x.elem_count() / width)
}

#[cfg(feature = "cuda")]
mod cuda {
    //! Launchers for `kernels/cuda/hyper_connection.cu`.

    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{CudaDType, CudaStorage, WrapErr};
    use candle_core::op::BackpropOp;
    use candle_core::{DType, Result, Storage, Tensor};

    mod ptx {
        include!(concat!(env!("OUT_DIR"), "/crane_kernels_ptx.rs"));
    }

    const MODULE_NAME: &str = "crane_hyper_connection";
    /// `HC_NORM_THREADS` in the kernel.
    const NORM_THREADS: u32 = 256;
    const THREADS: usize = 256;

    /// Whether `x` can take the CUDA path.
    pub fn supports(x: &Tensor) -> bool {
        x.device().is_cuda() && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
    }

    fn tag(dtype: DType) -> &'static str {
        match dtype {
            DType::F32 => "f32",
            DType::F16 => "f16",
            _ => "bf16",
        }
    }

    fn int(n: usize) -> Result<i32> {
        i32::try_from(n).map_err(|_| candle_core::Error::Msg(format!("{n} exceeds i32")))
    }

    fn one_d(n: usize) -> LaunchConfig {
        LaunchConfig {
            grid_dim: (n.div_ceil(THREADS).max(1) as u32, 1, 1),
            block_dim: (THREADS as u32, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    /// Dispatch `$body` with `$t` bound to the element type of `$x`.
    macro_rules! typed {
        ($x:expr, $t:ident => $body:expr) => {
            match $x.dtype() {
                DType::F32 => {
                    type $t = f32;
                    $body
                },
                DType::F16 => {
                    type $t = half::f16;
                    $body
                },
                _ => {
                    type $t = half::bf16;
                    $body
                },
            }
        };
    }

    fn view<'a, T: CudaDType>(
        storage: &'a Storage,
        offset: usize,
    ) -> Result<candle_core::cuda_backend::cudarc::driver::CudaView<'a, T>> {
        let Storage::Cuda(cuda) = storage else {
            candle_core::bail!("hyper-connection kernel input must be on CUDA")
        };
        Ok(cuda.as_cuda_slice::<T>()?.slice(offset..))
    }

    fn wrap<T: CudaDType>(
        buf: candle_core::cuda_backend::cudarc::driver::CudaSlice<T>,
        like: &Tensor,
        shape: &[usize],
    ) -> Result<Tensor> {
        let dev = like.device().as_cuda_device()?.clone();
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(buf, dev)),
            shape.to_vec(),
            BackpropOp::none(),
            false,
        ))
    }

    pub fn norm(
        x: &Tensor,
        alpha: &Tensor,
        groups: usize,
        group: usize,
        eps: f32,
    ) -> Result<Tensor> {
        let dev = x.device().as_cuda_device()?.clone();
        let func = dev.get_or_load_custom_func(
            &format!("hc_norm_{}", tag(x.dtype())),
            MODULE_NAME,
            ptx::HYPER_CONNECTION,
        )?;
        let rows_groups = x.elem_count() / group;
        let (groups_i, group_i) = (int(groups)?, int(group)?);
        typed!(x, T => {
            let (xs, xl) = x.storage_and_layout();
            let (als, all) = alpha.storage_and_layout();
            let xv = view::<T>(&xs, xl.start_offset())?;
            let av = view::<T>(&als, all.start_offset())?;
            let out = unsafe { dev.alloc::<T>(x.elem_count()) }?;
            let mut b = func.builder();
            b.arg(&xv).arg(&av).arg(&out).arg(&groups_i).arg(&group_i).arg(&eps);
            unsafe {
                b.launch(LaunchConfig {
                    grid_dim: (int(rows_groups)? as u32, 1, 1),
                    block_dim: (NORM_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .w()?;
            drop((xs, als));
            wrap(out, x, x.dims())
        })
    }

    pub fn low(x: &Tensor, scale: f64) -> Result<Tensor> {
        let dev = x.device().as_cuda_device()?.clone();
        let func = dev.get_or_load_custom_func(
            &format!("hc_low_{}", tag(x.dtype())),
            MODULE_NAME,
            ptx::HYPER_CONNECTION,
        )?;
        let n = x.elem_count();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale as f32;
        typed!(x, T => {
            let (xs, xl) = x.storage_and_layout();
            let xv = view::<T>(&xs, xl.start_offset())?;
            let out = unsafe { dev.alloc::<T>(n) }?;
            let mut b = func.builder();
            b.arg(&xv).arg(&out).arg(&n).arg(&scale);
            unsafe { b.launch(one_d(n)) }.w()?;
            drop(xs);
            wrap(out, x, x.dims())
        })
    }

    pub fn mix(gate: &Tensor, normed: &Tensor, groups: usize, group: usize) -> Result<Tensor> {
        let dev = gate.device().as_cuda_device()?.clone();
        let func = dev.get_or_load_custom_func(
            &format!("hc_mix_{}", tag(gate.dtype())),
            MODULE_NAME,
            ptx::HYPER_CONNECTION,
        )?;
        let rows = gate.elem_count() / (groups * group).max(1);
        let (groups_i, group_i) = (int(groups)?, int(group)?);
        let mut dims = gate.dims().to_vec();
        if let Some(last) = dims.last_mut() {
            *last = group;
        }
        typed!(gate, T => {
            let (gs, gl) = gate.storage_and_layout();
            let (ns, nl) = normed.storage_and_layout();
            let gv = view::<T>(&gs, gl.start_offset())?;
            let nv = view::<T>(&ns, nl.start_offset())?;
            let out = unsafe { dev.alloc::<T>(rows * group) }?;
            let mut b = func.builder();
            b.arg(&gv).arg(&nv).arg(&out).arg(&rows).arg(&groups_i).arg(&group_i);
            unsafe { b.launch(one_d(rows * group)) }.w()?;
            drop((gs, ns));
            wrap(out, gate, &dims)
        })
    }

    pub fn combine(
        streams: &Tensor,
        block: &Tensor,
        logits: &Tensor,
        groups: usize,
        group: usize,
        scale: f64,
    ) -> Result<Tensor> {
        let dev = streams.device().as_cuda_device()?.clone();
        let func = dev.get_or_load_custom_func(
            &format!("hc_combine_{}", tag(streams.dtype())),
            MODULE_NAME,
            ptx::HYPER_CONNECTION,
        )?;
        let n = streams.elem_count();
        let rows = n / (groups * group).max(1);
        let (groups_i, group_i) = (int(groups)?, int(group)?);
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale as f32;
        typed!(streams, T => {
            let (ss, sl) = streams.storage_and_layout();
            let (bs, bl) = block.storage_and_layout();
            let (ls, ll) = logits.storage_and_layout();
            let sv = view::<T>(&ss, sl.start_offset())?;
            let bv = view::<T>(&bs, bl.start_offset())?;
            let lv = view::<T>(&ls, ll.start_offset())?;
            let out = unsafe { dev.alloc::<T>(n) }?;
            let mut b = func.builder();
            b.arg(&sv).arg(&bv).arg(&lv).arg(&out).arg(&rows).arg(&groups_i).arg(&group_i).arg(&scale);
            unsafe { b.launch(one_d(n)) }.w()?;
            drop((ss, bs, ls));
            wrap(out, streams, streams.dims())
        })
    }
}

#[cfg(feature = "metal")]
mod metal {
    use candle_core::{DType, Result, Shape, Tensor};
    use candle_metal_kernels::metal::ComputeCommandEncoder;
    use objc2_metal::MTLSize;

    use crate::ops::metal_util;

    /// Threads per `hc_norm` threadgroup (`NORM_TG` in the kernel).
    pub const NORM_TG: usize = 256;

    /// `HcParams` in `kernels/metal/hyper_connection.metal`.
    #[repr(C)]
    #[derive(Default)]
    pub struct HcParams {
        pub rows: u32,
        pub groups: u32,
        pub group: u32,
        pub n: u32,
        pub eps: f32,
        pub scale: f32,
    }

    pub enum Grid {
        /// `count` threadgroups of `width` threads.
        Groups(usize, usize),
        /// One thread per grid point.
        Threads([usize; 3]),
    }

    /// Whether `x` can take the Metal path.
    pub fn supports(x: &Tensor) -> bool {
        x.device().is_metal() && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
    }

    pub fn uint(n: usize) -> Result<u32> {
        u32::try_from(n).map_err(|_| candle_core::Error::Msg(format!("{n} exceeds u32")))
    }

    /// Run `{kernel}_{dtype}` on contiguous `inputs` (buffers `0..`, then
    /// the output, then `params`) into a new tensor of `shape`, typed like
    /// `inputs[0]`.
    pub fn launch(
        kernel: &str,
        inputs: &[&Tensor],
        shape: Shape,
        params: &HcParams,
        grid: Grid,
    ) -> Result<Tensor> {
        let dev = inputs[0].device().as_metal_device()?.clone();
        let dtype = inputs[0].dtype();
        let name = format!("{kernel}_{}", metal_util::float_tag(dtype)?);
        let pipeline = metal_util::pipeline(
            &dev,
            "hyper_connection",
            || include_str!("../../kernels/metal/hyper_connection.metal").to_string(),
            &name,
        )?;
        let n = shape.elem_count();
        let out = metal_util::output(&dev, n, dtype, kernel)?;
        let guards: Vec<_> = inputs.iter().map(|t| t.storage_and_layout().0).collect();
        {
            let encoder = dev.command_encoder()?;
            let enc: &ComputeCommandEncoder = encoder.as_ref();
            enc.set_compute_pipeline_state(&pipeline);
            for (i, (guard, t)) in guards.iter().zip(inputs).enumerate() {
                let (buf, offset) = metal_util::buffer(guard, t, 0, kernel)?;
                enc.set_input_buffer(i, Some(buf), offset);
            }
            enc.set_output_buffer(inputs.len(), Some(&out), 0);
            enc.set_bytes(inputs.len() + 1, params);
            let size = |[width, height, depth]: [usize; 3]| MTLSize {
                width,
                height,
                depth,
            };
            match grid {
                Grid::Groups(count, width) => {
                    enc.dispatch_thread_groups(size([count, 1, 1]), size([width, 1, 1]));
                },
                Grid::Threads(dims) => {
                    let width = dims[0].clamp(1, 256);
                    enc.dispatch_threads(size(dims), size([width, 1, 1]));
                },
            }
        }
        drop(guards);
        Ok(metal_util::wrap(&dev, out, shape, dtype))
    }
}

#[cfg(feature = "sycl")]
mod sycl {
    use std::ffi::c_void;

    use candle_core::op::BackpropOp;
    use candle_core::{Result, Shape, Storage, SyclStorage, Tensor};

    // libcrane_gdn_sycl.so — linked by build.rs when `--features sycl`.
    unsafe extern "C" {
        pub fn crane_hc_norm_sycl(
            q: *mut c_void,
            dtype: i32,
            x: *const c_void,
            alpha: *const f32,
            out: *mut c_void,
            rows: i32,
            groups: i32,
            group: i32,
            eps: f32,
            block: *const c_void,
            logits: *const c_void,
            scale: f32,
            streams_out: *mut c_void,
        ) -> i32;
        pub fn crane_hc_norm_down_sycl(
            q: *mut c_void,
            dtype: i32,
            n_tok: i32,
            x: *const c_void,
            block: *const c_void,
            blk_logits: *const c_void,
            blk_scale: f32,
            streams_out: *mut c_void,
            alpha: *const c_void,
            groups: i32,
            group: i32,
            eps: f32,
            normed_out: *mut c_void,
            w_down: *const c_void,
            n_down: i32,
            w_inj: *const c_void,
            n_inj: i32,
            scale: f32,
            low: *mut c_void,
            logits: *mut c_void,
        ) -> i32;
        pub fn crane_hc_up_mix_sycl(
            q: *mut c_void,
            dtype: i32,
            n_tok: i32,
            low: *const c_void,
            w_up: *const c_void,
            k: i32,
            normed: *const c_void,
            groups: i32,
            group: i32,
            out: *mut c_void,
        ) -> i32;
        pub fn crane_hc_low_sycl(
            q: *mut c_void,
            dtype: i32,
            low: *const c_void,
            out: *mut c_void,
            n: usize,
            scale: f32,
        ) -> i32;
        pub fn crane_hc_mix_sycl(
            q: *mut c_void,
            dtype: i32,
            gate: *const c_void,
            normed: *const c_void,
            out: *mut c_void,
            rows: i32,
            groups: i32,
            group: i32,
        ) -> i32;
        pub fn crane_hc_combine_sycl(
            q: *mut c_void,
            dtype: i32,
            streams: *const c_void,
            block: *const c_void,
            logits: *const c_void,
            out: *mut c_void,
            rows: i32,
            groups: i32,
            group: i32,
            scale: f32,
        ) -> i32;
    }

    pub fn int(n: usize) -> Result<i32> {
        i32::try_from(n).map_err(|_| candle_core::Error::Msg(format!("{n} exceeds i32")))
    }

    /// Device pointer to the first element of contiguous `t`.
    pub fn ptr(t: &Tensor) -> Result<*const c_void> {
        let (storage, layout) = t.storage_and_layout();
        match &*storage {
            Storage::Sycl(st) => Ok(unsafe {
                st.buf()
                    .as_ptr()
                    .cast::<u8>()
                    .add(layout.start_offset() * t.dtype().size_in_bytes())
                    .cast::<c_void>()
            }),
            _ => candle_core::bail!("hyper-connection op: expected a sycl tensor"),
        }
    }

    /// The SYCL queue `t` lives on.
    pub fn queue(t: &Tensor) -> Result<*mut c_void> {
        Ok(t.device().as_sycl_device()?.queue().native_ptr())
    }

    /// An uninitialized tensor of `like`'s dtype and device with `shape`,
    /// for a kernel to fill.
    pub fn alloc_like(like: &Tensor, shape: Shape) -> Result<Tensor> {
        let dev = like.device().as_sycl_device()?.clone();
        let dtype = like.dtype();
        let n = shape.elem_count();
        let out = dev.alloc_bytes(n * dtype.size_in_bytes())?;
        Ok(Tensor::from_storage(
            Storage::Sycl(SyclStorage::from_buffer(&dev, out, dtype, n)),
            shape,
            BackpropOp::none(),
            false,
        ))
    }

    /// Allocate an output like `like` with `shape` and run `kernel` into it.
    pub fn launch(
        like: &Tensor,
        shape: Shape,
        kernel: impl FnOnce(*mut c_void, *mut c_void) -> Result<i32>,
    ) -> Result<Tensor> {
        let dev = like.device().as_sycl_device()?.clone();
        let dtype = like.dtype();
        let n = shape.elem_count();
        let out = dev.alloc_bytes(n * dtype.size_in_bytes())?;
        let status = kernel(dev.queue().native_ptr(), out.as_mut_ptr())?;
        if status != 0 {
            candle_core::bail!("hyper-connection SYCL kernel failed (status {status})");
        }
        Ok(Tensor::from_storage(
            Storage::Sycl(SyclStorage::from_buffer(&dev, out, dtype, n)),
            shape,
            BackpropOp::none(),
            false,
        ))
    }
}

#[cfg(all(test, any(feature = "sycl", feature = "metal", feature = "cuda")))]
mod tests {
    use candle_core::{DType, Device, Result, Tensor};

    /// Each SYCL kernel against the portable op chain (run on the CPU).
    #[cfg(feature = "sycl")]
    #[test]
    fn sycl_kernels_match_portable_chains() -> Result<()> {
        if !candle_core::utils::sycl_is_available() {
            return Ok(());
        }
        device_matches_cpu(&Device::new_sycl(0)?)
    }

    /// A speculative verify's block: the fused mixer over `n` = 2..8 rows
    /// gives every row exactly its one-row result (combined streams, normed,
    /// low, injection logits, mix), combining or not, f32 and f16.
    #[cfg(feature = "sycl")]
    #[test]
    fn sycl_fused_mixer_rows_match_one_row() -> Result<()> {
        use candle_core::quantized::{GgmlDType, QTensor};
        if !candle_core::utils::sycl_is_available() {
            return Ok(());
        }
        let dev = Device::new_sycl(0)?;
        let cpu = Device::Cpu;
        let (groups, group, rank, n_inj) = (4usize, 2048usize, 256usize, 4usize);
        let wide = groups * group;
        let quant = |r: usize, c: usize| -> Result<QTensor> {
            QTensor::quantize_onto(
                &Tensor::randn(0f32, 0.05, (r, c), &cpu)?,
                GgmlDType::Q8_0,
                &dev,
            )
        };
        let (down, inject, up) = (quant(rank, wide)?, quant(n_inj, wide)?, quant(wide, rank)?);
        let alpha = (Tensor::randn(0f32, 0.1, (groups, group), &dev)? + 1.0)?;
        let bits = |t: &Tensor| -> Result<Vec<u32>> {
            Ok(t.flatten_all()?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        for dtype in [DType::F32, DType::F16] {
            let streams = Tensor::randn(0f32, 1.0, (8, wide), &dev)?.to_dtype(dtype)?;
            let block = Tensor::randn(0f32, 1.0, (8, group), &dev)?.to_dtype(dtype)?;
            let blk_logits = Tensor::randn(0f32, 1.0, (8, groups), &dev)?.to_dtype(dtype)?;
            for combining in [false, true] {
                let run = |lo: usize, n: usize| -> Result<Vec<Vec<u32>>> {
                    let rows = |t: &Tensor| t.narrow(0, lo, n);
                    let (b, l) = (rows(&block)?, rows(&blk_logits)?);
                    let combine = combining.then_some((&b, &l, 0.25));
                    let (combined, normed, low, logits) = super::sycl_decode::norm_down(
                        &rows(&streams)?,
                        combine,
                        &alpha,
                        1e-6,
                        &down,
                        Some(&inject),
                        0.25,
                    )?
                    .expect("fused mixer should apply");
                    let mixed = super::sycl_decode::up_mix(&low, &up, &normed, groups)?
                        .expect("fused up projection should apply");
                    let mut out = vec![
                        bits(&normed)?,
                        bits(&low)?,
                        bits(&logits.expect("logits"))?,
                        bits(&mixed)?,
                    ];
                    if let Some(c) = combined {
                        out.push(bits(&c)?);
                    }
                    Ok(out)
                };
                for n in 2..=8usize {
                    let all = run(0, n)?;
                    for t in 0..n {
                        let alone = run(t, 1)?;
                        for (what, (a, b)) in all.iter().zip(&alone).enumerate() {
                            let w = b.len();
                            assert!(
                                a[t * w..(t + 1) * w] == b[..],
                                "{dtype:?} combining={combining} n={n} row {t}: output {what} differs"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The fused decode mixer kernels against the op chain they replace, on
    /// the same device: the combine bit for bit, the norm and the projections
    /// (float activations against dequantized `Q8_0` weights) to rounding.
    /// Shapes: Qwen4's mixer (4 streams of 2048, rank 256) and a small one with
    /// a ragged row count; with and without combining a block in first.
    #[cfg(feature = "sycl")]
    #[test]
    fn sycl_fused_mixer_matches_op_chain() -> Result<()> {
        use candle_core::quantized::{GgmlDType, QTensor};
        if !candle_core::utils::sycl_is_available() {
            return Ok(());
        }
        let dev = Device::new_sycl(0)?;
        let cpu = Device::Cpu;
        for (groups, group, rank, n_inj) in [(4usize, 2048usize, 256usize, 4usize), (4, 256, 64, 3)]
        {
            let wide = groups * group;
            let quant = |r: usize, c: usize| -> Result<QTensor> {
                let w = Tensor::randn(0f32, 0.05, (r, c), &cpu)?;
                QTensor::quantize_onto(&w, GgmlDType::Q8_0, &dev)
            };
            let (down, inject, up) = (quant(rank, wide)?, quant(n_inj, wide)?, quant(wide, rank)?);
            let deq = |w: &QTensor| w.dequantize(&dev);
            let (down_f, inject_f, up_f) = (deq(&down)?, deq(&inject)?, deq(&up)?);
            let alpha = (Tensor::randn(0f32, 0.1, (groups, group), &dev)? + 1.0)?;
            let streams0 = Tensor::randn(0f32, 1.0, (1, wide), &cpu)?;
            let block0 = Tensor::randn(0f32, 1.0, (1, group), &cpu)?;
            let blk_logits0 = Tensor::randn(0f32, 1.0, (1, groups), &cpu)?;
            for (dtype, tol) in [(DType::F32, 1e-4f32), (DType::F16, 1e-2)] {
                let on = |t: &Tensor| t.to_dtype(dtype)?.to_device(&dev);
                let (streams, block, blk_logits) =
                    (on(&streams0)?, on(&block0)?, on(&blk_logits0)?);
                let f32s = |t: &Tensor| -> Result<Vec<f32>> {
                    t.flatten_all()?.to_dtype(DType::F32)?.to_vec1()
                };
                let close = |got: &Tensor, want: &Tensor, what: &str| -> Result<()> {
                    let (got, want) = (f32s(got)?, f32s(want)?);
                    let scale = want.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
                    let diff = got
                        .iter()
                        .zip(&want)
                        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                    assert!(
                        diff / scale < tol,
                        "{what} {dtype:?} {wide}x{rank}: rel diff {}",
                        diff / scale
                    );
                    Ok(())
                };
                for combining in [false, true] {
                    let combine = combining.then_some((&block, &blk_logits, 0.25));
                    let (combined, normed, low, logits) = super::sycl_decode::norm_down(
                        &streams,
                        combine,
                        &alpha,
                        1e-6,
                        &down,
                        Some(&inject),
                        0.25,
                    )?
                    .expect("fused mixer should apply");
                    let want_streams = if combining {
                        let want = super::gated_combine(&streams, &block, &blk_logits, 0.25)?;
                        assert_eq!(
                            f32s(&combined.expect("combined streams"))?,
                            f32s(&want)?,
                            "combine {dtype:?}"
                        );
                        want
                    } else {
                        assert!(combined.is_none());
                        streams.clone()
                    };
                    let want_normed = super::grouped_rms_norm(&want_streams, &alpha, 1e-6)?;
                    close(&normed, &want_normed, "norm")?;
                    let nf = want_normed.to_dtype(DType::F32)?;
                    let want_low = super::scaled_silu(&nf.matmul(&down_f.t()?)?, 0.25)?;
                    close(&low, &want_low, "low")?;
                    close(
                        &logits.expect("injection logits"),
                        &nf.matmul(&inject_f.t()?)?,
                        "logits",
                    )?;
                    // The final mixer has no injection.
                    let (_, normed2, low2, none) = super::sycl_decode::norm_down(
                        &streams, combine, &alpha, 1e-6, &down, None, 0.25,
                    )?
                    .expect("fused mixer should apply without injection");
                    assert!(none.is_none());
                    close(&normed2, &want_normed, "norm (no injection)")?;
                    close(&low2, &want_low, "low (no injection)")?;
                    let mixed = super::sycl_decode::up_mix(&low, &up, &normed, groups)?
                        .expect("fused up projection should apply");
                    let gate = low.to_dtype(DType::F32)?.matmul(&up_f.t()?)?;
                    let want =
                        super::gated_stream_mean(&gate, &normed.to_dtype(DType::F32)?, groups)?;
                    close(&mixed, &want, "mix")?;
                }
            }
        }
        Ok(())
    }

    /// The CUDA kernels against the portable op chains (run on the CPU).
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_kernels_match_portable_chains() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        device_matches_cpu(&device)
    }

    /// The portable op chains on Metal against the CPU.
    #[cfg(feature = "metal")]
    #[test]
    fn metal_matches_cpu() -> Result<()> {
        if !candle_core::utils::metal_is_available() {
            return Ok(());
        }
        device_matches_cpu(&Device::new_metal(0)?)
    }

    fn device_matches_cpu(device: &Device) -> Result<()> {
        let cpu = Device::Cpu;
        // Flash-Next's 4 streams of 2560, and an odd width.
        for (rows, groups, group) in [(3usize, 4usize, 2560usize), (5, 4, 100)] {
            let wide = groups * group;
            let x = Tensor::randn(0f32, 1.0, (rows, wide), &cpu)?;
            let gate = Tensor::randn(0f32, 1.0, (rows, wide), &cpu)?;
            let alpha = (Tensor::randn(0f32, 0.1, (groups, group), &cpu)? + 1.0)?;
            let block = Tensor::randn(0f32, 1.0, (rows, group), &cpu)?;
            let logits = Tensor::randn(0f32, 1.0, (rows, groups), &cpu)?;
            let low = Tensor::randn(0f32, 1.0, (rows, 320), &cpu)?;

            let mut dtypes = vec![(DType::F32, 1e-5f32), (DType::F16, 5e-3)];
            if device.is_metal() || device.is_cuda() {
                dtypes.push((DType::BF16, 3e-2));
            }
            for (dtype, tol) in dtypes {
                let on = |t: &Tensor| t.to_dtype(dtype)?.to_device(device);
                let check = |got: Tensor, want: Tensor, what: &str| -> Result<()> {
                    let got = got.to_device(&cpu)?.to_dtype(DType::F32)?;
                    let scale = want.abs()?.max_all()?.to_scalar::<f32>()?.max(1e-6);
                    let diff = (got - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
                    assert!(
                        diff / scale < tol,
                        "{what} {dtype:?} [{rows}, {groups}x{group}]: rel diff {}",
                        diff / scale
                    );
                    Ok(())
                };
                check(
                    super::grouped_rms_norm(&on(&x)?, &on(&alpha)?, 1e-6)?,
                    super::grouped_rms_norm(&x, &alpha, 1e-6)?,
                    "norm",
                )?;
                check(
                    super::scaled_silu(&on(&low)?, 0.25)?,
                    super::scaled_silu(&low, 0.25)?,
                    "silu",
                )?;
                check(
                    super::gated_stream_mean(&on(&gate)?, &on(&x)?, groups)?,
                    super::gated_stream_mean(&gate, &x, groups)?,
                    "mix",
                )?;
                check(
                    super::gated_combine(&on(&x)?, &on(&block)?, &on(&logits)?, 0.25)?,
                    super::gated_combine(&x, &block, &logits, 0.25)?,
                    "combine",
                )?;
            }
        }
        Ok(())
    }
}
