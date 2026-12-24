// SPDX-License-Identifier: MIT

//! CUDA kernel launchers for the NeuTTS Mini fused ops.
//!
//! Kernels live in `kernels/cuda/q8_roundtrip.cu` and
//! `kernels/cuda/neutts_fused.cu` (embedded PTX, compiled by build.rs).
//! All three reproduce their candle op chains bit-for-bit — see the kernel
//! headers — so GPU trajectories are unchanged; they exist to collapse
//! launch storms (decode is launch-bound: ~1000 launches/step before).

use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
use candle_core::cuda_backend::{CudaStorage, WrapErr};
use candle_core::op::BackpropOp;
use candle_core::{Device, Result, Storage, Tensor};

mod ptx {
    include!(concat!(env!("OUT_DIR"), "/crane_kernels_ptx.rs"));
}

const MODULE: &str = "crane_neutts_fused";

/// ggml-exact Q8_0 activation quantize→dequantize (one launch instead of the
/// ~11-op candle chain). See `q8_roundtrip.cu`.
pub fn q8_roundtrip(x: &Tensor) -> Result<Tensor> {
    let x = x.contiguous()?;
    let n = x.elem_count();
    if n == 0 {
        return Ok(x);
    }
    let dev = x.device().as_cuda_device()?.clone();
    let (xs, xl) = x.storage_and_layout();
    let Storage::Cuda(xs) = &*xs else {
        candle_core::bail!("q8 roundtrip expects CUDA storage");
    };
    let xv = xs.as_cuda_slice::<f32>()?.slice(xl.start_offset()..);
    let mut out = unsafe { dev.alloc::<f32>(n) }?;
    let f =
        dev.get_or_load_custom_func("q8_roundtrip_f32", "crane_q8_roundtrip", ptx::Q8_ROUNDTRIP)?;
    let nn = n as u32;
    let mut b = f.builder();
    b.arg(&xv).arg(&mut out).arg(&nn);
    unsafe { b.launch(LaunchConfig::for_num_elems(nn)) }.w()?;
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev)),
        x.shape().clone(),
        BackpropOp::none(),
        false,
    ))
}

/// Fused split-half RoPE for `x` `[n, H, dh]` (arbitrary row/head strides —
/// the qkv narrow views are strided) at per-row positions `pos` `[n]` U32,
/// with the `[n_pos, half]` cos/sin tables. Returns contiguous `[n, H, dh]`.
pub fn rope_split_half(x: &Tensor, cosp: &Tensor, sinp: &Tensor, pos: &Tensor) -> Result<Tensor> {
    let (n, h, dh) = x.dims3()?;
    let half = dh / 2;
    let st = x.layout().stride();
    let (sx0, sx1) = (st[0], st[1]);
    let cosp = cosp.contiguous()?;
    let sinp = sinp.contiguous()?;
    let pos = pos.contiguous()?;
    let dev = x.device().as_cuda_device()?.clone();

    let (xs, xl) = x.storage_and_layout();
    let Storage::Cuda(xs) = &*xs else {
        candle_core::bail!("rope expects CUDA storage");
    };
    let xv = xs.as_cuda_slice::<f32>()?.slice(xl.start_offset()..);
    let (cs, cl) = cosp.storage_and_layout();
    let Storage::Cuda(cs) = &*cs else {
        candle_core::bail!("rope cos expects CUDA storage");
    };
    let cv = cs.as_cuda_slice::<f32>()?.slice(cl.start_offset()..);
    let (ss, sl) = sinp.storage_and_layout();
    let Storage::Cuda(ss) = &*ss else {
        candle_core::bail!("rope sin expects CUDA storage");
    };
    let sv = ss.as_cuda_slice::<f32>()?.slice(sl.start_offset()..);
    let (ps, pl) = pos.storage_and_layout();
    let Storage::Cuda(ps) = &*ps else {
        candle_core::bail!("rope pos expects CUDA storage");
    };
    let pv = ps.as_cuda_slice::<u32>()?.slice(pl.start_offset()..);

    let total = n * h * half;
    let mut out = unsafe { dev.alloc::<f32>(n * h * dh) }?;
    let f = dev.get_or_load_custom_func("rope_split_half_f32", MODULE, ptx::NEUTTS_FUSED)?;
    let (nn, hh, halfu) = (n as u32, h as u32, half as u32);
    let (sx0u, sx1u) = (sx0 as u32, sx1 as u32);
    let mut b = f.builder();
    b.arg(&xv)
        .arg(&cv)
        .arg(&sv)
        .arg(&pv)
        .arg(&mut out)
        .arg(&nn)
        .arg(&hh)
        .arg(&halfu)
        .arg(&sx0u)
        .arg(&sx1u);
    unsafe { b.launch(LaunchConfig::for_num_elems(total as u32)) }.w()?;
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev)),
        candle_core::Shape::from(vec![n, h, dh]),
        BackpropOp::none(),
        false,
    ))
}

/// Fused fast tanh-GELU (sigmoid form), flat elementwise. See `neutts_fused.cu`.
pub fn gelu_fast(x: &Tensor) -> Result<Tensor> {
    let x = x.contiguous()?;
    let n = x.elem_count();
    if n == 0 {
        return Ok(x);
    }
    let dev = x.device().as_cuda_device()?.clone();
    let (xs, xl) = x.storage_and_layout();
    let Storage::Cuda(xs) = &*xs else {
        candle_core::bail!("gelu expects CUDA storage");
    };
    let xv = xs.as_cuda_slice::<f32>()?.slice(xl.start_offset()..);
    let mut out = unsafe { dev.alloc::<f32>(n) }?;
    let f = dev.get_or_load_custom_func("gelu_fast_f32", MODULE, ptx::NEUTTS_FUSED)?;
    let nn = n as u32;
    let mut b = f.builder();
    b.arg(&xv).arg(&mut out).arg(&nn);
    unsafe { b.launch(LaunchConfig::for_num_elems(nn)) }.w()?;
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev)),
        x.shape().clone(),
        BackpropOp::none(),
        false,
    ))
}