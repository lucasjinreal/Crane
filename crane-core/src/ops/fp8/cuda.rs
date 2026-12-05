// SPDX-License-Identifier: MIT

//! CUDA kernel launchers for `kernels/cuda/mxfp8.cu`.

use candle_core::cuda_backend::WrapErr;
use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
use candle_core::op::BackpropOp;
use candle_core::{CudaStorage, DType, Result, Storage, Tensor, bail};

use crate::quantized::fp8::MXFP8_BLOCK_SIZE;

mod ptx {
    include!(concat!(env!("OUT_DIR"), "/crane_kernels_ptx.rs"));
}

const MODULE_NAME: &str = "crane_mxfp8";
const WARPS_PER_BLOCK: usize = 4;
const THREADS_PER_BLOCK: u32 = 128;

fn to_i32(val: usize, name: &str) -> Result<i32> {
    i32::try_from(val)
        .map_err(|_| candle_core::Error::Msg(format!("mxfp8 CUDA {name} ({val}) overflows i32")))
}

fn to_u32(val: usize, name: &str) -> Result<u32> {
    u32::try_from(val)
        .map_err(|_| candle_core::Error::Msg(format!("mxfp8 CUDA {name} ({val}) overflows u32")))
}

/// Quantizes `input` (`[..., cols]`, CUDA `F32`/`BF16`/`F16`) to MXFP8 in VRAM
/// and computes `Y = X_q @ W_q^T` (`[..., output_rows]` in `F32`) using the
/// GPU-resident `(weight_data, weight_scales)` `U8` tensors.
///
/// # Errors
///
/// Returns an error if `input`, `weight_data`, or `weight_scales` are not CUDA
/// tensors of the expected dtypes/shapes, if launch dimensions overflow CUDA
/// limits, or if kernel launch fails.
pub fn linear_f32(
    input: &Tensor,
    weight_data: &Tensor,
    weight_scales: &Tensor,
    output_rows: usize,
    cols: usize,
) -> Result<Tensor> {
    let dims = input.dims();
    let Some(&last) = dims.last() else {
        bail!("mxfp8 CUDA linear expects input rank >= 1");
    };
    if last != cols {
        bail!("mxfp8 CUDA input width ({last}) does not match weight cols ({cols})");
    }

    let m: usize = dims[..dims.len() - 1].iter().product();
    let mut out_dims = dims.to_vec();
    if let Some(d) = out_dims.last_mut() {
        *d = output_rows;
    }

    // Avoid launching zero-sized CUDA grids on empty tensors.
    if m == 0 || output_rows == 0 || cols == 0 {
        return Tensor::zeros(out_dims, DType::F32, input.device());
    }
    if m > usize::from(u16::MAX) {
        bail!("mxfp8 CUDA linear batch*seq ({m}) exceeds gridDim.y limit (65535)");
    }

    let input_f32 = input.to_dtype(DType::F32)?.contiguous()?;
    let weight_data = weight_data.contiguous()?;
    let weight_scales = weight_scales.contiguous()?;
    let dev = input_f32.device().as_cuda_device()?.clone();

    let (input_storage, input_layout) = input_f32.storage_and_layout();
    let input_slice = match &*input_storage {
        Storage::Cuda(storage) => storage.as_cuda_slice::<f32>()?,
        _ => bail!("mxfp8 CUDA input must be on a CUDA device"),
    };
    let input_slice = input_slice.slice(input_layout.start_offset()..);

    // 1. Quantize activations `X` -> `(lhs_data, lhs_scales)` in VRAM.
    let num_elems = m
        .checked_mul(cols)
        .ok_or_else(|| candle_core::Error::Msg("mxfp8 CUDA activation size overflow".into()))?;
    let num_blocks = num_elems / MXFP8_BLOCK_SIZE;

    let lhs_data_buf = unsafe { dev.alloc::<u8>(num_elems) }?;
    let lhs_scales_buf = unsafe { dev.alloc::<u8>(num_blocks) }?;

    let quant_func = dev.get_or_load_custom_func("mxfp8_quantize_f32", MODULE_NAME, ptx::MXFP8)?;
    let num_blocks_i = to_i32(num_blocks, "num_blocks")?;
    let mut q_builder = quant_func.builder();
    q_builder.arg(&input_slice);
    q_builder.arg(&lhs_data_buf);
    q_builder.arg(&lhs_scales_buf);
    q_builder.arg(&num_blocks_i);
    unsafe {
        q_builder.launch(LaunchConfig {
            grid_dim: (
                to_u32(num_blocks.div_ceil(WARPS_PER_BLOCK), "quant_grid_x")?,
                1,
                1,
            ),
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .w()?;

    // 2. Compute `Y = X_q @ W_q^T` in VRAM with FP32 accumulation.
    let (w_data_storage, w_data_layout) = weight_data.storage_and_layout();
    let w_data_slice = match &*w_data_storage {
        Storage::Cuda(storage) => storage.as_cuda_slice::<u8>()?,
        _ => bail!("mxfp8 CUDA weight data must be a CUDA u8 tensor"),
    };
    let w_data_slice = w_data_slice.slice(w_data_layout.start_offset()..);

    let (w_scales_storage, w_scales_layout) = weight_scales.storage_and_layout();
    let w_scales_slice = match &*w_scales_storage {
        Storage::Cuda(storage) => storage.as_cuda_slice::<u8>()?,
        _ => bail!("mxfp8 CUDA weight scales must be a CUDA u8 tensor"),
    };
    let w_scales_slice = w_scales_slice.slice(w_scales_layout.start_offset()..);

    let out_elems = m
        .checked_mul(output_rows)
        .ok_or_else(|| candle_core::Error::Msg("mxfp8 CUDA output size overflow".into()))?;
    let output_buf = unsafe { dev.alloc::<f32>(out_elems) }?;

    let matmul_func = dev.get_or_load_custom_func("mxfp8_matmul_t_f32", MODULE_NAME, ptx::MXFP8)?;
    let m_i = to_i32(m, "m")?;
    let n_i = to_i32(output_rows, "n")?;
    let k_i = to_i32(cols, "k")?;
    let mut m_builder = matmul_func.builder();
    m_builder.arg(&lhs_data_buf);
    m_builder.arg(&lhs_scales_buf);
    m_builder.arg(&w_data_slice);
    m_builder.arg(&w_scales_slice);
    m_builder.arg(&output_buf);
    m_builder.arg(&m_i);
    m_builder.arg(&n_i);
    m_builder.arg(&k_i);
    unsafe {
        m_builder.launch(LaunchConfig {
            grid_dim: (
                to_u32(output_rows.div_ceil(WARPS_PER_BLOCK), "matmul_grid_x")?,
                to_u32(m, "matmul_grid_y")?,
                1,
            ),
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .w()?;

    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(output_buf, dev)),
        out_dims,
        BackpropOp::none(),
        false,
    ))
}
