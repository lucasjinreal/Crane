// SPDX-License-Identifier: MIT

//! CUDA execution backend for MXFP8 linear layers (`kernels/cuda/mxfp8.cu` +
//! native Blackwell `cuBLASLt` `CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::Arc;

use candle_core::cuda_backend::cudarc::driver::{
    CudaSlice, CudaStream, CudaView, DeviceRepr, LaunchConfig, PushKernelArg,
};
use candle_core::cuda_backend::{CudaDType, CudaDevice, WrapErr};
use candle_core::op::BackpropOp;
use candle_core::{CudaStorage, DType, Result, Storage, Tensor, bail};
use half::bf16;

use super::linear::swizzled_scales_len;
use crate::quantized::fp8::MXFP8_BLOCK_SIZE;

#[allow(dead_code)]
mod ptx {
    include!(concat!(env!("OUT_DIR"), "/crane_kernels_ptx.rs"));
}

const MODULE_NAME: &str = "crane_mxfp8";
const WARPS_PER_BLOCK: usize = 4;
const THREADS_PER_BLOCK: u32 = 128;
/// Maximum `K` width for the single-launch shared-memory `M = 1` decode kernel
/// (`32 + 16384*2 + 512 = 33312` bytes, safely under the 48 KiB default dynamic
/// smem limit on all CUDA architectures without `cuFuncSetAttribute`).
const MAX_DECODE_SMEM_K: usize = 16_384;
const DECODE_SMEM_HEADER_BYTES: usize = 32;

#[derive(Copy, Clone)]
struct DecodeGeometry {
    rows_per_block: usize,
    threads_per_block: u32,
    kernel_bf16_bf16: &'static str,
    kernel_bf16_f32: &'static str,
    kernel_f32_f32: &'static str,
}

const fn select_decode_geometry(output_rows: usize) -> DecodeGeometry {
    if output_rows <= 512 {
        DecodeGeometry {
            rows_per_block: 1,
            threads_per_block: 128,
            kernel_bf16_bf16: "mxfp8_decode_m1_w4r1_bf16_bf16",
            kernel_bf16_f32: "mxfp8_decode_m1_w4r1_bf16_f32",
            kernel_f32_f32: "mxfp8_decode_m1_w4r1_f32_f32",
        }
    } else if output_rows <= 3072 {
        DecodeGeometry {
            rows_per_block: 4,
            threads_per_block: 256,
            kernel_bf16_bf16: "mxfp8_decode_m1_w2r4_bf16_bf16",
            kernel_bf16_f32: "mxfp8_decode_m1_w2r4_bf16_f32",
            kernel_f32_f32: "mxfp8_decode_m1_w2r4_f32_f32",
        }
    } else {
        DecodeGeometry {
            rows_per_block: 8,
            threads_per_block: 256,
            kernel_bf16_bf16: "mxfp8_decode_m1_w1r8_bf16_bf16",
            kernel_bf16_f32: "mxfp8_decode_m1_w1r8_bf16_f32",
            kernel_f32_f32: "mxfp8_decode_m1_w1r8_f32_f32",
        }
    }
}

struct ActivationScratch {
    data: CudaSlice<u8>,
    scales: CudaSlice<u8>,
}

thread_local! {
    static SCRATCH: RefCell<HashMap<usize, ActivationScratch>> = RefCell::new(HashMap::new());
}

fn to_i32(val: usize, name: &str) -> Result<i32> {
    i32::try_from(val)
        .map_err(|_| candle_core::Error::Msg(format!("mxfp8 CUDA {name} ({val}) overflows i32")))
}

fn to_u32(val: usize, name: &str) -> Result<u32> {
    u32::try_from(val)
        .map_err(|_| candle_core::Error::Msg(format!("mxfp8 CUDA {name} ({val}) overflows u32")))
}

fn cuda_slice<'a, T: CudaDType>(storage: &'a Storage, name: &str) -> Result<&'a CudaSlice<T>> {
    match storage {
        Storage::Cuda(c) => c.as_cuda_slice::<T>(),
        _ => bail!("mxfp8 CUDA {name} must be on a CUDA device"),
    }
}

fn wrap_output<T: CudaDType>(buf: CudaSlice<T>, dev: CudaDevice, out_dims: Vec<usize>) -> Tensor {
    Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(buf, dev)),
        out_dims,
        BackpropOp::none(),
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_decode_m1_typed<InT, OutT>(
    dev: &CudaDevice,
    kernel_name: &str,
    geom: DecodeGeometry,
    input: &Tensor,
    weight_data: &Tensor,
    weight_scales: &Tensor,
    fused_bias: Option<&Tensor>,
    output_rows: usize,
    cols: usize,
    out_dims: Vec<usize>,
) -> Result<Tensor>
where
    InT: CudaDType + DeviceRepr,
    OutT: CudaDType + DeviceRepr,
{
    let (x_storage, x_layout) = input.storage_and_layout();
    let x_view = cuda_slice::<InT>(&x_storage, "input")?.slice(x_layout.start_offset()..);

    let (w_data_storage, w_data_layout) = weight_data.storage_and_layout();
    let w_data_view =
        cuda_slice::<u8>(&w_data_storage, "weight data")?.slice(w_data_layout.start_offset()..);

    let (w_scales_storage, w_scales_layout) = weight_scales.storage_and_layout();
    let w_scales_view = cuda_slice::<u8>(&w_scales_storage, "weight scales")?
        .slice(w_scales_layout.start_offset()..);

    let null_ptr = 0u64;
    let bias_guard = fused_bias.map(Tensor::storage_and_layout);
    let bias_view = match &bias_guard {
        Some((storage, layout)) => {
            Some(cuda_slice::<OutT>(storage, "bias")?.slice(layout.start_offset()..))
        },
        None => None,
    };

    let mut output_buf = unsafe { dev.alloc::<OutT>(output_rows) }?;
    let func = dev.get_or_load_custom_func(kernel_name, MODULE_NAME, ptx::MXFP8)?;
    let n_i = to_i32(output_rows, "n")?;
    let k_i = to_i32(cols, "k")?;
    let smem_bytes = to_u32(
        DECODE_SMEM_HEADER_BYTES + cols * 2 + cols / MXFP8_BLOCK_SIZE,
        "decode_smem",
    )?;

    let mut builder = func.builder();
    builder.arg(&x_view);
    builder.arg(&w_data_view);
    builder.arg(&w_scales_view);
    if let Some(ref bv) = bias_view {
        builder.arg(bv);
    } else {
        builder.arg(&null_ptr);
    }
    builder.arg(&mut output_buf);
    builder.arg(&n_i);
    builder.arg(&k_i);

    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (
                to_u32(output_rows.div_ceil(geom.rows_per_block), "decode_grid_x")?,
                1,
                1,
            ),
            block_dim: (geom.threads_per_block, 1, 1),
            shared_mem_bytes: smem_bytes,
        })
    }
    .w()?;

    Ok(wrap_output(output_buf, dev.clone(), out_dims))
}

fn launch_quantize_swizzled<InT: CudaDType + DeviceRepr>(
    dev: &CudaDevice,
    kernel_name: &str,
    input: &Tensor,
    lhs_data: &mut CudaSlice<u8>,
    lhs_scales: &mut CudaSlice<u8>,
    m: usize,
    k_blocks: usize,
) -> Result<()> {
    let total_blocks = m
        .checked_mul(k_blocks)
        .ok_or_else(|| candle_core::Error::Msg("mxfp8 CUDA block count overflow".into()))?;
    let _ = to_i32(total_blocks, "total_blocks")?;
    let m_i = to_i32(m, "m")?;
    let k_blocks_i = to_i32(k_blocks, "k_blocks")?;

    let (x_storage, x_layout) = input.storage_and_layout();
    let x_view = cuda_slice::<InT>(&x_storage, "input")?.slice(x_layout.start_offset()..);

    let func = dev.get_or_load_custom_func(kernel_name, MODULE_NAME, ptx::MXFP8)?;
    let mut builder = func.builder();
    builder.arg(&x_view);
    builder.arg(lhs_data);
    builder.arg(lhs_scales);
    builder.arg(&m_i);
    builder.arg(&k_blocks_i);

    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (
                to_u32(total_blocks.div_ceil(WARPS_PER_BLOCK), "quant_grid_x")?,
                1,
                1,
            ),
            block_dim: (THREADS_PER_BLOCK, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .w()?;
    Ok(())
}

fn quantize_into_scratch(
    dev: &CudaDevice,
    stream: &Arc<CudaStream>,
    input: &Tensor,
    scratch: &mut ActivationScratch,
    m: usize,
    cols: usize,
    scales_len: usize,
) -> Result<()> {
    let k_blocks = cols / MXFP8_BLOCK_SIZE;
    let num_elems = m
        .checked_mul(cols)
        .ok_or_else(|| candle_core::Error::Msg("mxfp8 CUDA activation size overflow".into()))?;
    if scratch.data.len() < num_elems {
        scratch.data = unsafe { dev.alloc::<u8>(num_elems) }?;
    }
    if scratch.scales.len() < scales_len {
        scratch.scales = unsafe { dev.alloc::<u8>(scales_len) }?;
    }
    if !m.is_multiple_of(128) || !k_blocks.is_multiple_of(4) {
        let mut scales_mut = scratch.scales.slice_mut(0..scales_len);
        stream.memset_zeros(&mut scales_mut).w()?;
    }

    if input.dtype() == DType::BF16 {
        launch_quantize_swizzled::<bf16>(
            dev,
            "mxfp8_quantize_swizzled_bf16",
            input,
            &mut scratch.data,
            &mut scratch.scales,
            m,
            k_blocks,
        )
    } else {
        launch_quantize_swizzled::<f32>(
            dev,
            "mxfp8_quantize_swizzled_f32",
            input,
            &mut scratch.data,
            &mut scratch.scales,
            m,
            k_blocks,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_matmul_t_swizzled<OutT: CudaDType + DeviceRepr>(
    dev: &CudaDevice,
    kernel_name: &str,
    lhs_data: &CudaSlice<u8>,
    lhs_scales: &CudaSlice<u8>,
    w_data_view: &CudaView<'_, u8>,
    w_scales_view: &CudaView<'_, u8>,
    bias_view: Option<&CudaView<'_, OutT>>,
    output_buf: &mut CudaSlice<OutT>,
    m: usize,
    output_rows: usize,
    cols: usize,
) -> Result<()> {
    if m > usize::from(u16::MAX) {
        bail!("mxfp8 CUDA fallback batch*seq ({m}) exceeds gridDim.y limit (65535)");
    }
    let null_ptr = 0u64;
    let m_i = to_i32(m, "m")?;
    let n_i = to_i32(output_rows, "n")?;
    let k_i = to_i32(cols, "k")?;

    let func = dev.get_or_load_custom_func(kernel_name, MODULE_NAME, ptx::MXFP8)?;
    let mut builder = func.builder();
    builder.arg(lhs_data);
    builder.arg(lhs_scales);
    builder.arg(w_data_view);
    builder.arg(w_scales_view);
    if let Some(bv) = bias_view {
        builder.arg(bv);
    } else {
        builder.arg(&null_ptr);
    }
    builder.arg(output_buf);
    builder.arg(&m_i);
    builder.arg(&n_i);
    builder.arg(&k_i);

    unsafe {
        builder.launch(LaunchConfig {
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
    Ok(())
}

#[cfg(has_cublaslt_mxfp8)]
mod cublaslt_mxfp8 {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::collections::hash_map::Entry;
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::sync::{Arc, OnceLock};

    use candle_core::cuda_backend::cudarc::{
        cublaslt::{result as lt, sys},
        driver::{
            CudaSlice, CudaStream, CudaView, DevicePtr, DevicePtrMut, DeviceRepr,
            sys::CUdevice_attribute_enum as Attr,
        },
    };
    use candle_core::{Error, Result};

    const WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
    const CUBLAS_OP_N: i32 = 0;
    const CUBLAS_OP_T: i32 = 1;

    fn debug_enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var_os("CRANE_FP8_DEBUG").is_some())
    }

    struct Resource<T: Copy>(T, unsafe fn(T) -> std::result::Result<(), lt::CublasError>);

    impl<T: Copy> Drop for Resource<T> {
        fn drop(&mut self) {
            unsafe {
                let _ = (self.1)(self.0);
            }
        }
    }

    fn own<T: Copy>(
        value: std::result::Result<T, lt::CublasError>,
        free: unsafe fn(T) -> std::result::Result<(), lt::CublasError>,
    ) -> Result<Resource<T>> {
        Ok(Resource(value.map_err(Error::wrap)?, free))
    }

    unsafe fn set_attr<T>(
        desc: sys::cublasLtMatmulDesc_t,
        key: sys::cublasLtMatmulDescAttributes_t,
        value: &T,
    ) -> Result<()> {
        unsafe {
            lt::set_matmul_desc_attribute(
                desc,
                key,
                std::ptr::from_ref(value).cast(),
                size_of::<T>(),
            )
        }
        .map_err(Error::wrap)
    }

    unsafe fn set_pref<T>(
        pref: sys::cublasLtMatmulPreference_t,
        key: sys::cublasLtMatmulPreferenceAttributes_t,
        value: &T,
    ) -> Result<()> {
        unsafe {
            lt::set_matmul_pref_attribute(
                pref,
                key,
                std::ptr::from_ref(value).cast(),
                size_of::<T>(),
            )
        }
        .map_err(Error::wrap)
    }

    /// `(m, n, k, out_is_bf16, has_bias)`
    type PlanKey = (usize, usize, usize, bool, bool);

    struct Plan {
        desc: Resource<sys::cublasLtMatmulDesc_t>,
        a_layout: Resource<sys::cublasLtMatrixLayout_t>,
        b_layout: Resource<sys::cublasLtMatrixLayout_t>,
        d_layout: Resource<sys::cublasLtMatrixLayout_t>,
        algo: sys::cublasLtMatmulAlgo_t,
    }

    // Drop order is declaration order: plans -> workspace -> handle.
    struct StreamContext {
        plans: HashMap<PlanKey, Option<Plan>>,
        workspace: CudaSlice<u8>,
        handle: Resource<sys::cublasLtHandle_t>,
    }

    thread_local! {
        static BLACKWELL_CACHE: RefCell<HashMap<usize, bool>> = RefCell::new(HashMap::new());
        static LT_CONTEXTS: RefCell<HashMap<usize, StreamContext>> = RefCell::new(HashMap::new());
    }

    fn is_blackwell(stream: &Arc<CudaStream>, key: usize) -> bool {
        BLACKWELL_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            *cache.entry(key).or_insert_with(|| {
                stream
                    .context()
                    .attribute(Attr::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
                    .is_ok_and(|major| major >= 10)
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_plan(
        handle: sys::cublasLtHandle_t,
        m: usize,
        n: usize,
        k: usize,
        out_is_bf16: bool,
        has_bias: bool,
        weight_scale_raw: *const c_void,
        act_scale_raw: *const c_void,
        bias_raw: *const c_void,
    ) -> Result<Option<Plan>> {
        use sys::cublasLtMatmulDescAttributes_t as A;
        use sys::cublasLtMatmulMatrixScale_t as S;
        use sys::cublasLtMatmulPreferenceAttributes_t as P;

        let batch_rows = u64::try_from(m)
            .map_err(|_| Error::Msg(format!("mxfp8 cuBLASLt m ({m}) overflows u64")))?;
        let out_cols = u64::try_from(n)
            .map_err(|_| Error::Msg(format!("mxfp8 cuBLASLt n ({n}) overflows u64")))?;
        let inner_k = u64::try_from(k)
            .map_err(|_| Error::Msg(format!("mxfp8 cuBLASLt k ({k}) overflows u64")))?;
        let ld_out = i64::try_from(n)
            .map_err(|_| Error::Msg(format!("mxfp8 cuBLASLt n ({n}) overflows i64")))?;
        let ld_inner = i64::try_from(k)
            .map_err(|_| Error::Msg(format!("mxfp8 cuBLASLt k ({k}) overflows i64")))?;

        let out_ty = if out_is_bf16 {
            sys::cudaDataType_t::CUDA_R_16BF
        } else {
            sys::cudaDataType_t::CUDA_R_32F
        };

        let desc = own(
            lt::create_matmul_desc(
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                sys::cudaDataType_t::CUDA_R_32F,
            ),
            lt::destroy_matmul_desc,
        )?;
        let a_layout = own(
            lt::create_matrix_layout(
                sys::cudaDataType_t::CUDA_R_8F_E4M3,
                inner_k,
                out_cols,
                ld_inner,
            ),
            lt::destroy_matrix_layout,
        )?;
        let b_layout = own(
            lt::create_matrix_layout(
                sys::cudaDataType_t::CUDA_R_8F_E4M3,
                inner_k,
                batch_rows,
                ld_inner,
            ),
            lt::destroy_matrix_layout,
        )?;
        let d_layout = own(
            lt::create_matrix_layout(out_ty, out_cols, batch_rows, ld_out),
            lt::destroy_matrix_layout,
        )?;
        let pref = own(lt::create_matmul_pref(), lt::destroy_matmul_pref)?;

        let scale_mode = S::CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        let heuristic = unsafe {
            set_attr(desc.0, A::CUBLASLT_MATMUL_DESC_TRANSA, &CUBLAS_OP_T)?;
            set_attr(desc.0, A::CUBLASLT_MATMUL_DESC_TRANSB, &CUBLAS_OP_N)?;
            set_attr(desc.0, A::CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode)?;
            set_attr(desc.0, A::CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode)?;
            set_attr(
                desc.0,
                A::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                &weight_scale_raw,
            )?;
            set_attr(
                desc.0,
                A::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                &act_scale_raw,
            )?;
            if has_bias {
                set_attr(
                    desc.0,
                    A::CUBLASLT_MATMUL_DESC_EPILOGUE,
                    &sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS,
                )?;
                set_attr(desc.0, A::CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_raw)?;
            }
            set_pref(
                pref.0,
                P::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &WORKSPACE_BYTES,
            )?;
            lt::get_matmul_algo_heuristic(
                handle, desc.0, a_layout.0, b_layout.0, d_layout.0, d_layout.0, pref.0,
            )
        };

        match heuristic {
            Ok(h) => {
                if debug_enabled() {
                    eprintln!(
                        "[mxfp8] cuBLASLt SM120 plan cached: M={m} N={n} K={k} bf16={out_is_bf16} bias={has_bias}"
                    );
                }
                Ok(Some(Plan {
                    desc,
                    a_layout,
                    b_layout,
                    d_layout,
                    algo: h.algo,
                }))
            },
            Err(err) => {
                if debug_enabled() {
                    eprintln!(
                        "[mxfp8] cuBLASLt heuristic unsupported (M={m} N={n} K={k} bf16={out_is_bf16} bias={has_bias}): {err:?}"
                    );
                }
                Ok(None)
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_matmul<OutT: DeviceRepr>(
        stream: &Arc<CudaStream>,
        w_data: &CudaView<'_, u8>,
        w_scales: &CudaView<'_, u8>,
        x_data: &CudaSlice<u8>,
        x_scales: &CudaSlice<u8>,
        bias: Option<&CudaView<'_, OutT>>,
        out: &mut CudaSlice<OutT>,
        m: usize,
        n: usize,
        k: usize,
        out_is_bf16: bool,
    ) -> Result<bool> {
        use sys::cublasLtMatmulDescAttributes_t as A;

        let stream_key = Arc::as_ptr(stream).addr();
        if !is_blackwell(stream, stream_key) {
            return Ok(false);
        }

        let (weight_dev_ptr, _weight_guard) = w_data.device_ptr(stream);
        let (weight_scale_dev_ptr, _weight_scale_guard) = w_scales.device_ptr(stream);
        let (act_dev_ptr, _act_guard) = x_data.device_ptr(stream);
        let (act_scale_dev_ptr, _act_scale_guard) = x_scales.device_ptr(stream);
        let (out_dev_ptr, _out_guard) = out.device_ptr_mut(stream);
        let bias_locked = bias.map(|b| b.device_ptr(stream));
        let bias_dev_ptr = bias_locked.as_ref().map_or(0u64, |(p, _)| *p);

        // cuBLASLt FP8 / VEC32_UE8M0 requires 16-byte pointer alignment.
        if (weight_dev_ptr
            | weight_scale_dev_ptr
            | act_dev_ptr
            | act_scale_dev_ptr
            | out_dev_ptr
            | bias_dev_ptr)
            & 15
            != 0
        {
            return Ok(false);
        }

        let has_bias = bias.is_some();
        let plan_key: PlanKey = (m, n, k, out_is_bf16, has_bias);
        let weight_scale_raw = weight_scale_dev_ptr as *const c_void;
        let act_scale_raw = act_scale_dev_ptr as *const c_void;
        let bias_raw = bias_dev_ptr as *const c_void;

        LT_CONTEXTS.with(|contexts| -> Result<bool> {
            let mut contexts = contexts.borrow_mut();
            let ctx = match contexts.entry(stream_key) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let handle = own(lt::create_handle(), lt::destroy_handle)?;
                    let workspace =
                        unsafe { stream.alloc::<u8>(WORKSPACE_BYTES) }.map_err(Error::wrap)?;
                    entry.insert(StreamContext {
                        plans: HashMap::new(),
                        workspace,
                        handle,
                    })
                },
            };

            if let Entry::Vacant(entry) = ctx.plans.entry(plan_key) {
                let plan = build_plan(
                    ctx.handle.0,
                    m,
                    n,
                    k,
                    out_is_bf16,
                    has_bias,
                    weight_scale_raw,
                    act_scale_raw,
                    bias_raw,
                )?;
                entry.insert(plan);
            }

            let Some(plan) = ctx.plans.get(&plan_key).and_then(Option::as_ref) else {
                return Ok(false);
            };

            let (scratch_ptr, _sg) = ctx.workspace.device_ptr_mut(stream);
            let alpha = 1.0f32;
            let beta = 0.0f32;
            unsafe {
                set_attr(
                    plan.desc.0,
                    A::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                    &weight_scale_raw,
                )?;
                set_attr(
                    plan.desc.0,
                    A::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                    &act_scale_raw,
                )?;
                if has_bias {
                    set_attr(plan.desc.0, A::CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_raw)?;
                }
                lt::matmul(
                    ctx.handle.0,
                    plan.desc.0,
                    std::ptr::from_ref(&alpha).cast(),
                    std::ptr::from_ref(&beta).cast(),
                    weight_dev_ptr as *const c_void,
                    plan.a_layout.0,
                    act_dev_ptr as *const c_void,
                    plan.b_layout.0,
                    out_dev_ptr as *const c_void,
                    plan.d_layout.0,
                    out_dev_ptr as *mut c_void,
                    plan.d_layout.0,
                    std::ptr::from_ref(&plan.algo),
                    scratch_ptr as *mut c_void,
                    WORKSPACE_BYTES,
                    stream.cu_stream().cast(),
                )
                .map_err(Error::wrap)?;
            }
            Ok(true)
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn run_prefill_typed<OutT: CudaDType + DeviceRepr>(
    dev: &CudaDevice,
    stream: &Arc<CudaStream>,
    input: &Tensor,
    weight_data: &Tensor,
    weight_scales: &Tensor,
    fused_bias: Option<&Tensor>,
    m: usize,
    output_rows: usize,
    cols: usize,
    out_is_bf16: bool,
    out_dims: Vec<usize>,
) -> Result<(Tensor, bool)> {
    let k_blocks = cols / MXFP8_BLOCK_SIZE;
    let num_elems = m
        .checked_mul(cols)
        .ok_or_else(|| candle_core::Error::Msg("mxfp8 CUDA activation size overflow".into()))?;
    let scales_len = swizzled_scales_len(m, k_blocks);
    let out_elems = m
        .checked_mul(output_rows)
        .ok_or_else(|| candle_core::Error::Msg("mxfp8 CUDA output size overflow".into()))?;

    let (w_data_storage, w_data_layout) = weight_data.storage_and_layout();
    let w_data_view =
        cuda_slice::<u8>(&w_data_storage, "weight data")?.slice(w_data_layout.start_offset()..);

    let (w_scales_storage, w_scales_layout) = weight_scales.storage_and_layout();
    let w_scales_view = cuda_slice::<u8>(&w_scales_storage, "weight scales")?
        .slice(w_scales_layout.start_offset()..);

    let bias_guard = fused_bias.map(Tensor::storage_and_layout);
    let bias_view = match &bias_guard {
        Some((storage, layout)) => {
            Some(cuda_slice::<OutT>(storage, "bias")?.slice(layout.start_offset()..))
        },
        None => None,
    };

    let mut output_buf = unsafe { dev.alloc::<OutT>(out_elems) }?;
    let stream_key = Arc::as_ptr(stream).addr();

    let bias_fused = SCRATCH.with(|scratch_map| -> Result<bool> {
        let mut scratch_map = scratch_map.borrow_mut();
        let scratch = match scratch_map.entry(stream_key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let data = unsafe { dev.alloc::<u8>(num_elems) }?;
                let scales = unsafe { dev.alloc::<u8>(scales_len) }?;
                entry.insert(ActivationScratch { data, scales })
            },
        };
        quantize_into_scratch(dev, stream, input, scratch, m, cols, scales_len)?;

        // Try native Blackwell cuBLASLt VEC32_UE8M0 Tensor Core GEMM first.
        #[cfg(has_cublaslt_mxfp8)]
        {
            if out_is_bf16
                && bias_view.is_some()
                && cublaslt_mxfp8::try_matmul(
                    stream,
                    &w_data_view,
                    &w_scales_view,
                    &scratch.data,
                    &scratch.scales,
                    bias_view.as_ref(),
                    &mut output_buf,
                    m,
                    output_rows,
                    cols,
                    out_is_bf16,
                )?
            {
                return Ok(true);
            }
            if cublaslt_mxfp8::try_matmul(
                stream,
                &w_data_view,
                &w_scales_view,
                &scratch.data,
                &scratch.scales,
                None,
                &mut output_buf,
                m,
                output_rows,
                cols,
                out_is_bf16,
            )? {
                return Ok(false);
            }
        }

        // Portable uint4-vectorized fallback (also fuses matching bias).
        let fallback_kernel = if out_is_bf16 {
            "mxfp8_matmul_t_swizzled_bf16"
        } else {
            "mxfp8_matmul_t_swizzled_f32"
        };
        launch_matmul_t_swizzled(
            dev,
            fallback_kernel,
            &scratch.data,
            &scratch.scales,
            &w_data_view,
            &w_scales_view,
            bias_view.as_ref(),
            &mut output_buf,
            m,
            output_rows,
            cols,
        )?;
        Ok(bias_view.is_some())
    })?;

    Ok((wrap_output(output_buf, dev.clone(), out_dims), bias_fused))
}

#[allow(clippy::too_many_arguments)]
fn try_launch_decode_m1(
    dev: &CudaDevice,
    input: &Tensor,
    weight_data: &Tensor,
    weight_scales: &Tensor,
    fused_bias: Option<&Tensor>,
    output_rows: usize,
    cols: usize,
    out_dtype: DType,
    out_dims: &[usize],
) -> Result<Option<Tensor>> {
    let geom = select_decode_geometry(output_rows);
    match (input.dtype(), out_dtype) {
        (DType::BF16, DType::BF16) => Ok(Some(launch_decode_m1_typed::<bf16, bf16>(
            dev,
            geom.kernel_bf16_bf16,
            geom,
            input,
            weight_data,
            weight_scales,
            fused_bias,
            output_rows,
            cols,
            out_dims.to_vec(),
        )?)),
        (DType::BF16, DType::F32) => Ok(Some(launch_decode_m1_typed::<bf16, f32>(
            dev,
            geom.kernel_bf16_f32,
            geom,
            input,
            weight_data,
            weight_scales,
            fused_bias,
            output_rows,
            cols,
            out_dims.to_vec(),
        )?)),
        (DType::F32, DType::F32) => Ok(Some(launch_decode_m1_typed::<f32, f32>(
            dev,
            geom.kernel_f32_f32,
            geom,
            input,
            weight_data,
            weight_scales,
            fused_bias,
            output_rows,
            cols,
            out_dims.to_vec(),
        )?)),
        _ => Ok(None),
    }
}

/// Quantizes `input` (`[..., cols]`, CUDA `BF16`/`F32`/`F16`) to MXFP8 in VRAM
/// and computes `Y = X_q @ W_q^T (+ bias)` in `out_dtype` (`BF16` or `F32`)
/// using GPU-resident `(weight_data, weight_scales)` `U8` tensors (with
/// `weight_scales` packed in Blackwell `128x4` swizzled layout).
///
/// Dispatches `M = 1` decode to the single-launch shared-memory `uint4` kernel
/// and multi-row prefill to native Blackwell `cuBLASLt` `VEC32_UE8M0` Tensor
/// Cores (automatically falling back to the `uint4` kernel on older GPUs or
/// unsupported shapes).
///
/// # Errors
///
/// Returns an error if `out_dtype` is not `BF16` or `F32`, if tensors are not
/// on CUDA with compatible shapes, if launch dimensions overflow CUDA limits,
/// or if kernel / `cuBLASLt` execution fails.
pub fn linear(
    input: &Tensor,
    weight_data: &Tensor,
    weight_scales: &Tensor,
    bias: Option<&Tensor>,
    output_rows: usize,
    cols: usize,
    out_dtype: DType,
) -> Result<Tensor> {
    if !matches!(out_dtype, DType::BF16 | DType::F32) {
        bail!("mxfp8 CUDA linear only outputs BF16 or F32, got {out_dtype:?}");
    }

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
        return Tensor::zeros(out_dims, out_dtype, input.device());
    }

    let input = match input.dtype() {
        DType::BF16 | DType::F32 => input.contiguous()?,
        _ => input.to_dtype(DType::F32)?.contiguous()?,
    };
    let weight_data = weight_data.contiguous()?;
    let weight_scales = weight_scales.contiguous()?;
    let bias = bias.map(Tensor::contiguous).transpose()?;
    let fused_bias = bias.as_ref().filter(|b| b.dtype() == out_dtype);

    let dev = input.device().as_cuda_device()?.clone();
    let stream = dev.cuda_stream();

    // Fast path 1: single-launch fused M=1 decode (zero scratch allocation).
    if m == 1
        && cols <= MAX_DECODE_SMEM_K
        && let Some(out) = try_launch_decode_m1(
            &dev,
            &input,
            &weight_data,
            &weight_scales,
            fused_bias,
            output_rows,
            cols,
            out_dtype,
            &out_dims,
        )?
    {
        return match (&bias, fused_bias) {
            (Some(b), None) => out.broadcast_add(&b.to_dtype(out_dtype)?),
            _ => Ok(out),
        };
    }

    // Fast path 2: multi-row prefill via cuBLASLt SM120 Tensor Cores (or uint4 fallback).
    let (out, bias_fused) = if out_dtype == DType::BF16 {
        run_prefill_typed::<bf16>(
            &dev,
            &stream,
            &input,
            &weight_data,
            &weight_scales,
            fused_bias,
            m,
            output_rows,
            cols,
            true,
            out_dims,
        )?
    } else {
        run_prefill_typed::<f32>(
            &dev,
            &stream,
            &input,
            &weight_data,
            &weight_scales,
            fused_bias,
            m,
            output_rows,
            cols,
            false,
            out_dims,
        )?
    };

    match (&bias, bias_fused) {
        (Some(b), false) => out.broadcast_add(&b.to_dtype(out_dtype)?),
        _ => Ok(out),
    }
}

/// Quantizes a 2D `[rows, cols]` CUDA weight tensor (`BF16`/`F32`/`F16`)
/// directly in VRAM into `(data, swizzled_scales)` `U8` tensors without
/// round-tripping through host memory.
///
/// # Errors
///
/// Returns an error if `weight` is not a 2D CUDA tensor, if `cols` is not a
/// multiple of 32, or if allocation / kernel launch fails.
pub fn quantize_weight(weight: &Tensor) -> Result<(Tensor, Tensor)> {
    let (rows, cols) = weight.dims2()?;
    if !cols.is_multiple_of(MXFP8_BLOCK_SIZE) {
        bail!("mxfp8 CUDA weight cols ({cols}) must be a multiple of {MXFP8_BLOCK_SIZE}");
    }
    let k_blocks = cols / MXFP8_BLOCK_SIZE;
    let scales_len = swizzled_scales_len(rows, k_blocks);
    if rows == 0 || cols == 0 {
        return Ok((
            Tensor::zeros((rows, cols), DType::U8, weight.device())?,
            Tensor::zeros(scales_len, DType::U8, weight.device())?,
        ));
    }

    let num_elems = rows
        .checked_mul(cols)
        .ok_or_else(|| candle_core::Error::Msg("mxfp8 CUDA weight size overflow".into()))?;
    let weight = match weight.dtype() {
        DType::BF16 | DType::F32 => weight.contiguous()?,
        _ => weight.to_dtype(DType::F32)?.contiguous()?,
    };
    let dev = weight.device().as_cuda_device()?.clone();
    let stream = dev.cuda_stream();

    let mut data_buf = unsafe { dev.alloc::<u8>(num_elems) }?;
    let mut scales_buf = unsafe { dev.alloc::<u8>(scales_len) }?;
    if !rows.is_multiple_of(128) || !k_blocks.is_multiple_of(4) {
        stream.memset_zeros(&mut scales_buf).w()?;
    }

    if weight.dtype() == DType::BF16 {
        launch_quantize_swizzled::<bf16>(
            &dev,
            "mxfp8_quantize_swizzled_bf16",
            &weight,
            &mut data_buf,
            &mut scales_buf,
            rows,
            k_blocks,
        )?;
    } else {
        launch_quantize_swizzled::<f32>(
            &dev,
            "mxfp8_quantize_swizzled_f32",
            &weight,
            &mut data_buf,
            &mut scales_buf,
            rows,
            k_blocks,
        )?;
    }

    Ok((
        wrap_output(data_buf, dev.clone(), vec![rows, cols]),
        wrap_output(scales_buf, dev, vec![scales_len]),
    ))
}
