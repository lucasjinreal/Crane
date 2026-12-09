// Casts narrowed in this module (image/audio pixel and sample dimensions,
// profiling nanosecond counters) are bounded by realistic media sizes or by
// u64's own huge range, never by untrusted runtime input.
#![allow(clippy::cast_possible_truncation)]
// Profiling nanosecond counters narrowed to f64 here stay far below f64's
// exact-integer range (2^53 ns, ~104 days).
#![allow(clippy::cast_precision_loss)]

pub mod cast_var_builder;
pub mod float_cast;
pub mod image_utils;
pub mod prof;
pub mod quantized_var_builder;
pub mod sycl_env;
pub mod token_output_stream;
pub mod tokenizer_utils;
pub mod utils;

use anyhow::Result;
use candle_core::{
    Device,
    utils::{cuda_is_available as candle_cuda_is_available, metal_is_available},
};

/// # Errors
///
/// Returns an error if initializing the selected CUDA, Metal, or SYCL device
/// fails.
pub fn select_device(force_cpu: bool) -> Result<Device> {
    if force_cpu {
        Ok(Device::Cpu)
    } else if cuda_is_available() {
        Ok(Device::new_cuda(0)?)
    } else if metal_is_available() {
        Ok(Device::new_metal(0)?)
    } else {
        // Intel oneAPI / SYCL (proof-of-concept). Only reachable when built
        // `--features sycl` against the candle fork that provides the backend.
        #[cfg(feature = "sycl")]
        if candle_core::utils::sycl_is_available() {
            return Ok(Device::new_sycl(0)?);
        }
        Ok(Device::Cpu)
    }
}

pub fn cuda_is_available() -> bool {
    candle_cuda_is_available()
}

/// Whether `device` is a CUDA device that can compute in BF16: compute
/// capability >= 8.0. candle builds its BF16 kernels only for sm_80+, so on
/// older GPUs (e.g. V100, sm_70) every BF16 op fails to load; use F16 there.
#[must_use]
pub fn cuda_has_bf16(device: &Device) -> bool {
    #[cfg(feature = "cuda")]
    {
        use candle_core::cuda_backend::cudarc::driver::sys::CUdevice_attribute_enum as Attr;
        device.as_cuda_device().is_ok_and(|dev| {
            dev.cuda_stream()
                .context()
                .attribute(Attr::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
                .is_ok_and(|major| major >= 8)
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = device;
        false
    }
}

/// Adds ROCm/HIP and SYCL device detection to `Device`.
pub trait DeviceExt {
    /// Returns `true` if this device is a ROCm/HIP device.
    fn is_rocm(&self) -> bool;
    /// Returns `true` if this device is an Intel oneAPI/SYCL device.
    fn is_sycl(&self) -> bool;
}

impl DeviceExt for Device {
    fn is_rocm(&self) -> bool {
        false
    }

    fn is_sycl(&self) -> bool {
        false
    }
}
