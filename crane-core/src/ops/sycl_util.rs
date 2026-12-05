// SPDX-License-Identifier: MIT

//! Plumbing shared by Crane's own SYCL kernels (`kernels/sycl/*.cpp`, built
//! into `libcrane_gdn_sycl.so`): device pointers of candle tensors and
//! outputs allocated on candle's queue, so the kernels order with candle's
//! ops on the same in-order queue.

use std::ffi::c_void;

use candle_core::op::BackpropOp;
use candle_core::{DType, Result, Shape, Storage, SyclStorage, Tensor};

/// `n` as the kernels' `int`.
///
/// # Errors
///
/// Returns an error if `n` does not fit.
pub fn int(n: usize) -> Result<i32> {
    i32::try_from(n).map_err(|_| candle_core::Error::Msg(format!("{n} exceeds i32")))
}

/// Device pointer to the first element of `t` (its layout's start offset
/// applied; strides are the caller's business).
///
/// # Errors
///
/// Returns an error if `t` is not on a SYCL device.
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
        _ => candle_core::bail!("SYCL kernel: expected a sycl tensor"),
    }
}

/// An output of a kernel launch: a fresh buffer of `shape` and `dtype`.
pub struct Output {
    buf: candle_core::sycl_backend::k::DeviceBuffer,
    shape: Shape,
    dtype: DType,
}

impl Output {
    /// Allocate on `like`'s device.
    ///
    /// # Errors
    ///
    /// Returns an error if `like` is not on a SYCL device or allocation fails.
    pub fn new(like: &Tensor, shape: impl Into<Shape>, dtype: DType) -> Result<Self> {
        let shape = shape.into();
        let dev = like.device().as_sycl_device()?;
        let buf = dev.alloc_bytes(shape.elem_count() * dtype.size_in_bytes())?;
        Ok(Self { buf, shape, dtype })
    }

    #[must_use]
    pub fn ptr(&self) -> *mut c_void {
        self.buf.as_mut_ptr()
    }

    /// The written buffer as a tensor on `like`'s device.
    ///
    /// # Errors
    ///
    /// Returns an error if `like` is not on a SYCL device.
    pub fn into_tensor(self, like: &Tensor) -> Result<Tensor> {
        let dev = like.device().as_sycl_device()?;
        let n = self.shape.elem_count();
        Ok(Tensor::from_storage(
            Storage::Sycl(SyclStorage::from_buffer(dev, self.buf, self.dtype, n)),
            self.shape,
            BackpropOp::none(),
            false,
        ))
    }
}

/// The queue of `like`'s device, as the kernels take it.
///
/// # Errors
///
/// Returns an error if `like` is not on a SYCL device.
pub fn queue(like: &Tensor) -> Result<*mut c_void> {
    Ok(like.device().as_sycl_device()?.queue().native_ptr())
}

/// Turn a kernel's status code into a `Result`.
///
/// # Errors
///
/// Returns an error naming `what` if `status` is non-zero.
pub fn check(what: &str, status: i32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        candle_core::bail!("{what}: SYCL kernel failed (status {status})")
    }
}

/// Allocate an output like `like` with `shape` and run `kernel(queue, out)`
/// into it.
///
/// # Errors
///
/// Returns an error if allocation or the kernel fails.
pub fn launch(
    like: &Tensor,
    shape: Shape,
    kernel: impl FnOnce(*mut c_void, *mut c_void) -> Result<i32>,
) -> Result<Tensor> {
    let out = Output::new(like, shape, like.dtype())?;
    check("crane", kernel(queue(like)?, out.ptr())?)?;
    out.into_tensor(like)
}
