// SPDX-License-Identifier: MIT

//! OCP FP8 (`E4M3`) and Microscaling FP8 (`MXFP8`) data formats and CPU
//! reference quantization/dequantization.

#![warn(clippy::pedantic)]

pub mod e4m3;
pub mod e8m0;
pub mod linear;
pub mod mxfp8;

pub use e4m3::Fp8E4M3;
pub use e8m0::E8M0;
pub use linear::Mxfp8Linear;
pub use mxfp8::{MXFP8_BLOCK_SIZE, Mxfp8Matrix};
