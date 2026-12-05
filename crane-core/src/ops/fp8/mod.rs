// SPDX-License-Identifier: MIT

//! FP8 / MXFP8 operators (linear layer and CUDA kernel dispatch).

#![warn(clippy::pedantic)]

#[cfg(feature = "cuda")]
pub mod cuda;
pub mod linear;

pub use linear::Mxfp8Linear;
