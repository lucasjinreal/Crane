//! Gated Delta Net (GDN) implementation for hybrid attention models.
//!
//! Used by Qwen 3.5 (and other hybrid Mamba/Transformer architectures) for the
//! `linear_attention` layers that interleave with standard `full_attention`
//! layers.
//!
//! # Algorithm
//!
//! Given per-timestep Q, K, V, g (decay), β (write strength), and a learned
//! negative-exponent `A_log` used to derive per-head decay, the recurrence is:
//!
//! ```text
//! S = S * exp(g)                  // decay state by head-dependent factor
//! kv_mem = sum(S * k, d_state)    // retrieve current memory at this k
//! delta = (v - kv_mem) * beta     // delta-rule residual
//! S = S + outer(k, delta)         // write update
//! y = sum(S * q, d_state)         // output via q-projection of state
//! ```
//!
//! State shape: `[batch, num_v_heads, head_k_dim, head_v_dim]`, kept in f32
//! regardless of model dtype (`mamba_ssm_dtype: float32` in the HF config).
//!
//! The QKV input also passes through a causal `Conv1D` with kernel width 4
//! (`linear_conv_kernel_dim`) before the recurrence; the conv state is
//! maintained alongside the recurrent state for decode-step inference.
//!
//! # Origin
//!
//! Algorithm ported from [mistral.rs](https://github.com/EricLBuehler/mistral.rs)
//! (MIT licensed). Original `GatedDeltaNet` / `gdn` module:
//! `mistralrs-core/src/gdn/{config,cache,projection,norm,layer}.rs` and
//! `mistralrs-core/src/cuda/gdn.cu`. Crane's implementation drops the
//! `mistralrs_quant` / `DeviceMapper` / tensor-parallel abstractions and uses
//! plain `candle_nn::Linear` with single-device state.
//!
//! See also the [Gated Delta Net paper](https://arxiv.org/abs/2412.06464)
//! (Yang et al., 2024) for the original formulation.

#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

mod backend;
mod cache;
mod chunked;
#[cfg(feature = "cuda")]
pub mod chunked_fla;
mod config;
mod conv;
#[cfg(feature = "cuda")]
mod cuda_backend;
#[cfg(feature = "cuda")]
pub mod gdn_fused;
mod layer;
#[cfg(all(feature = "metal", not(feature = "cuda")))]
mod metal_backend;
mod norm;
mod projection;
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
mod rocm_backend;
#[cfg(all(feature = "sycl", not(feature = "cuda"), not(feature = "rocm")))]
mod sycl_backend;

pub use backend::{
    GdnGateConsts, apply_recurrence, compute_beta_g, gated_delta_rule_recurrence, l2_alpha,
    l2_norm, l2_norm_fused, softplus,
};
pub use cache::GdnLayerCache;
pub use config::{GdnConfig, GdnDims, VHeadOrder, defaults};
pub use conv::causal_conv1d;
#[cfg(feature = "cuda")]
pub use cuda_backend::gdn_recurrence_cuda;
pub use layer::GatedDeltaNet;
#[cfg(all(feature = "metal", not(feature = "cuda")))]
pub use metal_backend::{gdn_chunk_tri_inverse_metal, gdn_recurrence_metal};
pub use norm::{GateActivation, RmsNormGated};
pub use projection::{GdnInputProjection, GdnInputProjectionKind, GdnPart, GdnProjection};
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
pub use rocm_backend::gdn_recurrence_rocm;
#[cfg(all(feature = "sycl", not(feature = "cuda"), not(feature = "rocm")))]
pub(crate) use sycl_backend::sycl_ptr;
#[cfg(all(feature = "sycl", not(feature = "cuda"), not(feature = "rocm")))]
pub use sycl_backend::{gdn_fused_sycl, gdn_recurrence_sycl};
