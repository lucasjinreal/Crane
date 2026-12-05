// SPDX-License-Identifier: MIT

//! Inkling 2 (`inkling2_loop`, thinkingmachines/Inkling-2-Mini) from GGUF.
//!
//! - [`attention`]: relative-position-bias attention with sinks, Q/K clipping
//!   and short convolutions on K, V and the output.
//! - [`spec`]: greedy speculative decoding with the drafter.
//! - [`serving`]: the serving unit (tokenizer, stop tokens, optional drafter).
//! - [`sconv`]: the causal short convolutions and their carried state.
//! - [`fused`]: SYCL kernels for the per-visit op chains (decode speed).
//! - [`config`]: hyperparameters from GGUF metadata and the loop's schedule.
//! - [`dspark`]: the checkpoint's `DSpark` drafter for speculative decoding.
//! - [`model`]: the text model (block residuals, looped core, output head).

pub mod attention;
pub mod config;
pub mod dspark;
pub mod fused;
pub mod model;
pub mod sconv;
pub mod serving;
pub mod spec;
