//! PyTorch-style `nn.Module` building blocks in pure, zero-external-dependency Rust
//! (`#![deny(unsafe_code)]`).
//!
//! # Standard Layers
//! - [`Module`] trait (`named_parameters`, `named_buffers`, deduplicated `parameters` /
//!   `num_parameters`, `state_dict`, `load_state_dict`, `zero_grad`)
//! - [`Linear`], [`Embedding`], [`LayerNorm`], [`RMSNorm`], [`Conv1d`], [`Dropout`], [`SwiGLU`],
//!   [`Mlp`]
//! - [`CausalMultiHeadAttention`], [`DenseGptBlock`], [`DenseGPT`]
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod gpt;
pub mod layers;
pub mod module;

#[cfg(test)]
mod tests;

pub use gpt::{CausalMultiHeadAttention, DenseGPT, DenseGptBlock};
pub use layers::{Conv1d, Dropout, Embedding, LayerNorm, Linear, Mlp, RMSNorm, SwiGLU};
pub use module::{Module, NamedParam, ParamList};
