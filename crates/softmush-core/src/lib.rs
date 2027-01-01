//! PyTorch-style N-D `Tensor` and full reverse-mode dynamic autograd engine in pure Rust.
//!
//! Zero external crate dependencies (depends only on `softmush-softmax`), `#![deny(unsafe_code)]`,
//! deterministic PRNG (`Rng`), exact `bfloat16` (`Bf16`/`Bf16Vec`), activation checkpointing
//! (`checkpoint`), and portable atomic `.smpt` checkpoint serialization (`StateDict`).
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod autograd;
pub mod bf16;
pub mod dataloader;
pub mod fp8;
pub mod gguf;
pub mod graph;
pub mod io;
mod ops_act;
mod ops_elem;
mod ops_linalg;
mod ops_loss;
mod ops_nn;
mod ops_reduce;
mod ops_shape;
pub mod rng;
pub mod safetensors;
pub mod shape;
mod tensor;

pub use autograd::{checkpoint, is_grad_enabled, no_grad, with_grad_enabled};
pub use bf16::{Bf16, Bf16Vec};
pub use dataloader::{
    DataLoader, DataLoaderState, Dataset, Sample, TensorDataset, TokenShardDataset,
};
pub use fp8::{Fp8E4M3, Fp8Vec, FP8_E4M3_MAX, FP8_E4M3_MIN_SUBNORMAL};
pub use gguf::{
    load_gguf, load_gguf_bytes, write_minimal_gguf_v3, GgufFile, GgufTensorInfo, GgufTensorType,
    GgufValue,
};
pub use graph::{
    ActivationKind, BinaryOp, ComputeGraph, FusedElementwiseKernel, FusedPlan, FusedScalarOp,
    FusedValueRef, FusionReport, GraphBuilder, IrNode, IrOp, NodeId, PlanStep,
};
pub use io::{load_state_dict, save_state_dict_atomic, StateDict};
pub use ops_linalg::{cpu_num_threads, set_cpu_num_threads};
pub use ops_nn::embedding;
pub use rng::Rng;
pub use safetensors::{
    load_safetensors, load_safetensors_bytes, save_safetensors_atomic, save_safetensors_bytes,
    SafeTensorsDType,
};
pub use tensor::Tensor;
