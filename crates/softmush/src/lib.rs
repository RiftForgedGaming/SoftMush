//! **SoftMush**: Pure-Rust, zero-dependency PyTorch-style dynamic autograd engine.
//!
//! # Re-exported Subsystems
//! - [`softmax`]: Deterministic pairwise-summed softmax, log-softmax, and backward passes
//!   (100% `rust-softmax` lineage).
//! - [`core`]: N-D `Tensor`, reverse-mode dynamic autograd, `Rng`, `Bf16`/`Bf16Vec`, `Fp8E4M3`,
//!   `no_grad`, activation `checkpoint`, atomic `.smpt` `StateDict`, native HuggingFace
//!   `safetensors` and `GGUF` readers/writers, and cache-blocked multi-threaded CPU GEMM controls.
//! - [`nn`]: `Module` trait and standard layers (`Linear`, `Embedding`, `LayerNorm`, `RMSNorm`,
//!   `Conv1d`, `SwiGLU`, `CausalMultiHeadAttention`, `DenseGPT`).
//! - [`optim`]: `Optimizer`, `Sgd`, `AdamW`, `LionOpt`, `FactoredRMSOpt`, LR schedule and
//!   gradient clipping.
//! - [`gpu`]: Unified zero-dependency GPU runtime (`Device`, `ComputeBackend`, `CpuBackend`,
//!   `CudaBackend`, `CudaContext`, `VramPool`, `PooledGpuBuf`, `GpuTensor`, `CudaGraph`,
//!   `GpuTape`, `VulkanBackend`, `AutoBackend`, `BackendHandle`, and WGSL/GLSL/OpenCL shader
//!   registries).
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub use softmush_core as core;
pub use softmush_gpu as gpu;
pub use softmush_nn as nn;
pub use softmush_optim as optim;
pub use softmush_softmax as softmax;

/// Convenient re-exports of the most frequently used SoftMush types and functions.
pub mod prelude {
    pub use softmush_core::{
        checkpoint, cpu_num_threads, embedding, is_grad_enabled, load_gguf, load_gguf_bytes,
        load_safetensors, load_safetensors_bytes, load_state_dict, no_grad,
        save_safetensors_atomic, save_safetensors_bytes, save_state_dict_atomic,
        set_cpu_num_threads, with_grad_enabled, Bf16, Bf16Vec, ComputeGraph, DataLoader,
        DataLoaderState, Dataset, Fp8E4M3, Fp8Vec, FusedElementwiseKernel, FusedPlan, FusionReport,
        GgufFile, GgufTensorInfo, GgufTensorType, GgufValue, GraphBuilder, IrNode, IrOp, NodeId,
        PlanStep, Rng, SafeTensorsDType, Sample, StateDict, Tensor, TensorDataset,
        TokenShardDataset, FP8_E4M3_MAX, FP8_E4M3_MIN_SUBNORMAL,
    };
    pub use softmush_gpu::{
        ActivationKind, AutoBackend, BackendAvailability, BackendDeviceInfo, BackendHandle,
        BackendKind, BackendTargetInfo, BinaryOpKind, ComputeBackend, CpuBackend, CudaBackend,
        CudaContext, CudaGraph, CudaPinnedBuf, Device, GateKind, GpuError, GpuResult, GpuTape,
        GpuTensor, GpuVarId, PooledGpuBuf, ShaderPackStatus, VramPool, VramPoolStats,
        VulkanBackend,
    };
    pub use softmush_nn::{
        CausalMultiHeadAttention, Conv1d, DenseGPT, DenseGptBlock, Dropout, Embedding, LayerNorm,
        Linear, Mlp, Module, NamedParam, ParamList, RMSNorm, SwiGLU,
    };
    pub use softmush_optim::{
        clip_grad_norm, cosine_lr_scale, AdamW, FactoredRMSOpt, LionOpt, Optimizer, Sgd,
    };
    pub use softmush_softmax::{
        cross_entropy_row_f32, log_softmax_f32, log_softmax_f64, logsumexp_f32, logsumexp_f64,
        softmax_f32, softmax_f64, softmax_in_place_f32, softmax_in_place_f64,
    };
}
