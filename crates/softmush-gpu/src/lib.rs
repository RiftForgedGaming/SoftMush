//! Unified zero-dependency Rust GPU runtime for SoftMush covering:
//! - Pure-Rust CPU reference backend ([`CpuBackend`]) implementing all core ops via
//!   `softmush-core` and `softmush-softmax`.
//! - Dynamic zero-dep NVIDIA CUDA/cuBLAS backend ([`CudaBackend`], 39 required `sm_cuda_*`
//!   symbols + optional extras).
//! - Persistent VRAM execution runtime ([`CudaContext`], [`VramPool`], [`PooledGpuBuf`],
//!   [`GpuTensor`], [`CudaGraph`]) and an on-device autograd tape ([`GpuTape`]).
//! - Dynamic zero-dep cross-vendor Vulkan 1.1+ SPIR-V backend ([`VulkanBackend`], 11 `sm_vk_*`
//!   symbols, lazy `sm_vk_init` on first compute op).
//! - Portable shader & kernel pack discovery registry ([`shaders`]: 4 WGSL shaders, 4 Vulkan GLSL
//!   shaders, 5 OpenCL 1.2 kernels, and cross-platform [`BackendTargetInfo`] matrix).
//! - Automatic dispatch ([`AutoBackend`], [`BackendHandle`], [`BackendAvailability`]).
//!
//! Dynamic loading and availability probing (`CudaBackend::load`, `VulkanBackend::load`,
//! `AutoBackend::probe_available_libraries`) are **100% CPU-only** and never initialize any GPU
//! driver or runtime.
#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod cpu;
pub mod cuda;
pub mod dispatch;
mod dynlib;
pub mod gpu_autograd;
pub mod shaders;
pub mod types;
pub mod vram;
pub mod vulkan;

pub use cpu::CpuBackend;
pub use cuda::{
    CudaBackend, CudaDeviceBuf, CudaPinnedBuf, SmCudaDeviceInfo, CUDA_REQUIRED_SYMBOLS,
    SM_CUDA_ERR_NO_DEVICE, SM_CUDA_OK,
};
pub use dispatch::{
    AutoBackend, BackendAvailability, BackendHandle, AVAILABILITY_BIT_CPU, AVAILABILITY_BIT_CUDA,
    AVAILABILITY_BIT_OPENCL, AVAILABILITY_BIT_VULKAN, AVAILABILITY_BIT_WGSL,
};
pub use gpu_autograd::{GpuTape, GpuVarId};
pub use shaders::{
    discover_workspace_root, probe_shader_packs, probe_shader_packs_at, BackendTargetInfo,
    OpenClKernelSpec, ShaderPackStatus, ShaderSpec, BACKEND_TARGET_MATRIX, OPENCL_KERNELS,
    OPENCL_SOURCE_REL_PATH, VULKAN_GLSL_SHADERS, WGSL_SHADERS,
};
pub use types::{
    ActivationKind, BackendDeviceInfo, BackendKind, BinaryOpKind, ComputeBackend, Device, GateKind,
    GpuError, GpuResult,
};
pub use vram::{
    CudaContext, CudaGraph, GpuTensor, PooledGpuBuf, VramPool, VramPoolStats,
    VRAM_POOL_MIN_BUCKET_BYTES,
};
pub use vulkan::{
    SmVkDeviceInfo, VulkanBackend, SM_VK_ERR_NO_DEVICE, SM_VK_OK, VULKAN_REQUIRED_SYMBOLS,
};
