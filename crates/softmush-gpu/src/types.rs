//! Core device, operator, device-info, error, and [`ComputeBackend`] trait definitions for
//! `softmush-gpu`.

use std::error::Error;
use std::fmt;
use std::path::PathBuf;

/// Target compute device selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Device {
    /// Pure-Rust CPU reference backend (`softmush-core` / `softmush-softmax` / `softmush-optim`).
    Cpu,
    /// Native NVIDIA CUDA/cuBLAS backend (`softmush_cuda.dll` / `libsoftmush_cuda.so`) on device index.
    Cuda(usize),
    /// Cross-vendor Vulkan 1.1+ SPIR-V compute backend (`softmush_vulkan.dll` / `libsoftmush_vulkan.so`).
    Vulkan(usize),
    /// Portable WebGPU/WGSL backend target (shader pack registered in [`crate::shaders`]).
    WebGpu(usize),
    /// Portable OpenCL 1.2+ backend target (kernel pack registered in [`crate::shaders`]).
    OpenCl(usize),
    /// Automatically probe CUDA -> Vulkan -> CPU fallback.
    #[default]
    Auto,
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => write!(f, "cpu"),
            Self::Cuda(i) => write!(f, "cuda:{i}"),
            Self::Vulkan(i) => write!(f, "vulkan:{i}"),
            Self::WebGpu(i) => write!(f, "webgpu:{i}"),
            Self::OpenCl(i) => write!(f, "opencl:{i}"),
            Self::Auto => write!(f, "auto"),
        }
    }
}

/// Concrete backend family identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    /// Pure-Rust CPU backend.
    Cpu,
    /// Native NVIDIA CUDA backend.
    Cuda,
    /// Cross-vendor Vulkan 1.1+ compute backend.
    Vulkan,
    /// WebGPU/WGSL shader backend target.
    WebGpu,
    /// OpenCL 1.2+ kernel backend target.
    OpenCl,
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => write!(f, "CPU"),
            Self::Cuda => write!(f, "CUDA"),
            Self::Vulkan => write!(f, "Vulkan"),
            Self::WebGpu => write!(f, "WebGPU"),
            Self::OpenCl => write!(f, "OpenCL"),
        }
    }
}

/// Unary elementwise activation kind matching `SM_CUDA_ACT_*` and `SM_VK_ACT_*` C ABI codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum ActivationKind {
    /// Rectified Linear Unit: `max(0, x)`.
    ReLU = 0,
    /// Gaussian Error Linear Unit (tanh approximation matching `softmush-core`).
    GeluTanh = 1,
    /// Sigmoid Linear Unit (Swish): `x * sigmoid(x)`.
    SiLU = 2,
    /// Numerically stable logistic sigmoid: `1 / (1 + exp(-x))`.
    Sigmoid = 3,
    /// Hyperbolic tangent: `tanh(x)`.
    Tanh = 4,
}

impl ActivationKind {
    /// Converts to the C ABI integer discriminant (`0..=4`).
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Elementwise binary operator kind matching `SM_CUDA_BINOP_*` and `SM_VK_BIN_*` C ABI codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum BinaryOpKind {
    /// Addition: `a + b`.
    Add = 0,
    /// Subtraction: `a - b`.
    Sub = 1,
    /// Multiplication: `a * b`.
    Mul = 2,
    /// Division: `a / b`.
    Div = 3,
}

impl BinaryOpKind {
    /// Converts to the C ABI integer discriminant (`0..=3`).
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Elementwise gating function kind matching `SM_CUDA_GATE_*` C ABI codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum GateKind {
    /// Logistic sigmoid gate: `sigmoid(gate) * a`.
    Sigmoid = 0,
    /// SiLU (Swish) gate: `silu(gate) * a`.
    SiLU = 1,
}

impl GateKind {
    /// Converts to the C ABI integer discriminant (`0..=1`).
    #[inline]
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Unified hardware/device metadata returned by [`ComputeBackend::device_info`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendDeviceInfo {
    /// Backend family.
    pub kind: BackendKind,
    /// Zero-based device index within the backend.
    pub device_index: usize,
    /// Total number of devices exposed by the backend.
    pub device_count: usize,
    /// Human-readable device or runtime name.
    pub name: String,
    /// Total device memory in bytes (`0` if unreported, e.g. CPU).
    pub vram_bytes: u64,
    /// Currently free device memory in bytes, when reported by the backend.
    pub free_vram_bytes: Option<u64>,
    /// CUDA compute capability `(major, minor)`, when applicable.
    pub compute_capability: Option<(i32, i32)>,
    /// CUDA streaming multiprocessor count, when applicable.
    pub multiprocessor_count: Option<i32>,
    /// Vulkan packed API version (`VK_API_VERSION_*`), when applicable.
    pub api_version: Option<u32>,
    /// PCI vendor ID (e.g. `0x10DE` NVIDIA, `0x1002` AMD, `0x8086` Intel), when applicable.
    pub vendor_id: Option<u32>,
    /// PCI device ID, when applicable.
    pub device_id: Option<u32>,
    /// Vulkan subgroup / warp / wavefront width, when applicable.
    pub subgroup_size: Option<u32>,
}

/// Error returned by `softmush-gpu` dynamic loading, argument validation, or kernel execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuError {
    /// Invalid shape, slice length, target index, or numeric parameter.
    InvalidArgument(String),
    /// Shared library for the requested backend could not be loaded.
    LibraryNotFound {
        /// Backend whose dynamic library failed to load.
        backend: BackendKind,
        /// Candidate filesystem paths searched.
        searched: Vec<PathBuf>,
        /// OS loader error detail.
        detail: String,
    },
    /// Required C ABI symbol was missing from the loaded dynamic library.
    SymbolNotFound {
        /// Backend whose library was missing the symbol.
        backend: BackendKind,
        /// Exact missing C symbol name.
        symbol: &'static str,
    },
    /// Native backend function returned a non-zero C status code.
    BackendStatus {
        /// Backend that reported the error.
        backend: BackendKind,
        /// C function or operation name.
        op: &'static str,
        /// Non-zero C status code.
        code: i32,
    },
    /// No compatible hardware device was found for the backend.
    NoDevice {
        /// Backend queried.
        backend: BackendKind,
        /// Diagnostic detail.
        detail: String,
    },
    /// Backend is registered as a shader/kernel pack target without an in-process native runtime.
    UnsupportedBackend(BackendKind),
    /// Miscellaneous runtime error.
    Runtime(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::LibraryNotFound {
                backend,
                searched,
                detail,
            } => write!(
                f,
                "{backend} dynamic library not found (searched {} path(s); detail: {detail})",
                searched.len()
            ),
            Self::SymbolNotFound { backend, symbol } => {
                write!(f, "{backend} library missing required symbol `{symbol}`")
            }
            Self::BackendStatus { backend, op, code } => {
                write!(f, "{backend} op `{op}` failed with status code {code}")
            }
            Self::NoDevice { backend, detail } => {
                write!(f, "no {backend} device available: {detail}")
            }
            Self::UnsupportedBackend(kind) => write!(
                f,
                "{kind} runtime is not loaded in-process (use shader/kernel packs in softmush_gpu::shaders or CUDA/Vulkan/CPU)"
            ),
            Self::Runtime(msg) => write!(f, "gpu runtime error: {msg}"),
        }
    }
}

impl Error for GpuError {}

/// Convenience result alias for `softmush-gpu` operations.
pub type GpuResult<T> = Result<T, GpuError>;

/// Unified compute backend interface covering all core operators.
pub trait ComputeBackend: Send + Sync {
    /// Returns the concrete backend family.
    fn kind(&self) -> BackendKind;

    /// Returns the device descriptor bound to this backend instance.
    fn device(&self) -> Device;

    /// Queries device properties. Note: for GPU backends this touches the native device driver and
    /// must not be called unless GPU access is permitted.
    fn device_info(&self) -> GpuResult<BackendDeviceInfo>;

    /// Row-major FP32 GEMM: `C[m, n] = alpha * op(A)[m, k] @ op(B)[k, n] + beta * C[m, n]`.
    ///
    /// Storage shapes:
    /// - `a`: `[m, k]` if `!trans_a`, else `[k, m]`
    /// - `b`: `[k, n]` if `!trans_b`, else `[n, k]`
    /// - `c`: `[m, n]`
    #[allow(clippy::too_many_arguments)]
    fn gemm_f32(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    ) -> GpuResult<()>;

    /// Numerically stable row-wise softmax over `[rows, cols]`.
    fn softmax_f32(&self, x: &[f32], out: &mut [f32], rows: usize, cols: usize) -> GpuResult<()>;

    /// Numerically stable row-wise log-softmax over `[rows, cols]`.
    fn log_softmax_f32(
        &self,
        x: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
    ) -> GpuResult<()>;

    /// Row-wise LayerNorm over `[rows, d]` with optional affine `w` (`[d]`) and `b` (`[d]`).
    #[allow(clippy::too_many_arguments)]
    fn layernorm_f32(
        &self,
        x: &[f32],
        w: Option<&[f32]>,
        b: Option<&[f32]>,
        out: &mut [f32],
        rows: usize,
        d: usize,
        eps: f32,
    ) -> GpuResult<()>;

    /// Row-wise RMSNorm over `[rows, d]` with optional affine scale `w` (`[d]`).
    fn rmsnorm_f32(
        &self,
        x: &[f32],
        w: Option<&[f32]>,
        out: &mut [f32],
        rows: usize,
        d: usize,
        eps: f32,
    ) -> GpuResult<()>;

    /// Elementwise unary activation over `x.len()` floats.
    fn activation_f32(&self, x: &[f32], out: &mut [f32], kind: ActivationKind) -> GpuResult<()>;

    /// Elementwise binary op over `a.len()` floats.
    fn binary_op_f32(
        &self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        kind: BinaryOpKind,
    ) -> GpuResult<()>;

    /// Exact OCP `float8_e4m3fn` (`±448.0`, RNE) fake quantize-dequantize:
    /// `out[i] = fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(x[i] / eff_scale)) * eff_scale`
    /// where `eff_scale = if scale == 0.0 { 1.0 } else { scale }`.
    fn fp8_quant_dequant_f32(&self, x: &[f32], out: &mut [f32], scale: f32) -> GpuResult<()>;
}
