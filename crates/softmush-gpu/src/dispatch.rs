//! Unified dynamic backend handle ([`BackendHandle`]), CPU-only availability probe
//! ([`BackendAvailability`]), and automatic device selection ([`AutoBackend`]).

use std::fmt;
use std::path::PathBuf;

use crate::cpu::CpuBackend;
use crate::cuda::{CudaBackend, CUDA_REQUIRED_SYMBOLS};
use crate::shaders::{probe_shader_packs, ShaderPackStatus};
use crate::types::{
    ActivationKind, BackendDeviceInfo, BackendKind, BinaryOpKind, ComputeBackend, Device, GpuError,
    GpuResult,
};
use crate::vulkan::{VulkanBackend, VULKAN_REQUIRED_SYMBOLS};

/// Availability bitmask bit 0: pure-Rust CPU backend (always set).
pub const AVAILABILITY_BIT_CPU: u32 = 1 << 0;
/// Availability bitmask bit 1: `softmush_cuda` DLL/SO loaded with all 47 `sm_cuda_*` symbols.
pub const AVAILABILITY_BIT_CUDA: u32 = 1 << 1;
/// Availability bitmask bit 2: `softmush_vulkan` DLL/SO loaded with all 17 `sm_vk_*` symbols.
pub const AVAILABILITY_BIT_VULKAN: u32 = 1 << 2;
/// Availability bitmask bit 3: all 9 WebGPU WGSL shaders present on disk.
pub const AVAILABILITY_BIT_WGSL: u32 = 1 << 3;
/// Availability bitmask bit 4: OpenCL 1.2 kernel source present with all 10 primary kernels.
pub const AVAILABILITY_BIT_OPENCL: u32 = 1 << 4;

/// Type-erased handle to a concrete in-process SoftMush compute backend.
#[derive(Debug)]
pub enum BackendHandle {
    /// Pure-Rust CPU reference backend.
    Cpu(CpuBackend),
    /// Dynamically loaded CUDA/cuBLAS backend.
    Cuda(CudaBackend),
    /// Dynamically loaded Vulkan 1.1+ SPIR-V compute backend.
    Vulkan(VulkanBackend),
}

impl ComputeBackend for BackendHandle {
    fn kind(&self) -> BackendKind {
        match self {
            Self::Cpu(b) => b.kind(),
            Self::Cuda(b) => b.kind(),
            Self::Vulkan(b) => b.kind(),
        }
    }

    fn device(&self) -> Device {
        match self {
            Self::Cpu(b) => b.device(),
            Self::Cuda(b) => b.device(),
            Self::Vulkan(b) => b.device(),
        }
    }

    fn device_info(&self) -> GpuResult<BackendDeviceInfo> {
        match self {
            Self::Cpu(b) => b.device_info(),
            Self::Cuda(b) => b.device_info(),
            Self::Vulkan(b) => b.device_info(),
        }
    }

    fn gemm_f32(
        &self,
        a: &[f32],
        b_mat: &[f32],
        c: &mut [f32],
        m: usize,
        k: usize,
        n: usize,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    ) -> GpuResult<()> {
        match self {
            Self::Cpu(bk) => bk.gemm_f32(a, b_mat, c, m, k, n, trans_a, trans_b, alpha, beta),
            Self::Cuda(bk) => bk.gemm_f32(a, b_mat, c, m, k, n, trans_a, trans_b, alpha, beta),
            Self::Vulkan(bk) => bk.gemm_f32(a, b_mat, c, m, k, n, trans_a, trans_b, alpha, beta),
        }
    }

    fn softmax_f32(&self, x: &[f32], out: &mut [f32], rows: usize, cols: usize) -> GpuResult<()> {
        match self {
            Self::Cpu(bk) => bk.softmax_f32(x, out, rows, cols),
            Self::Cuda(bk) => bk.softmax_f32(x, out, rows, cols),
            Self::Vulkan(bk) => bk.softmax_f32(x, out, rows, cols),
        }
    }

    fn log_softmax_f32(
        &self,
        x: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
    ) -> GpuResult<()> {
        match self {
            Self::Cpu(bk) => bk.log_softmax_f32(x, out, rows, cols),
            Self::Cuda(bk) => bk.log_softmax_f32(x, out, rows, cols),
            Self::Vulkan(bk) => bk.log_softmax_f32(x, out, rows, cols),
        }
    }

    fn layernorm_f32(
        &self,
        x: &[f32],
        w: Option<&[f32]>,
        b: Option<&[f32]>,
        out: &mut [f32],
        rows: usize,
        d: usize,
        eps: f32,
    ) -> GpuResult<()> {
        match self {
            Self::Cpu(bk) => bk.layernorm_f32(x, w, b, out, rows, d, eps),
            Self::Cuda(bk) => bk.layernorm_f32(x, w, b, out, rows, d, eps),
            Self::Vulkan(bk) => bk.layernorm_f32(x, w, b, out, rows, d, eps),
        }
    }

    fn rmsnorm_f32(
        &self,
        x: &[f32],
        w: Option<&[f32]>,
        out: &mut [f32],
        rows: usize,
        d: usize,
        eps: f32,
    ) -> GpuResult<()> {
        match self {
            Self::Cpu(bk) => bk.rmsnorm_f32(x, w, out, rows, d, eps),
            Self::Cuda(bk) => bk.rmsnorm_f32(x, w, out, rows, d, eps),
            Self::Vulkan(bk) => bk.rmsnorm_f32(x, w, out, rows, d, eps),
        }
    }

    fn activation_f32(&self, x: &[f32], out: &mut [f32], kind: ActivationKind) -> GpuResult<()> {
        match self {
            Self::Cpu(bk) => bk.activation_f32(x, out, kind),
            Self::Cuda(bk) => bk.activation_f32(x, out, kind),
            Self::Vulkan(bk) => bk.activation_f32(x, out, kind),
        }
    }

    fn binary_op_f32(
        &self,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        kind: BinaryOpKind,
    ) -> GpuResult<()> {
        match self {
            Self::Cpu(bk) => bk.binary_op_f32(a, b, out, kind),
            Self::Cuda(bk) => bk.binary_op_f32(a, b, out, kind),
            Self::Vulkan(bk) => bk.binary_op_f32(a, b, out, kind),
        }
    }

    fn fp8_quant_dequant_f32(&self, x: &[f32], out: &mut [f32], scale: f32) -> GpuResult<()> {
        match self {
            Self::Cpu(bk) => bk.fp8_quant_dequant_f32(x, out, scale),
            Self::Cuda(bk) => bk.fp8_quant_dequant_f32(x, out, scale),
            Self::Vulkan(bk) => bk.fp8_quant_dequant_f32(x, out, scale),
        }
    }
}

/// 100% CPU-only snapshot of available native GPU libraries and portable shader/kernel packs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendAvailability {
    /// Pure-Rust CPU reference backend (always `true`).
    pub cpu_available: bool,
    /// `true` if `softmush_cuda` loaded cleanly and all 47 `sm_cuda_*` symbols resolved.
    pub cuda_library_loaded: bool,
    /// Path from which `softmush_cuda` was loaded, if any.
    pub cuda_library_path: Option<PathBuf>,
    /// Number of resolved CUDA symbols (`47` when loaded, `0` otherwise).
    pub cuda_symbols_resolved: usize,
    /// `true` if `softmush_vulkan` loaded cleanly and all 17 `sm_vk_*` symbols resolved.
    pub vulkan_library_loaded: bool,
    /// Path from which `softmush_vulkan` was loaded, if any.
    pub vulkan_library_path: Option<PathBuf>,
    /// Number of resolved Vulkan symbols (`17` when loaded, `0` otherwise).
    pub vulkan_symbols_resolved: usize,
    /// On-disk shader and OpenCL kernel pack verification status.
    pub shaders: ShaderPackStatus,
}

impl BackendAvailability {
    /// Returns the standardized 5-bit availability bitmask:
    /// - bit 0 (`0x01`): CPU (always 1)
    /// - bit 1 (`0x02`): CUDA DLL/SO + 47 symbols
    /// - bit 2 (`0x04`): Vulkan DLL/SO + 17 symbols
    /// - bit 3 (`0x08`): WGSL shader pack (9/9)
    /// - bit 4 (`0x10`): OpenCL 1.2 kernel pack (10/10)
    pub const fn bitmask(&self) -> u32 {
        let mut mask = 0u32;
        if self.cpu_available {
            mask |= AVAILABILITY_BIT_CPU;
        }
        if self.cuda_library_loaded && self.cuda_symbols_resolved == CUDA_REQUIRED_SYMBOLS.len() {
            mask |= AVAILABILITY_BIT_CUDA;
        }
        if self.vulkan_library_loaded
            && self.vulkan_symbols_resolved == VULKAN_REQUIRED_SYMBOLS.len()
        {
            mask |= AVAILABILITY_BIT_VULKAN;
        }
        if self.shaders.wgsl_complete() {
            mask |= AVAILABILITY_BIT_WGSL;
        }
        if self.shaders.opencl_complete() {
            mask |= AVAILABILITY_BIT_OPENCL;
        }
        mask
    }

    /// Formats a concise one-line human-readable backend availability summary.
    pub fn summary(&self) -> String {
        let cuda_str = if self.cuda_library_loaded {
            format!(
                "ok({}/{})",
                self.cuda_symbols_resolved,
                CUDA_REQUIRED_SYMBOLS.len()
            )
        } else {
            "missing".to_string()
        };
        let vk_str = if self.vulkan_library_loaded {
            format!(
                "ok({}/{})",
                self.vulkan_symbols_resolved,
                VULKAN_REQUIRED_SYMBOLS.len()
            )
        } else {
            "missing".to_string()
        };
        format!(
            "mask=0x{:02x} cpu=ok cuda={} vulkan={} wgsl={}/{} vk_glsl={}/{} opencl={}/{}",
            self.bitmask(),
            cuda_str,
            vk_str,
            self.shaders.wgsl_found,
            self.shaders.wgsl_total,
            self.shaders.vulkan_glsl_found,
            self.shaders.vulkan_glsl_total,
            self.shaders.opencl_kernels_verified,
            self.shaders.opencl_kernels_total
        )
    }
}

impl fmt::Display for BackendAvailability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.summary())
    }
}

/// Entry point for CPU-only library probing and automatic compute backend selection.
#[derive(Debug, Clone, Copy, Default)]
pub struct AutoBackend;

impl AutoBackend {
    /// Probes CUDA DLL (47 symbols), Vulkan DLL (17 symbols), and on-disk WGSL/GLSL/OpenCL shader
    /// packs strictly on CPU without initializing any GPU driver or runtime.
    pub fn probe_available_libraries() -> BackendAvailability {
        let (cuda_ok, cuda_path, cuda_syms) = match CudaBackend::load(0) {
            Ok(bk) => (
                true,
                Some(bk.library_path().to_path_buf()),
                bk.symbol_count(),
            ),
            Err(_) => (false, None, 0),
        };
        let (vk_ok, vk_path, vk_syms) = match VulkanBackend::load(0) {
            Ok(bk) => (
                true,
                Some(bk.library_path().to_path_buf()),
                bk.symbol_count(),
            ),
            Err(_) => (false, None, 0),
        };
        let shaders = probe_shader_packs();

        BackendAvailability {
            cpu_available: true,
            cuda_library_loaded: cuda_ok,
            cuda_library_path: cuda_path,
            cuda_symbols_resolved: cuda_syms,
            vulkan_library_loaded: vk_ok,
            vulkan_library_path: vk_path,
            vulkan_symbols_resolved: vk_syms,
            shaders,
        }
    }

    /// Selects a [`BackendHandle`] for the requested [`Device`].
    ///
    /// - `Device::Auto` probes `CUDA(0) -> Vulkan(0) -> Cpu` strictly via dynamic library +
    ///   symbol resolution (100% CPU-only until a GPU compute op or `device_info()` is called).
    /// - Explicit `Device::Cuda(i)` / `Device::Vulkan(i)` return an error if the library cannot be
    ///   loaded.
    /// - `Device::WebGpu` / `Device::OpenCl` return [`GpuError::UnsupportedBackend`] because their
    ///   shader/kernel packs are exported via [`crate::shaders`] rather than an in-process runtime.
    pub fn select(device: Device) -> GpuResult<BackendHandle> {
        match device {
            Device::Cpu => Ok(BackendHandle::Cpu(CpuBackend::new())),
            Device::Cuda(idx) => CudaBackend::load(idx).map(BackendHandle::Cuda),
            Device::Vulkan(idx) => VulkanBackend::load(idx).map(BackendHandle::Vulkan),
            Device::WebGpu(_) => Err(GpuError::UnsupportedBackend(BackendKind::WebGpu)),
            Device::OpenCl(_) => Err(GpuError::UnsupportedBackend(BackendKind::OpenCl)),
            Device::Auto => {
                if let Ok(cuda) = CudaBackend::load(0) {
                    return Ok(BackendHandle::Cuda(cuda));
                }
                if let Ok(vk) = VulkanBackend::load(0) {
                    return Ok(BackendHandle::Vulkan(vk));
                }
                Ok(BackendHandle::Cpu(CpuBackend::new()))
            }
        }
    }
}
