//! Cross-platform shader & kernel pack registry covering:
//! - 4 WebGPU WGSL shaders (`wgpu_backend/shaders/*.wgsl`)
//! - 4 Vulkan 1.1 GLSL 450 compute shaders (`vulkan_backend/shaders/*.comp`)
//! - 5 OpenCL 1.2+ C99 compute kernels (`wgpu_backend/opencl_kernels/softmush_kernels.cl`)
//! - Cross-platform backend target matrix ([`BACKEND_TARGET_MATRIX`]).

use std::fs;
use std::path::{Path, PathBuf};

use crate::types::BackendKind;

/// Metadata descriptor for a shader source file in the SoftMush shader pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShaderSpec {
    /// Short logical name (e.g. `"gemm"`).
    pub name: &'static str,
    /// Relative path from the SoftMush workspace root.
    pub rel_path: &'static str,
    /// Exported shader entry point(s).
    pub entry_points: &'static [&'static str],
    /// Declared compute workgroup dimensions `[x, y, z]`.
    pub workgroup: [u32; 3],
    /// Operator family implemented.
    pub op: &'static str,
}

/// Metadata descriptor for an OpenCL 1.2 kernel in `wgpu_backend/opencl_kernels/softmush_kernels.cl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenClKernelSpec {
    /// Exact `__kernel` symbol name.
    pub name: &'static str,
    /// Relative path to the OpenCL source file.
    pub rel_path: &'static str,
    /// Operator family implemented.
    pub op: &'static str,
}

/// Cross-platform backend target matrix entry describing hardware, OS, IR, and compilation model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendTargetInfo {
    /// Display name of the backend/target.
    pub name: &'static str,
    /// Associated [`BackendKind`].
    pub kind: BackendKind,
    /// Native IR, shader language, or compute API.
    pub ir_or_api: &'static str,
    /// Supported operating systems / runtimes.
    pub platforms: &'static str,
    /// Supported silicon vendors / accelerators.
    pub vendors: &'static str,
    /// Whether binaries/IR are pre-compiled offline (zero runtime shader compilation).
    pub zero_runtime_compile: bool,
}

/// All 4 core WebGPU WGSL shaders (`wgpu_backend/shaders/*.wgsl`).
pub const WGSL_SHADERS: [ShaderSpec; 4] = [
    ShaderSpec {
        name: "gemm",
        rel_path: "wgpu_backend/shaders/gemm.wgsl",
        entry_points: &["gemm_f32"],
        workgroup: [16, 16, 1],
        op: "16x16 tiled SGEMM (trans_a, trans_b, alpha, beta)",
    },
    ShaderSpec {
        name: "softmax",
        rel_path: "wgpu_backend/shaders/softmax.wgsl",
        entry_points: &["softmax_f32", "log_softmax_f32"],
        workgroup: [256, 1, 1],
        op: "Numerically stable row-wise Softmax & Log-Softmax",
    },
    ShaderSpec {
        name: "norm",
        rel_path: "wgpu_backend/shaders/norm.wgsl",
        entry_points: &["layernorm_f32", "rmsnorm_f32"],
        workgroup: [256, 1, 1],
        op: "LayerNorm & RMSNorm with optional weight/bias",
    },
    ShaderSpec {
        name: "activations",
        rel_path: "wgpu_backend/shaders/activations.wgsl",
        entry_points: &[
            "unary_act_f32",
            "binary_op_f32",
            "fp8_e4m3fn_quant",
            "fp8_e4m3fn_dequant",
        ],
        workgroup: [256, 1, 1],
        op: "Unary activations, binary ops, OCP FP8 E4M3FN",
    },
];

/// All 4 Vulkan 1.1 GLSL 450 compute shaders (`vulkan_backend/shaders/*.comp`).
pub const VULKAN_GLSL_SHADERS: [ShaderSpec; 4] = [
    ShaderSpec {
        name: "gemm",
        rel_path: "vulkan_backend/shaders/gemm.comp",
        entry_points: &["main"],
        workgroup: [16, 16, 1],
        op: "16x16 tiled SGEMM (trans_a, trans_b, alpha, beta)",
    },
    ShaderSpec {
        name: "softmax",
        rel_path: "vulkan_backend/shaders/softmax.comp",
        entry_points: &["main"],
        workgroup: [256, 1, 1],
        op: "Row-wise Softmax & Log-Softmax",
    },
    ShaderSpec {
        name: "norm",
        rel_path: "vulkan_backend/shaders/norm.comp",
        entry_points: &["main"],
        workgroup: [256, 1, 1],
        op: "LayerNorm & RMSNorm",
    },
    ShaderSpec {
        name: "activations",
        rel_path: "vulkan_backend/shaders/activations.comp",
        entry_points: &["main"],
        workgroup: [256, 1, 1],
        op: "Unary activations, binary ops, OCP FP8 E4M3FN, scalar scale",
    },
];

/// Relative path to the portable OpenCL 1.2+ C99 kernel source pack.
pub const OPENCL_SOURCE_REL_PATH: &str = "wgpu_backend/opencl_kernels/softmush_kernels.cl";

/// All 5 primary OpenCL 1.2+ compute kernels in [`OPENCL_SOURCE_REL_PATH`].
pub const OPENCL_KERNELS: [OpenClKernelSpec; 5] = [
    OpenClKernelSpec {
        name: "sm_cl_gemm_f32",
        rel_path: OPENCL_SOURCE_REL_PATH,
        op: "16x16 __local tiled SGEMM",
    },
    OpenClKernelSpec {
        name: "sm_cl_softmax_f32",
        rel_path: OPENCL_SOURCE_REL_PATH,
        op: "Row-wise Softmax & Log-Softmax",
    },
    OpenClKernelSpec {
        name: "sm_cl_layernorm_f32",
        rel_path: OPENCL_SOURCE_REL_PATH,
        op: "LayerNorm with optional weight/bias",
    },
    OpenClKernelSpec {
        name: "sm_cl_rmsnorm_f32",
        rel_path: OPENCL_SOURCE_REL_PATH,
        op: "RMSNorm with optional weight",
    },
    OpenClKernelSpec {
        name: "sm_cl_activation_f32",
        rel_path: OPENCL_SOURCE_REL_PATH,
        op: "Activations, binary ops, and OCP FP8 E4M3FN helpers",
    },
];

/// Complete cross-platform backend target matrix supported by SoftMush.
pub const BACKEND_TARGET_MATRIX: [BackendTargetInfo; 8] = [
    BackendTargetInfo {
        name: "CUDA (cuda_backend)",
        kind: BackendKind::Cuda,
        ir_or_api: "CUDA C++ (sm_86/sm_89 + compute_89 PTX) + cuBLAS",
        platforms: "Windows, Linux",
        vendors: "NVIDIA RTX / Tesla / Jetson",
        zero_runtime_compile: true,
    },
    BackendTargetInfo {
        name: "Vulkan 1.1+ (vulkan_backend)",
        kind: BackendKind::Vulkan,
        ir_or_api: "Vulkan 1.1 / SPIR-V 1.3 (embedded shaders_spv.h)",
        platforms: "Windows, Linux, Android, macOS (MoltenVK)",
        vendors: "NVIDIA, AMD, Intel, Apple, Qualcomm, ARM Mali",
        zero_runtime_compile: true,
    },
    BackendTargetInfo {
        name: "WebGPU WGSL (wgpu_backend)",
        kind: BackendKind::WebGpu,
        ir_or_api: "Core WebGPU WGSL (Capabilities::empty())",
        platforms: "Windows, Linux, macOS, Browser (Chrome/Edge/Firefox/Safari)",
        vendors: "All WebGPU-capable GPUs",
        zero_runtime_compile: false,
    },
    BackendTargetInfo {
        name: "DirectX 12 HLSL (naga target)",
        kind: BackendKind::WebGpu,
        ir_or_api: "HLSL Shader Model 6.0 (via wgpu_backend/naga)",
        platforms: "Windows 10/11, Xbox",
        vendors: "NVIDIA, AMD, Intel, Qualcomm Adreno",
        zero_runtime_compile: true,
    },
    BackendTargetInfo {
        name: "Apple Metal MSL (naga target)",
        kind: BackendKind::WebGpu,
        ir_or_api: "Metal Shading Language 2.1 (via wgpu_backend/naga)",
        platforms: "macOS, iOS, iPadOS",
        vendors: "Apple Silicon (M1-M4)",
        zero_runtime_compile: true,
    },
    BackendTargetInfo {
        name: "OpenGL 4.5+ GLSL (naga target)",
        kind: BackendKind::WebGpu,
        ir_or_api: "GLSL 450 Core Compute (via wgpu_backend/naga)",
        platforms: "Linux, Windows",
        vendors: "NVIDIA, AMD, Intel Mesa/Adrenalin",
        zero_runtime_compile: false,
    },
    BackendTargetInfo {
        name: "OpenCL 1.2+ (wgpu_backend/opencl_kernels)",
        kind: BackendKind::OpenCl,
        ir_or_api: "Portable OpenCL C 1.2 (zero fp64/float-atomic ext)",
        platforms: "Windows, Linux, macOS, Embedded",
        vendors: "AMD, Intel Arc/Xe, FPGAs (Altera/Xilinx), legacy GPUs",
        zero_runtime_compile: false,
    },
    BackendTargetInfo {
        name: "Pure-Rust CPU (softmush-core)",
        kind: BackendKind::Cpu,
        ir_or_api: "Safe Rust (zero unsafe, zero external crates)",
        platforms: "Windows, Linux, macOS, WebAssembly, Embedded",
        vendors: "x86-64, ARM64, RISC-V, Wasm32",
        zero_runtime_compile: true,
    },
];

/// On-disk verification report for all SoftMush shader and kernel packs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderPackStatus {
    /// Discovered SoftMush workspace root, if found.
    pub root: Option<PathBuf>,
    /// Number of WGSL shader files found on disk.
    pub wgsl_found: usize,
    /// Expected number of WGSL shader files (`4`).
    pub wgsl_total: usize,
    /// Number of Vulkan GLSL `.comp` shader files found on disk.
    pub vulkan_glsl_found: usize,
    /// Expected number of Vulkan GLSL `.comp` shader files (`4`).
    pub vulkan_glsl_total: usize,
    /// Number of compiled Vulkan `.spv` binaries found on disk.
    pub vulkan_spv_found: usize,
    /// Expected number of compiled Vulkan `.spv` binaries (`4`).
    pub vulkan_spv_total: usize,
    /// Whether `wgpu_backend/opencl_kernels/softmush_kernels.cl` exists on disk.
    pub opencl_source_found: bool,
    /// Number of primary OpenCL kernel definitions verified inside `softmush_kernels.cl`.
    pub opencl_kernels_verified: usize,
    /// Expected number of primary OpenCL kernels (`5`).
    pub opencl_kernels_total: usize,
}

impl ShaderPackStatus {
    /// Returns `true` when all 4 WGSL shaders are present on disk.
    #[inline]
    pub const fn wgsl_complete(&self) -> bool {
        self.wgsl_found == self.wgsl_total
    }

    /// Returns `true` when all 4 Vulkan GLSL `.comp` shaders are present on disk.
    #[inline]
    pub const fn vulkan_glsl_complete(&self) -> bool {
        self.vulkan_glsl_found == self.vulkan_glsl_total
    }

    /// Returns `true` when `softmush_kernels.cl` exists and defines all 5 primary OpenCL kernels.
    #[inline]
    pub const fn opencl_complete(&self) -> bool {
        self.opencl_source_found && self.opencl_kernels_verified == self.opencl_kernels_total
    }
}

/// Locates the SoftMush workspace root directory containing `wgpu_backend/` and `vulkan_backend/`.
pub fn discover_workspace_root() -> Option<PathBuf> {
    if let Ok(env_root) = std::env::var("SOFTMUSH_ROOT") {
        let p = PathBuf::from(env_root);
        if is_workspace_root(&p) {
            return Some(p);
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors().take(6) {
            if is_workspace_root(anc) {
                return Some(anc.to_path_buf());
            }
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for anc in dir.ancestors().take(6) {
                if is_workspace_root(anc) {
                    return Some(anc.to_path_buf());
                }
            }
        }
    }

    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for anc in manifest.ancestors().take(4) {
        if is_workspace_root(anc) {
            return Some(anc.to_path_buf());
        }
    }

    None
}

fn is_workspace_root(p: &Path) -> bool {
    p.join("wgpu_backend").join("shaders").is_dir()
        || p.join("vulkan_backend").join("shaders").is_dir()
}

/// Probes shader and OpenCL kernel pack availability starting from the discovered workspace root.
pub fn probe_shader_packs() -> ShaderPackStatus {
    match discover_workspace_root() {
        Some(root) => probe_shader_packs_at(&root),
        None => ShaderPackStatus {
            root: None,
            wgsl_found: 0,
            wgsl_total: WGSL_SHADERS.len(),
            vulkan_glsl_found: 0,
            vulkan_glsl_total: VULKAN_GLSL_SHADERS.len(),
            vulkan_spv_found: 0,
            vulkan_spv_total: VULKAN_GLSL_SHADERS.len(),
            opencl_source_found: false,
            opencl_kernels_verified: 0,
            opencl_kernels_total: OPENCL_KERNELS.len(),
        },
    }
}

/// Probes shader and OpenCL kernel pack availability at an explicit SoftMush workspace `root`.
pub fn probe_shader_packs_at(root: &Path) -> ShaderPackStatus {
    let wgsl_found = WGSL_SHADERS
        .iter()
        .filter(|s| root.join(s.rel_path).is_file())
        .count();

    let vulkan_glsl_found = VULKAN_GLSL_SHADERS
        .iter()
        .filter(|s| root.join(s.rel_path).is_file())
        .count();

    let vulkan_spv_found = VULKAN_GLSL_SHADERS
        .iter()
        .filter(|s| {
            let spv_rel = s.rel_path.trim_end_matches(".comp");
            root.join(format!("{spv_rel}.spv")).is_file()
        })
        .count();

    let opencl_path = root.join(OPENCL_SOURCE_REL_PATH);
    let (opencl_source_found, opencl_kernels_verified) = if opencl_path.is_file() {
        match fs::read_to_string(&opencl_path) {
            Ok(src) => {
                let count = OPENCL_KERNELS
                    .iter()
                    .filter(|k| src.contains(k.name))
                    .count();
                (true, count)
            }
            Err(_) => (true, 0),
        }
    } else {
        (false, 0)
    };

    ShaderPackStatus {
        root: Some(root.to_path_buf()),
        wgsl_found,
        wgsl_total: WGSL_SHADERS.len(),
        vulkan_glsl_found,
        vulkan_glsl_total: VULKAN_GLSL_SHADERS.len(),
        vulkan_spv_found,
        vulkan_spv_total: VULKAN_GLSL_SHADERS.len(),
        opencl_source_found,
        opencl_kernels_verified,
        opencl_kernels_total: OPENCL_KERNELS.len(),
    }
}
