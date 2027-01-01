//! Universal Cross-Platform WGSL Compute Shader Suite & Offline `naga 22.1.0` Cross-Compiler
//! for SoftMush.
//!
//! Embeds all 4 spec-compliant WGSL compute shaders covering SoftMush core operators
//! (SGEMM, Softmax/LogSoftmax, LayerNorm/RMSNorm, Activations + Binary Ops + OCP FP8 E4M3FN), strictly
//! validates each via `naga::valid::Validator` (`ValidationFlags::all()`, `Capabilities::empty()`),
//! and cross-compiles every shader offline to all four native GPU shader IRs:
//!
//! - **Vulkan / WebGPU**: SPIR-V 1.3 (`naga::back::spv`)
//! - **Apple Silicon / macOS / iOS**: Metal Shading Language 2.1 (`naga::back::msl`)
//! - **Windows DirectX 12**: HLSL Shader Model 6.0 (`naga::back::hlsl`)
//! - **OpenGL 4.5 / Cross-Platform Desktop**: GLSL 450 Core (`naga::back::glsl`)

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use naga::back::{glsl, hlsl, msl, spv};
use naga::proc::BoundsCheckPolicies;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{Module, ResourceBinding};

/// Native `wgpu 22.1.0` cross-platform GPU compute execution runtime (DX12 / Metal / Vulkan / WebGPU).
#[cfg(feature = "runtime")]
pub mod runtime;

#[cfg(feature = "runtime")]
pub use runtime::{
    ActivationKind, BinaryOpKind, WgpuAdapterSummary, WgpuComputeRuntime,
};

/// 16x16 workgroup-shared tiled SGEMM (`trans_a`, `trans_b`, `alpha`, `beta`).
pub const WGSL_GEMM: &str = include_str!("../shaders/gemm.wgsl");
/// Row-wise numerically stable `softmax` & `log_softmax` (workgroup parallel reduction).
pub const WGSL_SOFTMAX: &str = include_str!("../shaders/softmax.wgsl");
/// `LayerNorm` & `RMSNorm` (parallel mean/variance reduction, optional weight/bias).
pub const WGSL_NORM: &str = include_str!("../shaders/norm.wgsl");
/// `ReLU`, `GELU`, `SiLU`, `Sigmoid`, `Tanh`, binary `Add`/`Sub`/`Mul`/`Div`, and OCP `Fp8E4M3FN`.
pub const WGSL_ACTIVATIONS: &str = include_str!("../shaders/activations.wgsl");

/// Portable OpenCL 1.2+ C99 kernel pack (AMD / Intel / FPGA / legacy GPUs).
pub const OPENCL_KERNELS: &str = include_str!("../opencl_kernels/softmush_kernels.cl");

/// Registry of all 4 embedded WGSL compute shaders `(name, wgsl_source)`.
pub const ALL_SHADERS: &[(&str, &str)] = &[
    ("gemm", WGSL_GEMM),
    ("softmax", WGSL_SOFTMAX),
    ("norm", WGSL_NORM),
    ("activations", WGSL_ACTIVATIONS),
];

/// Full cross-compilation artifacts for a single WGSL compute shader module.
#[derive(Debug, Clone)]
pub struct CompiledShader {
    pub name: String,
    pub wgsl_bytes: usize,
    pub entry_points: Vec<String>,
    pub spirv_words: Vec<u32>,
    pub msl_source: String,
    pub hlsl_source: String,
    pub glsl_sources: Vec<(String, String)>,
}

/// Summary statistics returned by [`validate_all_wgsl`] and [`emit_cross_compiled_targets`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderReport {
    pub name: &'static str,
    pub wgsl_bytes: usize,
    pub entry_points: Vec<String>,
    pub spirv_words: usize,
    pub spirv_bytes: usize,
    pub msl_bytes: usize,
    pub hlsl_bytes: usize,
    pub glsl_bytes: usize,
    pub glsl_entry_points: usize,
}

/// Builds deterministic Metal buffer-slot mappings for every entry point in `module`
/// so MSL output binds real `[[buffer(slot)]]` slots with `fake_missing_bindings = false`.
fn build_msl_options(module: &Module) -> msl::Options {
    let mut binding_list: Vec<(ResourceBinding, bool)> = Vec::new();
    for (_handle, gv) in module.global_variables.iter() {
        if let Some(binding) = gv.binding.clone() {
            let mutable = matches!(
                gv.space,
                naga::AddressSpace::Storage { access }
                    if access.contains(naga::StorageAccess::STORE)
            );
            binding_list.push((binding, mutable));
        }
    }
    binding_list.sort_by_key(|(b, _)| (b.group, b.binding));

    let mut per_entry_point_map = msl::EntryPointResourceMap::new();
    for ep in &module.entry_points {
        let mut resources: msl::BindingMap = BTreeMap::new();
        let mut next_slot: msl::Slot = 0;
        for (rb, mutable) in &binding_list {
            resources.insert(
                rb.clone(),
                msl::BindTarget {
                    buffer: Some(next_slot),
                    texture: None,
                    sampler: None,
                    binding_array_size: None,
                    mutable: *mutable,
                },
            );
            next_slot = next_slot.saturating_add(1);
        }
        per_entry_point_map.insert(
            ep.name.clone(),
            msl::EntryPointResources {
                resources,
                push_constant_buffer: None,
                sizes_buffer: Some(next_slot),
            },
        );
    }

    msl::Options {
        lang_version: (2, 1),
        per_entry_point_map,
        inline_samplers: Vec::new(),
        spirv_cross_compatibility: false,
        fake_missing_bindings: false,
        bounds_check_policies: BoundsCheckPolicies::default(),
        zero_initialize_workgroup_memory: true,
    }
}

/// Builds deterministic HLSL Shader Model 6.0 binding mappings with `fake_missing_bindings = false`.
fn build_hlsl_options(module: &Module) -> hlsl::Options {
    let mut binding_map: hlsl::BindingMap = BTreeMap::new();
    for (_handle, gv) in module.global_variables.iter() {
        if let Some(rb) = gv.binding.clone() {
            binding_map.insert(
                rb.clone(),
                hlsl::BindTarget {
                    space: rb.group as u8,
                    register: rb.binding,
                    binding_array_size: None,
                },
            );
        }
    }
    hlsl::Options {
        shader_model: hlsl::ShaderModel::V6_0,
        binding_map,
        fake_missing_bindings: false,
        special_constants_binding: None,
        push_constants_target: None,
        zero_initialize_workgroup_memory: true,
    }
}

/// Parses, strictly validates (`ValidationFlags::all()`, `Capabilities::empty()`), and
/// cross-compiles a single WGSL shader to SPIR-V, Metal MSL, DirectX 12 HLSL, and OpenGL GLSL.
pub fn compile_wgsl_shader(name: &str, wgsl_src: &str) -> Result<CompiledShader, String> {
    // 1. Parse WGSL
    let module = naga::front::wgsl::parse_str(wgsl_src)
        .map_err(|e| format!("[{name}] WGSL parse error:\n{}", e.emit_to_string(wgsl_src)))?;

    // 2. Strict naga validation with zero extra capability assumptions (universal WebGPU baseline)
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    let info = validator
        .validate(&module)
        .map_err(|e| format!("[{name}] naga validation error:\n{}", e.emit_to_string(wgsl_src)))?;

    let entry_points: Vec<String> = module
        .entry_points
        .iter()
        .map(|ep| ep.name.clone())
        .collect();
    if entry_points.is_empty() {
        return Err(format!("[{name}] shader contains zero entry points"));
    }

    // 3. Cross-compile -> Vulkan / WebGPU SPIR-V 1.3
    let spv_opts = spv::Options {
        lang_version: (1, 3),
        flags: spv::WriterFlags::empty(),
        binding_map: spv::BindingMap::default(),
        capabilities: None,
        bounds_check_policies: BoundsCheckPolicies::default(),
        zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::Polyfill,
        debug_info: None,
    };
    let spirv_words = spv::write_vec(&module, &info, &spv_opts, None)
        .map_err(|e| format!("[{name}] SPIR-V backend error: {e}"))?;

    // 4. Cross-compile -> Apple Metal MSL 2.1
    let msl_opts = build_msl_options(&module);
    let msl_pipeline_opts = msl::PipelineOptions::default();
    let (msl_source, msl_info) =
        msl::write_string(&module, &info, &msl_opts, &msl_pipeline_opts)
            .map_err(|e| format!("[{name}] MSL backend error: {e}"))?;
    for (idx, ep_res) in msl_info.entry_point_names.iter().enumerate() {
        if let Err(err) = ep_res {
            return Err(format!(
                "[{name}] MSL entry point #{idx} translation error: {err}"
            ));
        }
    }

    // 5. Cross-compile -> Windows DirectX 12 HLSL SM 6.0
    let hlsl_opts = build_hlsl_options(&module);
    let mut hlsl_source = String::new();
    let hlsl_info = {
        let mut writer = hlsl::Writer::new(&mut hlsl_source, &hlsl_opts);
        writer
            .write(&module, &info, None)
            .map_err(|e| format!("[{name}] HLSL backend error: {e}"))?
    };
    for (idx, ep_res) in hlsl_info.entry_point_names.iter().enumerate() {
        if let Err(err) = ep_res {
            return Err(format!(
                "[{name}] HLSL entry point #{idx} translation error: {err}"
            ));
        }
    }

    // 6. Cross-compile -> OpenGL 4.5 GLSL (one compilation unit per compute entry point)
    let glsl_opts = glsl::Options {
        version: glsl::Version::Desktop(450),
        writer_flags: glsl::WriterFlags::empty(),
        binding_map: glsl::BindingMap::default(),
        zero_initialize_workgroup_memory: true,
    };
    let mut glsl_sources = Vec::with_capacity(module.entry_points.len());
    for ep in &module.entry_points {
        let pipeline_opts = glsl::PipelineOptions {
            shader_stage: ep.stage,
            entry_point: ep.name.clone(),
            multiview: None,
        };
        let mut glsl_out = String::new();
        {
            let mut writer = glsl::Writer::new(
                &mut glsl_out,
                &module,
                &info,
                &glsl_opts,
                &pipeline_opts,
                BoundsCheckPolicies::default(),
            )
            .map_err(|e| format!("[{name}::{}] GLSL init error: {e}", ep.name))?;
            writer
                .write()
                .map_err(|e| format!("[{name}::{}] GLSL write error: {e}", ep.name))?;
        }
        glsl_sources.push((ep.name.clone(), glsl_out));
    }

    Ok(CompiledShader {
        name: name.to_string(),
        wgsl_bytes: wgsl_src.len(),
        entry_points,
        spirv_words,
        msl_source,
        hlsl_source,
        glsl_sources,
    })
}

fn to_report(name: &'static str, compiled: &CompiledShader) -> ShaderReport {
    let glsl_bytes: usize = compiled.glsl_sources.iter().map(|(_, s)| s.len()).sum();
    ShaderReport {
        name,
        wgsl_bytes: compiled.wgsl_bytes,
        entry_points: compiled.entry_points.clone(),
        spirv_words: compiled.spirv_words.len(),
        spirv_bytes: compiled.spirv_words.len() * std::mem::size_of::<u32>(),
        msl_bytes: compiled.msl_source.len(),
        hlsl_bytes: compiled.hlsl_source.len(),
        glsl_bytes,
        glsl_entry_points: compiled.glsl_sources.len(),
    }
}

/// Strictly validates all 4 embedded WGSL shaders via `naga` and cross-compiles every shader
/// to SPIR-V (Vulkan), MSL (Apple Metal), HLSL (DirectX 12), and GLSL (OpenGL 4.5).
pub fn validate_all_wgsl() -> Result<Vec<ShaderReport>, String> {
    let mut reports = Vec::with_capacity(ALL_SHADERS.len());
    for &(name, src) in ALL_SHADERS {
        let compiled = compile_wgsl_shader(name, src)?;
        reports.push(to_report(name, &compiled));
    }
    Ok(reports)
}

/// Cross-compiles all 4 embedded WGSL shaders and writes the resulting SPIR-V (`.spv`),
/// Apple Metal (`.metal`), DirectX 12 HLSL (`.hlsl`), and OpenGL GLSL (`.comp.glsl`)
/// artifacts under `out_dir/{spirv,msl,hlsl,glsl}/`.
pub fn emit_cross_compiled_targets(out_dir: impl AsRef<Path>) -> Result<Vec<ShaderReport>, String> {
    let root = out_dir.as_ref();
    let spv_dir = root.join("spirv");
    let msl_dir = root.join("msl");
    let hlsl_dir = root.join("hlsl");
    let glsl_dir = root.join("glsl");

    for dir in [&spv_dir, &msl_dir, &hlsl_dir, &glsl_dir] {
        fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create {}: {e}", dir.display()))?;
    }

    let mut reports = Vec::with_capacity(ALL_SHADERS.len());
    for &(name, src) in ALL_SHADERS {
        let compiled = compile_wgsl_shader(name, src)?;

        // Write SPIR-V binary (little-endian u32 words)
        let mut spv_bytes = Vec::with_capacity(compiled.spirv_words.len() * 4);
        for &w in &compiled.spirv_words {
            spv_bytes.extend_from_slice(&w.to_le_bytes());
        }
        fs::write(spv_dir.join(format!("{name}.spv")), &spv_bytes)
            .map_err(|e| format!("failed to write SPIR-V for {name}: {e}"))?;

        // Write Metal MSL
        fs::write(msl_dir.join(format!("{name}.metal")), &compiled.msl_source)
            .map_err(|e| format!("failed to write MSL for {name}: {e}"))?;

        // Write DirectX 12 HLSL
        fs::write(hlsl_dir.join(format!("{name}.hlsl")), &compiled.hlsl_source)
            .map_err(|e| format!("failed to write HLSL for {name}: {e}"))?;

        // Write OpenGL GLSL (one file per entry point, or single file when unique)
        if compiled.glsl_sources.len() == 1 {
            let (_, ref code) = compiled.glsl_sources[0];
            fs::write(glsl_dir.join(format!("{name}.comp.glsl")), code)
                .map_err(|e| format!("failed to write GLSL for {name}: {e}"))?;
        } else {
            for (ep_name, code) in &compiled.glsl_sources {
                fs::write(
                    glsl_dir.join(format!("{name}__{ep_name}.comp.glsl")),
                    code,
                )
                .map_err(|e| format!("failed to write GLSL for {name}::{ep_name}: {e}"))?;
            }
        }

        reports.push(to_report(name, &compiled));
    }

    Ok(reports)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPIRV_MAGIC: u32 = 0x0723_0203;

    #[test]
    fn test_all_9_wgsl_shaders_validate_and_cross_compile_all_4_targets() {
        assert_eq!(ALL_SHADERS.len(), 4, "expected exactly 4 WGSL shaders");

        let reports = validate_all_wgsl().expect("all 4 WGSL shaders must validate & compile");
        assert_eq!(reports.len(), 4);

        let mut total_eps = 0usize;
        let mut total_spv_words = 0usize;
        let mut total_msl_bytes = 0usize;
        let mut total_hlsl_bytes = 0usize;
        let mut total_glsl_bytes = 0usize;

        for (report, &(name, src)) in reports.iter().zip(ALL_SHADERS.iter()) {
            assert_eq!(report.name, name);
            assert!(report.wgsl_bytes > 0);
            assert!(!report.entry_points.is_empty());
            assert!(report.spirv_words >= 5);
            assert!(report.msl_bytes > 0);
            assert!(report.hlsl_bytes > 0);
            assert!(report.glsl_bytes > 0);
            assert_eq!(report.glsl_entry_points, report.entry_points.len());

            // Also inspect compiled payload directly for magic headers & target signatures
            let compiled = compile_wgsl_shader(name, src).expect("re-compile succeeded");
            assert_eq!(
                compiled.spirv_words[0], SPIRV_MAGIC,
                "{name}: invalid SPIR-V magic word"
            );
            assert!(
                compiled.msl_source.contains("kernel void "),
                "{name}: MSL missing compute kernel entry"
            );
            assert!(
                compiled.hlsl_source.contains("[numthreads("),
                "{name}: HLSL missing [numthreads(...)] attribute"
            );
            for (ep, glsl_src) in &compiled.glsl_sources {
                assert!(
                    glsl_src.starts_with("#version 450 core"),
                    "{name}::{ep}: GLSL missing #version 450 core header"
                );
                assert!(
                    glsl_src.contains("local_size_x"),
                    "{name}::{ep}: GLSL missing compute local_size layout"
                );
            }

            total_eps += report.entry_points.len();
            total_spv_words += report.spirv_words;
            total_msl_bytes += report.msl_bytes;
            total_hlsl_bytes += report.hlsl_bytes;
            total_glsl_bytes += report.glsl_bytes;

            println!(
                "  {:<20} | eps={:<2} ({}) | wgsl={:>5}B | spv={:>5} words ({:>6}B) | msl={:>5}B | hlsl={:>5}B | glsl={:>5}B",
                report.name,
                report.entry_points.len(),
                report.entry_points.join(","),
                report.wgsl_bytes,
                report.spirv_words,
                report.spirv_bytes,
                report.msl_bytes,
                report.hlsl_bytes,
                report.glsl_bytes,
            );
        }

        println!(
            "TOTAL: 4/4 WGSL validated, {} compute entry points | SPV={} words ({}B) | MSL={}B | HLSL={}B | GLSL={}B",
            total_eps,
            total_spv_words,
            total_spv_words * 4,
            total_msl_bytes,
            total_hlsl_bytes,
            total_glsl_bytes,
        );
        assert_eq!(total_eps, 9, "expected 9 compute entry points across 4 WGSL modules");
    }

    #[test]
    fn test_emit_cross_compiled_targets_writes_valid_artifacts() {
        let out_dir = std::env::temp_dir().join(format!(
            "softmush_wgpu_emit_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&out_dir);

        let reports = emit_cross_compiled_targets(&out_dir)
            .expect("emit_cross_compiled_targets must succeed");
        assert_eq!(reports.len(), 4);

        for report in &reports {
            let spv_path = out_dir.join("spirv").join(format!("{}.spv", report.name));
            let spv_bytes = fs::read(&spv_path).expect("read .spv");
            assert_eq!(spv_bytes.len(), report.spirv_bytes);
            let magic = u32::from_le_bytes([spv_bytes[0], spv_bytes[1], spv_bytes[2], spv_bytes[3]]);
            assert_eq!(magic, SPIRV_MAGIC);

            let msl_path = out_dir.join("msl").join(format!("{}.metal", report.name));
            assert_eq!(fs::read_to_string(&msl_path).expect("read .metal").len(), report.msl_bytes);

            let hlsl_path = out_dir.join("hlsl").join(format!("{}.hlsl", report.name));
            assert_eq!(fs::read_to_string(&hlsl_path).expect("read .hlsl").len(), report.hlsl_bytes);

            if report.entry_points.len() == 1 {
                let glsl_path = out_dir.join("glsl").join(format!("{}.comp.glsl", report.name));
                assert_eq!(
                    fs::read_to_string(&glsl_path).expect("read .comp.glsl").len(),
                    report.glsl_bytes
                );
            } else {
                let mut sum_bytes = 0usize;
                for ep in &report.entry_points {
                    let glsl_path = out_dir
                        .join("glsl")
                        .join(format!("{}__{ep}.comp.glsl", report.name));
                    sum_bytes += fs::read_to_string(&glsl_path)
                        .expect("read multi-ep .comp.glsl")
                        .len();
                }
                assert_eq!(sum_bytes, report.glsl_bytes);
            }
        }

        let _ = fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn test_opencl_kernel_pack_contains_all_required_kernels() {
        let required = [
            "sm_cl_gemm_f32",
            "sm_cl_softmax_f32",
            "sm_cl_layernorm_f32",
            "sm_cl_rmsnorm_f32",
            "sm_cl_activation_f32",
        ];
        for kernel_name in required {
            let sig = format!("__kernel void {kernel_name}(");
            assert!(
                OPENCL_KERNELS.contains(&sig),
                "OpenCL pack missing required kernel signature: {sig}"
            );
        }
    }
}
