//! CLI helper to emit all 4 cross-compiled GPU targets (SPIR-V, Metal MSL, DirectX 12 HLSL,
//! OpenGL 4.5 GLSL) from the 4 embedded SoftMush WGSL shaders.

use std::env;
use std::process;

fn main() {
    let out_dir = env::args().nth(1).unwrap_or_else(|| "dist".to_string());
    match softmush_wgpu_backend::emit_cross_compiled_targets(&out_dir) {
        Ok(reports) => {
            println!(
                "Emitted {}/{} SoftMush WGSL shaders to `{out_dir}/{{spirv,msl,hlsl,glsl}}`:",
                reports.len(),
                softmush_wgpu_backend::ALL_SHADERS.len()
            );
            for r in &reports {
                println!(
                    "  {:<20} eps={:<2} spv={}B msl={}B hlsl={}B glsl={}B",
                    r.name,
                    r.entry_points.len(),
                    r.spirv_bytes,
                    r.msl_bytes,
                    r.hlsl_bytes,
                    r.glsl_bytes
                );
            }
        }
        Err(err) => {
            eprintln!("error: {err}");
            process::exit(1);
        }
    }
}
