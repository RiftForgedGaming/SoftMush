# SoftMush WGSL / naga / OpenCL Backend Pack (`wgpu_backend`)

Standalone crate (not part of the main workspace) containing:

- **WGSL compute shaders** (`shaders/*.wgsl`), validated with `naga 22.1.0`
  (`ValidationFlags::all()`, `Capabilities::empty()`).
- **Offline cross-compilation** of every shader to SPIR-V 1.3, Metal MSL 2.1, HLSL SM 6.0 and
  GLSL 450 (`validate_all_wgsl`, `emit_cross_compiled_targets`).
- **Optional `wgpu 22.1.0` runtime** (`--features runtime`, `WgpuComputeRuntime`) for
  DX12 / Metal / Vulkan / WebGPU execution.
- **OpenCL 1.2 kernel pack** (`opencl_kernels/softmush_kernels.cl`).

## WGSL Shaders

| Shader | Entry points | Operation |
|---|---|---|
| `gemm.wgsl` | `gemm_f32` | 16x16 tiled SGEMM |
| `softmax.wgsl` | `softmax_f32`, `log_softmax_f32` | Row-wise softmax and log-softmax |
| `norm.wgsl` | `layernorm_f32`, `rmsnorm_f32` | LayerNorm and RMSNorm |
| `activations.wgsl` | `unary_act_f32`, `binary_op_f32`, `fp8_e4m3fn_quant`, `fp8_e4m3fn_dequant` | Activations, binary ops, OCP FP8 E4M3FN |

## OpenCL Kernels

`sm_cl_gemm_f32`, `sm_cl_softmax_f32`, `sm_cl_layernorm_f32`, `sm_cl_rmsnorm_f32`,
`sm_cl_activation_f32`, plus FP8 quantize/dequantize helpers.

## Usage

```sh
cd wgpu_backend
cargo test                                  # validate + cross-compile all shaders (CPU only)
cargo test --features runtime               # also build the wgpu runtime
cargo run --example emit_targets -- dist    # write SPIR-V / MSL / HLSL / GLSL to ./dist
```

Live GPU runtime tests are skipped unless `SOFTMUSH_ALLOW_GPU_TEST=1` is set.
