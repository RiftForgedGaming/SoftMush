# SoftMush

A PyTorch-style N-D tensor library with reverse-mode autograd, written in pure Rust.

- **Dependencies:** zero external crate dependencies in the core workspace (Rust `std` only).
- **Safety:** `#![deny(unsafe_code)]` in the pure-CPU crates. `unsafe` is limited to the C ABI
  (`softmush-ffi`) and the dynamic-library loaders in `softmush-gpu`.
- **Determinism:** pairwise-summed softmax (from `rust-softmax`), a seeded PRNG, and
  reproducible CPU kernels.

## Workspace Crates

| Crate | Purpose | Key exports |
|---|---|---|
| `softmush-softmax` | Deterministic softmax primitives | `softmax_{f32,f64}`, `softmax_in_place_*`, `log_softmax_*`, `softmax_backward_*`, `log_softmax_backward_*`, `logsumexp_*`, `cross_entropy_row_f32` |
| `softmush-core` | N-D `Tensor`, dynamic autograd, model I/O | `Tensor`, `Rng`, `Bf16`, `Fp8E4M3`, `no_grad`, `checkpoint`, `DataLoader`, `StateDict` (`.smpt`), `safetensors` and `GGUF` readers/writers, graph IR with elementwise fusion |
| `softmush-nn` | `nn.Module`-style layers | `Module`, `Linear`, `Embedding`, `LayerNorm`, `RMSNorm`, `Conv1d`, `Dropout`, `SwiGLU`, `Mlp`, `CausalMultiHeadAttention`, `DenseGPT` |
| `softmush-optim` | Optimizers and schedules | `Optimizer`, `Sgd`, `AdamW`, `LionOpt`, `FactoredRMSOpt`, `cosine_lr_scale`, `clip_grad_norm` |
| `softmush-gpu` | GPU runtime and dispatch | `Device`, `ComputeBackend`, `CpuBackend`, `CudaBackend`, `VulkanBackend`, `AutoBackend`, `CudaContext`, `VramPool`, `GpuTensor`, `GpuTape`, `CudaGraph`, shader registry |
| `softmush-ffi` | C ABI + Python `ctypes` bindings | `rust_softmax_*` (ABI-compatible with `rust-softmax`), `softmush_log_softmax_*`, `SoftMushTensor` autograd handles, `softmush_gpu_available_mask`, `softmush_gpu_backend_summary` |
| `softmush` | Umbrella crate | `softmush::{softmax, core, nn, optim, gpu, prelude}` |

## GPU Backends

GPU support is optional. The Rust crates load the native libraries at run time and fall back to
the CPU backend when they are missing; nothing GPU-related is needed to build or test the
workspace.

- **CUDA / cuBLAS** (`cuda_backend/`): C ABI DLL/shared library with FP32 and BF16 Tensor Core
  GEMM, softmax, LayerNorm/RMSNorm, activations, embeddings, backward kernels, AdamW, OCP FP8
  E4M3 helpers, persistent contexts and CUDA Graph capture.
- **Vulkan 1.1+** (`vulkan_backend/`): cross-vendor SPIR-V compute (GEMM, softmax, norms,
  activations, FP8) with shaders embedded in `shaders_spv.h`.
- **WGSL / naga / OpenCL** (`wgpu_backend/`, standalone crate): WGSL shaders validated with
  `naga` and cross-compiled offline to SPIR-V, Metal MSL, HLSL and GLSL, an optional `wgpu`
  runtime (`--features runtime`), and a portable OpenCL 1.2 kernel pack.

## Quick Start

```sh
# Build and test the workspace (CPU only)
cargo build --workspace
cargo test --workspace

# Build the C/Python shared library and run the Python smoke test
cargo build --release -p softmush-ffi
python python/softmush.py
python python/test_softmush_cpu.py

# Optional: WGSL cross-compiler crate
cd wgpu_backend && cargo test
```

Optional native GPU libraries:

```powershell
pwsh -File cuda_backend/build_cuda.ps1      # Windows, needs CUDA Toolkit + MSVC
pwsh -File vulkan_backend/build_vulkan.ps1  # Windows, needs Vulkan SDK + MSVC
```

```sh
./cuda_backend/build_cuda.sh                # Linux, needs CUDA Toolkit
```

Live GPU parity tests are skipped unless `SOFTMUSH_ALLOW_GPU_TEST=1` is set.

## Example

```rust
use softmush::prelude::*;

let mut rng = Rng::new(0);
let x = rng.randn(&[4, 8]);
let layer = Linear::new(8, 2, true, &mut rng);
let loss = layer.forward(&x).relu().sum();
loss.backward();
```

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
Copyright 2026 RiftForged Development Corp.
