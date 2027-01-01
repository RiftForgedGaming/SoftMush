# SoftMush Architecture

Zero external crate dependencies in the core workspace (pure Rust `std`, offline-buildable,
deterministic, C/Python FFI-ready).

## Workspace Crates

1. **`softmush-softmax`** (`crates/softmush-softmax`):
   - Deterministic pairwise-summed `softmax_f32/f64` and `softmax_in_place_f32/f64` (direct
     lineage from `rust-softmax`, identical NaN/±inf/empty semantics and summation order).
   - `log_softmax_f32/f64`, `softmax_backward_f32/f64`, `log_softmax_backward_f32/f64`.
   - `logsumexp_f32/f64`, `cross_entropy_row_f32`.

2. **`softmush-core`** (`crates/softmush-core`, depends on `softmush-softmax`):
   - `Tensor`: cloneable handle to an N-D `f32` contiguous tensor with a reverse-mode dynamic
     autograd tape (define-by-run semantics).
   - `Rng`: deterministic SplitMix64 + Xoshiro256++ PRNG (uniform, normal, randperm, randint).
   - `Bf16` / `Bf16Vec`: bit-exact software `f32 <-> bf16` (round-to-nearest-even).
   - `Fp8E4M3` / `Fp8Vec`: OCP FP8 E4M3FN codec.
   - `no_grad(|| ...)` thread-local guard, `is_grad_enabled()`, activation `checkpoint()`.
   - N-D ops with analytical backward passes (verified by finite-difference `gradcheck`):
     - Creation: `zeros`, `ones`, `full`, `from_slice`, `from_vec`, `scalar`, `arange`,
       `linspace`, `eye`, `randn`, `rand`, `uniform`, `zeros_like`, `ones_like`.
     - Shape/indexing: `reshape`, `transpose`, `permute`, `t`, `unsqueeze`, `squeeze`,
       `expand`, `narrow`, `cat`, `stack`, `chunk`, `pad_last`, `pad_dim`, `gather`,
       `index_select`, `masked_fill`, `where_cond`, `topk`.
     - Elementwise (broadcasting): `add`, `sub`, `mul`, `div`, `neg`, `abs`, `powf`, `square`,
       `sqrt`, `rsqrt`, `exp`, `ln`, `log1p`, `floor`, `clamp*`, `sign`, scalar variants.
     - Activations: `relu`, `gelu`, `silu`, `sigmoid`, `log_sigmoid`, `tanh`, `softmax(dim)`,
       `log_softmax(dim)`.
     - Reductions: `sum`, `sum_dim`, `mean`, `mean_dim`, `max_dim`, `min_dim`, `var_dim`,
       `logsumexp`, `norm`, `argmax_dim`.
     - Linear algebra: `matmul` (2D, batched, broadcast N-D), `mm`, `bmm`; cache-blocked,
       multi-threaded CPU GEMM (`set_cpu_num_threads`).
     - Neural ops: `conv1d` (full/grouped/depthwise, dilated), `embedding`, `layer_norm`,
       `rms_norm`.
     - Losses: `mse_loss`, `cross_entropy`, `cross_entropy_per_token`, `cosine_similarity`.
   - Serialization: `.smpt` atomic checkpoints (`StateDict`), HuggingFace `safetensors`, `GGUF`.
   - `DataLoader`, `TensorDataset`, `TokenShardDataset`.
   - `graph`: static trace-and-fuse graph IR with a CPU interpreter and WGSL emission for fused
     elementwise kernels.

3. **`softmush-nn`** (`crates/softmush-nn`, depends on `softmush-core`):
   - `Module` trait, `NamedParam`, `ParamList`, state-dict loading/saving.
   - Layers: `Linear`, `Embedding`, `LayerNorm`, `RMSNorm`, `Conv1d`, `Dropout`, `SwiGLU`, `Mlp`,
     `CausalMultiHeadAttention`, `DenseGptBlock`, `DenseGPT`.

4. **`softmush-optim`** (`crates/softmush-optim`, depends on `softmush-core`):
   - `Optimizer` trait, `cosine_lr_scale`, `clip_grad_norm`.
   - `Sgd`, `AdamW`, `LionOpt` (optional `sparse_row_keep`), `FactoredRMSOpt` (Adafactor-style
     row+column second moments with RMS clipping).

5. **`softmush-gpu`** (`crates/softmush-gpu`):
   - `ComputeBackend` trait: GEMM, softmax/log-softmax, LayerNorm, RMSNorm, activations, binary
     ops, FP8 quantize/dequantize.
   - `CpuBackend` (reference), `CudaBackend` and `VulkanBackend` (dynamic loading; loading never
     initializes a GPU driver), `AutoBackend` with `CUDA -> Vulkan -> CPU` fallback.
   - CUDA runtime: `CudaContext`, `VramPool`, `PooledGpuBuf`, `GpuTensor`, `CudaGraph`, and the
     `GpuTape` on-device autograd tape.
   - `shaders`: registry of the WGSL, Vulkan GLSL and OpenCL kernel packs.

6. **`softmush-ffi`** (`crates/softmush-ffi`, `cdylib` + `staticlib`, `include/softmush.h`,
   `python/softmush.py`):
   - Exact C ABI compatibility with `rust-softmax` plus the `softmush_*` C API for log-softmax,
     `SoftMushTensor` autograd handles and GPU availability probing.

7. **`softmush`** (`crates/softmush`): umbrella crate re-exporting all subsystems and a `prelude`.

## Native Backends

- `cuda_backend/`: `softmush_cuda.cu` / `softmush_cuda.h` C ABI (see its README).
- `vulkan_backend/`: `softmush_vulkan.cpp` / `softmush_vulkan.h`, GLSL shaders and embedded
  SPIR-V (`shaders_spv.h`).
- `wgpu_backend/`: standalone crate with WGSL shaders, `naga` cross-compilation, an optional
  `wgpu` runtime, and OpenCL kernels.
