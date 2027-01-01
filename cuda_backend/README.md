# SoftMush CUDA Backend (`softmush_cuda`)

C ABI CUDA/cuBLAS kernel library loaded at run time by `softmush-gpu` (`CudaBackend`).
Builds targeting `sm_86`, `sm_89` and `compute_89` PTX.

## Exports

- **Device & memory:** `sm_cuda_device_info`, `sm_cuda_malloc`, `sm_cuda_free`, `sm_cuda_htod`,
  `sm_cuda_dtoh`, `sm_cuda_sync`, `sm_cuda_dtod`, `sm_cuda_memset_zero`,
  `sm_cuda_host_alloc`, `sm_cuda_host_free`.
- **Persistent context:** `sm_cuda_ctx_create`, `sm_cuda_ctx_destroy`,
  `sm_cuda_ctx_cublas_handle`, `sm_cuda_ctx_compute_stream`, `sm_cuda_ctx_copy_stream`.
- **CUDA Graphs:** `sm_cuda_graph_begin_capture`, `sm_cuda_graph_end_capture`,
  `sm_cuda_graph_launch`, `sm_cuda_graph_destroy`.
- **GEMM:** `sm_cuda_gemm_f32`, `sm_cuda_gemm_bf16_tc`, optional `sm_cuda_gemm_bf16_out_bf16`.
- **Softmax & norms:** `sm_cuda_softmax_f32`, `sm_cuda_log_softmax_f32`,
  `sm_cuda_layernorm_f32`, `sm_cuda_rmsnorm_f32`, and their backward kernels.
- **Elementwise:** `sm_cuda_activation_f32`, `sm_cuda_binary_op_f32`, `sm_cuda_gated_mul_*`,
  `sm_cuda_activation_bwd_f32`, `sm_cuda_softmax_bwd_f32`.
- **Precision:** `sm_cuda_f32_to_bf16`, `sm_cuda_bf16_to_f32`, OCP FP8 E4M3 quantize/dequantize
  helpers (`sm_cuda_fp8_*`).
- **Embeddings & optimizer:** `sm_cuda_embedding_fwd_f32`, `sm_cuda_embedding_bwd_f32`,
  `sm_cuda_adamw_step_f32`.

See `softmush_cuda.h` for the full signatures.

## Build

```powershell
pwsh -File cuda_backend/build_cuda.ps1            # Windows: CUDA Toolkit 12.x + MSVC
pwsh -File cuda_backend/build_cuda.ps1 -OutDir out
```

```sh
./cuda_backend/build_cuda.sh [out_dir]            # Linux
```

The scripts compile only; they never run GPU code.
