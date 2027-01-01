#ifndef SOFTMUSH_CUDA_H
#define SOFTMUSH_CUDA_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
  #ifdef SOFTMUSH_CUDA_EXPORTS
    #define SM_CUDA_API __declspec(dllexport)
  #else
    #define SM_CUDA_API __declspec(dllimport)
  #endif
#else
  #define SM_CUDA_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes returned by all SoftMush CUDA API functions. */
#define SM_CUDA_OK              0
#define SM_CUDA_ERR_INVALID_ARG (-1)
#define SM_CUDA_ERR_RUNTIME     (-2)
#define SM_CUDA_ERR_CUBLAS      (-3)
#define SM_CUDA_ERR_NO_DEVICE   (-4)
#define SM_CUDA_ERR_UNSUPPORTED (-5)

/* Activation kinds for sm_cuda_activation_f32. */
#define SM_CUDA_ACT_RELU        0
#define SM_CUDA_ACT_GELU_TANH   1
#define SM_CUDA_ACT_SILU        2
#define SM_CUDA_ACT_SIGMOID     3
#define SM_CUDA_ACT_TANH        4

/* Binary op kinds for sm_cuda_binary_op_f32. */
#define SM_CUDA_BINOP_ADD       0
#define SM_CUDA_BINOP_SUB       1
#define SM_CUDA_BINOP_MUL       2
#define SM_CUDA_BINOP_DIV       3

/* Gate kinds for sm_cuda_gated_mul_fwd_f32 / sm_cuda_gated_mul_bwd_f32. */
#define SM_CUDA_GATE_SIGMOID    0
#define SM_CUDA_GATE_SILU       1

/* Device properties and VRAM report for sm_cuda_device_info. */
typedef struct SmCudaDeviceInfo {
    int32_t  device_index;
    int32_t  device_count;
    int32_t  compute_major;
    int32_t  compute_minor;
    int32_t  multiprocessor_count;
    uint64_t free_vram_bytes;
    uint64_t total_vram_bytes;
    char     name[256];
} SmCudaDeviceInfo;

/* ------------------------------------------------------------------ Device Info & Lifecycle */

/* Query CUDA compute capability (e.g. sm_86 / sm_89) and free/total VRAM. */
SM_CUDA_API int32_t sm_cuda_device_info(
    int32_t device_index,
    SmCudaDeviceInfo* out_info
);

/* Allocate `bytes` of device memory into `*out_ptr` (bytes == 0 sets *out_ptr = NULL). */
SM_CUDA_API int32_t sm_cuda_malloc(
    size_t bytes,
    void** out_ptr
);

/* Free device memory allocated by sm_cuda_malloc (NULL-safe). */
SM_CUDA_API int32_t sm_cuda_free(
    void* ptr
);

/* Copy `bytes` from host buffer `src_host` to device buffer `dst_dev` on `stream`. */
SM_CUDA_API int32_t sm_cuda_htod(
    void* dst_dev,
    const void* src_host,
    size_t bytes,
    void* stream
);

/* Copy `bytes` from device buffer `src_dev` to host buffer `dst_host` on `stream`. */
SM_CUDA_API int32_t sm_cuda_dtoh(
    void* dst_host,
    const void* src_dev,
    size_t bytes,
    void* stream
);

/* Synchronize `stream` (NULL = default stream). */
SM_CUDA_API int32_t sm_cuda_sync(
    void* stream
);

/* ------------------------------------------------------------------ Persistent Context & Pinned/Async Memory */

/*
 * Create a persistent SoftMush CUDA execution context on `device_index` owning:
 *   - a persistent cublasHandle_t (TF32 enabled for fast FP32 + Tensor Core BF16)
 *   - a non-blocking compute_stream
 *   - a non-blocking copy_stream (for async H2D/D2H copies)
 */
SM_CUDA_API int32_t sm_cuda_ctx_create(
    int32_t device_index,
    void** out_ctx
);

/* Synchronize and destroy a persistent context created by sm_cuda_ctx_create (NULL-safe). */
SM_CUDA_API int32_t sm_cuda_ctx_destroy(
    void* ctx
);

/* Return the persistent cublasHandle_t owned by `ctx` (NULL if `ctx` is NULL). */
SM_CUDA_API void* sm_cuda_ctx_cublas_handle(
    void* ctx
);

/* Return the persistent non-blocking compute cudaStream_t owned by `ctx` (NULL if `ctx` is NULL). */
SM_CUDA_API void* sm_cuda_ctx_compute_stream(
    void* ctx
);

/* Return the persistent non-blocking copy cudaStream_t owned by `ctx` (NULL if `ctx` is NULL). */
SM_CUDA_API void* sm_cuda_ctx_copy_stream(
    void* ctx
);

/* Allocate `bytes` of portable page-locked (pinned) host memory (`cudaHostAllocPortable`). */
SM_CUDA_API int32_t sm_cuda_host_alloc(
    size_t bytes,
    void** out_ptr
);

/* Free pinned host memory allocated by sm_cuda_host_alloc (NULL-safe). */
SM_CUDA_API int32_t sm_cuda_host_free(
    void* ptr
);

/* Async device-to-device copy of `bytes` from `src_dev` to `dst_dev` on `stream`. */
SM_CUDA_API int32_t sm_cuda_dtod(
    void* dst_dev,
    const void* src_dev,
    size_t bytes,
    void* stream
);

/* Async zero-fill of `bytes` at `dst_dev` on `stream`. */
SM_CUDA_API int32_t sm_cuda_memset_zero(
    void* dst_dev,
    size_t bytes,
    void* stream
);

/* ------------------------------------------------------------------ CUDA Graph Capture & Replay */

/* Begin thread-local CUDA graph capture on non-NULL `stream` (`cudaStreamCaptureModeThreadLocal`). */
SM_CUDA_API int32_t sm_cuda_graph_begin_capture(
    void* stream
);

/* End capture on `stream`, instantiate `cudaGraphExec_t` into `*out_graph_exec`, and free template `cudaGraph_t`. */
SM_CUDA_API int32_t sm_cuda_graph_end_capture(
    void* stream,
    void** out_graph_exec
);

/* Launch an instantiated `cudaGraphExec_t` on `stream`. */
SM_CUDA_API int32_t sm_cuda_graph_launch(
    void* graph_exec,
    void* stream
);

/* Destroy an instantiated `cudaGraphExec_t` created by sm_cuda_graph_end_capture (NULL-safe). */
SM_CUDA_API int32_t sm_cuda_graph_destroy(
    void* graph_exec
);

/*
 * Exact OCP FP8 E4M3FN (+/-448.0, RNE, no infinities, min subnormal 2^-9 = 1/512)
 * fake quantize-dequantize kernel:
 *   out[i] = fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(x[i] / scale)) * scale
 *
 * Parameters:
 *   d_x, d_out : [n] float32 device pointers (may alias in-place)
 *   n          : element count (> 0)
 *   scale      : positive per-tensor scale (e.g. max(absmax / 448.0f, 1e-12f); 0.0f defaults to 1.0f)
 *   stream     : optional cudaStream_t cast to void* (NULL = default stream)
 */
SM_CUDA_API int32_t sm_cuda_fp8_quant_dequant_f32(
    const float* d_x,
    float* d_out,
    int32_t n,
    float scale,
    void* stream
);

/*
 * Exact OCP FP8 E4M3FN (+/-448.0, RNE, saturating, no infinities) quantizer:
 *   d_out[i] = f32_to_fp8_e4m3fn(d_in[i] * inv_scale)
 *
 * Parameters:
 *   d_in      : [n] float32 device input pointer
 *   d_out     : [n] uint8_t device output pointer (raw OCP E4M3FN bytes)
 *   n         : element count (> 0)
 *   inv_scale : non-negative reciprocal scale (e.g. 448.0f / absmax; 0.0f defaults to 1.0f)
 *   stream    : optional cudaStream_t cast to void* (NULL = default stream)
 */
SM_CUDA_API int32_t sm_cuda_fp8_quantize_e4m3(
    const float* d_in,
    uint8_t* d_out,
    int32_t n,
    float inv_scale,
    void* stream
);

/*
 * Exact OCP FP8 E4M3FN lossless dequantizer:
 *   d_out[i] = fp8_e4m3fn_to_f32(d_in[i]) * scale
 *
 * Parameters:
 *   d_in   : [n] uint8_t device input pointer (raw OCP E4M3FN bytes)
 *   d_out  : [n] float32 device output pointer
 *   n      : element count (> 0)
 *   scale  : non-negative per-tensor scale (0.0f defaults to 1.0f)
 *   stream : optional cudaStream_t cast to void* (NULL = default stream)
 */
SM_CUDA_API int32_t sm_cuda_fp8_dequantize_e4m3(
    const uint8_t* d_in,
    float* d_out,
    int32_t n,
    float scale,
    void* stream
);

/* ------------------------------------------------------------------ Dense GEMM (cuBLAS, Row-Major) */

/*
 * Row-major FP32 GEMM via cuBLAS:
 *   C[m, n] = alpha * op(A)[m, k] @ op(B)[k, n] + beta * C[m, n]
 *
 * Storage shapes (row-major):
 *   A : [m, k] if trans_a == 0, else [k, m]
 *   B : [k, n] if trans_b == 0, else [n, k]
 *   C : [m, n]
 */
SM_CUDA_API int32_t sm_cuda_gemm_f32(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int32_t m,
    int32_t k,
    int32_t n,
    int32_t trans_a,
    int32_t trans_b,
    float alpha,
    float beta,
    void* cublas_handle,
    void* stream
);

/*
 * Row-major BF16 Tensor Core GEMM with FP32 accumulation via cublasGemmEx
 * (CUDA_R_16BF inputs, CUDA_R_32F output, CUBLAS_COMPUTE_32F):
 *   C[m, n] = op(A)[m, k] @ op(B)[k, n]
 *
 * Storage shapes (row-major, raw IEEE-754 bfloat16 bit patterns as uint16_t):
 *   A : [m, k] if trans_a == 0, else [k, m]
 *   B : [k, n] if trans_b == 0, else [n, k]
 *   C : [m, n] float32
 */
SM_CUDA_API int32_t sm_cuda_gemm_bf16_tc(
    const uint16_t* d_a,
    const uint16_t* d_b,
    float* d_c,
    int32_t m,
    int32_t k,
    int32_t n,
    int32_t trans_a,
    int32_t trans_b,
    void* cublas_handle,
    void* stream
);

/* Same BF16 Tensor Core GEMM writing BF16 directly (2x less output bandwidth vs fp32). */
SM_CUDA_API int32_t sm_cuda_gemm_bf16_out_bf16(
    const uint16_t* d_a,
    const uint16_t* d_b,
    uint16_t* d_c,
    int32_t m,
    int32_t k,
    int32_t n,
    int32_t trans_a,
    int32_t trans_b,
    void* cublas_handle,
    void* stream
);

/* ------------------------------------------------------------------ Softmax & Normalization */

/* Numerically stable row-wise softmax over [rows, cols] (supports in-place d_out == d_x). */
SM_CUDA_API int32_t sm_cuda_softmax_f32(
    const float* d_x,
    float* d_out,
    int32_t rows,
    int32_t cols,
    void* stream
);

/* Numerically stable row-wise log-softmax over [rows, cols] (supports in-place d_out == d_x). */
SM_CUDA_API int32_t sm_cuda_log_softmax_f32(
    const float* d_x,
    float* d_out,
    int32_t rows,
    int32_t cols,
    void* stream
);

/*
 * Row-wise LayerNorm over [rows, d] (supports in-place d_out == d_x):
 *   y[r, j] = ((x[r, j] - mean_r) / sqrt(var_r + eps)) * w[j] + b[j]
 * d_w and d_b are optional (NULL = unit scale / zero bias).
 */
SM_CUDA_API int32_t sm_cuda_layernorm_f32(
    const float* d_x,
    const float* d_w,
    const float* d_b,
    float* d_out,
    int32_t rows,
    int32_t d,
    float eps,
    void* stream
);

/*
 * Row-wise RMSNorm over [rows, d] (supports in-place d_out == d_x):
 *   y[r, j] = (x[r, j] / sqrt(mean(x[r, :]^2) + eps)) * w[j]
 * d_w is optional (NULL = unit scale).
 */
SM_CUDA_API int32_t sm_cuda_rmsnorm_f32(
    const float* d_x,
    const float* d_w,
    float* d_out,
    int32_t rows,
    int32_t d,
    float eps,
    void* stream
);

/* ------------------------------------------------------------------ Activations & Elementwise */

/*
 * Elementwise activation over [n] floats (supports in-place d_out == d_x):
 *   kind: 0=ReLU, 1=GELU(tanh), 2=SiLU, 3=Sigmoid, 4=Tanh
 */
SM_CUDA_API int32_t sm_cuda_activation_f32(
    const float* d_x,
    float* d_out,
    int32_t n,
    int32_t kind,
    void* stream
);

/*
 * Elementwise binary op over [n] floats (supports in-place d_out == d_a or d_b):
 *   kind: 0=Add, 1=Sub, 2=Mul, 3=Div
 */
SM_CUDA_API int32_t sm_cuda_binary_op_f32(
    const float* d_a,
    const float* d_b,
    float* d_out,
    int32_t n,
    int32_t kind,
    void* stream
);

/* ------------------------------------------------------------------ Device Precision, Embeddings, Backward & Optimizers */

/* Exact IEEE-754 RNE conversion from FP32 [n] to BF16 raw uint16_t [n]. */
SM_CUDA_API int32_t sm_cuda_f32_to_bf16(
    const float* d_in,
    uint16_t* d_out,
    int32_t n,
    void* stream
);

/* Exact lossless conversion from BF16 raw uint16_t [n] to FP32 [n]. */
SM_CUDA_API int32_t sm_cuda_bf16_to_f32(
    const uint16_t* d_in,
    float* d_out,
    int32_t n,
    void* stream
);

/*
 * Embedding table forward gather:
 *   d_weight  : [vocab_size, d] float32
 *   d_indices : [n_tokens] int64_t (out-of-range indices emit zeros)
 *   d_out     : [n_tokens, d] float32
 */
SM_CUDA_API int32_t sm_cuda_embedding_fwd_f32(
    const float* d_weight,
    const int64_t* d_indices,
    float* d_out,
    int32_t n_tokens,
    int32_t vocab_size,
    int32_t d,
    void* stream
);

/*
 * Embedding table backward scatter-add (`atomicAdd` into `d_grad_weight`).
 * Does NOT zero `d_grad_weight` so caller can accumulate or call sm_cuda_memset_zero first.
 */
SM_CUDA_API int32_t sm_cuda_embedding_bwd_f32(
    const float* d_grad_out,
    const int64_t* d_indices,
    float* d_grad_weight,
    int32_t n_tokens,
    int32_t vocab_size,
    int32_t d,
    void* stream
);

/*
 * Exact row-wise LayerNorm backward over [rows, d].
 * `d_w`, `d_grad_x`, `d_grad_w`, and `d_grad_b` are optional (NULL to skip).
 * `d_grad_w` and `d_grad_b` are accumulated via `atomicAdd` (not zeroed internally).
 */
SM_CUDA_API int32_t sm_cuda_layernorm_bwd_f32(
    const float* d_grad_out,
    const float* d_x,
    const float* d_w,
    float* d_grad_x,
    float* d_grad_w,
    float* d_grad_b,
    int32_t rows,
    int32_t d,
    float eps,
    void* stream
);

/*
 * Exact row-wise RMSNorm backward over [rows, d].
 * `d_w`, `d_grad_x`, and `d_grad_w` are optional (NULL to skip).
 * `d_grad_w` is accumulated via `atomicAdd` (not zeroed internally).
 */
SM_CUDA_API int32_t sm_cuda_rmsnorm_bwd_f32(
    const float* d_grad_out,
    const float* d_x,
    const float* d_w,
    float* d_grad_x,
    float* d_grad_w,
    int32_t rows,
    int32_t d,
    float eps,
    void* stream
);

/*
 * Elementwise activation backward over [n] floats (supports in-place d_grad_x == d_grad_out or d_x):
 *   kind: 0=ReLU, 1=GELU(tanh), 2=SiLU, 3=Sigmoid, 4=Tanh
 */
SM_CUDA_API int32_t sm_cuda_activation_bwd_f32(
    const float* d_grad_out,
    const float* d_x,
    float* d_grad_x,
    int32_t n,
    int32_t kind,
    void* stream
);

/*
 * Exact row-wise Softmax backward over [rows, cols]:
 *   d_grad_x[r, c] = d_y[r, c] * (d_grad_out[r, c] - sum_j(d_grad_out[r, j] * d_y[r, j]))
 */
SM_CUDA_API int32_t sm_cuda_softmax_bwd_f32(
    const float* d_grad_out,
    const float* d_y,
    float* d_grad_x,
    int32_t rows,
    int32_t cols,
    void* stream
);

/*
 * Elementwise gated multiplication forward over [n] floats:
 *   gate_kind == 0: out[i] = sigmoid(gate[i]) * a[i]
 *   gate_kind == 1: out[i] = silu(gate[i])    * a[i]
 */
SM_CUDA_API int32_t sm_cuda_gated_mul_fwd_f32(
    const float* d_a,
    const float* d_gate,
    float* d_out,
    int32_t n,
    int32_t gate_kind,
    void* stream
);

/*
 * Elementwise gated multiplication backward over [n] floats:
 *   d_grad_a and d_grad_gate are optional (NULL to skip).
 */
SM_CUDA_API int32_t sm_cuda_gated_mul_bwd_f32(
    const float* d_grad_out,
    const float* d_a,
    const float* d_gate,
    float* d_grad_a,
    float* d_grad_gate,
    int32_t n,
    int32_t gate_kind,
    void* stream
);

/*
 * Decoupled AdamW single-step in-place parameter & moment update (100% on-device, graph-capturable):
 *   m = beta1 * m + (1 - beta1) * g
 *   v = beta2 * v + (1 - beta2) * g^2
 *   p = p * (1 - lr * weight_decay) - lr * (m / (1 - beta1^step)) / (sqrt(v / (1 - beta2^step)) + eps)
 */
SM_CUDA_API int32_t sm_cuda_adamw_step_f32(
    float* d_param,
    const float* d_grad,
    float* d_m,
    float* d_v,
    int32_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    int32_t step,
    void* stream
);

#ifdef __cplusplus
}
#endif

#endif /* SOFTMUSH_CUDA_H */
