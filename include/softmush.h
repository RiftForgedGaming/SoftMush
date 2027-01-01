/* SoftMush: C ABI header (100% compatible with rust-softmax). Apache License 2.0. */
#ifndef SOFTMUSH_H
#define SOFTMUSH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Status codes (0..4 are identical to rust-softmax).
 * On any non-zero status, nothing has been written to output buffers.
 * ============================================================================ */
#define RUST_SOFTMAX_OK           0
#define RUST_SOFTMAX_NULL_POINTER 1 /* a required pointer was null */
#define RUST_SOFTMAX_MISALIGNED   2 /* a pointer was not aligned for its type */
#define RUST_SOFTMAX_BAD_LENGTH   3 /* len is invalid, mismatched, or overflows memory */
#define RUST_SOFTMAX_OVERLAP      4 /* input and output buffers overlap */

#define SOFTMUSH_OK               0
#define SOFTMUSH_NULL_POINTER     1
#define SOFTMUSH_MISALIGNED       2
#define SOFTMUSH_BAD_LENGTH       3
#define SOFTMUSH_OVERLAP          4
#define SOFTMUSH_INVALID_ARG      5 /* invalid shape, dim, or non-scalar loss */
#define SOFTMUSH_NO_GRAD          6 /* no gradient accumulated on tensor */
#define SOFTMUSH_RUNTIME_ERR      7 /* caught internal runtime error */

/* GPU backend availability bitmask bits for softmush_gpu_available_mask(). */
#define SOFTMUSH_GPU_BIT_CPU      (1u << 0) /* pure-Rust CPU backend (always set) */
#define SOFTMUSH_GPU_BIT_CUDA     (1u << 1) /* CUDA DLL/SO + all 47 sm_cuda_* symbols */
#define SOFTMUSH_GPU_BIT_VULKAN   (1u << 2) /* Vulkan DLL/SO + all 17 sm_vk_* symbols */
#define SOFTMUSH_GPU_BIT_WGSL     (1u << 3) /* WGSL shader pack (9/9) on disk */
#define SOFTMUSH_GPU_BIT_OPENCL   (1u << 4) /* OpenCL 1.2 kernel pack (10/10) on disk */

/* ============================================================================
 * rust-softmax compatible deterministic pairwise-summed softmax API
 * ============================================================================ */

/* Writes the softmax of the len values at x to out. The arrays must not overlap.
   If len is 0, the pointers are ignored. */
int32_t rust_softmax_f32(const float *x, float *out, size_t len);
int32_t rust_softmax_f64(const double *x, double *out, size_t len);

/* Replaces the len values at x with their softmax. If len is 0, the pointer is ignored. */
int32_t rust_softmax_in_place_f32(float *x, size_t len);
int32_t rust_softmax_in_place_f64(double *x, size_t len);

/* Library version string (NUL-terminated static UTF-8). Do not free it. */
const char *rust_softmax_version(void);

/* ============================================================================
 * SoftMush core scalar/vector primitives
 * ============================================================================ */

/* SoftMush library version string (NUL-terminated static UTF-8). Do not free it. */
const char *softmush_version(void);

/* 100% CPU-only GPU backend availability bitmask (never initializes GPU drivers). */
uint32_t softmush_gpu_available_mask(void);

/* 100% CPU-only static NUL-terminated UTF-8 GPU backend summary string. Do not free it. */
const char *softmush_gpu_backend_summary(void);

/* Writes the log-softmax of the len values at x to out. Arrays must not overlap.
   If len is 0, the pointers are ignored. */
int32_t softmush_log_softmax_f32(const float *x, float *out, size_t len);
int32_t softmush_log_softmax_f64(const double *x, double *out, size_t len);

/* ============================================================================
 * Opaque SoftMushTensor reverse-mode autograd C API
 * ============================================================================ */

typedef struct SoftMushTensor SoftMushTensor;

/* Allocates a tensor copying data with shape[0..ndim]. Pass ndim=0 for a 0-D scalar.
   Returns NULL on invalid arguments. Free with softmush_tensor_free(). */
SoftMushTensor *softmush_tensor_from_f32(
    const float *data,
    const size_t *shape,
    size_t ndim,
    bool requires_grad
);

/* Frees a tensor handle (NULL is a safe no-op). */
void softmush_tensor_free(SoftMushTensor *handle);

/* Returns the total element count of handle, or 0 if handle is NULL. */
size_t softmush_tensor_numel(const SoftMushTensor *handle);

/* Copies tensor data into out[0..len]. Requires len == softmush_tensor_numel(handle). */
int32_t softmush_tensor_copy_data(const SoftMushTensor *handle, float *out, size_t len);

/* Copies accumulated gradient into out[0..len]. Returns SOFTMUSH_NO_GRAD if unset. */
int32_t softmush_tensor_copy_grad(const SoftMushTensor *handle, float *out, size_t len);

/* Sets requires_grad on handle. */
int32_t softmush_tensor_set_requires_grad(SoftMushTensor *handle, bool requires_grad);

/* Differentiable tensor ops (return NULL on error; free returned handles with softmush_tensor_free). */
SoftMushTensor *softmush_tensor_add(const SoftMushTensor *a, const SoftMushTensor *b);
SoftMushTensor *softmush_tensor_mul(const SoftMushTensor *a, const SoftMushTensor *b);
SoftMushTensor *softmush_tensor_matmul(const SoftMushTensor *a, const SoftMushTensor *b);
SoftMushTensor *softmush_tensor_softmax(const SoftMushTensor *x, size_t dim);
SoftMushTensor *softmush_tensor_relu(const SoftMushTensor *x);
SoftMushTensor *softmush_tensor_sum(const SoftMushTensor *x);

/* Runs reverse-mode autograd from a 1-element scalar loss tensor. */
int32_t softmush_tensor_backward(const SoftMushTensor *loss);

/* Clears accumulated gradient on handle. */
int32_t softmush_tensor_zero_grad(SoftMushTensor *handle);

#ifdef __cplusplus
}
#endif

#endif /* SOFTMUSH_H */
