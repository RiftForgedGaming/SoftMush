#ifndef SOFTMUSH_VULKAN_H
#define SOFTMUSH_VULKAN_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
  #ifdef SOFTMUSH_VULKAN_EXPORTS
    #define SM_VK_API __declspec(dllexport)
  #else
    #define SM_VK_API __declspec(dllimport)
  #endif
#else
  #define SM_VK_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes returned by all SoftMush Vulkan API functions (mirrors softmush_cuda.h). */
#define SM_VK_OK              0
#define SM_VK_ERR_INVALID_ARG (-1)
#define SM_VK_ERR_RUNTIME     (-2)
#define SM_VK_ERR_NO_DEVICE   (-4)

/* Activation kinds for sm_vk_activation_f32 (mirrors softmush_cuda.h). */
#define SM_VK_ACT_RELU    0
#define SM_VK_ACT_GELU    1
#define SM_VK_ACT_SILU    2
#define SM_VK_ACT_SIGMOID 3
#define SM_VK_ACT_TANH    4

/* Binary op kinds for sm_vk_binary_op_f32 (mirrors softmush_cuda.h). */
#define SM_VK_BIN_ADD 0
#define SM_VK_BIN_SUB 1
#define SM_VK_BIN_MUL 2
#define SM_VK_BIN_DIV 3

/* Vulkan 1.1+ physical device properties and VRAM report for sm_vk_device_info. */
typedef struct SmVkDeviceInfo {
    int32_t  device_index;
    int32_t  device_count;
    uint32_t api_version;
    uint32_t vendor_id;
    uint32_t device_id;
    uint64_t vram_bytes;
    uint32_t subgroup_size;
    char     name[256];
} SmVkDeviceInfo;

/* Query Vulkan 1.1+ physical device properties and VRAM without opening a VkDevice. */
SM_VK_API int32_t sm_vk_device_info(
    int32_t device_index,
    SmVkDeviceInfo* out_info
);

/* Initialize the Vulkan 1.1+ compute runtime and compile all embedded SPIR-V pipelines. */
SM_VK_API int32_t sm_vk_init(int32_t device_index);

/* Release all Vulkan pipelines, buffers, command pools, device, and instance resources. */
SM_VK_API void sm_vk_shutdown(void);

/*
 * 16x16 shared-memory tiled row-major SGEMM:
 *   C[m, n] = alpha * op(A) * op(B) + beta * C[m, n]
 *   trans_a == 0 -> A is [m, k]; trans_a != 0 -> A is [k, m]
 *   trans_b == 0 -> B is [k, n]; trans_b != 0 -> B is [n, k]
 */
SM_VK_API int32_t sm_vk_gemm_f32(
    const float* a,
    const float* b,
    float* c,
    int32_t m,
    int32_t k,
    int32_t n,
    int32_t trans_a,
    int32_t trans_b,
    float alpha,
    float beta
);

/* Numerically stable row-wise Softmax over [rows, cols]. */
SM_VK_API int32_t sm_vk_softmax_f32(
    const float* x,
    float* out,
    int32_t rows,
    int32_t cols
);

/* Numerically stable row-wise Log-Softmax over [rows, cols]. */
SM_VK_API int32_t sm_vk_log_softmax_f32(
    const float* x,
    float* out,
    int32_t rows,
    int32_t cols
);

/* LayerNorm over last dim d for [rows, d]; w ([d]) and b ([d]) are optional (NULL). */
SM_VK_API int32_t sm_vk_layernorm_f32(
    const float* x,
    const float* w,
    const float* b,
    float* out,
    int32_t rows,
    int32_t d,
    float eps
);

/* RMSNorm over last dim d for [rows, d]; w ([d]) is optional (NULL). */
SM_VK_API int32_t sm_vk_rmsnorm_f32(
    const float* x,
    const float* w,
    float* out,
    int32_t rows,
    int32_t d,
    float eps
);

/* Elementwise activation (kind: 0=ReLU, 1=GELU(tanh), 2=SiLU, 3=Sigmoid, 4=Tanh). */
SM_VK_API int32_t sm_vk_activation_f32(
    const float* x,
    float* out,
    int32_t n,
    int32_t kind
);

/* Elementwise binary op (kind: 0=Add, 1=Sub, 2=Mul, 3=Div). */
SM_VK_API int32_t sm_vk_binary_op_f32(
    const float* a,
    const float* b,
    float* out,
    int32_t n,
    int32_t kind
);

/* OCP float8_e4m3fn (+/-448, exact IEEE RNE) quantize + dequantize with per-tensor scale. */
SM_VK_API int32_t sm_vk_fp8_quant_dequant_f32(
    const float* x,
    float* out,
    int32_t n,
    float scale
);

#ifdef __cplusplus
}
#endif

#endif /* SOFTMUSH_VULKAN_H */
