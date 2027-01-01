#define SOFTMUSH_CUDA_EXPORTS
#include "softmush_cuda.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

namespace {

__device__ __forceinline__ float sm_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ uint16_t sm_f32_to_bf16_rne(float v) {
    const uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        /* Preserve NaN sign and quiet payload; never convert sNaN to Inf. */
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounded = bits + 0x7FFFu + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

__device__ __forceinline__ float sm_bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}


/* ------------------------------------------------------------------ Warp & Block Reductions */

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

/* Composable block reductions (blockDim.x must be a multiple of 32, <= 1024; smem[32]). */
__device__ __forceinline__ float block_reduce_max(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    v = warp_reduce_max(v);
    if (lane == 0) {
        smem[wid] = v;
    }
    __syncthreads();

    if (wid == 0) {
        float wv = (lane < num_warps) ? smem[lane] : -CUDART_INF_F;
        wv = warp_reduce_max(wv);
        if (lane == 0) {
            smem[0] = wv;
        }
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    v = warp_reduce_sum(v);
    if (lane == 0) {
        smem[wid] = v;
    }
    __syncthreads();

    if (wid == 0) {
        float wv = (lane < num_warps) ? smem[lane] : 0.0f;
        wv = warp_reduce_sum(wv);
        if (lane == 0) {
            smem[0] = wv;
        }
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

static inline int32_t choose_row_threads(int32_t cols) {
    if (cols <= 32)  return 32;
    if (cols <= 64)  return 64;
    if (cols <= 128) return 128;
    if (cols <= 256) return 256;
    return 512;
}

/* Persistent VRAM execution context (zero per-op cublasCreate overhead). */
struct SmCudaContext {
    int32_t device_index;
    cublasHandle_t cublas;
    cudaStream_t compute_stream;
    cudaStream_t copy_stream;
};

/* RAII wrapper managing optional caller-provided cuBLAS handle, stream, and host pointer mode. */
struct ScopedCublas {
    cublasHandle_t handle = nullptr;
    cudaStream_t stream = nullptr;
    cudaStream_t prev_stream = nullptr;
    cublasPointerMode_t prev_mode = CUBLAS_POINTER_MODE_HOST;
    bool own_handle = false;
    bool restore_stream = false;
    bool restore_mode = false;
    bool active = false;

    int32_t init(void* cublas_handle, void* cuda_stream) {
        stream = reinterpret_cast<cudaStream_t>(cuda_stream);
        handle = reinterpret_cast<cublasHandle_t>(cublas_handle);
        if (handle == nullptr) {
            /* Cache one persistent cuBLAS handle per thread (avoids ~0.5-1.5 ms create/destroy per op). */
            thread_local cublasHandle_t tls_handle = nullptr;
            if (tls_handle == nullptr) {
                if (cublasCreate(&tls_handle) != CUBLAS_STATUS_SUCCESS) {
                    return SM_CUDA_ERR_CUBLAS;
                }
            }
            handle = tls_handle;
            own_handle = false;
            (void)cublasGetStream(handle, &prev_stream);
            if (prev_stream != stream) {
                if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) {
                    return SM_CUDA_ERR_CUBLAS;
                }
                restore_stream = true;
            }
            (void)cublasGetPointerMode(handle, &prev_mode);
            if (prev_mode != CUBLAS_POINTER_MODE_HOST) {
                if (cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS) {
                    if (restore_stream) {
                        (void)cublasSetStream(handle, prev_stream);
                        restore_stream = false;
                    }
                    return SM_CUDA_ERR_CUBLAS;
                }
                restore_mode = true;
            }
        } else {
            (void)cublasGetStream(handle, &prev_stream);
            if (prev_stream != stream) {
                if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) {
                    return SM_CUDA_ERR_CUBLAS;
                }
                restore_stream = true;
            }
            (void)cublasGetPointerMode(handle, &prev_mode);
            if (prev_mode != CUBLAS_POINTER_MODE_HOST) {
                if (cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS) {
                    if (restore_stream) {
                        (void)cublasSetStream(handle, prev_stream);
                        restore_stream = false;
                    }
                    return SM_CUDA_ERR_CUBLAS;
                }
                restore_mode = true;
            }
        }
        active = true;
        return SM_CUDA_OK;
    }

    ~ScopedCublas() {
        if (!active || handle == nullptr) {
            return;
        }
        if (own_handle) {
            /* Ensure async cuBLAS work completes before destroying our temporary handle. */
            (void)cudaStreamSynchronize(stream);
            (void)cublasDestroy(handle);
        } else {
            if (restore_mode) {
                (void)cublasSetPointerMode(handle, prev_mode);
            }
            if (restore_stream) {
                (void)cublasSetStream(handle, prev_stream);
            }
        }
    }
};

/* ------------------------------------------------------------------ Kernel 5: Softmax & Log-Softmax */

template <bool LOG_SOFTMAX>
__global__ void softmax_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int32_t rows,
    int32_t cols
) {
    __shared__ float smem[32];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }

    const float* x_row = x + static_cast<int64_t>(row) * cols;
    float* out_row = out + static_cast<int64_t>(row) * cols;

    /* Pass 1: exact row maximum. */
    float local_max = -CUDART_INF_F;
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < cols; c += static_cast<int32_t>(blockDim.x)) {
        local_max = fmaxf(local_max, x_row[c]);
    }
    const float row_max = block_reduce_max(local_max, smem);

    /* Pass 2: exact shifted exponential sum. */
    float local_sum = 0.0f;
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < cols; c += static_cast<int32_t>(blockDim.x)) {
        local_sum += expf(x_row[c] - row_max);
    }
    const float row_sum = block_reduce_sum(local_sum, smem);

    /* Pass 3: write normalized probabilities or log-probabilities (safe for in-place out == x). */
    if (LOG_SOFTMAX) {
        const float log_sum = logf(row_sum);
        for (int32_t c = static_cast<int32_t>(threadIdx.x); c < cols; c += static_cast<int32_t>(blockDim.x)) {
            out_row[c] = (x_row[c] - row_max) - log_sum;
        }
    } else {
        const float inv_sum = 1.0f / row_sum;
        for (int32_t c = static_cast<int32_t>(threadIdx.x); c < cols; c += static_cast<int32_t>(blockDim.x)) {
            out_row[c] = expf(x_row[c] - row_max) * inv_sum;
        }
    }
}

/* ------------------------------------------------------------------ Kernel 6: LayerNorm & RMSNorm */

__global__ void layernorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out,
    int32_t rows,
    int32_t d,
    float eps
) {
    __shared__ float smem[32];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }

    const float* x_row = x + static_cast<int64_t>(row) * d;
    float* out_row = out + static_cast<int64_t>(row) * d;
    const float inv_d = 1.0f / static_cast<float>(d);

    /* Pass 1: mean. */
    float local_sum = 0.0f;
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d; j += static_cast<int32_t>(blockDim.x)) {
        local_sum += x_row[j];
    }
    const float mean = block_reduce_sum(local_sum, smem) * inv_d;

    /* Pass 2: centered variance (avoids E[x^2] - E[x]^2 cancellation). */
    float local_var = 0.0f;
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d; j += static_cast<int32_t>(blockDim.x)) {
        const float diff = x_row[j] - mean;
        local_var = fmaf(diff, diff, local_var);
    }
    const float var = block_reduce_sum(local_var, smem) * inv_d;
    const float inv_std = rsqrtf(var + eps);

    /* Pass 3: normalize + optional affine scale/bias (safe for in-place out == x). */
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d; j += static_cast<int32_t>(blockDim.x)) {
        float y = (x_row[j] - mean) * inv_std;
        if (w != nullptr) {
            y *= w[j];
        }
        if (b != nullptr) {
            y += b[j];
        }
        out_row[j] = y;
    }
}

__global__ void rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int32_t rows,
    int32_t d,
    float eps
) {
    __shared__ float smem[32];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }

    const float* x_row = x + static_cast<int64_t>(row) * d;
    float* out_row = out + static_cast<int64_t>(row) * d;
    const float inv_d = 1.0f / static_cast<float>(d);

    float local_sq = 0.0f;
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d; j += static_cast<int32_t>(blockDim.x)) {
        const float v = x_row[j];
        local_sq = fmaf(v, v, local_sq);
    }
    const float ms = block_reduce_sum(local_sq, smem) * inv_d;
    const float inv_rms = rsqrtf(ms + eps);

    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d; j += static_cast<int32_t>(blockDim.x)) {
        float y = x_row[j] * inv_rms;
        if (w != nullptr) {
            y *= w[j];
        }
        out_row[j] = y;
    }
}

/* ------------------------------------------------------------------ Kernel 7: Activations & Binary Ops */

template <int32_t KIND>
__global__ void activation_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int32_t n
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x)
                    + static_cast<int32_t>(threadIdx.x);
    if (i >= n) {
        return;
    }
    const float v = x[i];
    float y;
    if (KIND == SM_CUDA_ACT_RELU) {
        y = isnan(v) ? v : ((v > 0.0f) ? v : 0.0f);
    } else if (KIND == SM_CUDA_ACT_GELU_TANH) {
        /* 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) */
        const float inner = 0.7978845608028654f * fmaf(0.044715f * v * v, v, v);
        y = 0.5f * v * (1.0f + tanhf(inner));
    } else if (KIND == SM_CUDA_ACT_SILU) {
        y = v * sm_sigmoid_f32(v);
    } else if (KIND == SM_CUDA_ACT_SIGMOID) {
        y = sm_sigmoid_f32(v);
    } else {
        y = tanhf(v);
    }
    out[i] = y;
}

__global__ void binary_op_add_vec4_kernel(
    const float4* __restrict__ a4,
    const float4* __restrict__ b4,
    float4* __restrict__ out4,
    int32_t n4
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x)
                    + static_cast<int32_t>(threadIdx.x);
    if (i < n4) {
        const float4 av = a4[i];
        const float4 bv = b4[i];
        out4[i] = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
    }
}

template <int32_t KIND>
__global__ void binary_op_f32_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int32_t n
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x)
                    + static_cast<int32_t>(threadIdx.x);
    if (i >= n) {
        return;
    }
    const float av = a[i];
    const float bv = b[i];
    float y;
    if (KIND == SM_CUDA_BINOP_ADD) {
        y = av + bv;
    } else if (KIND == SM_CUDA_BINOP_SUB) {
        y = av - bv;
    } else if (KIND == SM_CUDA_BINOP_MUL) {
        y = av * bv;
    } else {
        y = av / bv;
    }
    out[i] = y;
}

/* ------------------------------------------------------------------ Kernel 8: OCP FP8 E4M3FN */

/* Exact bit-for-bit OCP float8_e4m3fn RNE saturating (+/-448.0) encoder. */
__device__ __forceinline__ uint8_t sm_f32_to_fp8_e4m3fn(float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    /* Hardware Ada/Hopper OCP E4M3FN RNE saturating conversion (1 instruction vs ~15 ops). */
    uint16_t packed;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(val), "f"(0.0f));
    return static_cast<uint8_t>(packed & 0xFFu);
#else
    const uint32_t bits = __float_as_uint(val);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;

    /* NaN -> preserve sign in 0x7F / 0xFF. */
    if (abs_bits > 0x7F800000u) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    /* Exact signed zero. */
    if (abs_bits == 0u) {
        return sign;
    }
    /* Saturate |val| >= 448.0f (0x43E00000), including +/-inf, to +/-448.0 (0x7E / 0xFE). */
    if (abs_bits >= 0x43E00000u) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }

    const uint32_t f32_exp = (abs_bits >> 23) & 0xFFu;
    if (f32_exp >= 121u) {
        /* Normal E4M3 range: |val| in [2^-6, 448.0). Exact RNE on 20 dropped mantissa bits. */
        const uint32_t lsb = (abs_bits >> 20) & 1u;
        const uint32_t rounded = abs_bits + 0x0007FFFFu + lsb;
        const uint32_t r_exp = ((rounded >> 23) & 0xFFu) - 120u;
        const uint32_t r_mant = (rounded >> 20) & 0x07u;
        return static_cast<uint8_t>(sign | (r_exp << 3) | r_mant);
    } else if (f32_exp >= 117u) {
        /* Subnormal E4M3 range: |val| in [2^-10, 2^-6) -> k * 2^-9 with RNE. */
        const uint32_t sig = (abs_bits & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 141u - f32_exp; /* 21..24 */
        const uint32_t q = sig >> shift;       /* 0..7 */
        const uint32_t mask = (1u << shift) - 1u;
        const uint32_t rem = sig & mask;
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t round_up = (rem > half || (rem == half && (q & 1u) == 1u)) ? 1u : 0u;
        return static_cast<uint8_t>(sign | (q + round_up));
    } else {
        /* |val| < 2^-10 = half of min subnormal -> signed zero. */
        return sign;
    }
#endif
}

/* Exact bit-for-bit OCP float8_e4m3fn lossless decoder to float32. */
__device__ __forceinline__ float sm_fp8_e4m3fn_to_f32(uint8_t b) {
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    uint32_t f32_bits;

    if (exp == 0x0Fu && mant == 0x07u) {
        f32_bits = sign | 0x7FC00000u;
    } else if (exp == 0u) {
        if (mant == 0u) {
            f32_bits = sign;
        } else {
            const uint32_t lz = static_cast<uint32_t>(__clz(static_cast<int>(mant)));
            const uint32_t shift = lz - 28u;
            const uint32_t m_norm = (mant << shift) & 0x07u;
            const uint32_t f32_exp = (121u - shift) << 23;
            f32_bits = sign | f32_exp | (m_norm << 20);
        }
    } else {
        f32_bits = sign | ((exp + 120u) << 23) | (mant << 20);
    }
    return __uint_as_float(f32_bits);
}

__global__ void fp8_quant_dequant_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int32_t n,
    float scale,
    float inv_scale
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x)
                    + static_cast<int32_t>(threadIdx.x);
    if (i >= n) {
        return;
    }
    const uint8_t q = sm_f32_to_fp8_e4m3fn(x[i] * inv_scale);
    out[i] = sm_fp8_e4m3fn_to_f32(q) * scale;
}

__device__ __forceinline__ uint16_t sm_f32x2_to_fp8x2_e4m3fn(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t packed;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(a), "f"(b));
    return packed;
#else
    return static_cast<uint16_t>(sm_f32_to_fp8_e4m3fn(a)) |
           (static_cast<uint16_t>(sm_f32_to_fp8_e4m3fn(b)) << 8);
#endif
}

__global__ void fp8_quantize_e4m3_vec4_kernel(
    const float4* __restrict__ in4,
    uint32_t* __restrict__ out4,
    int32_t n4,
    float inv_scale
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x)
                    + static_cast<int32_t>(threadIdx.x);
    if (i < n4) {
        const float4 v = in4[i];
        const uint16_t p0 = sm_f32x2_to_fp8x2_e4m3fn(v.x * inv_scale, v.y * inv_scale);
        const uint16_t p1 = sm_f32x2_to_fp8x2_e4m3fn(v.z * inv_scale, v.w * inv_scale);
        out4[i] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    }
}

__global__ void fp8_quantize_e4m3_kernel(
    const float* __restrict__ in,
    uint8_t* __restrict__ out,
    int32_t n,
    float inv_scale
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x)
                    + static_cast<int32_t>(threadIdx.x);
    if (i < n) {
        out[i] = sm_f32_to_fp8_e4m3fn(in[i] * inv_scale);
    }
}

__global__ void fp8_dequantize_e4m3_kernel(
    const uint8_t* __restrict__ in,
    float* __restrict__ out,
    int32_t n,
    float scale
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x)
                    + static_cast<int32_t>(threadIdx.x);
    if (i < n) {
        out[i] = sm_fp8_e4m3fn_to_f32(in[i]) * scale;
    }
}

/* ------------------------------------------------------------------ Kernel 10: FP32 <-> BF16 Exact RNE */

__global__ void f32_to_bf16_kernel(
    const float* __restrict__ in,
    uint16_t* __restrict__ out,
    int32_t n
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x)
                    + static_cast<int32_t>(threadIdx.x);
    if (i < n) {
        out[i] = sm_f32_to_bf16_rne(in[i]);
    }
}


__global__ void bf16_to_f32_kernel(
    const uint16_t* __restrict__ in,
    float* __restrict__ out,
    int32_t n
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x)
                    + static_cast<int32_t>(threadIdx.x);
    if (i < n) {
        out[i] = sm_bf16_to_f32(in[i]);
    }
}

/* ------------------------------------------------------------------ Kernel 11: Embedding Forward & Backward */

__global__ void embedding_fwd_f32_kernel(
    const float* __restrict__ weight,
    const int64_t* __restrict__ indices,
    float* __restrict__ out,
    int32_t n_tokens,
    int32_t vocab_size,
    int32_t d
) {
    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    if (tok >= n_tokens) {
        return;
    }
    const int64_t id = indices[tok];
    float* out_row = out + static_cast<int64_t>(tok) * d;

    if (id < 0 || id >= static_cast<int64_t>(vocab_size)) {
        for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d; j += static_cast<int32_t>(blockDim.x)) {
            out_row[j] = 0.0f;
        }
        return;
    }

    const float* w_row = weight + id * static_cast<int64_t>(d);
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d; j += static_cast<int32_t>(blockDim.x)) {
        out_row[j] = w_row[j];
    }
}

__global__ void embedding_bwd_f32_kernel(
    const float* __restrict__ grad_out,
    const int64_t* __restrict__ indices,
    float* __restrict__ grad_weight,
    int32_t n_tokens,
    int32_t vocab_size,
    int32_t d
) {
    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    if (tok >= n_tokens) {
        return;
    }
    const int64_t id = indices[tok];
    if (id < 0 || id >= static_cast<int64_t>(vocab_size)) {
        return;
    }

    const float* dy_row = grad_out + static_cast<int64_t>(tok) * d;
    float* gw_row = grad_weight + id * static_cast<int64_t>(d);
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d; j += static_cast<int32_t>(blockDim.x)) {
        atomicAdd(&gw_row[j], dy_row[j]);
    }
}

/* ------------------------------------------------------------------ Kernel 12: LayerNorm & RMSNorm Backward */

__global__ void layernorm_bwd_f32_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ grad_x,
    float* __restrict__ grad_w,
    float* __restrict__ grad_b,
    int32_t rows,
    int32_t d,
    float eps
) {
    __shared__ float smem[32];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }

    const int64_t row_off = static_cast<int64_t>(row) * d;
    const float* x_row = x + row_off;
    const float* dy_row = grad_out + row_off;
    float* dx_row = (grad_x != nullptr) ? (grad_x + row_off) : nullptr;
    const float inv_d = 1.0f / static_cast<float>(d);

    /* Pass 1: mean. */
    float local_sum = 0.0f;
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d; j += static_cast<int32_t>(blockDim.x)) {
        local_sum += x_row[j];
    }
    const float mean = block_reduce_sum(local_sum, smem) * inv_d;

    /* Pass 2: centered variance. */
    float local_var = 0.0f;
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d; j += static_cast<int32_t>(blockDim.x)) {
        const float diff = x_row[j] - mean;
        local_var = fmaf(diff, diff, local_var);
    }
    const float var = block_reduce_sum(local_var, smem) * inv_d;
    const float inv_std = rsqrtf(var + eps);

    /* Pass 3: dot sums for dx (only needed when grad_x != nullptr). */
    float mean_g = 0.0f;
    float mean_gx = 0.0f;
    if (dx_row != nullptr) {
        float local_s1 = 0.0f;
        float local_s2 = 0.0f;
        for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d; j += static_cast<int32_t>(blockDim.x)) {
            const float xhat = (x_row[j] - mean) * inv_std;
            const float g = (w != nullptr) ? (dy_row[j] * w[j]) : dy_row[j];
            local_s1 += g;
            local_s2 = fmaf(g, xhat, local_s2);
        }
        mean_g = block_reduce_sum(local_s1, smem) * inv_d;
        mean_gx = block_reduce_sum(local_s2, smem) * inv_d;
    }

    /* Pass 4: scatter grad_w/grad_b and write grad_x (safe in-place for grad_x == grad_out). */
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d; j += static_cast<int32_t>(blockDim.x)) {
        const float dy = dy_row[j];
        const float xhat = (x_row[j] - mean) * inv_std;
        if (grad_w != nullptr) {
            atomicAdd(&grad_w[j], dy * xhat);
        }
        if (grad_b != nullptr) {
            atomicAdd(&grad_b[j], dy);
        }
        if (dx_row != nullptr) {
            const float g = (w != nullptr) ? (dy * w[j]) : dy;
            dx_row[j] = inv_std * (g - mean_g - xhat * mean_gx);
        }
    }
}

__global__ void rmsnorm_bwd_f32_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ grad_x,
    float* __restrict__ grad_w,
    int32_t rows,
    int32_t d,
    float eps
) {
    __shared__ float smem[32];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }

    const int64_t row_off = static_cast<int64_t>(row) * d;
    const float* x_row = x + row_off;
    const float* dy_row = grad_out + row_off;
    float* dx_row = (grad_x != nullptr) ? (grad_x + row_off) : nullptr;
    const float inv_d = 1.0f / static_cast<float>(d);

    /* Pass 1: mean square. */
    float local_sq = 0.0f;
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d; j += static_cast<int32_t>(blockDim.x)) {
        const float v = x_row[j];
        local_sq = fmaf(v, v, local_sq);
    }
    const float ms = block_reduce_sum(local_sq, smem) * inv_d;
    const float inv_rms = rsqrtf(ms + eps);

    /* Pass 2: dot sum for dx. */
    float mean_gx = 0.0f;
    if (dx_row != nullptr) {
        float local_s2 = 0.0f;
        for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d; j += static_cast<int32_t>(blockDim.x)) {
            const float xhat = x_row[j] * inv_rms;
            const float g = (w != nullptr) ? (dy_row[j] * w[j]) : dy_row[j];
            local_s2 = fmaf(g, xhat, local_s2);
        }
        mean_gx = block_reduce_sum(local_s2, smem) * inv_d;
    }

    /* Pass 3: scatter grad_w and write grad_x (safe in-place for grad_x == grad_out). */
    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d; j += static_cast<int32_t>(blockDim.x)) {
        const float dy = dy_row[j];
        const float xhat = x_row[j] * inv_rms;
        if (grad_w != nullptr) {
            atomicAdd(&grad_w[j], dy * xhat);
        }
        if (dx_row != nullptr) {
            const float g = (w != nullptr) ? (dy * w[j]) : dy;
            dx_row[j] = inv_rms * (g - xhat * mean_gx);
        }
    }
}

/* Fast multi-row-per-block RMSNorm backward + optional residual add (d_accum_x += dx), reducing atomicAdd contention 32x. */
template <bool ACCUM_DX>
__global__ void rmsnorm_bwd_fast_f32_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ grad_x,
    float* __restrict__ grad_w,
    int32_t rows,
    int32_t d,
    float eps
) {
    __shared__ float smem[32];
    constexpr int32_t kRowsPerBlock = 32;
    const int32_t row_start = static_cast<int32_t>(blockIdx.x) * kRowsPerBlock;
    const int32_t row_end = (row_start + kRowsPerBlock < rows) ? (row_start + kRowsPerBlock) : rows;
    const float inv_d = 1.0f / static_cast<float>(d);

    /* Fast register-held path for d == 768 with blockDim.x == 256 (3 cols/thread). */
    if (d == 768 && blockDim.x == 256) {
        const int32_t c0 = static_cast<int32_t>(threadIdx.x);
        const int32_t c1 = c0 + 256;
        const int32_t c2 = c0 + 512;
        const float w0 = (w != nullptr) ? w[c0] : 1.0f;
        const float w1 = (w != nullptr) ? w[c1] : 1.0f;
        const float w2 = (w != nullptr) ? w[c2] : 1.0f;
        float gw0 = 0.0f, gw1 = 0.0f, gw2 = 0.0f;

        for (int32_t row = row_start; row < row_end; ++row) {
            const int64_t off = static_cast<int64_t>(row) * 768;
            const float x0 = x[off + c0];
            const float x1 = x[off + c1];
            const float x2 = x[off + c2];
            const float dy0 = grad_out[off + c0];
            const float dy1 = grad_out[off + c1];
            const float dy2 = grad_out[off + c2];

            const float local_sq = fmaf(x0, x0, fmaf(x1, x1, x2 * x2));
            const float ms = block_reduce_sum(local_sq, smem) * inv_d;
            const float inv_rms = rsqrtf(ms + eps);

            const float xh0 = x0 * inv_rms;
            const float xh1 = x1 * inv_rms;
            const float xh2 = x2 * inv_rms;
            gw0 = fmaf(dy0, xh0, gw0);
            gw1 = fmaf(dy1, xh1, gw1);
            gw2 = fmaf(dy2, xh2, gw2);

            if (grad_x != nullptr) {
                const float g0 = dy0 * w0;
                const float g1 = dy1 * w1;
                const float g2 = dy2 * w2;
                const float local_s2 = fmaf(g0, xh0, fmaf(g1, xh1, g2 * xh2));
                const float mean_gx = block_reduce_sum(local_s2, smem) * inv_d;
                const float dx0 = inv_rms * fmaf(-xh0, mean_gx, g0);
                const float dx1 = inv_rms * fmaf(-xh1, mean_gx, g1);
                const float dx2 = inv_rms * fmaf(-xh2, mean_gx, g2);
                if (ACCUM_DX) {
                    grad_x[off + c0] += dx0;
                    grad_x[off + c1] += dx1;
                    grad_x[off + c2] += dx2;
                } else {
                    grad_x[off + c0] = dx0;
                    grad_x[off + c1] = dx1;
                    grad_x[off + c2] = dx2;
                }
            }
        }
        if (grad_w != nullptr) {
            atomicAdd(&grad_w[c0], gw0);
            atomicAdd(&grad_w[c1], gw1);
            atomicAdd(&grad_w[c2], gw2);
        }
        return;
    }

    for (int32_t row = row_start; row < row_end; ++row) {
        const int64_t row_off = static_cast<int64_t>(row) * d;
        const float* x_row = x + row_off;
        const float* dy_row = grad_out + row_off;
        float* dx_row = (grad_x != nullptr) ? (grad_x + row_off) : nullptr;
        float local_sq = 0.0f;
        for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d; j += static_cast<int32_t>(blockDim.x)) {
            const float v = x_row[j];
            local_sq = fmaf(v, v, local_sq);
        }
        const float ms = block_reduce_sum(local_sq, smem) * inv_d;
        const float inv_rms = rsqrtf(ms + eps);
        float mean_gx = 0.0f;
        if (dx_row != nullptr) {
            float local_s2 = 0.0f;
            for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d; j += static_cast<int32_t>(blockDim.x)) {
                const float xhat = x_row[j] * inv_rms;
                const float g = (w != nullptr) ? (dy_row[j] * w[j]) : dy_row[j];
                local_s2 = fmaf(g, xhat, local_s2);
            }
            mean_gx = block_reduce_sum(local_s2, smem) * inv_d;
        }
        for (int32_t j = static_cast<int32_t>(threadIdx.x); j < d; j += static_cast<int32_t>(blockDim.x)) {
            const float dy = dy_row[j];
            const float xhat = x_row[j] * inv_rms;
            if (grad_w != nullptr) {
                atomicAdd(&grad_w[j], dy * xhat);
            }
            if (dx_row != nullptr) {
                const float g = (w != nullptr) ? (dy * w[j]) : dy;
                const float dx = inv_rms * (g - xhat * mean_gx);
                if (ACCUM_DX) {
                    dx_row[j] += dx;
                } else {
                    dx_row[j] = dx;
                }
            }
        }
    }
}

/* ------------------------------------------------------------------ Kernel 13: Activation, Softmax & Gated-Mul Backward */

template <int32_t KIND>
__global__ void activation_bwd_f32_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ x,
    float* __restrict__ grad_x,
    int32_t n
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x)
                    + static_cast<int32_t>(threadIdx.x);
    if (i >= n) {
        return;
    }
    const float dy = grad_out[i];
    const float v = x[i];
    float dx;

    if (KIND == SM_CUDA_ACT_RELU) {
        dx = isnan(v) ? v : ((v > 0.0f) ? dy : 0.0f);
    } else if (KIND == SM_CUDA_ACT_GELU_TANH) {
        const float k = 0.7978845608028654f;
        const float v2 = v * v;
        const float u = k * fmaf(0.044715f * v2, v, v);
        const float t = tanhf(u);
        const float sech2 = 1.0f - t * t;
        const float term2 = (sech2 == 0.0f)
            ? 0.0f
            : (0.5f * v * sech2 * (k * fmaf(0.134145f, v2, 1.0f)));
        dx = dy * (0.5f * (1.0f + t) + term2);
    } else if (KIND == SM_CUDA_ACT_SILU) {
        const float s = sm_sigmoid_f32(v);
        const float one_m_s = sm_sigmoid_f32(-v);
        dx = dy * (s * fmaf(v, one_m_s, 1.0f));
    } else if (KIND == SM_CUDA_ACT_SIGMOID) {
        const float s = sm_sigmoid_f32(v);
        const float one_m_s = sm_sigmoid_f32(-v);
        dx = dy * (s * one_m_s);
    } else {
        const float t = tanhf(v);
        dx = dy * (1.0f - t * t);
    }
    grad_x[i] = dx;
}

__global__ void softmax_bwd_f32_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ y,
    float* __restrict__ grad_x,
    int32_t rows,
    int32_t cols
) {
    __shared__ float smem[32];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }

    const int64_t row_off = static_cast<int64_t>(row) * cols;
    const float* dy_row = grad_out + row_off;
    const float* y_row = y + row_off;
    float* dx_row = grad_x + row_off;

    float local_dot = 0.0f;
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < cols; c += static_cast<int32_t>(blockDim.x)) {
        local_dot = fmaf(dy_row[c], y_row[c], local_dot);
    }
    const float dot = block_reduce_sum(local_dot, smem);

    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < cols; c += static_cast<int32_t>(blockDim.x)) {
        dx_row[c] = y_row[c] * (dy_row[c] - dot);
    }
}

template <int32_t GATE_KIND>
__global__ void gated_mul_fwd_f32_kernel(
    const float* __restrict__ a,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int32_t n
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x)
                    + static_cast<int32_t>(threadIdx.x);
    if (i >= n) {
        return;
    }
    const float av = a[i];
    const float g = gate[i];
    const float s = sm_sigmoid_f32(g);
    if (GATE_KIND == SM_CUDA_GATE_SIGMOID) {
        out[i] = s * av;
    } else {
        out[i] = (g * s) * av;
    }
}

template <int32_t GATE_KIND>
__global__ void gated_mul_bwd_f32_kernel(
    const float* __restrict__ grad_out,
    const float* __restrict__ a,
    const float* __restrict__ gate,
    float* __restrict__ grad_a,
    float* __restrict__ grad_gate,
    int32_t n
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x)
                    + static_cast<int32_t>(threadIdx.x);
    if (i >= n) {
        return;
    }
    const float dy = grad_out[i];
    const float av = a[i];
    const float g = gate[i];
    const float s = sm_sigmoid_f32(g);
    const float one_m_s = sm_sigmoid_f32(-g);

    if (GATE_KIND == SM_CUDA_GATE_SIGMOID) {
        if (grad_a != nullptr) {
            grad_a[i] = dy * s;
        }
        if (grad_gate != nullptr) {
            grad_gate[i] = dy * av * s * one_m_s;
        }
    } else {
        if (grad_a != nullptr) {
            grad_a[i] = dy * (g * s);
        }
        if (grad_gate != nullptr) {
            grad_gate[i] = dy * av * (s * fmaf(g, one_m_s, 1.0f));
        }
    }
}

/* ------------------------------------------------------------------ Kernel 14: AdamW Optimizer */

__global__ void adamw_step_f32_kernel(
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    int32_t n,
    float lr,
    float beta1,
    float one_m_b1,
    float beta2,
    float one_m_b2,
    float inv_bc1,
    float inv_sqrt_bc2,
    float eps,
    float decay_factor
) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x)
                    + static_cast<int32_t>(threadIdx.x);
    if (i >= n) {
        return;
    }
    const float g = grad[i];
    const float m_new = fmaf(beta1, m[i], one_m_b1 * g);
    const float v_new = fmaf(beta2, v[i], one_m_b2 * g * g);
    m[i] = m_new;
    v[i] = v_new;

    const float m_hat = m_new * inv_bc1;
    const float v_hat_sqrt = sqrtf(v_new) * inv_sqrt_bc2;
    const float p_decayed = param[i] * decay_factor;
    param[i] = p_decayed - lr * (m_hat / (v_hat_sqrt + eps));
}

} /* anonymous namespace */

/* ------------------------------------------------------------------ Public C ABI */

extern "C" {

SM_CUDA_API int32_t sm_cuda_device_info(int32_t device_index, SmCudaDeviceInfo* out_info) {
    if (out_info == nullptr) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    memset(out_info, 0, sizeof(SmCudaDeviceInfo));

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        return SM_CUDA_ERR_NO_DEVICE;
    }
    if (device_index < 0 || device_index >= count) {
        return SM_CUDA_ERR_INVALID_ARG;
    }

    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, device_index);
    if (err != cudaSuccess) {
        return SM_CUDA_ERR_RUNTIME;
    }

    int prev_dev = 0;
    bool restore_dev = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device_index);
    if (restore_dev) {
        if (cudaSetDevice(device_index) != cudaSuccess) {
            return SM_CUDA_ERR_RUNTIME;
        }
    }

    size_t free_b = 0;
    size_t total_b = 0;
    err = cudaMemGetInfo(&free_b, &total_b);

    if (restore_dev) {
        (void)cudaSetDevice(prev_dev);
    }
    if (err != cudaSuccess) {
        return SM_CUDA_ERR_RUNTIME;
    }

    out_info->device_index = device_index;
    out_info->device_count = count;
    out_info->compute_major = prop.major;
    out_info->compute_minor = prop.minor;
    out_info->multiprocessor_count = prop.multiProcessorCount;
    out_info->free_vram_bytes = static_cast<uint64_t>(free_b);
    out_info->total_vram_bytes = static_cast<uint64_t>(total_b);

    size_t name_len = 0;
    while (name_len + 1 < sizeof(out_info->name) && prop.name[name_len] != '\0') {
        out_info->name[name_len] = prop.name[name_len];
        ++name_len;
    }
    out_info->name[name_len] = '\0';
    return SM_CUDA_OK;
}

SM_CUDA_API int32_t sm_cuda_malloc(size_t bytes, void** out_ptr) {
    if (out_ptr == nullptr) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    *out_ptr = nullptr;
    if (bytes == 0) {
        return SM_CUDA_OK;
    }
    return (cudaMalloc(out_ptr, bytes) == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_free(void* ptr) {
    if (ptr == nullptr) {
        return SM_CUDA_OK;
    }
    return (cudaFree(ptr) == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_htod(
    void* dst_dev,
    const void* src_host,
    size_t bytes,
    void* stream
) {
    if (bytes == 0) {
        return SM_CUDA_OK;
    }
    if (dst_dev == nullptr || src_host == nullptr) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    return (cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess)
        ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_dtoh(
    void* dst_host,
    const void* src_dev,
    size_t bytes,
    void* stream
) {
    if (bytes == 0) {
        return SM_CUDA_OK;
    }
    if (dst_host == nullptr || src_dev == nullptr) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    return (cudaMemcpyAsync(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost, s) == cudaSuccess)
        ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_sync(void* stream) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    return (cudaStreamSynchronize(s) == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

/* ------------------------------------------------------------------ Persistent Context & Pinned/Async Memory */

SM_CUDA_API int32_t sm_cuda_ctx_create(int32_t device_index, void** out_ctx) {
    if (out_ctx == nullptr) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    *out_ctx = nullptr;

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return SM_CUDA_ERR_NO_DEVICE;
    }
    if (device_index < 0 || device_index >= count) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    if (cudaSetDevice(device_index) != cudaSuccess) {
        return SM_CUDA_ERR_RUNTIME;
    }
    /* Avoid burning 100% of a CPU core spin-waiting during cudaStreamSynchronize (helps laptop thermals). */
    (void)cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    (void)cudaGetLastError();

    SmCudaContext* ctx = static_cast<SmCudaContext*>(calloc(1, sizeof(SmCudaContext)));
    if (ctx == nullptr) {
        return SM_CUDA_ERR_RUNTIME;
    }
    ctx->device_index = device_index;

    if (cudaStreamCreateWithFlags(&ctx->compute_stream, cudaStreamNonBlocking) != cudaSuccess) {
        free(ctx);
        return SM_CUDA_ERR_RUNTIME;
    }
    if (cudaStreamCreateWithFlags(&ctx->copy_stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void)cudaStreamDestroy(ctx->compute_stream);
        free(ctx);
        return SM_CUDA_ERR_RUNTIME;
    }
    if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) {
        (void)cudaStreamDestroy(ctx->copy_stream);
        (void)cudaStreamDestroy(ctx->compute_stream);
        free(ctx);
        return SM_CUDA_ERR_CUBLAS;
    }

    /* Enable TF32 for fast FP32 GEMM/SYRK while preserving Tensor Core BF16 via cublasGemmEx. */
    if (cublasSetMathMode(ctx->cublas, CUBLAS_TF32_TENSOR_OP_MATH) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(ctx->cublas, ctx->compute_stream) != CUBLAS_STATUS_SUCCESS ||
        cublasSetPointerMode(ctx->cublas, CUBLAS_POINTER_MODE_HOST) != CUBLAS_STATUS_SUCCESS) {
        (void)cublasDestroy(ctx->cublas);
        (void)cudaStreamDestroy(ctx->copy_stream);
        (void)cudaStreamDestroy(ctx->compute_stream);
        free(ctx);
        return SM_CUDA_ERR_CUBLAS;
    }

    *out_ctx = ctx;
    return SM_CUDA_OK;
}

SM_CUDA_API int32_t sm_cuda_ctx_destroy(void* ctx) {
    if (ctx == nullptr) {
        return SM_CUDA_OK;
    }
    SmCudaContext* c = static_cast<SmCudaContext*>(ctx);
    (void)cudaSetDevice(c->device_index);

    int32_t rc = SM_CUDA_OK;
    if (c->compute_stream != nullptr) {
        (void)cudaStreamSynchronize(c->compute_stream);
    }
    if (c->copy_stream != nullptr) {
        (void)cudaStreamSynchronize(c->copy_stream);
    }
    if (c->cublas != nullptr) {
        if (cublasDestroy(c->cublas) != CUBLAS_STATUS_SUCCESS) {
            rc = SM_CUDA_ERR_CUBLAS;
        }
    }
    if (c->copy_stream != nullptr) {
        if (cudaStreamDestroy(c->copy_stream) != cudaSuccess && rc == SM_CUDA_OK) {
            rc = SM_CUDA_ERR_RUNTIME;
        }
    }
    if (c->compute_stream != nullptr) {
        if (cudaStreamDestroy(c->compute_stream) != cudaSuccess && rc == SM_CUDA_OK) {
            rc = SM_CUDA_ERR_RUNTIME;
        }
    }
    free(c);
    return rc;
}

SM_CUDA_API void* sm_cuda_ctx_cublas_handle(void* ctx) {
    if (ctx == nullptr) {
        return nullptr;
    }
    return reinterpret_cast<void*>(static_cast<SmCudaContext*>(ctx)->cublas);
}

SM_CUDA_API void* sm_cuda_ctx_compute_stream(void* ctx) {
    if (ctx == nullptr) {
        return nullptr;
    }
    return reinterpret_cast<void*>(static_cast<SmCudaContext*>(ctx)->compute_stream);
}

SM_CUDA_API void* sm_cuda_ctx_copy_stream(void* ctx) {
    if (ctx == nullptr) {
        return nullptr;
    }
    return reinterpret_cast<void*>(static_cast<SmCudaContext*>(ctx)->copy_stream);
}

SM_CUDA_API int32_t sm_cuda_host_alloc(size_t bytes, void** out_ptr) {
    if (out_ptr == nullptr) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    *out_ptr = nullptr;
    if (bytes == 0) {
        return SM_CUDA_OK;
    }
    return (cudaHostAlloc(out_ptr, bytes, cudaHostAllocPortable) == cudaSuccess)
        ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_host_free(void* ptr) {
    if (ptr == nullptr) {
        return SM_CUDA_OK;
    }
    return (cudaFreeHost(ptr) == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_dtod(
    void* dst_dev,
    const void* src_dev,
    size_t bytes,
    void* stream
) {
    if (bytes == 0) {
        return SM_CUDA_OK;
    }
    if (dst_dev == nullptr || src_dev == nullptr) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    return (cudaMemcpyAsync(dst_dev, src_dev, bytes, cudaMemcpyDeviceToDevice, s) == cudaSuccess)
        ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_memset_zero(
    void* dst_dev,
    size_t bytes,
    void* stream
) {
    if (bytes == 0) {
        return SM_CUDA_OK;
    }
    if (dst_dev == nullptr) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    return (cudaMemsetAsync(dst_dev, 0, bytes, s) == cudaSuccess)
        ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

/* ------------------------------------------------------------------ CUDA Graph Capture & Replay */

SM_CUDA_API int32_t sm_cuda_graph_begin_capture(void* stream) {
    if (stream == nullptr) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    return (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess)
        ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_graph_end_capture(void* stream, void** out_graph_exec) {
    if (stream == nullptr || out_graph_exec == nullptr) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    *out_graph_exec = nullptr;

    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(s, &graph) != cudaSuccess || graph == nullptr) {
        return SM_CUDA_ERR_RUNTIME;
    }

    cudaGraphExec_t graph_exec = nullptr;
    const cudaError_t inst_err = cudaGraphInstantiate(&graph_exec, graph, 0);
    (void)cudaGraphDestroy(graph);
    if (inst_err != cudaSuccess || graph_exec == nullptr) {
        return SM_CUDA_ERR_RUNTIME;
    }

    *out_graph_exec = reinterpret_cast<void*>(graph_exec);
    return SM_CUDA_OK;
}

SM_CUDA_API int32_t sm_cuda_graph_launch(void* graph_exec, void* stream) {
    if (graph_exec == nullptr) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    cudaGraphExec_t exec = reinterpret_cast<cudaGraphExec_t>(graph_exec);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    return (cudaGraphLaunch(exec, s) == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_graph_destroy(void* graph_exec) {
    if (graph_exec == nullptr) {
        return SM_CUDA_OK;
    }
    cudaGraphExec_t exec = reinterpret_cast<cudaGraphExec_t>(graph_exec);
    return (cudaGraphExecDestroy(exec) == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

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
) {
    if (d_a == nullptr || d_b == nullptr || d_c == nullptr || m <= 0 || k <= 0 || n <= 0) {
        return SM_CUDA_ERR_INVALID_ARG;
    }

    ScopedCublas blas;
    const int32_t init_rc = blas.init(cublas_handle, stream);
    if (init_rc != SM_CUDA_OK) {
        return init_rc;
    }

    /* Row-major C[m,n] = op(A)[m,k] @ op(B)[k,n]  <=>  Col-major C^T[n,m] = op(B)^T[n,k] @ op(A)^T[k,m]. */
    const cublasOperation_t op_b = (trans_b != 0) ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_a = (trans_a != 0) ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int32_t ldb = (trans_b != 0) ? k : n;
    const int32_t lda = (trans_a != 0) ? m : k;

    const cublasStatus_t st = cublasSgemm(
        blas.handle,
        op_b, op_a,
        n, m, k,
        &alpha,
        d_b, ldb,
        d_a, lda,
        &beta,
        d_c, n
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? SM_CUDA_OK : SM_CUDA_ERR_CUBLAS;
}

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
) {
    if (d_a == nullptr || d_b == nullptr || d_c == nullptr || m <= 0 || k <= 0 || n <= 0) {
        return SM_CUDA_ERR_INVALID_ARG;
    }

    ScopedCublas blas;
    const int32_t init_rc = blas.init(cublas_handle, stream);
    if (init_rc != SM_CUDA_OK) {
        return init_rc;
    }

    const cublasOperation_t op_b = (trans_b != 0) ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_a = (trans_a != 0) ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int32_t ldb = (trans_b != 0) ? k : n;
    const int32_t lda = (trans_a != 0) ? m : k;
    const float alpha = 1.0f;
    const float beta = 0.0f;

    const cublasStatus_t st = cublasGemmEx(
        blas.handle,
        op_b, op_a,
        n, m, k,
        &alpha,
        d_b, CUDA_R_16BF, ldb,
        d_a, CUDA_R_16BF, lda,
        &beta,
        d_c, CUDA_R_32F, n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? SM_CUDA_OK : SM_CUDA_ERR_CUBLAS;
}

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
) {
    if (d_a == nullptr || d_b == nullptr || d_c == nullptr || m <= 0 || k <= 0 || n <= 0) {
        return SM_CUDA_ERR_INVALID_ARG;
    }

    ScopedCublas blas;
    const int32_t init_rc = blas.init(cublas_handle, stream);
    if (init_rc != SM_CUDA_OK) {
        return init_rc;
    }

    const cublasOperation_t op_b = (trans_b != 0) ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_a = (trans_a != 0) ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int32_t ldb = (trans_b != 0) ? k : n;
    const int32_t lda = (trans_a != 0) ? m : k;
    const float alpha = 1.0f;
    const float beta = 0.0f;

    const cublasStatus_t st = cublasGemmEx(
        blas.handle,
        op_b, op_a,
        n, m, k,
        &alpha,
        d_b, CUDA_R_16BF, ldb,
        d_a, CUDA_R_16BF, lda,
        &beta,
        d_c, CUDA_R_16BF, n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? SM_CUDA_OK : SM_CUDA_ERR_CUBLAS;
}

SM_CUDA_API int32_t sm_cuda_softmax_f32(
    const float* d_x,
    float* d_out,
    int32_t rows,
    int32_t cols,
    void* stream
) {
    if (d_x == nullptr || d_out == nullptr || rows <= 0 || cols <= 0) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    const int32_t threads = choose_row_threads(cols);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    softmax_f32_kernel<false><<<static_cast<uint32_t>(rows), static_cast<uint32_t>(threads), 0, s>>>(
        d_x, d_out, rows, cols
    );
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_log_softmax_f32(
    const float* d_x,
    float* d_out,
    int32_t rows,
    int32_t cols,
    void* stream
) {
    if (d_x == nullptr || d_out == nullptr || rows <= 0 || cols <= 0) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    const int32_t threads = choose_row_threads(cols);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    softmax_f32_kernel<true><<<static_cast<uint32_t>(rows), static_cast<uint32_t>(threads), 0, s>>>(
        d_x, d_out, rows, cols
    );
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_layernorm_f32(
    const float* d_x,
    const float* d_w,
    const float* d_b,
    float* d_out,
    int32_t rows,
    int32_t d,
    float eps,
    void* stream
) {
    if (d_x == nullptr || d_out == nullptr || rows <= 0 || d <= 0 || eps < 0.0f) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    const int32_t threads = choose_row_threads(d);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    layernorm_f32_kernel<<<static_cast<uint32_t>(rows), static_cast<uint32_t>(threads), 0, s>>>(
        d_x, d_w, d_b, d_out, rows, d, eps
    );
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_rmsnorm_f32(
    const float* d_x,
    const float* d_w,
    float* d_out,
    int32_t rows,
    int32_t d,
    float eps,
    void* stream
) {
    if (d_x == nullptr || d_out == nullptr || rows <= 0 || d <= 0 || eps < 0.0f) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    const int32_t threads = choose_row_threads(d);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    rmsnorm_f32_kernel<<<static_cast<uint32_t>(rows), static_cast<uint32_t>(threads), 0, s>>>(
        d_x, d_w, d_out, rows, d, eps
    );
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_activation_f32(
    const float* d_x,
    float* d_out,
    int32_t n,
    int32_t kind,
    void* stream
) {
    if (d_x == nullptr || d_out == nullptr || n <= 0) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    const int32_t threads = 256;
    const uint32_t blocks = static_cast<uint32_t>((static_cast<int64_t>(n) + threads - 1) / threads);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    switch (kind) {
        case SM_CUDA_ACT_RELU:
            activation_f32_kernel<SM_CUDA_ACT_RELU><<<blocks, threads, 0, s>>>(d_x, d_out, n);
            break;
        case SM_CUDA_ACT_GELU_TANH:
            activation_f32_kernel<SM_CUDA_ACT_GELU_TANH><<<blocks, threads, 0, s>>>(d_x, d_out, n);
            break;
        case SM_CUDA_ACT_SILU:
            activation_f32_kernel<SM_CUDA_ACT_SILU><<<blocks, threads, 0, s>>>(d_x, d_out, n);
            break;
        case SM_CUDA_ACT_SIGMOID:
            activation_f32_kernel<SM_CUDA_ACT_SIGMOID><<<blocks, threads, 0, s>>>(d_x, d_out, n);
            break;
        case SM_CUDA_ACT_TANH:
            activation_f32_kernel<SM_CUDA_ACT_TANH><<<blocks, threads, 0, s>>>(d_x, d_out, n);
            break;
        default:
            return SM_CUDA_ERR_INVALID_ARG;
    }
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_binary_op_f32(
    const float* d_a,
    const float* d_b,
    float* d_out,
    int32_t n,
    int32_t kind,
    void* stream
) {
    if (d_a == nullptr || d_b == nullptr || d_out == nullptr || n <= 0) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    const int32_t threads = 256;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (kind == SM_CUDA_BINOP_ADD &&
        (n & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(d_a) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(d_b) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(d_out) & 15u) == 0) {
        const int32_t n4 = n >> 2;
        const uint32_t blocks = static_cast<uint32_t>((static_cast<int64_t>(n4) + threads - 1) / threads);
        binary_op_add_vec4_kernel<<<blocks, threads, 0, s>>>(
            reinterpret_cast<const float4*>(d_a),
            reinterpret_cast<const float4*>(d_b),
            reinterpret_cast<float4*>(d_out),
            n4
        );
        return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
    }
    const uint32_t blocks = static_cast<uint32_t>((static_cast<int64_t>(n) + threads - 1) / threads);

    switch (kind) {
        case SM_CUDA_BINOP_ADD:
            binary_op_f32_kernel<SM_CUDA_BINOP_ADD><<<blocks, threads, 0, s>>>(d_a, d_b, d_out, n);
            break;
        case SM_CUDA_BINOP_SUB:
            binary_op_f32_kernel<SM_CUDA_BINOP_SUB><<<blocks, threads, 0, s>>>(d_a, d_b, d_out, n);
            break;
        case SM_CUDA_BINOP_MUL:
            binary_op_f32_kernel<SM_CUDA_BINOP_MUL><<<blocks, threads, 0, s>>>(d_a, d_b, d_out, n);
            break;
        case SM_CUDA_BINOP_DIV:
            binary_op_f32_kernel<SM_CUDA_BINOP_DIV><<<blocks, threads, 0, s>>>(d_a, d_b, d_out, n);
            break;
        default:
            return SM_CUDA_ERR_INVALID_ARG;
    }
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_fp8_quant_dequant_f32(
    const float* d_x,
    float* d_out,
    int32_t n,
    float scale,
    void* stream
) {
    if (d_x == nullptr || d_out == nullptr || n <= 0 || scale < 0.0f || !isfinite(scale)) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    const float eff_scale = (scale == 0.0f) ? 1.0f : scale;
    const float inv_scale = 1.0f / eff_scale;
    const int32_t threads = 256;
    const uint32_t blocks = static_cast<uint32_t>((static_cast<int64_t>(n) + threads - 1) / threads);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    fp8_quant_dequant_f32_kernel<<<blocks, threads, 0, s>>>(d_x, d_out, n, eff_scale, inv_scale);
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_fp8_quantize_e4m3(
    const float* d_in,
    uint8_t* d_out,
    int32_t n,
    float inv_scale,
    void* stream
) {
    if (d_in == nullptr || d_out == nullptr || n <= 0 || inv_scale < 0.0f || !isfinite(inv_scale)) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    const float eff_inv_scale = (inv_scale == 0.0f) ? 1.0f : inv_scale;
    const int32_t threads = 256;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if ((n & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(d_in) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(d_out) & 3u) == 0) {
        const int32_t n4 = n >> 2;
        const uint32_t blocks = static_cast<uint32_t>((static_cast<int64_t>(n4) + threads - 1) / threads);
        fp8_quantize_e4m3_vec4_kernel<<<blocks, threads, 0, s>>>(
            reinterpret_cast<const float4*>(d_in),
            reinterpret_cast<uint32_t*>(d_out),
            n4,
            eff_inv_scale
        );
    } else {
        const uint32_t blocks = static_cast<uint32_t>((static_cast<int64_t>(n) + threads - 1) / threads);
        fp8_quantize_e4m3_kernel<<<blocks, threads, 0, s>>>(d_in, d_out, n, eff_inv_scale);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_fp8_dequantize_e4m3(
    const uint8_t* d_in,
    float* d_out,
    int32_t n,
    float scale,
    void* stream
) {
    if (d_in == nullptr || d_out == nullptr || n <= 0 || scale < 0.0f || !isfinite(scale)) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    const float eff_scale = (scale == 0.0f) ? 1.0f : scale;
    const int32_t threads = 256;
    const uint32_t blocks = static_cast<uint32_t>((static_cast<int64_t>(n) + threads - 1) / threads);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    fp8_dequantize_e4m3_kernel<<<blocks, threads, 0, s>>>(d_in, d_out, n, eff_scale);
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

/* ------------------------------------------------------------------ Device Precision, Embeddings, Backward & Optimizers */

SM_CUDA_API int32_t sm_cuda_f32_to_bf16(
    const float* d_in,
    uint16_t* d_out,
    int32_t n,
    void* stream
) {
    if (d_in == nullptr || d_out == nullptr || n <= 0) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    const int32_t threads = 256;
    const uint32_t blocks = static_cast<uint32_t>((static_cast<int64_t>(n) + threads - 1) / threads);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    f32_to_bf16_kernel<<<blocks, threads, 0, s>>>(d_in, d_out, n);
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_bf16_to_f32(
    const uint16_t* d_in,
    float* d_out,
    int32_t n,
    void* stream
) {
    if (d_in == nullptr || d_out == nullptr || n <= 0) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    const int32_t threads = 256;
    const uint32_t blocks = static_cast<uint32_t>((static_cast<int64_t>(n) + threads - 1) / threads);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    bf16_to_f32_kernel<<<blocks, threads, 0, s>>>(d_in, d_out, n);
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_embedding_fwd_f32(
    const float* d_weight,
    const int64_t* d_indices,
    float* d_out,
    int32_t n_tokens,
    int32_t vocab_size,
    int32_t d,
    void* stream
) {
    if (d_weight == nullptr || d_indices == nullptr || d_out == nullptr ||
        n_tokens <= 0 || vocab_size <= 0 || d <= 0) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    const int32_t threads = choose_row_threads(d);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    embedding_fwd_f32_kernel<<<static_cast<uint32_t>(n_tokens), static_cast<uint32_t>(threads), 0, s>>>(
        d_weight, d_indices, d_out, n_tokens, vocab_size, d
    );
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_embedding_bwd_f32(
    const float* d_grad_out,
    const int64_t* d_indices,
    float* d_grad_weight,
    int32_t n_tokens,
    int32_t vocab_size,
    int32_t d,
    void* stream
) {
    if (d_grad_out == nullptr || d_indices == nullptr || d_grad_weight == nullptr ||
        n_tokens <= 0 || vocab_size <= 0 || d <= 0) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    const int32_t threads = choose_row_threads(d);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    embedding_bwd_f32_kernel<<<static_cast<uint32_t>(n_tokens), static_cast<uint32_t>(threads), 0, s>>>(
        d_grad_out, d_indices, d_grad_weight, n_tokens, vocab_size, d
    );
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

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
) {
    if (d_grad_out == nullptr || d_x == nullptr || rows <= 0 || d <= 0 || eps < 0.0f) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    if (d_grad_x == nullptr && d_grad_w == nullptr && d_grad_b == nullptr) {
        return SM_CUDA_OK;
    }
    const int32_t threads = choose_row_threads(d);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    layernorm_bwd_f32_kernel<<<static_cast<uint32_t>(rows), static_cast<uint32_t>(threads), 0, s>>>(
        d_grad_out, d_x, d_w, d_grad_x, d_grad_w, d_grad_b, rows, d, eps
    );
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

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
) {
    if (d_grad_out == nullptr || d_x == nullptr || rows <= 0 || d <= 0 || eps < 0.0f) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    if (d_grad_x == nullptr && d_grad_w == nullptr) {
        return SM_CUDA_OK;
    }
    const int32_t threads = choose_row_threads(d);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (d == 768) {
        const uint32_t blocks = static_cast<uint32_t>((rows + 31) / 32);
        rmsnorm_bwd_fast_f32_kernel<false><<<blocks, 256u, 0, s>>>(
            d_grad_out, d_x, d_w, d_grad_x, d_grad_w, rows, d, eps
        );
    } else {
        rmsnorm_bwd_f32_kernel<<<static_cast<uint32_t>(rows), static_cast<uint32_t>(threads), 0, s>>>(
            d_grad_out, d_x, d_w, d_grad_x, d_grad_w, rows, d, eps
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_activation_bwd_f32(
    const float* d_grad_out,
    const float* d_x,
    float* d_grad_x,
    int32_t n,
    int32_t kind,
    void* stream
) {
    if (d_grad_out == nullptr || d_x == nullptr || d_grad_x == nullptr || n <= 0) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    const int32_t threads = 256;
    const uint32_t blocks = static_cast<uint32_t>((static_cast<int64_t>(n) + threads - 1) / threads);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    switch (kind) {
        case SM_CUDA_ACT_RELU:
            activation_bwd_f32_kernel<SM_CUDA_ACT_RELU><<<blocks, threads, 0, s>>>(d_grad_out, d_x, d_grad_x, n);
            break;
        case SM_CUDA_ACT_GELU_TANH:
            activation_bwd_f32_kernel<SM_CUDA_ACT_GELU_TANH><<<blocks, threads, 0, s>>>(d_grad_out, d_x, d_grad_x, n);
            break;
        case SM_CUDA_ACT_SILU:
            activation_bwd_f32_kernel<SM_CUDA_ACT_SILU><<<blocks, threads, 0, s>>>(d_grad_out, d_x, d_grad_x, n);
            break;
        case SM_CUDA_ACT_SIGMOID:
            activation_bwd_f32_kernel<SM_CUDA_ACT_SIGMOID><<<blocks, threads, 0, s>>>(d_grad_out, d_x, d_grad_x, n);
            break;
        case SM_CUDA_ACT_TANH:
            activation_bwd_f32_kernel<SM_CUDA_ACT_TANH><<<blocks, threads, 0, s>>>(d_grad_out, d_x, d_grad_x, n);
            break;
        default:
            return SM_CUDA_ERR_INVALID_ARG;
    }
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_softmax_bwd_f32(
    const float* d_grad_out,
    const float* d_y,
    float* d_grad_x,
    int32_t rows,
    int32_t cols,
    void* stream
) {
    if (d_grad_out == nullptr || d_y == nullptr || d_grad_x == nullptr || rows <= 0 || cols <= 0) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    const int32_t threads = choose_row_threads(cols);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    softmax_bwd_f32_kernel<<<static_cast<uint32_t>(rows), static_cast<uint32_t>(threads), 0, s>>>(
        d_grad_out, d_y, d_grad_x, rows, cols
    );
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_gated_mul_fwd_f32(
    const float* d_a,
    const float* d_gate,
    float* d_out,
    int32_t n,
    int32_t gate_kind,
    void* stream
) {
    if (d_a == nullptr || d_gate == nullptr || d_out == nullptr || n <= 0) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    const int32_t threads = 256;
    const uint32_t blocks = static_cast<uint32_t>((static_cast<int64_t>(n) + threads - 1) / threads);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    switch (gate_kind) {
        case SM_CUDA_GATE_SIGMOID:
            gated_mul_fwd_f32_kernel<SM_CUDA_GATE_SIGMOID><<<blocks, threads, 0, s>>>(d_a, d_gate, d_out, n);
            break;
        case SM_CUDA_GATE_SILU:
            gated_mul_fwd_f32_kernel<SM_CUDA_GATE_SILU><<<blocks, threads, 0, s>>>(d_a, d_gate, d_out, n);
            break;
        default:
            return SM_CUDA_ERR_INVALID_ARG;
    }
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

SM_CUDA_API int32_t sm_cuda_gated_mul_bwd_f32(
    const float* d_grad_out,
    const float* d_a,
    const float* d_gate,
    float* d_grad_a,
    float* d_grad_gate,
    int32_t n,
    int32_t gate_kind,
    void* stream
) {
    if (d_grad_out == nullptr || d_a == nullptr || d_gate == nullptr || n <= 0) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    if (gate_kind != SM_CUDA_GATE_SIGMOID && gate_kind != SM_CUDA_GATE_SILU) {
        return SM_CUDA_ERR_INVALID_ARG;
    }
    if (d_grad_a == nullptr && d_grad_gate == nullptr) {
        return SM_CUDA_OK;
    }
    const int32_t threads = 256;
    const uint32_t blocks = static_cast<uint32_t>((static_cast<int64_t>(n) + threads - 1) / threads);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    if (gate_kind == SM_CUDA_GATE_SIGMOID) {
        gated_mul_bwd_f32_kernel<SM_CUDA_GATE_SIGMOID><<<blocks, threads, 0, s>>>(
            d_grad_out, d_a, d_gate, d_grad_a, d_grad_gate, n
        );
    } else {
        gated_mul_bwd_f32_kernel<SM_CUDA_GATE_SILU><<<blocks, threads, 0, s>>>(
            d_grad_out, d_a, d_gate, d_grad_a, d_grad_gate, n
        );
    }
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}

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
) {
    if (d_param == nullptr || d_grad == nullptr || d_m == nullptr || d_v == nullptr ||
        n <= 0 || step <= 0 || eps < 0.0f ||
        beta1 < 0.0f || beta1 >= 1.0f || beta2 < 0.0f || beta2 >= 1.0f) {
        return SM_CUDA_ERR_INVALID_ARG;
    }

    const double bc1 = 1.0 - pow(static_cast<double>(beta1), static_cast<double>(step));
    const double bc2 = 1.0 - pow(static_cast<double>(beta2), static_cast<double>(step));
    const float inv_bc1 = static_cast<float>(1.0 / bc1);
    const float inv_sqrt_bc2 = static_cast<float>(1.0 / sqrt(bc2));
    const float one_m_b1 = 1.0f - beta1;
    const float one_m_b2 = 1.0f - beta2;
    const float decay_factor = 1.0f - lr * weight_decay;

    const int32_t threads = 256;
    const uint32_t blocks = static_cast<uint32_t>((static_cast<int64_t>(n) + threads - 1) / threads);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);

    adamw_step_f32_kernel<<<blocks, threads, 0, s>>>(
        d_param, d_grad, d_m, d_v, n,
        lr, beta1, one_m_b1, beta2, one_m_b2,
        inv_bc1, inv_sqrt_bc2, eps, decay_factor
    );
    return (cudaGetLastError() == cudaSuccess) ? SM_CUDA_OK : SM_CUDA_ERR_RUNTIME;
}
} /* extern "C" */
