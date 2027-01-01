/*
 * SoftMush Portable OpenCL 1.2+ C99 Compute Kernel Pack
 * Target devices: AMD (ROCm/Adrenalin), Intel (Arc/Iris/Xe), Apple legacy GPUs,
 *                 FPGAs (Intel/Altera, Xilinx/AMD), embedded & legacy OpenCL 1.2+ GPUs.
 *
 * Strictly OpenCL C 1.2 compliant (zero float atomics, zero fp64/fp16 extensions required).
 *
 * Kernels provided:
 *   1. sm_cl_gemm_f32                : 16x16 __local tiled SGEMM (trans_a, trans_b, alpha, beta)
 *   2. sm_cl_softmax_f32             : Row-wise numerically stable softmax & log_softmax
 *   3. sm_cl_layernorm_f32           : LayerNorm (parallel mean/variance reduction, optional weight/bias)
 *   4. sm_cl_rmsnorm_f32             : RMSNorm (parallel mean-square reduction, optional weight/bias)
 *   5. sm_cl_activation_f32          : ReLU, GELU (tanh), SiLU, Sigmoid, Tanh, Binary Add/Sub/Mul/Div,
 *                                      plus OCP Fp8E4M3FN (+/-448) exact bit-level RNE helpers & kernels
 */

#define SM_CL_TILE       16
#define SM_CL_WG_SIZE    256
#define SM_CL_NEG_MAX    (-3.40282347e+38f)

inline float sm_cl_sigmoid_stable(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + exp(-x));
    }
    float ex = exp(x);
    return ex / (1.0f + ex);
}

/* Exact bit-level OCP float8_e4m3fn (+/-448.0, RNE, no infinities, 0x7F/0xFF=NaN). */
inline uchar sm_cl_f32_to_fp8_e4m3fn(float val) {
    uint bits = as_uint(val);
    uint sign = (bits >> 24) & 0x80u;
    uint abs_bits = bits & 0x7FFFFFFFu;

    if (abs_bits > 0x7F800000u) {
        return (uchar)(sign | 0x7Fu);
    }
    if (abs_bits == 0u) {
        return (uchar)sign;
    }
    if (abs_bits >= 0x43E00000u) {
        return (uchar)(sign | 0x7Eu);
    }

    uint f32_exp = (abs_bits >> 23) & 0xFFu;
    if (f32_exp >= 121u) {
        uint lsb = (abs_bits >> 20) & 1u;
        uint rounded = abs_bits + 0x0007FFFFu + lsb;
        uint r_exp = ((rounded >> 23) & 0xFFu) - 120u;
        uint r_mant = (rounded >> 20) & 0x07u;
        return (uchar)(sign | (r_exp << 3) | r_mant);
    }
    if (f32_exp >= 117u) {
        uint sig = (abs_bits & 0x007FFFFFu) | 0x00800000u;
        uint shift = 141u - f32_exp;
        uint q = sig >> shift;
        uint mask = (1u << shift) - 1u;
        uint rem = sig & mask;
        uint half = 1u << (shift - 1u);
        uint round_up = (rem > half || (rem == half && (q & 1u) == 1u)) ? 1u : 0u;
        return (uchar)(sign | (q + round_up));
    }
    return (uchar)sign;
}

inline float sm_cl_fp8_e4m3fn_to_f32(uchar b) {
    uint bu = (uint)b;
    uint sign = (bu & 0x80u) << 24;
    uint exp_bits = (bu >> 3) & 0x0Fu;
    uint mant = bu & 0x07u;

    if (exp_bits == 0x0Fu && mant == 0x07u) {
        return as_float(sign | 0x7FC00000u);
    }
    if (exp_bits == 0u) {
        if (mant == 0u) {
            return as_float(sign);
        }
        uint m = mant;
        uint e = 118u; /* 127 - 9 */
        while ((m & 0x08u) == 0u) {
            m <<= 1;
            e -= 1u;
        }
        uint f32_exp = (e + 3u) << 23;
        uint f32_mant = (m & 0x07u) << 20;
        return as_float(sign | f32_exp | f32_mant);
    }
    uint f32_exp = (exp_bits + 120u) << 23;
    uint f32_mant = mant << 20;
    return as_float(sign | f32_exp | f32_mant);
}

/* ================================================================ 1. Tiled 16x16 SGEMM */

/*
 * Computes C = alpha * op(A) * op(B) + beta * C (row-major).
 * Dispatch: local_work_size = (16, 16), global_work_size = (ceil(N/16)*16, ceil(M/16)*16).
 */
__kernel void sm_cl_gemm_f32(
    __global const float* restrict A,
    __global const float* restrict B,
    __global float* restrict C,
    const int M,
    const int N,
    const int K,
    const int trans_a,
    const int trans_b,
    const float alpha,
    const float beta
) {
    __local float tile_a[SM_CL_TILE][SM_CL_TILE];
    __local float tile_b[SM_CL_TILE][SM_CL_TILE];

    const int tx = (int)get_local_id(0);
    const int ty = (int)get_local_id(1);
    const int col = (int)get_group_id(0) * SM_CL_TILE + tx;
    const int row = (int)get_group_id(1) * SM_CL_TILE + ty;

    float acc = 0.0f;
    const int num_tiles = (K + SM_CL_TILE - 1) / SM_CL_TILE;

    for (int t = 0; t < num_tiles; ++t) {
        const int a_col = t * SM_CL_TILE + tx;
        float a_val = 0.0f;
        if (row < M && a_col < K) {
            a_val = (trans_a == 0) ? A[(long)row * K + a_col] : A[(long)a_col * M + row];
        }
        tile_a[ty][tx] = a_val;

        const int b_row = t * SM_CL_TILE + ty;
        float b_val = 0.0f;
        if (b_row < K && col < N) {
            b_val = (trans_b == 0) ? B[(long)b_row * N + col] : B[(long)col * K + b_row];
        }
        tile_b[ty][tx] = b_val;

        barrier(CLK_LOCAL_MEM_FENCE);

        for (int kk = 0; kk < SM_CL_TILE; ++kk) {
            acc = fma(tile_a[ty][kk], tile_b[kk][tx], acc);
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (row < M && col < N) {
        const long c_idx = (long)row * N + col;
        if (beta == 0.0f) {
            C[c_idx] = alpha * acc;
        } else {
            C[c_idx] = fma(alpha, acc, beta * C[c_idx]);
        }
    }
}

/* ================================================================ 2. Softmax / LogSoftmax */

/*
 * Numerically stable row-wise softmax (is_log == 0) or log_softmax (is_log != 0).
 * Dispatch: local_work_size = (256), global_work_size = (rows * 256).
 */
__kernel void sm_cl_softmax_f32(
    __global const float* restrict x,
    __global float* restrict y,
    const int rows,
    const int cols,
    const int is_log
) {
    __local float smem[SM_CL_WG_SIZE];

    const int row = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    const int row_valid = (row < rows);
    const long row_off = (long)row * cols;

    float local_max = SM_CL_NEG_MAX;
    if (row_valid) {
        for (int c = tid; c < cols; c += SM_CL_WG_SIZE) {
            local_max = fmax(local_max, x[row_off + c]);
        }
    }
    smem[tid] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = SM_CL_WG_SIZE >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] = fmax(smem[tid], smem[tid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float row_max = smem[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    float local_sum = 0.0f;
    if (row_valid) {
        for (int c = tid; c < cols; c += SM_CL_WG_SIZE) {
            local_sum += exp(x[row_off + c] - row_max);
        }
    }
    smem[tid] = local_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = SM_CL_WG_SIZE >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float sum_exp = fmax(smem[0], 1.17549435e-38f);

    if (row_valid) {
        if (is_log != 0) {
            const float lse = row_max + log(sum_exp);
            for (int c = tid; c < cols; c += SM_CL_WG_SIZE) {
                y[row_off + c] = x[row_off + c] - lse;
            }
        } else {
            const float inv_sum = 1.0f / sum_exp;
            for (int c = tid; c < cols; c += SM_CL_WG_SIZE) {
                y[row_off + c] = exp(x[row_off + c] - row_max) * inv_sum;
            }
        }
    }
}

/* ================================================================ 3. LayerNorm */

/*
 * Row-wise LayerNorm with optional affine weight & bias.
 * Dispatch: local_work_size = (256), global_work_size = (rows * 256).
 */
__kernel void sm_cl_layernorm_f32(
    __global const float* restrict x,
    __global const float* restrict weight,
    __global const float* restrict bias,
    __global float* restrict y,
    const int rows,
    const int cols,
    const float eps,
    const int has_weight,
    const int has_bias
) {
    __local float smem[SM_CL_WG_SIZE];

    const int row = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    const int row_valid = (row < rows);
    const long row_off = (long)row * cols;
    const float inv_cols = 1.0f / fmax((float)cols, 1.0f);

    float local_sum = 0.0f;
    if (row_valid) {
        for (int c = tid; c < cols; c += SM_CL_WG_SIZE) {
            local_sum += x[row_off + c];
        }
    }
    smem[tid] = local_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = SM_CL_WG_SIZE >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float mean = smem[0] * inv_cols;
    barrier(CLK_LOCAL_MEM_FENCE);

    float local_sq = 0.0f;
    if (row_valid) {
        for (int c = tid; c < cols; c += SM_CL_WG_SIZE) {
            float diff = x[row_off + c] - mean;
            local_sq = fma(diff, diff, local_sq);
        }
    }
    smem[tid] = local_sq;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = SM_CL_WG_SIZE >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv_std = rsqrt(smem[0] * inv_cols + eps);

    if (row_valid) {
        for (int c = tid; c < cols; c += SM_CL_WG_SIZE) {
            float val = (x[row_off + c] - mean) * inv_std;
            if (has_weight != 0) {
                val *= weight[c];
            }
            if (has_bias != 0) {
                val += bias[c];
            }
            y[row_off + c] = val;
        }
    }
}

/* ================================================================ 4. RMSNorm */

/*
 * Row-wise RMSNorm with optional affine weight & bias.
 * Dispatch: local_work_size = (256), global_work_size = (rows * 256).
 */
__kernel void sm_cl_rmsnorm_f32(
    __global const float* restrict x,
    __global const float* restrict weight,
    __global const float* restrict bias,
    __global float* restrict y,
    const int rows,
    const int cols,
    const float eps,
    const int has_weight,
    const int has_bias
) {
    __local float smem[SM_CL_WG_SIZE];

    const int row = (int)get_group_id(0);
    const int tid = (int)get_local_id(0);
    const int row_valid = (row < rows);
    const long row_off = (long)row * cols;
    const float inv_cols = 1.0f / fmax((float)cols, 1.0f);

    float local_sq = 0.0f;
    if (row_valid) {
        for (int c = tid; c < cols; c += SM_CL_WG_SIZE) {
            float xv = x[row_off + c];
            local_sq = fma(xv, xv, local_sq);
        }
    }
    smem[tid] = local_sq;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = SM_CL_WG_SIZE >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv_rms = rsqrt(smem[0] * inv_cols + eps);

    if (row_valid) {
        for (int c = tid; c < cols; c += SM_CL_WG_SIZE) {
            float val = x[row_off + c] * inv_rms;
            if (has_weight != 0) {
                val *= weight[c];
            }
            if (has_bias != 0) {
                val += bias[c];
            }
            y[row_off + c] = val;
        }
    }
}

/* ================================================================ 5. Activations, Binary Ops & FP8 */

/*
 * Elementwise activations & binary ops:
 *   op_code:
 *     0 = ReLU       : max(a, 0)
 *     1 = GELU (tanh): 0.5 * a * (1 + tanh(sqrt(2/pi) * (a + 0.044715 * a^3)))
 *     2 = SiLU       : a * sigmoid(a)
 *     3 = Sigmoid    : 1 / (1 + exp(-a))
 *     4 = Tanh       : tanh(a)
 *     5 = Add        : a + b
 *     6 = Sub        : a - b
 *     7 = Mul        : a * b
 *     8 = Div        : a / b
 *     9 = FP8 E4M3FN round-trip quant-dequant: dequant(quant(a * inv_scale)) * scale
 */
__kernel void sm_cl_activation_f32(
    __global const float* restrict src_a,
    __global const float* restrict src_b,
    __global float* restrict dst,
    const int numel,
    const int op_code,
    const float scale,
    const float inv_scale
) {
    const int i = (int)get_global_id(0);
    if (i >= numel) {
        return;
    }

    const float a = src_a[i];
    float y = a;

    switch (op_code) {
        case 0: /* ReLU */
            y = fmax(a, 0.0f);
            break;
        case 1: { /* GELU tanh approx */
            float u = 0.7978845608f * (a + 0.044715f * a * a * a);
            y = 0.5f * a * (1.0f + tanh(clamp(u, -20.0f, 20.0f)));
            break;
        }
        case 2: /* SiLU */
            y = a * sm_cl_sigmoid_stable(a);
            break;
        case 3: /* Sigmoid */
            y = sm_cl_sigmoid_stable(a);
            break;
        case 4: /* Tanh */
            y = tanh(clamp(a, -20.0f, 20.0f));
            break;
        case 5: /* Add */
            y = a + src_b[i];
            break;
        case 6: /* Sub */
            y = a - src_b[i];
            break;
        case 7: /* Mul */
            y = a * src_b[i];
            break;
        case 8: /* Div */
            y = a / src_b[i];
            break;
        case 9: { /* OCP FP8 E4M3FN quant-dequant */
            uchar q = sm_cl_f32_to_fp8_e4m3fn(a * inv_scale);
            y = sm_cl_fp8_e4m3fn_to_f32(q) * scale;
            break;
        }
        default:
            y = a;
            break;
    }

    dst[i] = y;
}

__kernel void sm_cl_fp8_e4m3fn_quant_f32(
    __global const float* restrict src,
    __global uchar* restrict dst_fp8,
    const int numel,
    const float inv_scale
) {
    const int i = (int)get_global_id(0);
    if (i < numel) {
        dst_fp8[i] = sm_cl_f32_to_fp8_e4m3fn(src[i] * inv_scale);
    }
}

__kernel void sm_cl_fp8_e4m3fn_dequant_f32(
    __global const uchar* restrict src_fp8,
    __global float* restrict dst,
    const int numel,
    const float scale
) {
    const int i = (int)get_global_id(0);
    if (i < numel) {
        dst[i] = sm_cl_fp8_e4m3fn_to_f32(src_fp8[i]) * scale;
    }
}
