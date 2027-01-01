// SoftMush WGSL Compute Shader: LayerNorm & RMSNorm
// 1 workgroup of 256 invocations per row; parallel shared-memory mean/variance reduction
// with optional affine weight and bias.

struct NormParams {
    rows: u32,
    cols: u32,
    eps: f32,
    has_weight: u32,
    has_bias: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> params: NormParams;
@group(0) @binding(1) var<storage, read> input_x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> output_y: array<f32>;

const WG_SIZE: u32 = 256u;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn layernorm_f32(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let row = wg_id.x;
    let tid = local_id.x;
    let row_valid = row < params.rows;
    let row_off = row * params.cols;
    let inv_cols = 1.0 / max(f32(params.cols), 1.0);

    // Pass 1: parallel mean
    var local_sum: f32 = 0.0;
    if (row_valid) {
        for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
            local_sum = local_sum + input_x[row_off + c];
        }
    }
    smem[tid] = local_sum;
    workgroupBarrier();

    var stride: u32 = WG_SIZE >> 1u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let mean = smem[0] * inv_cols;
    workgroupBarrier();

    // Pass 2: parallel variance
    var local_sq: f32 = 0.0;
    if (row_valid) {
        for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
            let diff = input_x[row_off + c] - mean;
            local_sq = fma(diff, diff, local_sq);
        }
    }
    smem[tid] = local_sq;
    workgroupBarrier();

    stride = WG_SIZE >> 1u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let inv_std = inverseSqrt(smem[0] * inv_cols + params.eps);

    // Pass 3: normalize + optional affine transform
    if (row_valid) {
        for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
            var val = (input_x[row_off + c] - mean) * inv_std;
            if (params.has_weight != 0u) {
                val = val * weight[c];
            }
            if (params.has_bias != 0u) {
                val = val + bias[c];
            }
            output_y[row_off + c] = val;
        }
    }
}

@compute @workgroup_size(256, 1, 1)
fn rmsnorm_f32(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let row = wg_id.x;
    let tid = local_id.x;
    let row_valid = row < params.rows;
    let row_off = row * params.cols;
    let inv_cols = 1.0 / max(f32(params.cols), 1.0);

    // Pass 1: parallel mean square
    var local_sq: f32 = 0.0;
    if (row_valid) {
        for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
            let xv = input_x[row_off + c];
            local_sq = fma(xv, xv, local_sq);
        }
    }
    smem[tid] = local_sq;
    workgroupBarrier();

    var stride: u32 = WG_SIZE >> 1u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            smem[tid] = smem[tid] + smem[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let inv_rms = inverseSqrt(smem[0] * inv_cols + params.eps);

    // Pass 2: normalize + optional affine transform
    if (row_valid) {
        for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
            var val = input_x[row_off + c] * inv_rms;
            if (params.has_weight != 0u) {
                val = val * weight[c];
            }
            if (params.has_bias != 0u) {
                val = val + bias[c];
            }
            output_y[row_off + c] = val;
        }
    }
}
