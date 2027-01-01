// SoftMush WGSL Compute Shader: Numerically Stable Softmax & Log-Softmax
// 1 workgroup of 256 invocations per row; shared-memory parallel max & sum reductions.

struct SoftmaxParams {
    rows: u32,
    cols: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> params: SoftmaxParams;
@group(0) @binding(1) var<storage, read> input_x: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_y: array<f32>;

const WG_SIZE: u32 = 256u;
const NEG_MAX_F32: f32 = -3.40282347e+38;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn softmax_f32(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let row = wg_id.x;
    let tid = local_id.x;
    let row_valid = row < params.rows;
    let row_off = row * params.cols;

    // Pass 1: parallel row maximum
    var local_max: f32 = NEG_MAX_F32;
    if (row_valid) {
        for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
            local_max = max(local_max, input_x[row_off + c]);
        }
    }
    smem[tid] = local_max;
    workgroupBarrier();

    var stride: u32 = WG_SIZE >> 1u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            smem[tid] = max(smem[tid], smem[tid + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let row_max = smem[0];
    workgroupBarrier();

    // Pass 2: parallel sum of exp(x - row_max)
    var local_sum: f32 = 0.0;
    if (row_valid) {
        for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
            local_sum = local_sum + exp(input_x[row_off + c] - row_max);
        }
    }
    smem[tid] = local_sum;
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
    let inv_sum = 1.0 / max(smem[0], 1.17549435e-38);

    // Pass 3: normalize
    if (row_valid) {
        for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
            output_y[row_off + c] = exp(input_x[row_off + c] - row_max) * inv_sum;
        }
    }
}

@compute @workgroup_size(256, 1, 1)
fn log_softmax_f32(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let row = wg_id.x;
    let tid = local_id.x;
    let row_valid = row < params.rows;
    let row_off = row * params.cols;

    // Pass 1: parallel row maximum
    var local_max: f32 = NEG_MAX_F32;
    if (row_valid) {
        for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
            local_max = max(local_max, input_x[row_off + c]);
        }
    }
    smem[tid] = local_max;
    workgroupBarrier();

    var stride: u32 = WG_SIZE >> 1u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            smem[tid] = max(smem[tid], smem[tid + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let row_max = smem[0];
    workgroupBarrier();

    // Pass 2: parallel sum of exp(x - row_max)
    var local_sum: f32 = 0.0;
    if (row_valid) {
        for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
            local_sum = local_sum + exp(input_x[row_off + c] - row_max);
        }
    }
    smem[tid] = local_sum;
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
    let lse = row_max + log(max(smem[0], 1.17549435e-38));

    // Pass 3: subtract log-sum-exp
    if (row_valid) {
        for (var c: u32 = tid; c < params.cols; c = c + WG_SIZE) {
            output_y[row_off + c] = input_x[row_off + c] - lse;
        }
    }
}
