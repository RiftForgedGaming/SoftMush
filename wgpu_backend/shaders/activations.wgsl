// SoftMush WGSL Compute Shader: Activations, Binary Elementwise Ops, and OCP FP8 E4M3FN
// - Unary activations (op_code): 0=ReLU, 1=GELU(tanh), 2=SiLU, 3=Sigmoid, 4=Tanh
// - Binary ops        (op_code): 0=Add, 1=Sub, 2=Mul, 3=Div
// - OCP float8_e4m3fn (+/-448.0, no infinities, 0x7F/0xFF=NaN) exact bit-level RNE quant/dequant

struct ActParams {
    numel: u32,
    op_code: u32,
    scale: f32,
    inv_scale: f32,
}

@group(0) @binding(0) var<uniform> params: ActParams;
@group(0) @binding(1) var<storage, read> src_a: array<f32>;
@group(0) @binding(2) var<storage, read> src_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst_f32: array<f32>;
@group(0) @binding(4) var<storage, read_write> packed_fp8: array<u32>;

const SQRT_2_OVER_PI: f32 = 0.7978845608;
const GELU_COEFF: f32 = 0.044715;

fn sigmoid_stable(x: f32) -> f32 {
    if (x >= 0.0) {
        return 1.0 / (1.0 + exp(-x));
    }
    let ex = exp(x);
    return ex / (1.0 + ex);
}

// Exact bit-level OCP float8_e4m3fn RNE quantization (matching softmush-core/src/fp8.rs).
fn f32_to_fp8_e4m3fn(val: f32) -> u32 {
    let bits = bitcast<u32>(val);
    let sign = (bits >> 24u) & 0x80u;
    let abs_bits = bits & 0x7FFFFFFFu;

    // NaN -> preserve sign in 0x7F / 0xFF
    if (abs_bits > 0x7F800000u) {
        return sign | 0x7Fu;
    }
    // Exact zero -> preserve sign (+0.0 / -0.0)
    if (abs_bits == 0u) {
        return sign;
    }
    // Saturate |val| >= 448.0 (0x43E00000, including +/-inf) to +/-448.0 (0x7E / 0xFE)
    if (abs_bits >= 0x43E00000u) {
        return sign | 0x7Eu;
    }

    let f32_exp = (abs_bits >> 23u) & 0xFFu;
    if (f32_exp >= 121u) {
        // Normal E4M3 range: |val| in [2^-6, 448.0), RNE on 20 dropped mantissa bits
        let lsb = (abs_bits >> 20u) & 1u;
        let rounded = abs_bits + 0x0007FFFFu + lsb;
        let r_exp = ((rounded >> 23u) & 0xFFu) - 120u;
        let r_mant = (rounded >> 20u) & 0x07u;
        return sign | (r_exp << 3u) | r_mant;
    }
    if (f32_exp >= 117u) {
        // Subnormal E4M3 range (plus boundary rounding up to min normal 2^-6 = 0x08)
        let sig = (abs_bits & 0x007FFFFFu) | 0x00800000u;
        let shift = 141u - f32_exp; // in 21..=24
        let q = sig >> shift;       // in 0..=7
        let mask = (1u << shift) - 1u;
        let rem = sig & mask;
        let half = 1u << (shift - 1u);
        let round_up = select(0u, 1u, rem > half || (rem == half && (q & 1u) == 1u));
        return sign | (q + round_up);
    }
    // |val| < 2^-10 (half of min subnormal) -> signed zero
    return sign;
}

// Exact lossless bit-level OCP float8_e4m3fn -> f32 decoding.
fn fp8_e4m3fn_to_f32(byte_in: u32) -> f32 {
    let b = byte_in & 0xFFu;
    let sign = (b & 0x80u) << 24u;
    let exp_bits = (b >> 3u) & 0x0Fu;
    let mant = b & 0x07u;

    if (exp_bits == 0x0Fu && mant == 0x07u) {
        return bitcast<f32>(sign | 0x7FC00000u);
    }
    if (exp_bits == 0u) {
        if (mant == 0u) {
            return bitcast<f32>(sign);
        }
        // Subnormal: (-1)^s * mant * 2^-9
        var m = mant;
        var e: u32 = 118u; // 127 - 9
        loop {
            if ((m & 0x08u) != 0u) {
                break;
            }
            m = m << 1u;
            e = e - 1u;
        }
        let f32_exp = (e + 3u) << 23u;
        let f32_mant = (m & 0x07u) << 20u;
        return bitcast<f32>(sign | f32_exp | f32_mant);
    }
    let f32_exp = (exp_bits + 120u) << 23u;
    let f32_mant = mant << 20u;
    return bitcast<f32>(sign | f32_exp | f32_mant);
}

@compute @workgroup_size(256, 1, 1)
fn unary_act_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numel) {
        return;
    }
    let x = src_a[i];
    var y: f32 = x;
    switch (params.op_code) {
        case 0u: {
            // ReLU
            y = max(x, 0.0);
        }
        case 1u: {
            // GELU (tanh approx)
            let u = SQRT_2_OVER_PI * (x + GELU_COEFF * x * x * x);
            y = 0.5 * x * (1.0 + tanh(clamp(u, -20.0, 20.0)));
        }
        case 2u: {
            // SiLU / Swish
            y = x * sigmoid_stable(x);
        }
        case 3u: {
            // Sigmoid
            y = sigmoid_stable(x);
        }
        case 4u: {
            // Tanh
            y = tanh(clamp(x, -20.0, 20.0));
        }
        default: {
            y = x;
        }
    }
    dst_f32[i] = y;
}

@compute @workgroup_size(256, 1, 1)
fn binary_op_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numel) {
        return;
    }
    let a = src_a[i];
    let b = src_b[i];
    var y: f32 = a;
    switch (params.op_code) {
        case 0u: { y = a + b; }
        case 1u: { y = a - b; }
        case 2u: { y = a * b; }
        case 3u: { y = a / b; }
        default: { y = a + b; }
    }
    dst_f32[i] = y;
}

// Quantize 4 consecutive f32 elements per invocation into 1 little-endian u32 word of OCP FP8 E4M3FN.
@compute @workgroup_size(256, 1, 1)
fn fp8_e4m3fn_quant(@builtin(global_invocation_id) gid: vec3<u32>) {
    let word_idx = gid.x;
    let base = word_idx * 4u;
    if (base >= params.numel) {
        return;
    }
    var packed: u32 = 0u;
    for (var j: u32 = 0u; j < 4u; j = j + 1u) {
        let idx = base + j;
        if (idx < params.numel) {
            let q = f32_to_fp8_e4m3fn(src_a[idx] * params.inv_scale);
            packed = packed | (q << (j * 8u));
        }
    }
    packed_fp8[word_idx] = packed;
}

// Dequantize packed OCP FP8 E4M3FN bytes back to f32 (scaled by params.scale).
@compute @workgroup_size(256, 1, 1)
fn fp8_e4m3fn_dequant(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numel) {
        return;
    }
    let word = packed_fp8[i >> 2u];
    let byte_val = (word >> ((i & 3u) * 8u)) & 0xFFu;
    dst_f32[i] = fp8_e4m3fn_to_f32(byte_val) * params.scale;
}
