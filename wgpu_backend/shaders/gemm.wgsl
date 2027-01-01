// SoftMush WGSL Compute Shader: Tiled 16x16 SGEMM
// Computes C = alpha * op(A) * op(B) + beta * C
//   op(A): [M, K] (trans_a == 0: A is [M, K]; trans_a != 0: A is [K, M])
//   op(B): [K, N] (trans_b == 0: B is [K, N]; trans_b != 0: B is [N, K])
//   C    : [M, N] row-major

struct GemmParams {
    m: u32,
    n: u32,
    k: u32,
    trans_a: u32,
    trans_b: u32,
    alpha: f32,
    beta: f32,
    pad0: u32,
}

@group(0) @binding(0) var<uniform> params: GemmParams;
@group(0) @binding(1) var<storage, read> mat_a: array<f32>;
@group(0) @binding(2) var<storage, read> mat_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> mat_c: array<f32>;

const TILE: u32 = 16u;

var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn gemm_f32(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let tx = local_id.x;
    let ty = local_id.y;
    let row = wg_id.y * TILE + ty;
    let col = wg_id.x * TILE + tx;

    var acc: f32 = 0.0;
    let num_tiles = (params.k + TILE - 1u) / TILE;

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let a_col = t * TILE + tx;
        var a_val: f32 = 0.0;
        if (row < params.m && a_col < params.k) {
            if (params.trans_a == 0u) {
                a_val = mat_a[row * params.k + a_col];
            } else {
                a_val = mat_a[a_col * params.m + row];
            }
        }
        tile_a[ty * TILE + tx] = a_val;

        let b_row = t * TILE + ty;
        var b_val: f32 = 0.0;
        if (b_row < params.k && col < params.n) {
            if (params.trans_b == 0u) {
                b_val = mat_b[b_row * params.n + col];
            } else {
                b_val = mat_b[col * params.k + b_row];
            }
        }
        tile_b[ty * TILE + tx] = b_val;

        workgroupBarrier();

        for (var kk: u32 = 0u; kk < TILE; kk = kk + 1u) {
            acc = fma(tile_a[ty * TILE + kk], tile_b[kk * TILE + tx], acc);
        }

        workgroupBarrier();
    }

    if (row < params.m && col < params.n) {
        let c_idx = row * params.n + col;
        if (params.beta == 0.0) {
            mat_c[c_idx] = params.alpha * acc;
        } else {
            mat_c[c_idx] = fma(params.alpha, acc, params.beta * mat_c[c_idx]);
        }
    }
}
