//! CPU conformance, finite-difference gradcheck, CPU-only dynamic DLL symbol-load tests, shader
//! registry tests, and gated live GPU parity tests (`SOFTMUSH_ALLOW_GPU_TEST=1`).

use softmush_core::{Fp8E4M3, Rng, Tensor};
use softmush_gpu::gpu_autograd::{
    check_embedding_shape, check_matmul_shape, check_rmsnorm_shape, check_same_shape,
};
use softmush_gpu::{
    probe_shader_packs, ActivationKind, AutoBackend, BackendKind, BinaryOpKind, ComputeBackend,
    CpuBackend, CudaBackend, CudaContext, CudaGraph, Device, GpuError, GpuTape, GpuTensor,
    VramPool, VulkanBackend, AVAILABILITY_BIT_CPU, AVAILABILITY_BIT_CUDA, AVAILABILITY_BIT_OPENCL,
    AVAILABILITY_BIT_VULKAN, AVAILABILITY_BIT_WGSL, BACKEND_TARGET_MATRIX, CUDA_REQUIRED_SYMBOLS,
    OPENCL_KERNELS, VULKAN_GLSL_SHADERS, VULKAN_REQUIRED_SYMBOLS, WGSL_SHADERS,
};

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert!(!a.is_empty(), "max_abs_diff received empty slices");
    assert_eq!(a.len(), b.len(), "max_abs_diff length mismatch");
    let mut max_d = 0.0f32;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(
            x.is_finite() && y.is_finite(),
            "max_abs_diff non-finite value at index {i}: a={x}, b={y}"
        );
        let d = (x - y).abs();
        assert!(
            d.is_finite(),
            "max_abs_diff overflow at index {i}: |{x} - {y}| = {d}"
        );
        if d > max_d {
            max_d = d;
        }
    }
    max_d
}

#[test]
fn test_max_abs_diff_rejects_non_finite_and_empty() {
    assert_eq!(max_abs_diff(&[1.0, 2.0], &[1.0, 2.5]), 0.5);
    assert!(std::panic::catch_unwind(|| max_abs_diff(&[], &[])).is_err());
    assert!(std::panic::catch_unwind(|| max_abs_diff(&[f32::NAN, 1.0], &[1.0, 1.0])).is_err());
    assert!(std::panic::catch_unwind(|| max_abs_diff(&[f32::NAN, f32::NAN], &[1.0, 1.0])).is_err());
    assert!(std::panic::catch_unwind(|| max_abs_diff(&[f32::INFINITY], &[f32::INFINITY])).is_err());
    assert!(std::panic::catch_unwind(|| max_abs_diff(&[f32::NEG_INFINITY], &[0.0])).is_err());
}

#[test]
fn cpu_gemm_all_transpose_and_alpha_beta_modes() {
    let cpu = CpuBackend::new();
    let mut rng = Rng::new(42);
    let (m, k, n) = (7, 11, 5);
    let a = rng.randn(&[m, k]).to_vec();
    let b = rng.randn(&[k, n]).to_vec();
    let c0 = rng.randn(&[m, n]).to_vec();

    // Transpose helpers
    let mut a_t = vec![0.0f32; k * m];
    for i in 0..m {
        for kk in 0..k {
            a_t[kk * m + i] = a[i * k + kk];
        }
    }
    let mut b_t = vec![0.0f32; n * k];
    for kk in 0..k {
        for j in 0..n {
            b_t[j * k + kk] = b[kk * n + j];
        }
    }

    let alpha = 1.35f32;
    let beta = -0.45f32;
    let mut expected = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for kk in 0..k {
                acc += (a[i * k + kk] as f64) * (b[kk * n + j] as f64);
            }
            expected[i * n + j] =
                (alpha as f64 * acc + beta as f64 * (c0[i * n + j] as f64)) as f32;
        }
    }

    for (ta, tb, a_in, b_in) in [
        (false, false, a.as_slice(), b.as_slice()),
        (true, false, a_t.as_slice(), b.as_slice()),
        (false, true, a.as_slice(), b_t.as_slice()),
        (true, true, a_t.as_slice(), b_t.as_slice()),
    ] {
        let mut c = c0.clone();
        cpu.gemm_f32(a_in, b_in, &mut c, m, k, n, ta, tb, alpha, beta)
            .unwrap();
        assert!(
            max_abs_diff(&c, &expected) < 1e-5,
            "GEMM mismatch for ta={ta}, tb={tb}"
        );
    }
}

#[test]
fn cpu_softmax_and_log_softmax_conformance() {
    let cpu = CpuBackend::new();
    let mut rng = Rng::new(7);
    let (rows, cols) = (9, 37);
    let x = rng.randn(&[rows, cols]).to_vec();

    let mut probs = vec![0.0f32; rows * cols];
    let mut lprobs = vec![0.0f32; rows * cols];
    cpu.softmax_f32(&x, &mut probs, rows, cols).unwrap();
    cpu.log_softmax_f32(&x, &mut lprobs, rows, cols).unwrap();

    for r in 0..rows {
        let p_row = &probs[r * cols..(r + 1) * cols];
        let lp_row = &lprobs[r * cols..(r + 1) * cols];
        let sum: f32 = p_row.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "row {r} sum={sum}");
        for j in 0..cols {
            assert!((lp_row[j].exp() - p_row[j]).abs() < 1e-5);
        }
    }
}

#[test]
fn cpu_layernorm_and_rmsnorm_conformance() {
    let cpu = CpuBackend::new();
    let mut rng = Rng::new(19);
    let (rows, d) = (6, 23);
    let x = rng.randn(&[rows, d]).to_vec();
    let w = rng.randn(&[d]).to_vec();
    let b = rng.randn(&[d]).to_vec();
    let eps = 1e-5f32;

    let mut ln_out = vec![0.0f32; rows * d];
    cpu.layernorm_f32(&x, None, None, &mut ln_out, rows, d, eps)
        .unwrap();
    for r in 0..rows {
        let row = &ln_out[r * d..(r + 1) * d];
        let mean: f32 = row.iter().sum::<f32>() / (d as f32);
        let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (d as f32);
        assert!(mean.abs() < 1e-5);
        assert!((var - 1.0).abs() < 1e-3);
    }

    let mut ln_aff = vec![0.0f32; rows * d];
    cpu.layernorm_f32(&x, Some(&w), Some(&b), &mut ln_aff, rows, d, eps)
        .unwrap();
    for r in 0..rows {
        for j in 0..d {
            let expected = ln_out[r * d + j] * w[j] + b[j];
            assert!((ln_aff[r * d + j] - expected).abs() < 1e-5);
        }
    }

    let mut rms_out = vec![0.0f32; rows * d];
    cpu.rmsnorm_f32(&x, Some(&w), &mut rms_out, rows, d, eps)
        .unwrap();
    for r in 0..rows {
        let xr = &x[r * d..(r + 1) * d];
        let ms: f64 = xr.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (d as f64);
        let inv = 1.0 / (ms + eps as f64).sqrt();
        for j in 0..d {
            let expected = ((xr[j] as f64) * inv) as f32 * w[j];
            assert!((rms_out[r * d + j] - expected).abs() < 1e-5);
        }
    }
}

#[test]
fn cpu_activations_and_binary_ops_conformance() {
    let cpu = CpuBackend::new();
    let x = [-4.0f32, -1.5, -0.25, 0.0, 0.25, 1.5, 4.0];
    let t = Tensor::from_slice(&x, &[x.len()]);
    let mut out = vec![0.0f32; x.len()];

    for (kind, ref_vec) in [
        (ActivationKind::ReLU, t.relu().to_vec()),
        (ActivationKind::GeluTanh, t.gelu().to_vec()),
        (ActivationKind::SiLU, t.silu().to_vec()),
        (ActivationKind::Sigmoid, t.sigmoid().to_vec()),
        (ActivationKind::Tanh, t.tanh().to_vec()),
    ] {
        cpu.activation_f32(&x, &mut out, kind).unwrap();
        assert!(
            max_abs_diff(&out, &ref_vec) < 1e-6,
            "activation {kind:?} mismatch"
        );
    }

    let a = [1.0f32, -2.5, 3.25, 8.0];
    let b = [0.5f32, 4.0, -1.25, 2.0];
    let mut bout = [0.0f32; 4];

    cpu.binary_op_f32(&a, &b, &mut bout, BinaryOpKind::Add)
        .unwrap();
    assert_eq!(bout, [1.5, 1.5, 2.0, 10.0]);
    cpu.binary_op_f32(&a, &b, &mut bout, BinaryOpKind::Sub)
        .unwrap();
    assert_eq!(bout, [0.5, -6.5, 4.5, 6.0]);
    cpu.binary_op_f32(&a, &b, &mut bout, BinaryOpKind::Mul)
        .unwrap();
    assert_eq!(bout, [0.5, -10.0, -4.0625, 16.0]);
    cpu.binary_op_f32(&a, &b, &mut bout, BinaryOpKind::Div)
        .unwrap();
    assert_eq!(bout, [2.0, -0.625, -2.6, 4.0]);
}

#[test]
fn cpu_fp8_e4m3fn_exact_bit_level_conformance() {
    let cpu = CpuBackend::new();
    let x = [
        -600.0f32,
        -448.0,
        -1.375,
        -0.001953125,
        -0.0,
        0.0,
        0.001953125,
        0.015625,
        1.5,
        448.0,
        999.0,
    ];
    let mut out = vec![0.0f32; x.len()];
    let scale = 0.5f32;
    cpu.fp8_quant_dequant_f32(&x, &mut out, scale).unwrap();
    for (&xv, &ov) in x.iter().zip(out.iter()) {
        let expected = Fp8E4M3::from_f32(xv / scale).to_f32() * scale;
        assert_eq!(ov.to_bits(), expected.to_bits());
    }

    // scale == 0.0 defaults to 1.0
    cpu.fp8_quant_dequant_f32(&x, &mut out, 0.0).unwrap();
    assert_eq!(out[0], -448.0);
    assert_eq!(out[10], 448.0);
}

#[test]
fn shader_registry_and_auto_probe_cpu_only() {
    assert_eq!(WGSL_SHADERS.len(), 4);
    assert_eq!(VULKAN_GLSL_SHADERS.len(), 4);
    assert_eq!(OPENCL_KERNELS.len(), 5);
    assert_eq!(BACKEND_TARGET_MATRIX.len(), 8);

    let pack = probe_shader_packs();
    assert!(pack.root.is_some(), "workspace root should be discovered");
    assert!(
        pack.wgsl_complete(),
        "expected 4/4 WGSL shaders, found {}/{}",
        pack.wgsl_found,
        pack.wgsl_total
    );
    assert!(
        pack.vulkan_glsl_complete(),
        "expected 4/4 Vulkan GLSL shaders, found {}/{}",
        pack.vulkan_glsl_found,
        pack.vulkan_glsl_total
    );
    assert!(
        pack.opencl_complete(),
        "expected 5/5 OpenCL kernels, found {}/{}",
        pack.opencl_kernels_verified,
        pack.opencl_kernels_total
    );

    let avail = AutoBackend::probe_available_libraries();
    let mask = avail.bitmask();
    assert_ne!(mask & AVAILABILITY_BIT_CPU, 0);
    assert_ne!(mask & AVAILABILITY_BIT_WGSL, 0);
    assert_ne!(mask & AVAILABILITY_BIT_OPENCL, 0);

    // Unsupported direct handles return clean error
    assert!(matches!(
        AutoBackend::select(Device::WebGpu(0)),
        Err(GpuError::UnsupportedBackend(BackendKind::WebGpu))
    ));
    assert!(matches!(
        AutoBackend::select(Device::OpenCl(0)),
        Err(GpuError::UnsupportedBackend(BackendKind::OpenCl))
    ));

    // CPU selection & pure-host device_info
    let cpu_handle = AutoBackend::select(Device::Cpu).unwrap();
    assert_eq!(cpu_handle.kind(), BackendKind::Cpu);
    let info = cpu_handle.device_info().unwrap();
    assert_eq!(info.kind, BackendKind::Cpu);
    assert_eq!(info.device_count, 1);
}

#[test]
fn dll_symbol_load_cpu_only() {
    let avail = AutoBackend::probe_available_libraries();

    // CUDA DLL: 39 required symbols (ZERO GPU calls during load)
    if avail.cuda_library_loaded {
        assert_ne!(avail.bitmask() & AVAILABILITY_BIT_CUDA, 0);
        let cuda = CudaBackend::load(0).expect("CUDA DLL should load cleanly");
        assert_eq!(cuda.symbol_count(), CUDA_REQUIRED_SYMBOLS.len());
        assert_eq!(cuda.symbol_count(), 39);
    }

    // Vulkan DLL: 11 symbols (ZERO sm_vk_init / ZERO GPU calls during load)
    if avail.vulkan_library_loaded {
        assert_ne!(avail.bitmask() & AVAILABILITY_BIT_VULKAN, 0);
        let vk = VulkanBackend::load(0).expect("Vulkan DLL should load cleanly");
        assert_eq!(vk.symbol_count(), VULKAN_REQUIRED_SYMBOLS.len());
        assert_eq!(vk.symbol_count(), 11);
        assert!(
            !vk.is_initialized(),
            "VulkanBackend::load must NOT call sm_vk_init"
        );
    }
}

fn verify_backend_against_cpu(gpu: &dyn ComputeBackend, tol_gemm: f32) {
    let cpu = CpuBackend::new();
    let mut rng = Rng::new(999);

    // 1. GEMM
    let (m, k, n) = (16, 24, 12);
    let a = rng.randn(&[m, k]).to_vec();
    let b = rng.randn(&[k, n]).to_vec();
    let mut c_cpu = vec![0.0f32; m * n];
    let mut c_gpu = vec![0.0f32; m * n];
    cpu.gemm_f32(&a, &b, &mut c_cpu, m, k, n, false, false, 1.0, 0.0)
        .unwrap();
    gpu.gemm_f32(&a, &b, &mut c_gpu, m, k, n, false, false, 1.0, 0.0)
        .unwrap();
    assert!(max_abs_diff(&c_cpu, &c_gpu) < tol_gemm);

    // 2 & 3. Softmax & Log-Softmax
    let x = rng.randn(&[8, 33]).to_vec();
    let (mut s_cpu, mut s_gpu) = (vec![0.0f32; x.len()], vec![0.0f32; x.len()]);
    cpu.softmax_f32(&x, &mut s_cpu, 8, 33).unwrap();
    gpu.softmax_f32(&x, &mut s_gpu, 8, 33).unwrap();
    assert!(max_abs_diff(&s_cpu, &s_gpu) < 1e-5);
    cpu.log_softmax_f32(&x, &mut s_cpu, 8, 33).unwrap();
    gpu.log_softmax_f32(&x, &mut s_gpu, 8, 33).unwrap();
    assert!(max_abs_diff(&s_cpu, &s_gpu) < 1e-5);

    // 4 & 5. LayerNorm & RMSNorm
    let w = rng.randn(&[33]).to_vec();
    let bias = rng.randn(&[33]).to_vec();
    cpu.layernorm_f32(&x, Some(&w), Some(&bias), &mut s_cpu, 8, 33, 1e-5)
        .unwrap();
    gpu.layernorm_f32(&x, Some(&w), Some(&bias), &mut s_gpu, 8, 33, 1e-5)
        .unwrap();
    assert!(max_abs_diff(&s_cpu, &s_gpu) < 1e-4);
    cpu.rmsnorm_f32(&x, Some(&w), &mut s_cpu, 8, 33, 1e-5)
        .unwrap();
    gpu.rmsnorm_f32(&x, Some(&w), &mut s_gpu, 8, 33, 1e-5)
        .unwrap();
    assert!(max_abs_diff(&s_cpu, &s_gpu) < 1e-4);

    // 6. Activations
    for kind in [
        ActivationKind::ReLU,
        ActivationKind::GeluTanh,
        ActivationKind::SiLU,
        ActivationKind::Sigmoid,
        ActivationKind::Tanh,
    ] {
        cpu.activation_f32(&x, &mut s_cpu, kind).unwrap();
        gpu.activation_f32(&x, &mut s_gpu, kind).unwrap();
        assert!(max_abs_diff(&s_cpu, &s_gpu) < 1e-5);
    }

    // 7. Binary ops
    let y_bin = rng.randn(&[x.len()]).to_vec();
    for kind in [
        BinaryOpKind::Add,
        BinaryOpKind::Sub,
        BinaryOpKind::Mul,
        BinaryOpKind::Div,
    ] {
        cpu.binary_op_f32(&x, &y_bin, &mut s_cpu, kind).unwrap();
        gpu.binary_op_f32(&x, &y_bin, &mut s_gpu, kind).unwrap();
        assert!(max_abs_diff(&s_cpu, &s_gpu) < 1e-4);
    }

    // 8. FP8 E4M3FN
    cpu.fp8_quant_dequant_f32(&x, &mut s_cpu, 0.25).unwrap();
    gpu.fp8_quant_dequant_f32(&x, &mut s_gpu, 0.25).unwrap();
    assert!(max_abs_diff(&s_cpu, &s_gpu) < 1e-6);
}

#[test]
fn gpu_live_cuda_parity_all_core_ops() {
    if std::env::var("SOFTMUSH_ALLOW_GPU_TEST").as_deref() != Ok("1") {
        return;
    }
    let cuda =
        CudaBackend::load(0).expect("softmush_cuda library must be available for live GPU test");
    let info = cuda.device_info().expect("sm_cuda_device_info");
    assert!(info.device_count >= 1);
    verify_backend_against_cpu(&cuda, 1e-4);
}

#[test]
fn gpu_live_vulkan_parity_all_core_ops() {
    if std::env::var("SOFTMUSH_ALLOW_GPU_TEST").as_deref() != Ok("1") {
        return;
    }
    let vk = VulkanBackend::load(0)
        .expect("softmush_vulkan library must be available for live GPU test");
    let info = vk.device_info().expect("sm_vk_device_info");
    assert!(info.device_count >= 1);
    verify_backend_against_cpu(&vk, 1e-4);
}

#[test]
fn vram_pool_bucket_size_power_of_two_cpu_only() {
    assert_eq!(VramPool::bucket_size_for(0).unwrap(), 0);
    assert_eq!(VramPool::bucket_size_for(1).unwrap(), 256);
    assert_eq!(VramPool::bucket_size_for(256).unwrap(), 256);
    assert_eq!(VramPool::bucket_size_for(257).unwrap(), 512);
    assert_eq!(VramPool::bucket_size_for(1024).unwrap(), 1024);
    assert_eq!(VramPool::bucket_size_for(1025).unwrap(), 2048);
    assert_eq!(VramPool::bucket_size_for(1_000_000).unwrap(), 1_048_576);
}

#[test]
fn gpu_tape_var_id_generation_and_shape_validation_cpu_only() {
    // Shape validation errors across all GpuTape ops (100% CPU-only, no CUDA init).
    assert_eq!(check_matmul_shape(&[4, 8], &[8, 16]).unwrap(), (4, 8, 16));
    assert!(check_matmul_shape(&[4, 8], &[7, 16]).is_err());
    assert!(check_matmul_shape(&[4, 8, 2], &[2, 4]).is_err());
    assert!(check_matmul_shape(&[0, 8], &[8, 4]).is_err());

    assert_eq!(check_same_shape("add", &[2, 8], &[2, 8]).unwrap(), 16);
    assert!(check_same_shape("add", &[2, 8], &[8, 2]).is_err());
    assert!(check_same_shape("sub", &[3, 4], &[3, 5]).is_err());
    assert!(check_same_shape("mul", &[3, 4], &[12]).is_err());

    assert_eq!(check_rmsnorm_shape(&[2, 4, 8], &[8], 1e-5).unwrap(), (8, 8));
    assert!(check_rmsnorm_shape(&[2, 8], &[4], 1e-5).is_err());
    assert!(check_rmsnorm_shape(&[2, 8], &[8], 0.0).is_err());
    assert!(check_rmsnorm_shape(&[2, 8], &[8], f32::NAN).is_err());
    assert!(check_rmsnorm_shape(&[], &[], 1e-5).is_err());

    assert_eq!(check_embedding_shape(&[32, 8], 64, 8, 32, 8).unwrap(), 64);
    assert!(check_embedding_shape(&[32, 8], 32, 8, 32, 8).is_err());
    assert!(check_embedding_shape(&[32, 7], 64, 8, 32, 8).is_err());
}

#[test]
fn gpu_live_cuda_graph_capture_and_replay_parity() {
    if std::env::var("SOFTMUSH_ALLOW_GPU_TEST").as_deref() != Ok("1") {
        return;
    }

    let ctx = CudaContext::create(0).expect("CudaContext::create(0)");
    let (rows, d) = (64usize, 256usize);
    let eps = 1e-5f32;
    let mut rng = Rng::new(808);
    let x_host = rng.randn(&[rows, d]).to_vec();
    let w_host: Vec<f32> = (0..d).map(|i| 0.5 + ((i % 13) as f32) * 0.05).collect();
    let r_host = rng.randn(&[rows, d]).to_vec();

    // Pre-allocate inputs outside capture.
    let x_gpu = GpuTensor::upload_f32(&ctx, &x_host, &[rows, d]).unwrap();
    let w_gpu = GpuTensor::upload_f32(&ctx, &w_host, &[d]).unwrap();
    let r_gpu = GpuTensor::upload_f32(&ctx, &r_host, &[rows, d]).unwrap();

    // Warm up eager execution & pool so capture performs zero mallocs or host syncs.
    let mut eager_tape = GpuTape::new(ctx.clone());
    let ex = eager_tape.input(x_gpu);
    let ew = eager_tape.input(w_gpu);
    let er = eager_tape.input(r_gpu);
    let eh1 = eager_tape.rmsnorm(ex, ew, eps).unwrap();
    let eh2 = eager_tape
        .activation(eh1, ActivationKind::GeluTanh)
        .unwrap();
    let ey = eager_tape.add(eh2, er).unwrap();
    let expected = eager_tape.data(ey).unwrap().download_f32(&ctx).unwrap();

    // Measure eager latency (warmup=5, iters=50).
    let warmup = 5usize;
    let iters = 50usize;
    for _ in 0..warmup {
        let mut t = GpuTape::new(ctx.clone());
        let tx = t.input(GpuTensor::upload_f32(&ctx, &x_host, &[rows, d]).unwrap());
        let tw = t.input(GpuTensor::upload_f32(&ctx, &w_host, &[d]).unwrap());
        let tr = t.input(GpuTensor::upload_f32(&ctx, &r_host, &[rows, d]).unwrap());
        let h1 = t.rmsnorm(tx, tw, eps).unwrap();
        let h2 = t.activation(h1, ActivationKind::GeluTanh).unwrap();
        let _y = t.add(h2, tr).unwrap();
        ctx.sync_compute().unwrap();
    }
    drop(eager_tape);

    // Separate pre-allocated inputs for graph capture/replay (zero host uploads in loop).
    let x_cap = GpuTensor::upload_f32(&ctx, &x_host, &[rows, d]).unwrap();
    let w_cap = GpuTensor::upload_f32(&ctx, &w_host, &[d]).unwrap();
    let r_cap = GpuTensor::upload_f32(&ctx, &r_host, &[rows, d]).unwrap();

    // Prime VramPool buckets with one non-captured pass before graph capture.
    let mut cap_tape = GpuTape::new(ctx.clone());
    let cx0 = cap_tape.input(x_cap);
    let cw0 = cap_tape.input(w_cap);
    let cr0 = cap_tape.input(r_cap);
    let _ = cap_tape.rmsnorm(cx0, cw0, eps).unwrap();
    let _ = cap_tape.activation(cx0, ActivationKind::GeluTanh).unwrap();
    let _ = cap_tape.add(cx0, cr0).unwrap();
    ctx.sync_compute().unwrap();
    drop(cap_tape);

    let x_g = GpuTensor::upload_f32(&ctx, &x_host, &[rows, d]).unwrap();
    let w_g = GpuTensor::upload_f32(&ctx, &w_host, &[d]).unwrap();
    let r_g = GpuTensor::upload_f32(&ctx, &r_host, &[rows, d]).unwrap();
    let mut g_tape = GpuTape::new(ctx.clone());
    let gx = g_tape.input(x_g);
    let gw = g_tape.input(w_g);
    let gr = g_tape.input(r_g);

    let mallocs_before_capture = ctx.pool().malloc_calls();
    let mut out_id = None;
    let graph = CudaGraph::capture(&ctx, || {
        let h1 = g_tape.rmsnorm(gx, gw, eps)?;
        let h2 = g_tape.activation(h1, ActivationKind::GeluTanh)?;
        let y = g_tape.add(h2, gr)?;
        out_id = Some(y);
        Ok(())
    })
    .expect("CudaGraph::capture");
    let capture_mallocs = ctx.pool().malloc_calls() - mallocs_before_capture;
    assert_eq!(capture_mallocs, 0, "capture must perform zero cudaMallocs");
    let out_id = out_id.unwrap();

    // Time eager replay (pre-allocated inputs, no host upload).
    let mut eager_start = std::time::Instant::now();
    for i in 0..(warmup + iters) {
        if i == warmup {
            ctx.sync_compute().unwrap();
            eager_start = std::time::Instant::now();
        }
        let h1 = g_tape.rmsnorm(gx, gw, eps).unwrap();
        let h2 = g_tape.activation(h1, ActivationKind::GeluTanh).unwrap();
        let _y = g_tape.add(h2, gr).unwrap();
        ctx.sync_compute().unwrap();
    }
    let eager_us = eager_start.elapsed().as_secs_f64() * 1e6 / (iters as f64);

    // Time CUDA Graph replay (warmup=5, iters=50).
    let mut graph_start = std::time::Instant::now();
    for i in 0..(warmup + iters) {
        if i == warmup {
            ctx.sync_compute().unwrap();
            graph_start = std::time::Instant::now();
        }
        graph.launch(&ctx).unwrap();
        ctx.sync_compute().unwrap();
    }
    let graph_us = graph_start.elapsed().as_secs_f64() * 1e6 / (iters as f64);

    let got = g_tape.data(out_id).unwrap().download_f32(&ctx).unwrap();
    let diff = max_abs_diff(&got, &expected);
    let ratio = eager_us / graph_us.max(1e-9);
    println!(
        "S08 CudaGraph parity: max_abs_diff={diff:.2e}, eager={eager_us:.2}us, graph={graph_us:.2}us, ratio={ratio:.2}x"
    );
    assert!(
        diff < 1e-6,
        "CudaGraph output mismatch: max_abs_diff={diff}"
    );
}
