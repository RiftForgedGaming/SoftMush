//! Comprehensive verification suite for `softmush-optim`:
//! convergence, exact state memory savings, and checkpoint round-trips.

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use softmush_core::{load_state_dict, save_state_dict_atomic, Rng, Tensor};
use softmush_optim::{
    clip_grad_norm, cosine_lr_scale, AdamW, FactoredRMSOpt, LionOpt, Optimizer, Sgd,
};

fn unique_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time before epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "softmush_optim_{tag}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("failed to create temp dir");
    dir
}

/// Simple 2-layer MLP `(x @ w1 + b1).relu() @ w2 + b2` for regression / classification tests.
struct TinyMlp {
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
}

impl TinyMlp {
    fn new(in_dim: usize, hidden: usize, out_dim: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let s1 = (2.0 / in_dim as f32).sqrt();
        let s2 = (2.0 / hidden as f32).sqrt();
        let w1 = Tensor::param(
            rng.randn(&[in_dim, hidden])
                .to_vec()
                .into_iter()
                .map(|v| v * s1)
                .collect(),
            &[in_dim, hidden],
        );
        let b1 = Tensor::param(vec![0.0; hidden], &[hidden]);
        let w2 = Tensor::param(
            rng.randn(&[hidden, out_dim])
                .to_vec()
                .into_iter()
                .map(|v| v * s2)
                .collect(),
            &[hidden, out_dim],
        );
        let b2 = Tensor::param(vec![0.0; out_dim], &[out_dim]);
        Self { w1, b1, w2, b2 }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        x.matmul(&self.w1)
            .add(&self.b1)
            .relu()
            .matmul(&self.w2)
            .add(&self.b2)
    }

    fn params(&self) -> Vec<Tensor> {
        vec![
            self.w1.clone(),
            self.b1.clone(),
            self.w2.clone(),
            self.b2.clone(),
        ]
    }
}

/// Deterministic 3-class linearly/nonlinearly separable classification dataset `[24, 6] -> 3 classes`.
fn make_classification_data() -> (Tensor, Vec<i64>) {
    let mut rng = Rng::new(2026);
    let centers = [
        [1.5f32, 1.5, -1.0, -1.0, 0.5, -0.5],
        [-1.5, 1.0, 1.5, -0.5, -1.0, 1.0],
        [0.0, -1.5, -0.5, 1.5, 1.5, 0.5],
    ];
    let mut xs = Vec::with_capacity(24 * 6);
    let mut ys = Vec::with_capacity(24);
    for (c, center) in centers.iter().enumerate() {
        for _ in 0..8 {
            let noise = rng.randn(&[6]).to_vec();
            for j in 0..6 {
                xs.push(center[j] + 0.25 * noise[j]);
            }
            ys.push(c as i64);
        }
    }
    (Tensor::from_vec(xs, &[24, 6]), ys)
}

#[test]
fn test_cosine_lr_scale() {
    // Warmup floor & linear ramp
    assert!((cosine_lr_scale(0, 2000, 10000, 0.1) - 1e-3).abs() < 1e-6);
    assert!((cosine_lr_scale(0, 10, 100, 0.1) - 0.1).abs() < 1e-6);
    assert!((cosine_lr_scale(4, 10, 100, 0.1) - 0.5).abs() < 1e-6);
    assert!((cosine_lr_scale(9, 10, 100, 0.1) - 1.0).abs() < 1e-6);

    // Cosine annealing
    assert!((cosine_lr_scale(10, 10, 110, 0.1) - 1.0).abs() < 1e-6);
    assert!((cosine_lr_scale(60, 10, 110, 0.1) - 0.55).abs() < 1e-6);
    assert!((cosine_lr_scale(110, 10, 110, 0.1) - 0.1).abs() < 1e-6);
    assert!((cosine_lr_scale(200, 10, 110, 0.1) - 0.1).abs() < 1e-6);

    // Zero warmup edge case
    assert!((cosine_lr_scale(0, 0, 100, 0.2) - 1.0).abs() < 1e-6);
    assert!((cosine_lr_scale(100, 0, 100, 0.2) - 0.2).abs() < 1e-6);
}

#[test]
fn test_clip_grad_norm_and_dedup() {
    let p1 = Tensor::param(vec![1.0, 2.0], &[2]);
    let p2 = Tensor::param(vec![3.0], &[1]);
    p1.set_grad(Some(Tensor::from_slice(&[3.0, 4.0], &[2])));
    p2.set_grad(Some(Tensor::from_slice(&[12.0], &[1])));

    // Pass p1 twice (simulating weight tying) -> true norm must be sqrt(3^2 + 4^2 + 12^2) = 13.0
    let pre_norm = clip_grad_norm(&[p1.clone(), p2.clone(), p1.clone()], 6.5);
    assert!((pre_norm - 13.0).abs() < 1e-5, "pre_norm={pre_norm}");

    // Post-clip norm should be ~6.5 (slightly below due to +1e-6 denominator)
    let g1 = p1.grad().unwrap().to_vec();
    let g2 = p2.grad().unwrap().to_vec();
    let post_norm = (g1[0] * g1[0] + g1[1] * g1[1] + g2[0] * g2[0]).sqrt();
    assert!((post_norm - 6.5).abs() < 1e-4, "post_norm={post_norm}");

    // When max_norm >= norm, gradients must not be scaled up
    let before = p1.grad().unwrap().to_vec();
    let norm2 = clip_grad_norm(&[p1.clone(), p2.clone()], 10.0);
    assert!((norm2 - 6.5).abs() < 1e-4);
    assert_eq!(p1.grad().unwrap().to_vec(), before);
}

#[test]
fn test_sgd_convergence_and_state_dict() {
    // Plain SGD on quadratic f(x) = sum((x - target)^2)
    let target = Tensor::from_slice(&[3.0, -2.0, 5.0, 1.0], &[4]);
    let x = Tensor::param(vec![0.0; 4], &[4]);
    let mut sgd_plain = Sgd::new(vec![x.clone()], 0.2);
    assert_eq!(sgd_plain.state_bytes(), 0);
    for _ in 0..40 {
        sgd_plain.zero_grad();
        let loss = x.sub(&target).square().sum();
        loss.backward();
        sgd_plain.step();
    }
    let err = x.sub(&target).square().sum().item();
    assert!(err < 1e-6, "plain SGD failed to converge: err={err}");

    // Nesterov SGD on MLP regression + checkpoint round-trip
    let mlp = TinyMlp::new(4, 16, 2, 11);
    let mut rng = Rng::new(77);
    let inp = rng.randn(&[16, 4]);
    let w_true = rng.randn(&[4, 2]);
    let y_true = inp.matmul(&w_true);

    let mut opt = Sgd::with_config(mlp.params(), 0.05, 0.9, true, 1e-4);
    let total_numel: usize = mlp.params().iter().map(|p| p.numel()).sum();
    assert_eq!(opt.state_bytes(), 4 * total_numel);

    let init_loss = mlp.forward(&inp).sub(&y_true).square().mean().item();
    for _ in 0..120 {
        opt.zero_grad();
        let loss = mlp.forward(&inp).sub(&y_true).square().mean();
        loss.backward();
        opt.step();
    }
    let final_loss = mlp.forward(&inp).sub(&y_true).square().mean().item();
    assert!(
        final_loss < init_loss * 0.05,
        "Nesterov SGD did not converge: {init_loss} -> {final_loss}"
    );

    // StateDict .smpt round-trip
    let dir = unique_temp_dir("sgd_ckpt");
    let path = dir.join("sgd.smpt");
    save_state_dict_atomic(&path, &opt.state_dict(), false).unwrap();
    let loaded_sd = load_state_dict(&path).unwrap();

    // Clone weights & verify 1 more step matches bit-for-bit
    let p_clone: Vec<Tensor> = mlp
        .params()
        .iter()
        .map(|p| Tensor::param(p.to_vec(), p.shape()))
        .collect();
    let mut opt_restored = Sgd::with_config(p_clone.clone(), 0.05, 0.9, true, 1e-4);
    opt_restored.load_state_dict(&loaded_sd).unwrap();

    let fake_grads: Vec<Vec<f32>> = mlp
        .params()
        .iter()
        .enumerate()
        .map(|(k, p)| vec![0.01 * (k as f32 + 1.0); p.numel()])
        .collect();
    for (p, g) in mlp.params().iter().zip(fake_grads.iter()) {
        p.set_grad(Some(Tensor::from_vec(g.clone(), p.shape())));
    }
    for (p, g) in p_clone.iter().zip(fake_grads.iter()) {
        p.set_grad(Some(Tensor::from_vec(g.clone(), p.shape())));
    }
    opt.step();
    opt_restored.step();
    for (a, b) in mlp.params().iter().zip(p_clone.iter()) {
        assert_eq!(a.to_vec(), b.to_vec());
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_adamw_exact_step_classification_and_state_dict() {
    // Exact 1-step numerical check against closed-form AdamW equation
    let p = Tensor::param(vec![2.0], &[1]);
    p.set_grad(Some(Tensor::from_slice(&[0.5], &[1])));
    let mut adam = AdamW::with_betas_eps(vec![p.clone()], 0.1, (0.9, 0.999), 1e-8, 0.05);
    assert_eq!(adam.state_bytes(), 8);
    adam.step();
    // Decoupled decay: 2.0 * (1 - 0.1 * 0.05) = 1.99
    // Step 1: m_hat = 0.5, v_hat = 0.25, sqrt(v_hat) = 0.5 -> update = 0.1 * 0.5 / (0.5 + 1e-8)
    let expected = 2.0 * (1.0 - 0.1 * 0.05) - 0.1 * 0.5 / (0.5 + 1e-8);
    assert!(
        (p.item() - expected).abs() < 1e-6,
        "got {}, expected {expected}",
        p.item()
    );
    assert_eq!(adam.step_count(), 1);

    // MLP 3-class classification convergence
    let (xs, ys) = make_classification_data();
    let mlp = TinyMlp::new(6, 24, 3, 42);
    let mut opt = AdamW::new(mlp.params(), 2e-2, 1e-2);
    let total_numel: usize = mlp.params().iter().map(|p| p.numel()).sum();
    assert_eq!(opt.state_bytes(), 8 * total_numel);

    let init_loss = mlp.forward(&xs).cross_entropy(&ys, -100).item();
    for step in 0..80 {
        opt.set_lr_scale(cosine_lr_scale(step, 5, 80, 0.1));
        opt.zero_grad();
        let loss = mlp.forward(&xs).cross_entropy(&ys, -100);
        loss.backward();
        opt.step();
    }
    let logits = mlp.forward(&xs);
    let final_loss = logits.cross_entropy(&ys, -100).item();
    assert!(
        final_loss < 0.05 && final_loss < init_loss * 0.05,
        "AdamW failed to converge: {init_loss} -> {final_loss}"
    );

    // Verify .smpt state_dict round-trip
    let dir = unique_temp_dir("adamw_ckpt");
    let path = dir.join("adamw.smpt");
    save_state_dict_atomic(&path, &opt.state_dict(), false).unwrap();
    let sd = load_state_dict(&path).unwrap();

    let p_clone: Vec<Tensor> = mlp
        .params()
        .iter()
        .map(|p| Tensor::param(p.to_vec(), p.shape()))
        .collect();
    let mut opt2 = AdamW::new(p_clone.clone(), 2e-2, 1e-2);
    opt2.load_state_dict(&sd).unwrap();
    assert_eq!(opt2.step_count(), opt.step_count());

    for (a, b) in mlp.params().iter().zip(p_clone.iter()) {
        let g = Tensor::full(a.shape(), 0.02);
        a.set_grad(Some(g.clone()));
        b.set_grad(Some(g));
    }
    opt.step();
    opt2.step();
    for (a, b) in mlp.params().iter().zip(p_clone.iter()) {
        assert_eq!(a.to_vec(), b.to_vec());
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_lion_and_sparse_lion_convergence() {
    // Dense Lion on 3-class MLP classification
    let (xs, ys) = make_classification_data();
    let mlp = TinyMlp::new(6, 24, 3, 123);
    let mut opt = LionOpt::new(mlp.params(), 1e-2, 1e-2);
    let init_loss = mlp.forward(&xs).cross_entropy(&ys, -100).item();
    for _ in 0..80 {
        opt.zero_grad();
        let loss = mlp.forward(&xs).cross_entropy(&ys, -100);
        loss.backward();
        opt.step();
    }
    let final_loss = mlp.forward(&xs).cross_entropy(&ys, -100).item();
    assert!(
        final_loss < 0.05 && final_loss < init_loss * 0.05,
        "LionOpt failed to converge: {init_loss} -> {final_loss}"
    );

    // Sparse Lion row-mask verification on [40, 32] matrix (min >= 32, keep = 0.5)
    let w = Tensor::param(vec![1.0; 40 * 32], &[40, 32]);
    let mut g_data = vec![0.0f32; 40 * 32];
    for r in 0..40 {
        // Rows 20..40 have high energy, rows 0..20 have tiny energy
        let val = if r >= 20 { 10.0 } else { 0.001 };
        for c in 0..32 {
            g_data[r * 32 + c] = val;
        }
    }
    w.set_grad(Some(Tensor::from_vec(g_data, &[40, 32])));
    let mut sparse_opt = LionOpt::with_config(vec![w.clone()], 0.1, (0.9, 0.99), 0.0, 0.5);
    sparse_opt.step();
    let after = w.to_vec();
    for r in 0..20 {
        assert_eq!(
            after[r * 32],
            1.0,
            "low-energy row {r} should be skipped when wd=0"
        );
    }
    for r in 20..40 {
        assert!(
            (after[r * 32] - 0.9).abs() < 1e-6,
            "high-energy row {r} should step by -lr: got {}",
            after[r * 32]
        );
    }

    // Sparse Lion convergence on a [32, 32] regression problem
    let mut rng = Rng::new(555);
    let x_big = rng.randn(&[32, 32]);
    let w_target = rng.randn(&[32, 32]);
    let y_big = x_big.matmul(&w_target);
    let w_learn = Tensor::param(vec![0.0; 32 * 32], &[32, 32]);
    let mut s_opt = LionOpt::with_config(vec![w_learn.clone()], 0.05, (0.9, 0.99), 0.0, 0.5);
    let l0 = x_big.matmul(&w_learn).sub(&y_big).square().mean().item();
    for _ in 0..120 {
        s_opt.zero_grad();
        let loss = x_big.matmul(&w_learn).sub(&y_big).square().mean();
        loss.backward();
        s_opt.step();
    }
    let l1 = x_big.matmul(&w_learn).sub(&y_big).square().mean().item();
    assert!(
        l1 < l0 * 0.1,
        "Sparse LionOpt did not converge on 32x32 regression: {l0} -> {l1}"
    );
}

#[test]
fn test_factored_rms_convergence_and_rms_clip() {
    let (xs, ys) = make_classification_data();
    let mlp = TinyMlp::new(6, 24, 3, 321);
    let mut opt = FactoredRMSOpt::new(mlp.params(), 2e-2, 1e-2);

    let init_loss = mlp.forward(&xs).cross_entropy(&ys, -100).item();
    for _ in 0..100 {
        opt.zero_grad();
        let loss = mlp.forward(&xs).cross_entropy(&ys, -100);
        loss.backward();
        opt.step();
    }
    let final_loss = mlp.forward(&xs).cross_entropy(&ys, -100).item();
    assert!(
        final_loss < 0.1 && final_loss < init_loss * 0.1,
        "FactoredRMSOpt failed to converge: {init_loss} -> {final_loss}"
    );

    // RMS clipping guard: huge spike gradient must NOT move parameter by more than O(lr)
    let p = Tensor::param(vec![0.0; 16], &[4, 4]);
    let mut clip_opt = FactoredRMSOpt::new(vec![p.clone()], 0.01, 0.0);
    p.set_grad(Some(Tensor::full(&[4, 4], 1e6)));
    clip_opt.step();
    let rms_step = (p.to_vec().iter().map(|v| v * v).sum::<f32>() / 16.0).sqrt();
    assert!(
        rms_step <= 0.01 + 1e-6,
        "RMS clip failed to bound step: rms_step={rms_step}"
    );

    // StateDict .smpt round-trip
    let dir = unique_temp_dir("factored_ckpt");
    let path = dir.join("factored.smpt");
    save_state_dict_atomic(&path, &opt.state_dict(), false).unwrap();
    let sd = load_state_dict(&path).unwrap();
    let p_clone: Vec<Tensor> = mlp
        .params()
        .iter()
        .map(|t| Tensor::param(t.to_vec(), t.shape()))
        .collect();
    let mut opt2 = FactoredRMSOpt::new(p_clone.clone(), 2e-2, 1e-2);
    opt2.load_state_dict(&sd).unwrap();
    for (a, b) in mlp.params().iter().zip(p_clone.iter()) {
        let g = Tensor::full(a.shape(), 0.04);
        a.set_grad(Some(g.clone()));
        b.set_grad(Some(g));
    }
    opt.step();
    opt2.step();
    for (a, b) in mlp.params().iter().zip(p_clone.iter()) {
        assert_eq!(a.to_vec(), b.to_vec());
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_exact_optimizer_state_memory_savings() {
    // Realistic multi-layer 2D LM backbone (d=128, L=4, V=256, ctx=64, tied head=tok)
    let d = 128usize;
    let tok = Tensor::param(vec![0.0; 256 * d], &[256, d]);
    let pos = Tensor::param(vec![0.0; 64 * d], &[64, d]);
    let ln_f = Tensor::param(vec![1.0; d], &[d]);

    let mut named: Vec<(String, Tensor)> = vec![
        ("tok.weight".to_string(), tok.clone()),
        ("pos.weight".to_string(), pos),
        ("ln_f.weight".to_string(), ln_f),
        ("head.weight".to_string(), tok), // weight-tied!
    ];
    for l in 0..4 {
        named.push((
            format!("blocks.{l}.ln1.weight"),
            Tensor::param(vec![1.0; d], &[d]),
        ));
        named.push((
            format!("blocks.{l}.mixer.proj_vg.weight"),
            Tensor::param(vec![0.0; (2 * d) * d], &[2 * d, d]),
        ));
        named.push((
            format!("blocks.{l}.mixer.proj_o.weight"),
            Tensor::param(vec![0.0; d * d], &[d, d]),
        ));
        named.push((
            format!("blocks.{l}.ln2.weight"),
            Tensor::param(vec![1.0; d], &[d]),
        ));
        named.push((
            format!("blocks.{l}.mlp.0.weight"),
            Tensor::param(vec![0.0; (4 * d) * d], &[4 * d, d]),
        ));
        named.push((
            format!("blocks.{l}.mlp.2.weight"),
            Tensor::param(vec![0.0; d * (4 * d)], &[d, 4 * d]),
        ));
    }

    let flat_params: Vec<Tensor> = named.iter().map(|(_, p)| p.clone()).collect();
    let adamw = AdamW::new(flat_params.clone(), 1e-3, 0.01);
    let lion = LionOpt::new(flat_params.clone(), 2.5e-4, 0.05);
    let factored = FactoredRMSOpt::new(flat_params, 2e-3, 0.01);

    let ab = adamw.state_bytes();
    let lb = lion.state_bytes();
    let fb = factored.state_bytes();

    assert!(ab > 0);
    assert_eq!(
        lb * 2,
        ab,
        "LionOpt must be exactly 50% of AdamW: {lb} vs {ab}"
    );
    assert!(
        (fb as f64) / (ab as f64) < 0.05,
        "FactoredRMSOpt must be < 5% of AdamW: {fb}/{ab} = {:.2}%",
        100.0 * fb as f64 / ab as f64
    );
}
