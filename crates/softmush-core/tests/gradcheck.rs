#![allow(clippy::cloned_ref_to_slice_refs, clippy::needless_range_loop)]

use std::env;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use softmush_core::{
    checkpoint, embedding, is_grad_enabled, load_state_dict, no_grad, save_state_dict_atomic,
    with_grad_enabled, Bf16, Bf16Vec, Rng, StateDict, Tensor,
};

fn assert_send_sync<T: Send + Sync>() {}

/// Central finite-difference gradcheck for a scalar-output function `f(&[Tensor]) -> Tensor`.
///
/// Compares analytical gradients from `.backward()` against `(f(x + h) - f(x - h)) / (2h)` for
/// every element of every input tensor that has `requires_grad() == true`.
fn gradcheck<F>(name: &str, inputs: &[Tensor], h: f32, atol: f32, rtol: f32, f: F)
where
    F: Fn(&[Tensor]) -> Tensor,
{
    for t in inputs {
        t.zero_grad();
    }
    let out = f(inputs);
    assert_eq!(
        out.numel(),
        1,
        "{name}: gradcheck function must return scalar"
    );
    out.backward();

    let analytical: Vec<Option<Vec<f32>>> = inputs
        .iter()
        .map(|t| t.grad().map(|g| g.to_vec()))
        .collect();

    for (ti, inp) in inputs.iter().enumerate() {
        if !inp.requires_grad() {
            assert!(
                analytical[ti].is_none(),
                "{name}: non-grad input {ti} unexpectedly received grad"
            );
            continue;
        }
        let ana = analytical[ti]
            .as_ref()
            .unwrap_or_else(|| panic!("{name}: input {ti} did not receive gradient"));
        let orig = inp.to_vec();
        assert_eq!(ana.len(), orig.len());

        for idx in 0..orig.len() {
            let mut plus = orig.clone();
            plus[idx] += h;
            let mut minus = orig.clone();
            minus[idx] -= h;

            let fp = no_grad(|| {
                inp.copy_from_slice_no_grad(&plus);
                f(inputs).item()
            });
            let fm = no_grad(|| {
                inp.copy_from_slice_no_grad(&minus);
                f(inputs).item()
            });
            inp.copy_from_slice_no_grad(&orig);

            let num = (fp - fm) / (2.0 * h);
            let diff = (ana[idx] - num).abs();
            let tol = atol + rtol * num.abs().max(ana[idx].abs());
            assert!(
                diff <= tol,
                "{name}: grad mismatch at input {ti} elem {idx}: analytical={} numerical={} diff={diff} tol={tol}",
                ana[idx],
                num
            );
        }
    }
}

/// Helper that projects any tensor `y` to a deterministic weighted scalar `sum(y * w)` so
/// non-scalar ops are tested with non-uniform upstream gradients.
fn weighted_sum(y: &Tensor, rng_seed: u64) -> Tensor {
    let mut rng = Rng::new(rng_seed);
    let w = rng.uniform(y.shape(), -1.3, 1.3);
    y.mul(&w).sum()
}

#[test]
fn tensor_is_send_sync_and_creation_ops() {
    assert_send_sync::<Tensor>();

    let z = Tensor::zeros(&[2, 3]);
    assert_eq!(z.shape(), &[2, 3]);
    assert_eq!(z.ndim(), 2);
    assert_eq!(z.numel(), 6);
    assert_eq!(z.to_vec(), vec![0.0; 6]);

    let o = Tensor::ones(&[2, 2]);
    assert_eq!(o.to_vec(), vec![1.0; 4]);
    assert_eq!(o.zeros_like().to_vec(), vec![0.0; 4]);
    assert_eq!(z.ones_like().to_vec(), vec![1.0; 6]);

    let f = Tensor::full(&[3], 4.5);
    assert_eq!(f.to_vec(), vec![4.5; 3]);

    let sc = Tensor::scalar(7.25);
    assert_eq!(sc.shape(), &[] as &[usize]);
    assert_eq!(sc.item(), 7.25);

    let ar = Tensor::arange(1.0, 5.0, 1.0);
    assert_eq!(ar.to_vec(), vec![1.0, 2.0, 3.0, 4.0]);

    let ls = Tensor::linspace(0.0, 1.0, 5);
    assert_eq!(ls.to_vec(), vec![0.0, 0.25, 0.5, 0.75, 1.0]);

    let eye = Tensor::eye(3);
    assert_eq!(
        eye.to_vec(),
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    );

    let p = Tensor::param(vec![1.0, 2.0], &[2]);
    assert!(p.requires_grad());
    p.update_data_no_grad(|d| {
        for v in d.iter_mut() {
            *v *= 3.0;
        }
    });
    assert_eq!(p.to_vec(), vec![3.0, 6.0]);
    let detached = p.clone_detached();
    assert!(!detached.requires_grad());
    assert_eq!(detached.to_vec(), vec![3.0, 6.0]);
}

#[test]
fn rng_determinism_and_distributions() {
    let mut r1 = Rng::new(42);
    let mut r2 = Rng::new(42);
    for _ in 0..32 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }
    let t1 = Tensor::randn(&[64], &mut r1);
    let t2 = Tensor::randn(&[64], &mut r2);
    assert_eq!(t1.to_vec(), t2.to_vec());

    let u = Tensor::rand(&[1000], &mut r1).to_vec();
    assert!(u.iter().all(|&v| (0.0..1.0).contains(&v)));

    let perm = r1.randperm(16);
    let mut sorted = perm.clone();
    sorted.sort();
    assert_eq!(sorted, (0..16).collect::<Vec<_>>());

    for _ in 0..100 {
        let v = r1.randint(-5, 7);
        assert!((-5..7).contains(&v));
    }
}

#[test]
fn bf16_exact_rne_rounding_and_vec() {
    // Exact zeros and infinities
    assert_eq!(Bf16::from_f32(0.0).to_bits(), 0x0000);
    assert_eq!(Bf16::from_f32(-0.0).to_bits(), 0x8000);
    assert_eq!(Bf16::from_f32(f32::INFINITY).to_bits(), 0x7F80);
    assert_eq!(Bf16::from_f32(f32::NEG_INFINITY).to_bits(), 0xFF80);
    assert!(Bf16::from_f32(f32::NAN).to_f32().is_nan());

    // Exact halfway ties: round to even!
    // 0x3F80_8000 has even top LSB (0x3F80) -> stays 0x3F80
    assert_eq!(
        Bf16::from_f32(f32::from_bits(0x3F80_8000)).to_bits(),
        0x3F80
    );
    // 0x3F81_8000 has odd top LSB (0x3F81) -> rounds up to 0x3F82
    assert_eq!(
        Bf16::from_f32(f32::from_bits(0x3F81_8000)).to_bits(),
        0x3F82
    );
    // Just above halfway with even LSB -> rounds up to 0x3F81
    assert_eq!(
        Bf16::from_f32(f32::from_bits(0x3F80_8001)).to_bits(),
        0x3F81
    );
    // Overflow to +inf
    assert_eq!(Bf16::from_f32(f32::MAX).to_bits(), 0x7F80);

    // Bf16Vec operations
    let vals = [1.0f32, -2.5, 0.125, 16.0];
    let mut bv = Bf16Vec::from_f32_slice(&vals);
    assert_eq!(bv.len(), 4);
    assert_eq!(bv.nbytes(), 8);
    assert_eq!(bv.to_f32_vec(), vals.to_vec());

    let vals2 = [3.0f32, 0.5, -4.0, 0.0];
    bv.copy_from_f32(&vals2);
    assert_eq!(bv.to_f32_vec(), vals2.to_vec());
}

#[test]
fn gradcheck_shape_and_indexing_ops() {
    let mut rng = Rng::new(101);
    let x = rng.uniform(&[2, 3, 4], -1.5, 1.5).with_requires_grad(true);

    gradcheck("reshape", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].reshape(&[4, 6]), 1)
    });
    gradcheck("transpose", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].transpose(0, 2), 2)
    });
    gradcheck("permute", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].permute(&[2, 0, 1]), 3)
    });
    let m2d = rng.uniform(&[3, 4], -1.0, 1.0).with_requires_grad(true);
    gradcheck("t", &[m2d.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].t(), 4)
    });
    gradcheck("unsqueeze_squeeze", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].unsqueeze(1).squeeze(1), 5)
    });
    let small = rng.uniform(&[1, 3, 1], -1.0, 1.0).with_requires_grad(true);
    gradcheck("expand", &[small], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].expand(&[2, 3, 4]), 6)
    });
    gradcheck("narrow", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].narrow(2, 1, 2), 7)
    });

    let a = rng.uniform(&[2, 2, 3], -1.0, 1.0).with_requires_grad(true);
    let b = rng.uniform(&[2, 1, 3], -1.0, 1.0).with_requires_grad(true);
    gradcheck("cat", &[a.clone(), b.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&Tensor::cat(&[&xs[0], &xs[1]], 1), 8)
    });

    let s1 = rng.uniform(&[2, 3], -1.0, 1.0).with_requires_grad(true);
    let s2 = rng.uniform(&[2, 3], -1.0, 1.0).with_requires_grad(true);
    gradcheck("stack", &[s1, s2], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&Tensor::stack(&[&xs[0], &xs[1]], 1), 9)
    });

    gradcheck("chunk", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        let parts = xs[0].chunk(2, 2);
        weighted_sum(&parts[0].add(&parts[1].mul_scalar(2.0)), 10)
    });

    gradcheck("pad_dim", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].pad_dim(2, 2, 1, -0.5), 11)
    });

    let g_indices = vec![3, 0, 2, 2, 1, 0, 3, 1, 0, 1, 2, 3];
    gradcheck("gather", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].gather(2, &g_indices, &[2, 3, 2]), 12)
    });

    gradcheck("index_select", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].index_select(1, &[2, 0, 2]), 13)
    });

    // Broadcasted mask [1, 3, 4] -> [2, 3, 4]
    let mask = vec![
        true, false, true, false, false, true, false, true, true, true, false, false,
    ];
    gradcheck("masked_fill", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].masked_fill(&mask, &[1, 3, 4], -10.0), 14)
    });

    let y = rng.uniform(&[2, 1, 4], -1.0, 1.0).with_requires_grad(true);
    gradcheck("where_cond", &[x.clone(), y], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].where_cond(&mask, &[1, 3, 4], &xs[1]), 15)
    });

    // Well-separated values for topk so finite-diff step doesn't cross ties
    let tk_data: Vec<f32> = (0..12).map(|i| (i as f32) * 0.43 - 2.5).collect();
    let tk_x = Tensor::from_vec_leaf(tk_data, &[3, 4]);
    gradcheck("topk_largest", &[tk_x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        let (vals, _idx) = xs[0].topk(1, 2, true);
        weighted_sum(&vals, 16)
    });
    gradcheck("topk_smallest", &[tk_x], 1e-3, 1e-3, 1e-3, |xs| {
        let (vals, _idx) = xs[0].topk(1, 2, false);
        weighted_sum(&vals, 17)
    });
}

#[test]
fn gradcheck_elementwise_and_broadcasting() {
    let mut rng = Rng::new(202);
    let a = rng.uniform(&[2, 1, 4], 0.5, 2.5).with_requires_grad(true);
    let b = rng.uniform(&[1, 3, 4], 0.5, 2.5).with_requires_grad(true);

    gradcheck(
        "add_broadcast",
        &[a.clone(), b.clone()],
        1e-3,
        1e-3,
        1e-3,
        |xs| weighted_sum(&(&xs[0] + &xs[1]), 20),
    );
    gradcheck(
        "sub_broadcast",
        &[a.clone(), b.clone()],
        1e-3,
        1e-3,
        1e-3,
        |xs| weighted_sum(&(&xs[0] - &xs[1]), 21),
    );
    gradcheck(
        "mul_broadcast",
        &[a.clone(), b.clone()],
        1e-3,
        1e-3,
        1e-3,
        |xs| weighted_sum(&(&xs[0] * &xs[1]), 22),
    );
    gradcheck(
        "div_broadcast",
        &[a.clone(), b.clone()],
        1e-3,
        2e-3,
        2e-3,
        |xs| weighted_sum(&(&xs[0] / &xs[1]), 23),
    );

    // Unary ops (avoid non-differentiable kinks at 0)
    let x = Tensor::from_vec_leaf(vec![-1.7, -0.6, 0.4, 1.3, 2.1, -0.9], &[2, 3]);
    let xp = Tensor::from_vec_leaf(vec![0.4, 0.9, 1.5, 2.2, 3.1, 0.7], &[2, 3]);

    gradcheck("neg", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&(-&xs[0]), 24)
    });
    gradcheck("abs", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].abs(), 25)
    });
    gradcheck("powf", &[xp.clone()], 1e-3, 2e-3, 2e-3, |xs| {
        weighted_sum(&xs[0].powf(2.3), 26)
    });
    gradcheck("square", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].square(), 27)
    });
    gradcheck("sqrt", &[xp.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].sqrt(), 28)
    });
    gradcheck("rsqrt", &[xp.clone()], 1e-3, 2e-3, 2e-3, |xs| {
        weighted_sum(&xs[0].rsqrt(), 29)
    });
    gradcheck("exp", &[x.clone()], 1e-3, 2e-3, 2e-3, |xs| {
        weighted_sum(&xs[0].exp(), 30)
    });
    gradcheck("ln", &[xp.clone()], 1e-3, 2e-3, 2e-3, |xs| {
        weighted_sum(&xs[0].ln(), 31)
    });
    gradcheck("log1p", &[xp.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].log1p(), 32)
    });
    gradcheck("clamp", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].clamp(-1.0, 1.5), 33)
    });
    gradcheck("clamp_min", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].clamp_min(-0.8), 34)
    });
    gradcheck("clamp_max", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].clamp_max(1.0), 35)
    });
    gradcheck("scalar_ops", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(
            &xs[0]
                .add_scalar(1.5)
                .sub_scalar(0.3)
                .mul_scalar(2.2)
                .div_scalar(1.7),
            36,
        )
    });

    // floor & sign have zero grad
    x.zero_grad();
    x.floor().sum().backward();
    assert_eq!(x.grad().unwrap().to_vec(), vec![0.0; 6]);
    x.zero_grad();
    x.sign().sum().backward();
    assert_eq!(x.grad().unwrap().to_vec(), vec![0.0; 6]);
}

#[test]
fn gradcheck_activations() {
    let x = Tensor::from_vec_leaf(
        vec![
            -1.8, -0.7, -0.25, 0.35, 0.9, 1.6, -1.1, 0.5, 2.0, -0.4, 1.2, -2.1,
        ],
        &[2, 2, 3],
    );

    gradcheck("relu", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].relu(), 40)
    });
    gradcheck("gelu", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].gelu(), 41)
    });
    gradcheck("silu", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].silu(), 42)
    });
    gradcheck("sigmoid", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].sigmoid(), 43)
    });
    gradcheck("log_sigmoid", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].log_sigmoid(), 44)
    });
    gradcheck("tanh", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].tanh(), 45)
    });
    gradcheck("softmax_last", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].softmax(2), 46)
    });
    gradcheck("softmax_mid", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].softmax(1), 47)
    });
    gradcheck("log_softmax_last", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].log_softmax(2), 48)
    });
    gradcheck("log_softmax_mid", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].log_softmax(1), 49)
    });

    // Extreme values stability for log_sigmoid
    let ext = Tensor::from_vec_leaf(vec![-80.0, 0.0, 80.0], &[3]);
    let ls = ext.log_sigmoid();
    let lsv = ls.to_vec();
    assert!((lsv[0] - (-80.0)).abs() < 1e-4);
    assert!((lsv[1] - (-std::f32::consts::LN_2)).abs() < 1e-6);
    assert!(lsv[2].abs() < 1e-6);
    ls.sum().backward();
    let g = ext.grad().unwrap().to_vec();
    assert!(g.iter().all(|v| v.is_finite()));
    assert!((g[0] - 1.0).abs() < 1e-6);
    assert!((g[1] - 0.5).abs() < 1e-6);
    assert!(g[2].abs() < 1e-6);
}

#[test]
fn gradcheck_reductions() {
    // Distinct values so max_dim / min_dim have unique extrema
    let data: Vec<f32> = (0..12)
        .map(|i| ((i * 7 % 12) as f32) * 0.31 - 1.7)
        .collect();
    let x = Tensor::from_vec_leaf(data, &[2, 2, 3]);

    gradcheck("sum", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| xs[0].sum());
    gradcheck("sum_dim", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].sum_dim(1, false), 50)
    });
    gradcheck("sum_dim_keep", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].sum_dim(2, true), 51)
    });
    gradcheck("mean", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| xs[0].mean());
    gradcheck("mean_dim", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].mean_dim(2, false), 52)
    });
    gradcheck("max_dim", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].max_dim(2, false), 53)
    });
    gradcheck("min_dim", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].min_dim(1, true), 54)
    });
    gradcheck("var_dim_biased", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].var_dim(2, false, false), 55)
    });
    gradcheck("var_dim_unbiased", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].var_dim(2, true, true), 56)
    });
    gradcheck("logsumexp_last", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].logsumexp(2, false), 57)
    });
    gradcheck("logsumexp_mid", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].logsumexp(1, true), 58)
    });
    gradcheck("norm", &[x.clone()], 1e-3, 1e-3, 1e-3, |xs| xs[0].norm());

    let am = Tensor::from_slice(&[1.0, 5.0, 2.0, 9.0, 3.0, 4.0], &[2, 3]).argmax_dim(1);
    assert_eq!(am, vec![1, 0]);
}

#[test]
fn gradcheck_matmul_2d_3d_and_nd_broadcast() {
    let mut rng = Rng::new(303);

    // 2D mm
    let a2 = rng.uniform(&[3, 4], -1.0, 1.0).with_requires_grad(true);
    let b2 = rng.uniform(&[4, 2], -1.0, 1.0).with_requires_grad(true);
    gradcheck("mm_2d", &[a2, b2], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].mm(&xs[1]), 60)
    });

    // 3D bmm
    let a3 = rng.uniform(&[2, 3, 4], -1.0, 1.0).with_requires_grad(true);
    let b3 = rng.uniform(&[2, 4, 2], -1.0, 1.0).with_requires_grad(true);
    gradcheck("bmm_3d", &[a3, b3], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&xs[0].bmm(&xs[1]), 61)
    });

    // 5D broadcast: (H, 1, C, C) @ (B, H, N, C, hd) -> (B, H, N, C, hd)
    let decay = rng
        .uniform(&[2, 1, 3, 3], -0.8, 0.8)
        .with_requires_grad(true);
    let chunks = rng
        .uniform(&[2, 2, 2, 3, 2], -0.8, 0.8)
        .with_requires_grad(true);
    let out = decay.matmul(&chunks);
    assert_eq!(out.shape(), &[2, 2, 2, 3, 2]);
    gradcheck(
        "matmul_5d_broadcast",
        &[decay, chunks],
        1e-3,
        2e-3,
        2e-3,
        |xs| weighted_sum(&xs[0].matmul(&xs[1]), 62),
    );

    // 1D matmul cases
    let v1 = rng.uniform(&[4], -1.0, 1.0).with_requires_grad(true);
    let v2 = rng.uniform(&[4], -1.0, 1.0).with_requires_grad(true);
    gradcheck("matmul_1d_dot", &[v1, v2], 1e-3, 1e-3, 1e-3, |xs| {
        xs[0].matmul(&xs[1])
    });
}

#[test]
fn gradcheck_neural_ops_conv1d_embedding_norms() {
    let mut rng = Rng::new(404);

    // Standard conv1d with stride=2, padding=1
    let x = rng.uniform(&[2, 3, 7], -1.0, 1.0).with_requires_grad(true);
    let w = rng.uniform(&[4, 3, 3], -0.8, 0.8).with_requires_grad(true);
    let b = rng.uniform(&[4], -0.5, 0.5).with_requires_grad(true);
    gradcheck(
        "conv1d_standard",
        &[x.clone(), w, b],
        1e-3,
        2e-3,
        2e-3,
        |xs| weighted_sum(&xs[0].conv1d(&xs[1], Some(&xs[2]), 2, 1, 1, 1), 70),
    );

    // Depthwise dilated causal conv1d (groups = C_in, dilation = 2)
    let w_dw = rng.uniform(&[3, 1, 3], -0.8, 0.8).with_requires_grad(true);
    let b_dw = rng.uniform(&[3], -0.5, 0.5).with_requires_grad(true);
    gradcheck(
        "conv1d_depthwise_dilated",
        &[x, w_dw, b_dw],
        1e-3,
        2e-3,
        2e-3,
        |xs| weighted_sum(&xs[0].conv1d(&xs[1], Some(&xs[2]), 1, 2, 2, 3), 71),
    );

    // Embedding with duplicate indices (verifies scatter_add!)
    let emb_w = rng.uniform(&[5, 4], -1.0, 1.0).with_requires_grad(true);
    let idx = vec![2, 0, 2, 4, 1, 2];
    gradcheck("embedding", &[emb_w], 1e-3, 1e-3, 1e-3, |xs| {
        weighted_sum(&embedding(&idx, &[2, 3], &xs[0]), 72)
    });

    // LayerNorm (with & without affine)
    let ln_x = rng.uniform(&[2, 3, 4], -1.5, 1.5).with_requires_grad(true);
    let ln_w = rng.uniform(&[4], 0.5, 1.5).with_requires_grad(true);
    let ln_b = rng.uniform(&[4], -0.5, 0.5).with_requires_grad(true);
    gradcheck(
        "layer_norm_affine",
        &[ln_x.clone(), ln_w, ln_b],
        1e-3,
        2e-3,
        2e-3,
        |xs| weighted_sum(&xs[0].layer_norm(Some(&xs[1]), Some(&xs[2]), 1e-5), 73),
    );
    gradcheck(
        "layer_norm_plain",
        &[ln_x.clone()],
        1e-3,
        2e-3,
        2e-3,
        |xs| weighted_sum(&xs[0].layer_norm(None, None, 1e-5), 74),
    );

    // RMSNorm (with & without weight)
    let rms_w = rng.uniform(&[4], 0.5, 1.5).with_requires_grad(true);
    gradcheck(
        "rms_norm_weighted",
        &[ln_x.clone(), rms_w],
        1e-3,
        2e-3,
        2e-3,
        |xs| weighted_sum(&xs[0].rms_norm(Some(&xs[1]), 1e-5), 75),
    );
    gradcheck("rms_norm_plain", &[ln_x], 1e-3, 2e-3, 2e-3, |xs| {
        weighted_sum(&xs[0].rms_norm(None, 1e-5), 76)
    });
}

#[test]
fn gradcheck_losses() {
    let mut rng = Rng::new(505);

    // MSE loss
    let pred = rng.uniform(&[2, 4], -1.5, 1.5).with_requires_grad(true);
    let targ = rng.uniform(&[2, 4], -1.5, 1.5).with_requires_grad(true);
    gradcheck("mse_loss", &[pred, targ], 1e-3, 1e-3, 1e-3, |xs| {
        xs[0].mse_loss(&xs[1])
    });

    // Cross-entropy and per-token cross-entropy with ignore_index
    let logits = rng.uniform(&[2, 3, 5], -2.0, 2.0).with_requires_grad(true);
    let targets = vec![1i64, -100, 4, 0, 2, -100];
    gradcheck("cross_entropy", &[logits.clone()], 1e-3, 1e-3, 1e-3, |xs| {
        xs[0].cross_entropy(&targets, -100)
    });
    gradcheck(
        "cross_entropy_per_token",
        &[logits],
        1e-3,
        1e-3,
        1e-3,
        |xs| {
            let pt = xs[0].cross_entropy_per_token(&targets, -100);
            assert_eq!(pt.shape(), &[6]);
            assert_eq!(pt.to_vec()[1], 0.0);
            assert_eq!(pt.to_vec()[5], 0.0);
            weighted_sum(&pt, 80)
        },
    );

    // Cosine similarity
    let c1 = rng.uniform(&[2, 3, 4], -1.5, 1.5).with_requires_grad(true);
    let c2 = rng.uniform(&[2, 3, 4], -1.5, 1.5).with_requires_grad(true);
    gradcheck("cosine_similarity", &[c1, c2], 1e-3, 2e-3, 2e-3, |xs| {
        weighted_sum(&xs[0].cosine_similarity(&xs[1], 1, 1e-8), 81)
    });
    // Zero-vector safety for cosine_similarity
    let z1 = Tensor::zeros(&[2, 4]).with_requires_grad(true);
    let z2 = Tensor::ones(&[2, 4]).with_requires_grad(true);
    let cs = z1.cosine_similarity(&z2, 1, 1e-8);
    assert_eq!(cs.to_vec(), vec![0.0, 0.0]);
    cs.sum().backward();
    assert!(z1.grad().unwrap().to_vec().iter().all(|v| v.is_finite()));
    assert!(z2.grad().unwrap().to_vec().iter().all(|v| v.is_finite()));
}

#[test]
fn shared_weight_accumulation_no_grad_and_checkpoint() {
    let mut rng = Rng::new(606);

    // 1. Shared-weight DAG + repeated backward accumulation
    let w = rng.uniform(&[3, 3], -1.0, 1.0).with_requires_grad(true);
    let x = rng.uniform(&[2, 3], -1.0, 1.0).with_requires_grad(true);

    // Weight-tied style: h = (x @ w).relu(); y = h @ w.t()
    gradcheck(
        "shared_weight_dag",
        &[x.clone(), w.clone()],
        1e-3,
        2e-3,
        2e-3,
        |xs| {
            let h = xs[0].mm(&xs[1]).silu();
            let y = h.mm(&xs[1].t());
            weighted_sum(&y, 90)
        },
    );

    // Repeated backward accumulates; zero_grad resets
    w.zero_grad();
    x.zero_grad();
    let l1 = x.mm(&w).sum();
    l1.backward();
    let g1 = w.grad().unwrap().to_vec();
    let l2 = x.mm(&w).sum();
    l2.backward();
    let g2 = w.grad().unwrap().to_vec();
    for (a, b) in g1.iter().zip(g2.iter()) {
        assert!((2.0 * a - b).abs() < 1e-6);
    }
    w.zero_grad();
    assert!(w.grad().is_none());

    // 2. no_grad and nested with_grad_enabled
    assert!(is_grad_enabled());
    let y_ng = no_grad(|| {
        assert!(!is_grad_enabled());
        let nested = with_grad_enabled(true, || {
            assert!(is_grad_enabled());
            x.mm(&w)
        });
        assert!(nested.requires_grad());
        assert!(!is_grad_enabled());
        x.mm(&w)
    });
    assert!(is_grad_enabled());
    assert!(!y_ng.requires_grad());

    // 3. Activation checkpointing exact parity with standard forward/backward
    let cx = rng.uniform(&[2, 4], -1.0, 1.0).with_requires_grad(true);
    let cw1 = rng.uniform(&[4, 4], -0.7, 0.7).with_requires_grad(true);
    let cw2 = rng.uniform(&[4, 4], -0.7, 0.7).with_requires_grad(true);

    let block = |ins: &[Tensor]| -> Tensor {
        let h = ins[0].mm(&ins[1]).gelu();
        h.layer_norm(None, None, 1e-5).mm(&ins[2]).add(&ins[0])
    };

    // Uncheckpointed
    let ref_out = block(&[cx.clone(), cw1.clone(), cw2.clone()]);
    let ref_loss = weighted_sum(&ref_out, 95);
    ref_loss.backward();
    let gx_ref = cx.grad().unwrap().to_vec();
    let gw1_ref = cw1.grad().unwrap().to_vec();
    let gw2_ref = cw2.grad().unwrap().to_vec();

    // Checkpointed
    cx.zero_grad();
    cw1.zero_grad();
    cw2.zero_grad();
    let ck_out = checkpoint(&[cx.clone(), cw1.clone(), cw2.clone()], block);
    assert_eq!(ref_out.to_vec(), ck_out.to_vec());
    let ck_loss = weighted_sum(&ck_out, 95);
    ck_loss.backward();
    let gx_ck = cx.grad().unwrap().to_vec();
    let gw1_ck = cw1.grad().unwrap().to_vec();
    let gw2_ck = cw2.grad().unwrap().to_vec();

    for (a, b) in gx_ref.iter().zip(gx_ck.iter()) {
        assert!((a - b).abs() < 1e-6);
    }
    for (a, b) in gw1_ref.iter().zip(gw1_ck.iter()) {
        assert!((a - b).abs() < 1e-6);
    }
    for (a, b) in gw2_ref.iter().zip(gw2_ck.iter()) {
        assert!((a - b).abs() < 1e-6);
    }

    // Also run finite-difference gradcheck through checkpoint
    gradcheck(
        "checkpoint_gradcheck",
        &[cx, cw1, cw2],
        1e-3,
        2e-3,
        2e-3,
        |xs| {
            let o = checkpoint(xs, block);
            weighted_sum(&o, 96)
        },
    );
}

#[test]
fn state_dict_smpt_atomic_roundtrip_and_checksum() {
    let mut rng = Rng::new(707);
    let mut sd = StateDict::new();
    sd.set_meta("arch", "tiny_lm");
    sd.set_meta("step", "1234");
    let w1 = rng.randn(&[4, 8]);
    let b1 = Tensor::from_slice(&[0.5, -1.25, 0.0, 3.75], &[4]);
    sd.insert("layer0.weight", w1.clone());
    sd.insert("layer0.bias", b1.clone());

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("softmush_smpt_test_{stamp}"));
    let path_f32 = dir.join("ckpt_f32.smpt");
    let path_bf16 = dir.join("ckpt_bf16.smpt");

    // f32 bit-exact roundtrip
    save_state_dict_atomic(&path_f32, &sd, false).unwrap();
    let loaded_f32 = load_state_dict(&path_f32).unwrap();
    assert_eq!(loaded_f32.get_meta("arch"), Some("tiny_lm"));
    assert_eq!(loaded_f32.get_meta("step"), Some("1234"));
    assert_eq!(loaded_f32.get("layer0.weight").unwrap().shape(), &[4, 8]);
    assert_eq!(
        loaded_f32.get("layer0.weight").unwrap().to_vec(),
        w1.to_vec()
    );
    assert_eq!(loaded_f32.get("layer0.bias").unwrap().to_vec(), b1.to_vec());

    // Atomic overwrite works cleanly
    sd.set_meta("step", "1235");
    save_state_dict_atomic(&path_f32, &sd, false).unwrap();
    let loaded_overwritten = load_state_dict(&path_f32).unwrap();
    assert_eq!(loaded_overwritten.get_meta("step"), Some("1235"));

    // bf16 roundtrip & smaller size
    save_state_dict_atomic(&path_bf16, &sd, true).unwrap();
    let sz_f32 = fs::metadata(&path_f32).unwrap().len();
    let sz_bf16 = fs::metadata(&path_bf16).unwrap().len();
    assert!(
        sz_bf16 < sz_f32,
        "bf16 checkpoint should be smaller than f32"
    );

    let loaded_bf16 = load_state_dict(&path_bf16).unwrap();
    let expected_bf16: Vec<f32> = w1
        .to_vec()
        .into_iter()
        .map(|v| Bf16::from_f32(v).to_f32())
        .collect();
    assert_eq!(
        loaded_bf16.get("layer0.weight").unwrap().to_vec(),
        expected_bf16
    );
    assert_eq!(
        loaded_bf16.get("layer0.bias").unwrap().to_vec(),
        b1.to_vec()
    );

    // Corruption detection via checksum
    let mut raw = fs::read(&path_f32).unwrap();
    raw[10] ^= 0xFF;
    let corrupt_path = dir.join("corrupt.smpt");
    fs::write(&corrupt_path, &raw).unwrap();
    assert!(load_state_dict(&corrupt_path).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn gradcheck_index_add_and_register_blocked_gemm_shapes() {
    let mut rng = Rng::new(808);
    let base = rng.uniform(&[5, 4], -1.2, 1.2).with_requires_grad(true);
    let src = rng.uniform(&[3, 4], -1.2, 1.2).with_requires_grad(true);
    let indices = [3usize, 0, 3]; // includes duplicate index to test scatter-add accumulation

    gradcheck(
        "index_add_dim0",
        &[base.clone(), src.clone()],
        1e-3,
        1e-3,
        1e-3,
        |xs| weighted_sum(&xs[0].index_add(0, &indices, &xs[1]), 81),
    );

    // Verify 4x8 register-blocked GEMM across odd, tail-heavy, and multi-block dimensions
    for &(m, k, n) in &[
        (1usize, 1usize, 1usize),
        (3, 5, 7),
        (4, 8, 8),
        (13, 17, 19),
        (65, 67, 71),
    ] {
        let a = rng.uniform(&[m, k], -1.0, 1.0);
        let b = rng.uniform(&[k, n], -1.0, 1.0);
        let c = no_grad(|| a.mm(&b)).to_vec();
        let av = a.to_vec();
        let bv = b.to_vec();
        let mut max_err = 0.0f32;
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += (av[i * k + kk] as f64) * (bv[kk * n + j] as f64);
                }
                let err = (c[i * n + j] - acc as f32).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        assert!(
            max_err < 1e-4,
            "GEMM mismatch for ({m}x{k})@({k}x{n}): max_err={max_err:.3e}"
        );
    }

    // Gradcheck non-divisible matmul backward (exercises gemm_nt_add and gemm_tn_add)
    let a_g = rng.uniform(&[5, 9], -0.8, 0.8).with_requires_grad(true);
    let b_g = rng.uniform(&[9, 11], -0.8, 0.8).with_requires_grad(true);
    gradcheck(
        "matmul_non_divisible_4x8",
        &[a_g, b_g],
        1e-3,
        2e-3,
        2e-3,
        |xs| weighted_sum(&xs[0].mm(&xs[1]), 82),
    );
}
