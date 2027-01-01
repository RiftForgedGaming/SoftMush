use softmush_softmax::*;

const INF: f32 = f32::INFINITY;

fn run(x: &[f32]) -> Vec<f32> {
    let mut out = vec![9.0; x.len()];
    softmax_f32(x, &mut out);
    out
}

/// Repeatable made-up inputs between -20 and 20 (ported from rust-softmax).
fn numbers(n: usize) -> Vec<f32> {
    let mut s = 12345u64;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 40.0 - 20.0
        })
        .collect()
}

// --- Ported rust-softmax tests ---

#[test]
fn known_values() {
    let want = [0.09003057317038046, 0.24472847105479764, 0.6652409557748218];
    let mut p = [0.0f64; 3];
    softmax_f64(&[1.0, 2.0, 3.0], &mut p);
    for (a, b) in p.iter().zip(want) {
        assert!((a - b).abs() < 1e-15);
    }
    for (a, b) in run(&[1.0, 2.0, 3.0]).iter().zip(want) {
        assert!((f64::from(*a) - b).abs() < 1e-7);
    }
}

#[test]
fn equal_inputs_share_equally() {
    assert_eq!(run(&[5.0; 4]), [0.25; 4]);
    assert_eq!(run(&[-3.0]), [1.0]);
}

#[test]
fn large_inputs_do_not_overflow() {
    assert_eq!(run(&[1000.0, 1000.0]), [0.5, 0.5]);
    assert_eq!(run(&[f32::MAX, f32::MIN]), [1.0, 0.0]);
}

#[test]
fn sums_to_one_and_agrees_with_f64() {
    for n in [1, 7, 8, 9, 100, 151_936] {
        let x = numbers(n);
        let p = run(&x);
        let wide: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        let mut q = vec![0.0; n];
        softmax_f64(&wide, &mut q);
        assert!((p.iter().map(|&v| f64::from(v)).sum::<f64>() - 1.0).abs() < 1e-6);
        assert!((q.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        for (a, b) in p.iter().zip(&q) {
            assert!(
                (f64::from(*a) - b).abs() <= 1e-5 * b,
                "{n}: {a} against {b}"
            );
        }
    }
}

#[test]
fn in_place_and_repeat_runs_give_the_same_bits() {
    let x = numbers(1000);
    let bits = |v: &[f32]| v.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
    let mut y = x.clone();
    softmax_in_place_f32(&mut y);
    assert_eq!(bits(&run(&x)), bits(&y));
    assert_eq!(bits(&run(&x)), bits(&run(&x)));
}

#[test]
fn special_inputs() {
    assert!(run(&[]).is_empty());
    assert_eq!(run(&[0.0, -INF, 0.0]), [0.5, 0.0, 0.5]);
    for x in [[1.0, f32::NAN], [f32::NAN, INF], [1.0, INF], [-INF, -INF]] {
        assert!(run(&x).iter().all(|v| v.is_nan()), "{x:?}");
    }
}

#[test]
#[should_panic(expected = "same length")]
fn different_lengths_panic() {
    softmax_f32(&[1.0, 2.0], &mut [0.0]);
}

// --- New log_softmax, logsumexp, cross_entropy_row, and backward tests ---

#[test]
fn log_softmax_and_logsumexp_values_and_edges() {
    let x = [1.0f64, 2.0, 3.0];
    let mut p = [0.0f64; 3];
    let mut lp = [0.0f64; 3];
    softmax_f64(&x, &mut p);
    log_softmax_f64(&x, &mut lp);
    for (a, b) in lp.iter().zip(p.iter()) {
        assert!((a - b.ln()).abs() < 1e-14);
    }

    let lse = logsumexp_f64(&x);
    assert!((lse - (1.0f64.exp() + 2.0f64.exp() + 3.0f64.exp()).ln()).abs() < 1e-14);

    // f32 parity and large-value stability
    let xf = [1000.0f32, 1001.0, 1002.0];
    let mut lpf = [0.0f32; 3];
    log_softmax_f32(&xf, &mut lpf);
    for (a, b) in lpf.iter().zip(lp.iter()) {
        assert!((f64::from(*a) - b).abs() < 1e-5);
    }
    assert!((cross_entropy_row_f32(&xf, 2) - (-lpf[2])).abs() < 1e-6);

    // Edge cases
    let mut empty: [f32; 0] = [];
    log_softmax_in_place_f32(&mut empty);
    assert_eq!(logsumexp_f32(&[]), f32::NEG_INFINITY);
    assert_eq!(logsumexp_f32(&[-INF, -INF]), f32::NEG_INFINITY);
    assert_eq!(logsumexp_f32(&[1.0, INF]), INF);
    assert!(logsumexp_f32(&[1.0, f32::NAN]).is_nan());

    let mut neg_inf_case = [0.0f32, -INF, 0.0];
    log_softmax_in_place_f32(&mut neg_inf_case);
    assert!((neg_inf_case[0] - (-std::f32::consts::LN_2)).abs() < 1e-6);
    assert_eq!(neg_inf_case[1], -INF);
    assert!((neg_inf_case[2] - (-std::f32::consts::LN_2)).abs() < 1e-6);

    for bad in [[1.0, f32::NAN], [1.0, INF], [-INF, -INF]] {
        let mut out = [0.0f32; 2];
        log_softmax_f32(&bad, &mut out);
        assert!(out.iter().all(|v| v.is_nan()), "{bad:?}");
    }
}

#[test]
fn softmax_backward_finite_diff_f64_and_f32() {
    let x = [0.4f64, -1.2, 2.1, 0.0, -0.7, 1.5, 0.9, -0.3, 0.2];
    let dy = [-0.5f64, 1.3, 0.7, -2.0, 0.4, 0.9, -1.1, 0.2, 0.6];
    let mut p = vec![0.0; x.len()];
    softmax_f64(&x, &mut p);
    let mut dx = vec![0.0; x.len()];
    softmax_backward_f64(&p, &dy, &mut dx);

    let eps = 1e-6;
    for i in 0..x.len() {
        let mut xp = x.to_vec();
        let mut xm = x.to_vec();
        xp[i] += eps;
        xm[i] -= eps;
        let mut pp = vec![0.0; x.len()];
        let mut pm = vec![0.0; x.len()];
        softmax_f64(&xp, &mut pp);
        softmax_f64(&xm, &mut pm);
        let fp: f64 = pp.iter().zip(&dy).map(|(a, b)| a * b).sum();
        let fm: f64 = pm.iter().zip(&dy).map(|(a, b)| a * b).sum();
        let num = (fp - fm) / (2.0 * eps);
        assert!(
            (dx[i] - num).abs() < 1e-8,
            "softmax_backward_f64 mismatch at {i}: analytical={} num={}",
            dx[i],
            num
        );
    }

    // f32 matches f64
    let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let dyf: Vec<f32> = dy.iter().map(|&v| v as f32).collect();
    let mut pf = vec![0.0f32; xf.len()];
    let mut dxf = vec![0.0f32; xf.len()];
    softmax_f32(&xf, &mut pf);
    softmax_backward_f32(&pf, &dyf, &mut dxf);
    for (i, (&a, &b)) in dxf.iter().zip(&dx).enumerate() {
        assert!((f64::from(a) - b).abs() < 1e-6, "f32 mismatch at {i}");
    }
}

#[test]
fn log_softmax_backward_finite_diff_f64_and_f32() {
    let x = [0.4f64, -1.2, 2.1, 0.0, -0.7, 1.5, 0.9, -0.3, 0.2];
    let dy = [-0.5f64, 1.3, 0.7, -2.0, 0.4, 0.9, -1.1, 0.2, 0.6];
    let mut lp = vec![0.0; x.len()];
    log_softmax_f64(&x, &mut lp);
    let mut dx = vec![0.0; x.len()];
    log_softmax_backward_f64(&lp, &dy, &mut dx);

    let eps = 1e-6;
    for i in 0..x.len() {
        let mut xp = x.to_vec();
        let mut xm = x.to_vec();
        xp[i] += eps;
        xm[i] -= eps;
        let mut lpp = vec![0.0; x.len()];
        let mut lpm = vec![0.0; x.len()];
        log_softmax_f64(&xp, &mut lpp);
        log_softmax_f64(&xm, &mut lpm);
        let fp: f64 = lpp.iter().zip(&dy).map(|(a, b)| a * b).sum();
        let fm: f64 = lpm.iter().zip(&dy).map(|(a, b)| a * b).sum();
        let num = (fp - fm) / (2.0 * eps);
        assert!(
            (dx[i] - num).abs() < 1e-8,
            "log_softmax_backward_f64 mismatch at {i}: analytical={} num={}",
            dx[i],
            num
        );
    }

    let xf: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let dyf: Vec<f32> = dy.iter().map(|&v| v as f32).collect();
    let mut lpf = vec![0.0f32; xf.len()];
    let mut dxf = vec![0.0f32; xf.len()];
    log_softmax_f32(&xf, &mut lpf);
    log_softmax_backward_f32(&lpf, &dyf, &mut dxf);
    for (i, (&a, &b)) in dxf.iter().zip(&dx).enumerate() {
        assert!((f64::from(a) - b).abs() < 1e-6, "f32 mismatch at {i}");
    }
}
