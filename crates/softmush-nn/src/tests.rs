//! Unit tests for `softmush-nn`.

use softmush_core::{no_grad, Rng, Tensor};

use crate::*;

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(
        a.shape(),
        b.shape(),
        "shape mismatch {:?} vs {:?}",
        a.shape(),
        b.shape()
    );
    let ad = a.data_read();
    let bd = b.data_read();
    let mut mx = 0.0f32;
    for (&x, &y) in ad.iter().zip(bd.iter()) {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite value detected: {x}, {y}"
        );
        let d = (x - y).abs();
        if d > mx {
            mx = d;
        }
    }
    mx
}

#[test]
fn test_standard_layers_and_weight_tying_dedup() {
    let mut rng = Rng::new(42);
    let lin = Linear::new(8, 12, true, &mut rng);
    let x = rng.randn(&[2, 5, 8]).with_requires_grad(true);
    let y = lin.forward(&x);
    assert_eq!(y.shape(), &[2, 5, 12]);
    y.sum().backward();
    assert!(x.grad().is_some());
    assert!(lin.weight.grad().is_some());
    assert!(lin.bias.as_ref().unwrap().grad().is_some());

    let rms = RMSNorm::new(12);
    let yr = rms.forward(&y.detach());
    assert_eq!(yr.shape(), &[2, 5, 12]);

    let swiglu = SwiGLU::new(12, 16, &mut rng);
    assert_eq!(swiglu.forward(&yr).shape(), &[2, 5, 12]);

    let mut drop = Dropout::new(0.5);
    let yd_train = drop.forward(&yr, &mut rng);
    assert_eq!(yd_train.shape(), yr.shape());
    drop.set_training(false);
    assert_eq!(max_abs_diff(&drop.forward(&yr, &mut rng), &yr), 0.0);

    // DenseGPT weight-tying dedup + causality test
    let gpt = DenseGPT::new(32, 16, 4, 2, 16, &mut rng);
    assert_eq!(gpt.head.weight.id(), gpt.tok.weight.id());
    let unique_count: usize = gpt.parameters().iter().map(|p| p.numel()).sum();
    let named_total: usize = gpt.named_parameters().iter().map(|(_, p)| p.numel()).sum();
    assert_eq!(gpt.num_parameters(), unique_count);
    assert_eq!(named_total - unique_count, 32 * 16); // head.weight tied to tok.weight

    // Verify strict causality: changing token at t=5 does not change logits at t=0..5
    let idx_a = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let idx_b = vec![1, 2, 3, 4, 5, 19, 21, 29];
    let lg_a = no_grad(|| gpt.forward(&idx_a, &[1, 8]));
    let lg_b = no_grad(|| gpt.forward(&idx_b, &[1, 8]));
    assert_eq!(
        max_abs_diff(&lg_a.narrow(1, 0, 5), &lg_b.narrow(1, 0, 5)),
        0.0
    );
    assert!(max_abs_diff(&lg_a.narrow(1, 5, 3), &lg_b.narrow(1, 5, 3)) > 1e-4);
}
