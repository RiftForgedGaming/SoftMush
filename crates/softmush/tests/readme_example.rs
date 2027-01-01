//! Keeps the README example compiling and running.

use softmush::prelude::*;

#[test]
fn readme_example_runs() {
    let mut rng = Rng::new(0);
    let x = rng.randn(&[4, 8]);
    let layer = Linear::new(8, 2, true, &mut rng);
    let loss = layer.forward(&x).relu().sum();
    loss.backward();
    assert!(layer.weight.grad().is_some());
}
