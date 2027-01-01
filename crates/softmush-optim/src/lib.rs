//! PyTorch-style optimizers and LR schedules for SoftMush.
//!
//! Zero external crate dependencies (depends only on `softmush-core`), `#![deny(unsafe_code)]`,
//! deterministic, and `.smpt`-checkpoint compatible.
#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::collections::HashSet;

use softmush_core::Tensor;

pub mod adamw;
pub mod factored_rms;
pub mod lion;
pub mod sgd;

pub use adamw::AdamW;
pub use factored_rms::FactoredRMSOpt;
pub use lion::LionOpt;
pub use sgd::Sgd;

/// Common interface implemented by all SoftMush optimizers.
pub trait Optimizer {
    /// Applies a single optimization step using currently accumulated parameter gradients.
    fn step(&mut self);

    /// Clears gradients (`grad = None`) on all parameters managed by this optimizer.
    fn zero_grad(&self);

    /// Sets the multiplicative learning-rate schedule scale factor (default `1.0`).
    fn set_lr_scale(&mut self, scale: f32);

    /// Returns the exact optimizer state memory footprint in bytes (e.g., momentum / variance
    /// buffers).
    fn state_bytes(&self) -> usize;
}

/// Linear warmup followed by cosine annealing decay down to `min_frac`.
///
/// Schedule:
/// - For `step < warmup_steps`: `max(1e-3, (step + 1) / max(1, warmup_steps))`
/// - Otherwise: `min_frac + 0.5 * (1 - min_frac) * (1 + cos(pi * prog))` where
///   `prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))`.
pub fn cosine_lr_scale(step: usize, warmup_steps: usize, total_steps: usize, min_frac: f32) -> f32 {
    if step < warmup_steps {
        let denom = warmup_steps.max(1) as f64;
        let frac = ((step + 1) as f64 / denom) as f32;
        return frac.max(1e-3);
    }
    let denom = total_steps.saturating_sub(warmup_steps).max(1) as f64;
    let prog = ((step - warmup_steps) as f64 / denom).min(1.0);
    let min_f = min_frac as f64;
    let cos_val = (std::f64::consts::PI * prog).cos();
    (min_f + 0.5 * (1.0 - min_f) * (1.0 + cos_val)) as f32
}

/// Clips the global L2 gradient norm of `params` in place to at most `max_norm`, returning the
/// pre-clip total L2 norm (PyTorch `torch.nn.utils.clip_grad_norm_` equivalent).
///
/// Duplicate parameter handles (e.g., weight-tied embeddings and output heads) are deduplicated
/// by [`Tensor::id`] so their gradients are neither double-counted nor double-scaled.
pub fn clip_grad_norm(params: &[Tensor], max_norm: f32) -> f32 {
    let mut seen = HashSet::with_capacity(params.len());
    let mut grads = Vec::with_capacity(params.len());
    let mut sum_sq: f64 = 0.0;

    for p in params {
        if !seen.insert(p.id()) {
            continue;
        }
        if let Some(g) = p.grad() {
            {
                let data = g.data_read();
                for &v in data.iter() {
                    let vf = v as f64;
                    sum_sq += vf * vf;
                }
            }
            grads.push(g);
        }
    }

    let total_norm = sum_sq.sqrt() as f32;
    let clip_coef = max_norm / (total_norm + 1e-6);
    if clip_coef < 1.0 {
        for g in &grads {
            g.update_data_no_grad(|data| {
                for v in data.iter_mut() {
                    *v *= clip_coef;
                }
            });
        }
    }
    total_norm
}

/// Deduplicates a list of parameter tensors by [`Tensor::id`], preserving first-seen order.
pub(crate) fn dedup_params(params: Vec<Tensor>) -> Vec<Tensor> {
    let mut seen = HashSet::with_capacity(params.len());
    let mut out = Vec::with_capacity(params.len());
    for p in params {
        if seen.insert(p.id()) {
            out.push(p);
        }
    }
    out
}
