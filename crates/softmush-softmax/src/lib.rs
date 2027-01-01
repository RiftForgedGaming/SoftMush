//! Deterministic pairwise-summed softmax, log-softmax, and backward passes in pure Rust.
//! Zero dependencies, `#![deny(unsafe_code)]`.
//!
//! # Softmax Lineage & Determinism
//!
//! `softmax_f32`, `softmax_in_place_f32`, `softmax_f64`, and `softmax_in_place_f64` preserve the
//! exact pairwise-summation order (blocks of up to 8 summed left to right; longer slices split in
//! half) and edge-case semantics of `rust-softmax`:
//!
//! - An empty slice is a no-op.
//! - A `-inf` entry produces `0.0` (when another finite entry exists).
//! - Any `NaN`, any `+inf`, or a slice of only `-inf` produces all `NaN`.
//!
//! ```
//! let mut p = [0.0f32; 3];
//! softmush_softmax::softmax_f32(&[1.0, 2.0, 3.0], &mut p);
//! assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
//! ```
#![deny(unsafe_code)]
#![warn(missing_docs)]

macro_rules! softmax_impl {
    (
        $T:ty,
        $softmax:ident,
        $softmax_in_place:ident,
        $log_softmax:ident,
        $log_softmax_in_place:ident,
        $logsumexp:ident,
        $softmax_backward:ident,
        $log_softmax_backward:ident,
        $row_max:ident,
        $pairwise_sum:ident,
        $pairwise_exp_sum:ident,
        $pairwise_dot:ident
    ) => {
        /// Writes the softmax of `x` to `out`.
        ///
        /// # Panics
        /// Panics if `x` and `out` have different lengths.
        pub fn $softmax(x: &[$T], out: &mut [$T]) {
            assert_eq!(x.len(), out.len(), "x and out must have the same length");
            out.copy_from_slice(x);
            $softmax_in_place(out);
        }

        /// Replaces `x` with its softmax in place.
        pub fn $softmax_in_place(x: &mut [$T]) {
            if x.is_empty() {
                return;
            }
            let max = $row_max(x);
            for v in x.iter_mut() {
                *v = (*v - max).exp();
            }
            let sum = $pairwise_sum(x);
            for v in x.iter_mut() {
                *v /= sum;
            }
        }

        /// Writes the log-softmax of `x` to `out`.
        ///
        /// Special inputs match `softmax`: empty slice is a no-op; `-inf` gets `-inf` when a
        /// finite entry exists; any `NaN`, any `+inf`, or all `-inf` produces all `NaN`.
        ///
        /// # Panics
        /// Panics if `x` and `out` have different lengths.
        pub fn $log_softmax(x: &[$T], out: &mut [$T]) {
            assert_eq!(x.len(), out.len(), "x and out must have the same length");
            out.copy_from_slice(x);
            $log_softmax_in_place(out);
        }

        /// Replaces `x` with its log-softmax in place.
        pub fn $log_softmax_in_place(x: &mut [$T]) {
            if x.is_empty() {
                return;
            }
            let max = $row_max(x);
            let log_sum = $pairwise_exp_sum(x, max).ln();
            for v in x.iter_mut() {
                *v = (*v - max) - log_sum;
            }
        }

        /// Computes `log(sum_i exp(x[i]))` stably with pairwise summation.
        ///
        /// Returns `-inf` for an empty slice or all `-inf`, `+inf` if any entry is `+inf` (and
        /// none is `NaN`), and `NaN` if any entry is `NaN`.
        pub fn $logsumexp(x: &[$T]) -> $T {
            if x.is_empty() {
                return <$T>::NEG_INFINITY;
            }
            let max = $row_max(x);
            if max.is_nan() {
                return <$T>::NAN;
            }
            if max == <$T>::NEG_INFINITY {
                return <$T>::NEG_INFINITY;
            }
            if max == <$T>::INFINITY {
                return <$T>::INFINITY;
            }
            let sum = $pairwise_exp_sum(x, max);
            max + sum.ln()
        }

        /// Computes the vector-Jacobian product for `softmax`:
        /// `grad_in[i] = probs[i] * (grad_out[i] - sum_j(probs[j] * grad_out[j]))`.
        ///
        /// # Panics
        /// Panics if `probs`, `grad_out`, and `grad_in` do not all have the same length.
        pub fn $softmax_backward(probs: &[$T], grad_out: &[$T], grad_in: &mut [$T]) {
            assert_eq!(
                probs.len(),
                grad_out.len(),
                "probs and grad_out must have the same length"
            );
            assert_eq!(
                probs.len(),
                grad_in.len(),
                "probs and grad_in must have the same length"
            );
            if probs.is_empty() {
                return;
            }
            let dot = $pairwise_dot(probs, grad_out);
            for ((&p, &dy), dx) in probs.iter().zip(grad_out.iter()).zip(grad_in.iter_mut()) {
                *dx = p * (dy - dot);
            }
        }

        /// Computes the vector-Jacobian product for `log_softmax`:
        /// `grad_in[i] = grad_out[i] - exp(log_probs[i]) * sum_j(grad_out[j])`.
        ///
        /// # Panics
        /// Panics if `log_probs`, `grad_out`, and `grad_in` do not all have the same length.
        pub fn $log_softmax_backward(log_probs: &[$T], grad_out: &[$T], grad_in: &mut [$T]) {
            assert_eq!(
                log_probs.len(),
                grad_out.len(),
                "log_probs and grad_out must have the same length"
            );
            assert_eq!(
                log_probs.len(),
                grad_in.len(),
                "log_probs and grad_in must have the same length"
            );
            if log_probs.is_empty() {
                return;
            }
            let sum_dy = $pairwise_sum(grad_out);
            for ((&lp, &dy), dx) in log_probs
                .iter()
                .zip(grad_out.iter())
                .zip(grad_in.iter_mut())
            {
                *dx = dy - lp.exp() * sum_dy;
            }
        }

        /// Largest entry; `NaN` if any entry is `NaN`.
        fn $row_max(x: &[$T]) -> $T {
            let mut max = <$T>::NEG_INFINITY;
            for &v in x {
                if v.is_nan() {
                    return <$T>::NAN;
                }
                if v > max {
                    max = v;
                }
            }
            max
        }

        /// Blocks of up to 8 are added left to right; longer slices are split in half.
        fn $pairwise_sum(x: &[$T]) -> $T {
            if x.len() <= 8 {
                let mut sum: $T = 0.0;
                for &v in x {
                    sum += v;
                }
                sum
            } else {
                let (a, b) = x.split_at(x.len() / 2);
                $pairwise_sum(a) + $pairwise_sum(b)
            }
        }

        /// Pairwise sum of `(v - max).exp()` in the exact same order as `$pairwise_sum`.
        fn $pairwise_exp_sum(x: &[$T], max: $T) -> $T {
            if x.len() <= 8 {
                let mut sum: $T = 0.0;
                for &v in x {
                    sum += (v - max).exp();
                }
                sum
            } else {
                let (a, b) = x.split_at(x.len() / 2);
                $pairwise_exp_sum(a, max) + $pairwise_exp_sum(b, max)
            }
        }

        /// Pairwise dot product `sum_i a[i] * b[i]` in blocks of up to 8.
        fn $pairwise_dot(a: &[$T], b: &[$T]) -> $T {
            if a.len() <= 8 {
                let mut sum: $T = 0.0;
                for (&va, &vb) in a.iter().zip(b.iter()) {
                    sum += va * vb;
                }
                sum
            } else {
                let mid = a.len() / 2;
                let (a0, a1) = a.split_at(mid);
                let (b0, b1) = b.split_at(mid);
                $pairwise_dot(a0, b0) + $pairwise_dot(a1, b1)
            }
        }
    };
}

softmax_impl!(
    f32,
    softmax_f32,
    softmax_in_place_f32,
    log_softmax_f32,
    log_softmax_in_place_f32,
    logsumexp_f32,
    softmax_backward_f32,
    log_softmax_backward_f32,
    row_max_f32,
    pairwise_sum_f32,
    pairwise_exp_sum_f32,
    pairwise_dot_f32
);

softmax_impl!(
    f64,
    softmax_f64,
    softmax_in_place_f64,
    log_softmax_f64,
    log_softmax_in_place_f64,
    logsumexp_f64,
    softmax_backward_f64,
    log_softmax_backward_f64,
    row_max_f64,
    pairwise_sum_f64,
    pairwise_exp_sum_f64,
    pairwise_dot_f64
);

/// Computes the single-row cross-entropy loss `-log_softmax(logits)[target]` in nats.
///
/// # Panics
/// Panics if `target >= logits.len()`.
pub fn cross_entropy_row_f32(logits: &[f32], target: usize) -> f32 {
    assert!(
        target < logits.len(),
        "target index {target} out of bounds for len {}",
        logits.len()
    );
    let max = row_max_f32(logits);
    let log_sum = pairwise_exp_sum_f32(logits, max).ln();
    -((logits[target] - max) - log_sum)
}
