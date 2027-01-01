//! Loss functions: `mse_loss`, `cross_entropy`, `cross_entropy_per_token`, `cosine_similarity`,
//! all with exact analytical backward passes.

use softmush_softmax::log_softmax_f32;

use crate::autograd::BackwardFn;
use crate::Tensor;

impl Tensor {
    /// Mean squared error loss `mean((self - target)^2)`.
    pub fn mse_loss(&self, target: &Tensor) -> Self {
        self.sub(target).square().mean()
    }

    /// Per-token cross-entropy negative log-likelihood for logits of shape `[..., V]` (leading
    /// product `N = targets.len()`).
    ///
    /// Returns a 1-D tensor of shape `[N]`. Tokens where `targets[i] == ignore_index` produce `0.0`
    /// and zero gradient.
    pub fn cross_entropy_per_token(&self, targets: &[i64], ignore_index: i64) -> Self {
        assert!(
            self.ndim() >= 1,
            "cross_entropy_per_token requires ndim >= 1"
        );
        let v = *self.shape().last().unwrap();
        assert!(v > 0, "cross_entropy_per_token requires vocab size > 0");
        let n = self.numel() / v;
        assert_eq!(
            targets.len(),
            n,
            "targets len {} does not match leading dims product {n} of {:?}",
            targets.len(),
            self.shape()
        );

        let logits = self.data_read();
        let mut log_probs = vec![0.0f32; n * v];
        let mut out = vec![0.0f32; n];

        for i in 0..n {
            let t = targets[i];
            if t == ignore_index {
                out[i] = 0.0;
                continue;
            }
            assert!(
                t >= 0 && (t as usize) < v,
                "target {t} out of bounds [0, {v}) at row {i}"
            );
            let off = i * v;
            log_softmax_f32(&logits[off..off + v], &mut log_probs[off..off + v]);
            out[i] = -log_probs[off + t as usize];
        }
        drop(logits);

        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, vec![n], false);
        }

        let orig_shape = self.shape().to_vec();
        let targets_saved = targets.to_vec();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let mut gx = vec![0.0f32; n * v];
            for i in 0..n {
                let t = targets_saved[i];
                if t == ignore_index {
                    continue;
                }
                let tu = t as usize;
                let gi = g[i];
                let off = i * v;
                for c in 0..v {
                    let p = log_probs[off + c].exp();
                    let indicator = if c == tu { 1.0 } else { 0.0 };
                    gx[off + c] = gi * (p - indicator);
                }
            }
            vec![Some(Tensor::from_vec(gx, &orig_shape))]
        });

        Self::from_op(out, vec![n], vec![self.clone()], backward_fn)
    }

    /// Mean cross-entropy loss over all valid tokens (`targets[i] != ignore_index`), returning a
    /// 0-D scalar tensor (or `0.0` if all tokens are ignored).
    pub fn cross_entropy(&self, targets: &[i64], ignore_index: i64) -> Self {
        let valid_count = targets.iter().filter(|&&t| t != ignore_index).count();
        let per_tok = self.cross_entropy_per_token(targets, ignore_index);
        if valid_count == 0 {
            per_tok.sum().mul_scalar(0.0)
        } else {
            per_tok.sum().div_scalar(valid_count as f32)
        }
    }

    /// Cosine similarity between `self` and `other` along `dim`, clamped by `eps` for zero-norm
    /// safety (`sum(x1 * x2) / (max(||x1||, eps) * max(||x2||, eps))`).
    pub fn cosine_similarity(&self, other: &Tensor, dim: usize, eps: f32) -> Self {
        assert_eq!(
            self.shape(),
            other.shape(),
            "cosine_similarity requires matching shapes, got {:?} vs {:?}",
            self.shape(),
            other.shape()
        );
        assert!(
            dim < self.ndim(),
            "cosine_similarity dim {dim} out of bounds for rank {}",
            self.ndim()
        );

        let dim_size = self.shape()[dim];
        let outer: usize = self.shape()[..dim].iter().product();
        let inner: usize = self.shape()[dim + 1..].iter().product();
        let mut out_shape = self.shape().to_vec();
        out_shape.remove(dim);

        let a = self.data_read();
        let b = other.data_read();
        let n_out = outer * inner;
        let mut out = vec![0.0f32; n_out];
        let mut n1_raw = vec![0.0f32; n_out];
        let mut n2_raw = vec![0.0f32; n_out];

        for o in 0..outer {
            for ii in 0..inner {
                let mut dot = 0.0f32;
                let mut s1 = 0.0f32;
                let mut s2 = 0.0f32;
                for j in 0..dim_size {
                    let idx = (o * dim_size + j) * inner + ii;
                    let va = a[idx];
                    let vb = b[idx];
                    dot += va * vb;
                    s1 += va * va;
                    s2 += vb * vb;
                }
                let r1 = s1.sqrt();
                let r2 = s2.sqrt();
                let w1 = r1.max(eps);
                let w2 = r2.max(eps);
                let pos = o * inner + ii;
                n1_raw[pos] = r1;
                n2_raw[pos] = r2;
                out[pos] = dot / (w1 * w2);
            }
        }
        let a_saved = a.clone();
        let b_saved = b.clone();
        drop(a);
        drop(b);

        if !Self::should_record(&[self, other]) {
            return Self::new_leaf(out, out_shape, false);
        }

        let a_req = self.requires_grad();
        let b_req = other.requires_grad();
        let orig_shape = self.shape().to_vec();
        let cos_saved = out.clone();

        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let mut ga = if a_req {
                vec![0.0f32; outer * dim_size * inner]
            } else {
                Vec::new()
            };
            let mut gb = if b_req {
                vec![0.0f32; outer * dim_size * inner]
            } else {
                Vec::new()
            };

            for o in 0..outer {
                for ii in 0..inner {
                    let pos = o * inner + ii;
                    let go = g[pos];
                    let r1 = n1_raw[pos];
                    let r2 = n2_raw[pos];
                    let w1 = r1.max(eps);
                    let w2 = r2.max(eps);
                    let inv_w1w2 = 1.0 / (w1 * w2);
                    let cos = cos_saved[pos];

                    for j in 0..dim_size {
                        let idx = (o * dim_size + j) * inner + ii;
                        let va = a_saved[idx];
                        let vb = b_saved[idx];
                        if a_req {
                            let d_norm = if r1 > eps {
                                (cos / (w1 * r1)) * va
                            } else {
                                0.0
                            };
                            ga[idx] = go * (vb * inv_w1w2 - d_norm);
                        }
                        if b_req {
                            let d_norm = if r2 > eps {
                                (cos / (w2 * r2)) * vb
                            } else {
                                0.0
                            };
                            gb[idx] = go * (va * inv_w1w2 - d_norm);
                        }
                    }
                }
            }

            vec![
                if a_req {
                    Some(Tensor::from_vec(ga, &orig_shape))
                } else {
                    None
                },
                if b_req {
                    Some(Tensor::from_vec(gb, &orig_shape))
                } else {
                    None
                },
            ]
        });

        Self::from_op(
            out,
            out_shape,
            vec![self.clone(), other.clone()],
            backward_fn,
        )
    }
}
