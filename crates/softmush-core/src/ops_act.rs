//! Activation functions (`relu`, `gelu`, `silu`, `sigmoid`, `log_sigmoid`, `tanh`, `softmax`,
//! `log_softmax`) with exact analytical backward passes.

use softmush_softmax::{
    log_softmax_backward_f32, log_softmax_f32, softmax_backward_f32, softmax_f32,
};

use crate::autograd::BackwardFn;
use crate::Tensor;

/// Numerically stable scalar sigmoid `1 / (1 + exp(-x))`.
#[inline]
fn sigmoid_scalar(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

impl Tensor {
    /// Rectified linear unit `max(0, x)`.
    pub fn relu(&self) -> Self {
        let x = self.to_vec();
        let out: Vec<f32> = x.iter().map(|&v| v.max(0.0)).collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let gx: Vec<f32> = g
                .iter()
                .zip(x.iter())
                .map(|(&gv, &xv)| if xv > 0.0 { gv } else { 0.0 })
                .collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Gaussian Error Linear Unit using the standard tanh approximation:
    /// `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`.
    ///
    /// The backward pass computes the exact analytical derivative of this tanh approximation.
    pub fn gelu(&self) -> Self {
        const SQRT_2_OVER_PI: f32 = 0.797_884_6; // (2.0 / PI).sqrt()
        const COEFF: f32 = 0.044_715;
        let x = self.to_vec();
        let out: Vec<f32> = x
            .iter()
            .map(|&v| {
                let u = SQRT_2_OVER_PI * (v + COEFF * v * v * v);
                0.5 * v * (1.0 + u.tanh())
            })
            .collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let gx: Vec<f32> = g
                .iter()
                .zip(x.iter())
                .map(|(&gv, &v)| {
                    let u = SQRT_2_OVER_PI * (v + COEFF * v * v * v);
                    let t = u.tanh();
                    let du = SQRT_2_OVER_PI * (1.0 + 3.0 * COEFF * v * v);
                    let dy = 0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * du;
                    gv * dy
                })
                .collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Sigmoid Linear Unit (Swish): `x * sigmoid(x)`.
    pub fn silu(&self) -> Self {
        let x = self.to_vec();
        let out: Vec<f32> = x.iter().map(|&v| v * sigmoid_scalar(v)).collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let gx: Vec<f32> = g
                .iter()
                .zip(x.iter())
                .map(|(&gv, &v)| {
                    let s = sigmoid_scalar(v);
                    gv * s * (1.0 + v * (1.0 - s))
                })
                .collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Logistic sigmoid `1 / (1 + exp(-x))` (numerically stable).
    pub fn sigmoid(&self) -> Self {
        let out: Vec<f32> = self
            .data_read()
            .iter()
            .map(|&v| sigmoid_scalar(v))
            .collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let y = out.clone();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let gx: Vec<f32> = g
                .iter()
                .zip(y.iter())
                .map(|(&gv, &yv)| gv * yv * (1.0 - yv))
                .collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Numerically stable log-sigmoid: `log(sigmoid(x)) = -softplus(-x)`.
    pub fn log_sigmoid(&self) -> Self {
        let x = self.to_vec();
        let out: Vec<f32> = x
            .iter()
            .map(|&v| {
                if v >= 0.0 {
                    -(-v).exp().ln_1p()
                } else {
                    v - v.exp().ln_1p()
                }
            })
            .collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let gx: Vec<f32> = g
                .iter()
                .zip(x.iter())
                .map(|(&gv, &v)| gv * sigmoid_scalar(-v))
                .collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Hyperbolic tangent `tanh(x)`.
    pub fn tanh(&self) -> Self {
        let out: Vec<f32> = self.data_read().iter().map(|&v| v.tanh()).collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let y = out.clone();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let gx: Vec<f32> = g
                .iter()
                .zip(y.iter())
                .map(|(&gv, &yv)| gv * (1.0 - yv * yv))
                .collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Deterministic pairwise-summed softmax along `dim`, delegating to
    /// [`softmush_softmax::softmax_f32`] and [`softmush_softmax::softmax_backward_f32`].
    pub fn softmax(&self, dim: usize) -> Self {
        assert!(
            dim < self.ndim(),
            "softmax dim {dim} out of bounds for rank {}",
            self.ndim()
        );
        let shape = self.shape().to_vec();
        let outer: usize = shape[..dim].iter().product();
        let dim_size = shape[dim];
        let inner: usize = shape[dim + 1..].iter().product();

        let src = self.data_read();
        let mut out = vec![0.0f32; src.len()];
        if inner == 1 {
            for o in 0..outer {
                let off = o * dim_size;
                softmax_f32(&src[off..off + dim_size], &mut out[off..off + dim_size]);
            }
        } else {
            let mut row_in = vec![0.0f32; dim_size];
            let mut row_out = vec![0.0f32; dim_size];
            for o in 0..outer {
                for ii in 0..inner {
                    for j in 0..dim_size {
                        row_in[j] = src[(o * dim_size + j) * inner + ii];
                    }
                    softmax_f32(&row_in, &mut row_out);
                    for j in 0..dim_size {
                        out[(o * dim_size + j) * inner + ii] = row_out[j];
                    }
                }
            }
        }
        drop(src);

        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let probs = out.clone();
        let shape_saved = shape.clone();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let mut gx = vec![0.0f32; g.len()];
            if inner == 1 {
                for o in 0..outer {
                    let off = o * dim_size;
                    softmax_backward_f32(
                        &probs[off..off + dim_size],
                        &g[off..off + dim_size],
                        &mut gx[off..off + dim_size],
                    );
                }
            } else {
                let mut p_row = vec![0.0f32; dim_size];
                let mut dy_row = vec![0.0f32; dim_size];
                let mut dx_row = vec![0.0f32; dim_size];
                for o in 0..outer {
                    for ii in 0..inner {
                        for j in 0..dim_size {
                            let idx = (o * dim_size + j) * inner + ii;
                            p_row[j] = probs[idx];
                            dy_row[j] = g[idx];
                        }
                        softmax_backward_f32(&p_row, &dy_row, &mut dx_row);
                        for j in 0..dim_size {
                            gx[(o * dim_size + j) * inner + ii] = dx_row[j];
                        }
                    }
                }
            }
            vec![Some(Tensor::from_vec(gx, &shape_saved))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Deterministic pairwise-summed log-softmax along `dim`, delegating to
    /// [`softmush_softmax::log_softmax_f32`] and [`softmush_softmax::log_softmax_backward_f32`].
    pub fn log_softmax(&self, dim: usize) -> Self {
        assert!(
            dim < self.ndim(),
            "log_softmax dim {dim} out of bounds for rank {}",
            self.ndim()
        );
        let shape = self.shape().to_vec();
        let outer: usize = shape[..dim].iter().product();
        let dim_size = shape[dim];
        let inner: usize = shape[dim + 1..].iter().product();

        let src = self.data_read();
        let mut out = vec![0.0f32; src.len()];
        if inner == 1 {
            for o in 0..outer {
                let off = o * dim_size;
                log_softmax_f32(&src[off..off + dim_size], &mut out[off..off + dim_size]);
            }
        } else {
            let mut row_in = vec![0.0f32; dim_size];
            let mut row_out = vec![0.0f32; dim_size];
            for o in 0..outer {
                for ii in 0..inner {
                    for j in 0..dim_size {
                        row_in[j] = src[(o * dim_size + j) * inner + ii];
                    }
                    log_softmax_f32(&row_in, &mut row_out);
                    for j in 0..dim_size {
                        out[(o * dim_size + j) * inner + ii] = row_out[j];
                    }
                }
            }
        }
        drop(src);

        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let log_probs = out.clone();
        let shape_saved = shape.clone();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let mut gx = vec![0.0f32; g.len()];
            if inner == 1 {
                for o in 0..outer {
                    let off = o * dim_size;
                    log_softmax_backward_f32(
                        &log_probs[off..off + dim_size],
                        &g[off..off + dim_size],
                        &mut gx[off..off + dim_size],
                    );
                }
            } else {
                let mut lp_row = vec![0.0f32; dim_size];
                let mut dy_row = vec![0.0f32; dim_size];
                let mut dx_row = vec![0.0f32; dim_size];
                for o in 0..outer {
                    for ii in 0..inner {
                        for j in 0..dim_size {
                            let idx = (o * dim_size + j) * inner + ii;
                            lp_row[j] = log_probs[idx];
                            dy_row[j] = g[idx];
                        }
                        log_softmax_backward_f32(&lp_row, &dy_row, &mut dx_row);
                        for j in 0..dim_size {
                            gx[(o * dim_size + j) * inner + ii] = dx_row[j];
                        }
                    }
                }
            }
            vec![Some(Tensor::from_vec(gx, &shape_saved))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }
}
