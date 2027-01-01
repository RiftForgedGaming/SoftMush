//! Reduction ops (`sum`, `sum_dim`, `mean`, `mean_dim`, `max_dim`, `min_dim`, `var_dim`,
//! `logsumexp`, `norm`, `argmax_dim`) with exact analytical backward passes.

use softmush_softmax::logsumexp_f32;

use crate::autograd::BackwardFn;
use crate::Tensor;

fn reduced_shape(shape: &[usize], dim: usize, keepdim: bool) -> Vec<usize> {
    let mut out = shape.to_vec();
    if keepdim {
        out[dim] = 1;
    } else {
        out.remove(dim);
    }
    out
}

impl Tensor {
    /// Sum of all elements, returning a 0-D scalar tensor (shape `[]`).
    pub fn sum(&self) -> Self {
        let total: f32 = self.data_read().iter().copied().sum();
        if !Self::should_record(&[self]) {
            return Self::scalar(total);
        }
        let orig_shape = self.shape().to_vec();
        let n = self.numel();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let gv = grad_out.item();
            vec![Some(Tensor::from_vec(vec![gv; n], &orig_shape))]
        });
        Self::from_op(vec![total], Vec::new(), vec![self.clone()], backward_fn)
    }

    /// Sum along dimension `dim`.
    pub fn sum_dim(&self, dim: usize, keepdim: bool) -> Self {
        assert!(
            dim < self.ndim(),
            "sum_dim {dim} out of bounds for rank {}",
            self.ndim()
        );
        let outer: usize = self.shape()[..dim].iter().product();
        let dim_size = self.shape()[dim];
        let inner: usize = self.shape()[dim + 1..].iter().product();
        let out_shape = reduced_shape(self.shape(), dim, keepdim);

        let src = self.data_read();
        let mut out = vec![0.0f32; outer * inner];
        for o in 0..outer {
            for j in 0..dim_size {
                let src_off = (o * dim_size + j) * inner;
                let dst_off = o * inner;
                for ii in 0..inner {
                    out[dst_off + ii] += src[src_off + ii];
                }
            }
        }
        drop(src);

        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, out_shape, false);
        }
        let orig_shape = self.shape().to_vec();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let mut gx = vec![0.0f32; outer * dim_size * inner];
            for o in 0..outer {
                let g_off = o * inner;
                for j in 0..dim_size {
                    let dst_off = (o * dim_size + j) * inner;
                    gx[dst_off..dst_off + inner].copy_from_slice(&g[g_off..g_off + inner]);
                }
            }
            vec![Some(Tensor::from_vec(gx, &orig_shape))]
        });
        Self::from_op(out, out_shape, vec![self.clone()], backward_fn)
    }

    /// Mean of all elements, returning a 0-D scalar tensor (shape `[]`).
    pub fn mean(&self) -> Self {
        let n = self.numel();
        assert!(n > 0, "mean() requires non-empty tensor");
        self.sum().div_scalar(n as f32)
    }

    /// Mean along dimension `dim`.
    pub fn mean_dim(&self, dim: usize, keepdim: bool) -> Self {
        assert!(
            dim < self.ndim(),
            "mean_dim {dim} out of bounds for rank {}",
            self.ndim()
        );
        let dim_size = self.shape()[dim];
        assert!(dim_size > 0, "mean_dim requires non-empty reduction axis");
        self.sum_dim(dim, keepdim).div_scalar(dim_size as f32)
    }

    /// Maximum values along dimension `dim` (routes gradient to the first maximum index on ties).
    pub fn max_dim(&self, dim: usize, keepdim: bool) -> Self {
        assert!(
            dim < self.ndim(),
            "max_dim {dim} out of bounds for rank {}",
            self.ndim()
        );
        let dim_size = self.shape()[dim];
        assert!(dim_size > 0, "max_dim requires non-empty reduction axis");
        let outer: usize = self.shape()[..dim].iter().product();
        let inner: usize = self.shape()[dim + 1..].iter().product();
        let out_shape = reduced_shape(self.shape(), dim, keepdim);

        let src = self.data_read();
        let mut out = vec![f32::NEG_INFINITY; outer * inner];
        let mut argmax = vec![0usize; outer * inner];
        for o in 0..outer {
            for ii in 0..inner {
                let mut best_v = src[o * dim_size * inner + ii];
                let mut best_j = 0usize;
                for j in 1..dim_size {
                    let v = src[(o * dim_size + j) * inner + ii];
                    if v > best_v {
                        best_v = v;
                        best_j = j;
                    }
                }
                out[o * inner + ii] = best_v;
                argmax[o * inner + ii] = best_j;
            }
        }
        drop(src);

        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, out_shape, false);
        }
        let orig_shape = self.shape().to_vec();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let mut gx = vec![0.0f32; outer * dim_size * inner];
            for o in 0..outer {
                for ii in 0..inner {
                    let pos = o * inner + ii;
                    let j = argmax[pos];
                    gx[(o * dim_size + j) * inner + ii] = g[pos];
                }
            }
            vec![Some(Tensor::from_vec(gx, &orig_shape))]
        });
        Self::from_op(out, out_shape, vec![self.clone()], backward_fn)
    }

    /// Minimum values along dimension `dim` (routes gradient to the first minimum index on ties).
    pub fn min_dim(&self, dim: usize, keepdim: bool) -> Self {
        assert!(
            dim < self.ndim(),
            "min_dim {dim} out of bounds for rank {}",
            self.ndim()
        );
        let dim_size = self.shape()[dim];
        assert!(dim_size > 0, "min_dim requires non-empty reduction axis");
        let outer: usize = self.shape()[..dim].iter().product();
        let inner: usize = self.shape()[dim + 1..].iter().product();
        let out_shape = reduced_shape(self.shape(), dim, keepdim);

        let src = self.data_read();
        let mut out = vec![f32::INFINITY; outer * inner];
        let mut argmin = vec![0usize; outer * inner];
        for o in 0..outer {
            for ii in 0..inner {
                let mut best_v = src[o * dim_size * inner + ii];
                let mut best_j = 0usize;
                for j in 1..dim_size {
                    let v = src[(o * dim_size + j) * inner + ii];
                    if v < best_v {
                        best_v = v;
                        best_j = j;
                    }
                }
                out[o * inner + ii] = best_v;
                argmin[o * inner + ii] = best_j;
            }
        }
        drop(src);

        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, out_shape, false);
        }
        let orig_shape = self.shape().to_vec();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let mut gx = vec![0.0f32; outer * dim_size * inner];
            for o in 0..outer {
                for ii in 0..inner {
                    let pos = o * inner + ii;
                    let j = argmin[pos];
                    gx[(o * dim_size + j) * inner + ii] = g[pos];
                }
            }
            vec![Some(Tensor::from_vec(gx, &orig_shape))]
        });
        Self::from_op(out, out_shape, vec![self.clone()], backward_fn)
    }

    /// Variance along dimension `dim` (Bessel-corrected if `unbiased == true`).
    pub fn var_dim(&self, dim: usize, keepdim: bool, unbiased: bool) -> Self {
        assert!(
            dim < self.ndim(),
            "var_dim {dim} out of bounds for rank {}",
            self.ndim()
        );
        let dim_size = self.shape()[dim];
        assert!(dim_size > 0, "var_dim requires non-empty reduction axis");
        let denom = if unbiased {
            (dim_size as isize - 1) as f32
        } else {
            dim_size as f32
        };

        let outer: usize = self.shape()[..dim].iter().product();
        let inner: usize = self.shape()[dim + 1..].iter().product();
        let out_shape = reduced_shape(self.shape(), dim, keepdim);

        let src = self.data_read();
        let mut means = vec![0.0f32; outer * inner];
        for o in 0..outer {
            for j in 0..dim_size {
                let src_off = (o * dim_size + j) * inner;
                let m_off = o * inner;
                for ii in 0..inner {
                    means[m_off + ii] += src[src_off + ii];
                }
            }
        }
        let inv_n = 1.0 / (dim_size as f32);
        for m in means.iter_mut() {
            *m *= inv_n;
        }

        let mut out = vec![0.0f32; outer * inner];
        for o in 0..outer {
            let m_off = o * inner;
            for j in 0..dim_size {
                let src_off = (o * dim_size + j) * inner;
                for ii in 0..inner {
                    let d = src[src_off + ii] - means[m_off + ii];
                    out[m_off + ii] += d * d;
                }
            }
        }
        for v in out.iter_mut() {
            *v = if denom > 0.0 { *v / denom } else { f32::NAN };
        }
        let x_saved = src.clone();
        drop(src);

        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, out_shape, false);
        }
        let orig_shape = self.shape().to_vec();
        let scale = if denom > 0.0 { 2.0 / denom } else { f32::NAN };
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let mut gx = vec![0.0f32; outer * dim_size * inner];
            for o in 0..outer {
                let m_off = o * inner;
                for j in 0..dim_size {
                    let off = (o * dim_size + j) * inner;
                    for ii in 0..inner {
                        gx[off + ii] =
                            scale * (x_saved[off + ii] - means[m_off + ii]) * g[m_off + ii];
                    }
                }
            }
            vec![Some(Tensor::from_vec(gx, &orig_shape))]
        });
        Self::from_op(out, out_shape, vec![self.clone()], backward_fn)
    }

    /// Numerically stable `log(sum(exp(x)))` along dimension `dim`, delegating to
    /// [`softmush_softmax::logsumexp_f32`].
    pub fn logsumexp(&self, dim: usize, keepdim: bool) -> Self {
        assert!(
            dim < self.ndim(),
            "logsumexp dim {dim} out of bounds for rank {}",
            self.ndim()
        );
        let outer: usize = self.shape()[..dim].iter().product();
        let dim_size = self.shape()[dim];
        let inner: usize = self.shape()[dim + 1..].iter().product();
        let out_shape = reduced_shape(self.shape(), dim, keepdim);

        let src = self.data_read();
        let mut out = vec![0.0f32; outer * inner];
        if inner == 1 {
            for (o, dst) in out.iter_mut().enumerate().take(outer) {
                let off = o * dim_size;
                *dst = logsumexp_f32(&src[off..off + dim_size]);
            }
        } else {
            let mut row = vec![0.0f32; dim_size];
            for o in 0..outer {
                for ii in 0..inner {
                    for j in 0..dim_size {
                        row[j] = src[(o * dim_size + j) * inner + ii];
                    }
                    out[o * inner + ii] = logsumexp_f32(&row);
                }
            }
        }
        let x_saved = src.clone();
        drop(src);

        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, out_shape, false);
        }
        let orig_shape = self.shape().to_vec();
        let lse_saved = out.clone();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let mut gx = vec![0.0f32; outer * dim_size * inner];
            for o in 0..outer {
                let l_off = o * inner;
                for j in 0..dim_size {
                    let off = (o * dim_size + j) * inner;
                    for ii in 0..inner {
                        let p = (x_saved[off + ii] - lse_saved[l_off + ii]).exp();
                        gx[off + ii] = g[l_off + ii] * p;
                    }
                }
            }
            vec![Some(Tensor::from_vec(gx, &orig_shape))]
        });
        Self::from_op(out, out_shape, vec![self.clone()], backward_fn)
    }

    /// Global L2 (Frobenius) norm `sqrt(sum(x^2))`, returning a 0-D scalar tensor.
    pub fn norm(&self) -> Self {
        let x = self.to_vec();
        let sum_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let nrm = sum_sq.sqrt() as f32;
        if !Self::should_record(&[self]) {
            return Self::scalar(nrm);
        }
        let orig_shape = self.shape().to_vec();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let gv = grad_out.item();
            let gx: Vec<f32> = if nrm == 0.0 {
                vec![0.0; x.len()]
            } else {
                let scale = gv / nrm;
                x.iter().map(|&v| v * scale).collect()
            };
            vec![Some(Tensor::from_vec(gx, &orig_shape))]
        });
        Self::from_op(vec![nrm], Vec::new(), vec![self.clone()], backward_fn)
    }

    /// Returns the index of the first maximum value along dimension `dim` as a flat `Vec<usize>`
    /// (non-differentiable).
    pub fn argmax_dim(&self, dim: usize) -> Vec<usize> {
        assert!(
            dim < self.ndim(),
            "argmax_dim {dim} out of bounds for rank {}",
            self.ndim()
        );
        let dim_size = self.shape()[dim];
        assert!(dim_size > 0, "argmax_dim requires non-empty reduction axis");
        let outer: usize = self.shape()[..dim].iter().product();
        let inner: usize = self.shape()[dim + 1..].iter().product();

        let src = self.data_read();
        let mut out = vec![0usize; outer * inner];
        for o in 0..outer {
            for ii in 0..inner {
                let mut best_v = src[o * dim_size * inner + ii];
                let mut best_j = 0usize;
                for j in 1..dim_size {
                    let v = src[(o * dim_size + j) * inner + ii];
                    if v > best_v {
                        best_v = v;
                        best_j = j;
                    }
                }
                out[o * inner + ii] = best_j;
            }
        }
        out
    }
}
