//! Elementwise binary (with full NumPy broadcasting), unary, and scalar ops + Rust operators.

use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::autograd::BackwardFn;
use crate::shape::{broadcast_shape, for_each_broadcast2, numel, unbroadcast_data};
use crate::Tensor;

impl Tensor {
    /// Elementwise addition with full NumPy broadcasting.
    pub fn add(&self, other: &Tensor) -> Self {
        let out_shape = broadcast_shape(self.shape(), other.shape());
        let out_n = numel(&out_shape);
        let a = self.data_read();
        let b = other.data_read();
        let mut out = vec![0.0f32; out_n];
        if self.shape() == other.shape() {
            for ((dst, &va), &vb) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
                *dst = va + vb;
            }
        } else {
            for_each_broadcast2(self.shape(), other.shape(), &out_shape, |io, ia, ib| {
                out[io] = a[ia] + b[ib];
            });
        }
        drop(a);
        drop(b);

        if !Self::should_record(&[self, other]) {
            return Self::new_leaf(out, out_shape, false);
        }
        let a_req = self.requires_grad();
        let b_req = other.requires_grad();
        let a_shape = self.shape().to_vec();
        let b_shape = other.shape().to_vec();
        let out_shape_saved = out_shape.clone();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let ga = if a_req {
                Some(Tensor::from_vec(
                    unbroadcast_data(&g, &out_shape_saved, &a_shape),
                    &a_shape,
                ))
            } else {
                None
            };
            let gb = if b_req {
                Some(Tensor::from_vec(
                    unbroadcast_data(&g, &out_shape_saved, &b_shape),
                    &b_shape,
                ))
            } else {
                None
            };
            vec![ga, gb]
        });
        Self::from_op(
            out,
            out_shape,
            vec![self.clone(), other.clone()],
            backward_fn,
        )
    }

    /// Elementwise subtraction with full NumPy broadcasting.
    pub fn sub(&self, other: &Tensor) -> Self {
        let out_shape = broadcast_shape(self.shape(), other.shape());
        let out_n = numel(&out_shape);
        let a = self.data_read();
        let b = other.data_read();
        let mut out = vec![0.0f32; out_n];
        if self.shape() == other.shape() {
            for ((dst, &va), &vb) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
                *dst = va - vb;
            }
        } else {
            for_each_broadcast2(self.shape(), other.shape(), &out_shape, |io, ia, ib| {
                out[io] = a[ia] - b[ib];
            });
        }
        drop(a);
        drop(b);

        if !Self::should_record(&[self, other]) {
            return Self::new_leaf(out, out_shape, false);
        }
        let a_req = self.requires_grad();
        let b_req = other.requires_grad();
        let a_shape = self.shape().to_vec();
        let b_shape = other.shape().to_vec();
        let out_shape_saved = out_shape.clone();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let ga = if a_req {
                Some(Tensor::from_vec(
                    unbroadcast_data(&g, &out_shape_saved, &a_shape),
                    &a_shape,
                ))
            } else {
                None
            };
            let gb = if b_req {
                let neg_g: Vec<f32> = g.iter().map(|&v| -v).collect();
                Some(Tensor::from_vec(
                    unbroadcast_data(&neg_g, &out_shape_saved, &b_shape),
                    &b_shape,
                ))
            } else {
                None
            };
            vec![ga, gb]
        });
        Self::from_op(
            out,
            out_shape,
            vec![self.clone(), other.clone()],
            backward_fn,
        )
    }

    /// Elementwise multiplication with full NumPy broadcasting.
    pub fn mul(&self, other: &Tensor) -> Self {
        let out_shape = broadcast_shape(self.shape(), other.shape());
        let out_n = numel(&out_shape);
        let a = self.data_read();
        let b = other.data_read();
        let mut out = vec![0.0f32; out_n];
        if self.shape() == other.shape() {
            for ((dst, &va), &vb) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
                *dst = va * vb;
            }
        } else {
            for_each_broadcast2(self.shape(), other.shape(), &out_shape, |io, ia, ib| {
                out[io] = a[ia] * b[ib];
            });
        }
        drop(a);
        drop(b);

        if !Self::should_record(&[self, other]) {
            return Self::new_leaf(out, out_shape, false);
        }
        let a_req = self.requires_grad();
        let b_req = other.requires_grad();
        let a_saved = if b_req { Some(self.to_vec()) } else { None };
        let b_saved = if a_req { Some(other.to_vec()) } else { None };
        let a_shape = self.shape().to_vec();
        let b_shape = other.shape().to_vec();
        let out_shape_saved = out_shape.clone();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let same_shape = a_shape == b_shape && a_shape == out_shape_saved;
            let ga = if a_req {
                let bv = b_saved.as_ref().unwrap();
                if same_shape {
                    let buf: Vec<f32> = g.iter().zip(bv.iter()).map(|(&gv, &b)| gv * b).collect();
                    Some(Tensor::from_vec(buf, &a_shape))
                } else {
                    let mut buf = vec![0.0f32; numel(&a_shape)];
                    for_each_broadcast2(&a_shape, &b_shape, &out_shape_saved, |io, ia, ib| {
                        buf[ia] += g[io] * bv[ib];
                    });
                    Some(Tensor::from_vec(buf, &a_shape))
                }
            } else {
                None
            };
            let gb = if b_req {
                let av = a_saved.as_ref().unwrap();
                if same_shape {
                    let buf: Vec<f32> = g.iter().zip(av.iter()).map(|(&gv, &a)| gv * a).collect();
                    Some(Tensor::from_vec(buf, &b_shape))
                } else {
                    let mut buf = vec![0.0f32; numel(&b_shape)];
                    for_each_broadcast2(&a_shape, &b_shape, &out_shape_saved, |io, ia, ib| {
                        buf[ib] += g[io] * av[ia];
                    });
                    Some(Tensor::from_vec(buf, &b_shape))
                }
            } else {
                None
            };
            vec![ga, gb]
        });
        Self::from_op(
            out,
            out_shape,
            vec![self.clone(), other.clone()],
            backward_fn,
        )
    }

    /// Elementwise division with full NumPy broadcasting.
    pub fn div(&self, other: &Tensor) -> Self {
        let out_shape = broadcast_shape(self.shape(), other.shape());
        let out_n = numel(&out_shape);
        let a = self.data_read();
        let b = other.data_read();
        let mut out = vec![0.0f32; out_n];
        if self.shape() == other.shape() {
            for ((dst, &va), &vb) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
                *dst = va / vb;
            }
        } else {
            for_each_broadcast2(self.shape(), other.shape(), &out_shape, |io, ia, ib| {
                out[io] = a[ia] / b[ib];
            });
        }
        drop(a);
        drop(b);

        if !Self::should_record(&[self, other]) {
            return Self::new_leaf(out, out_shape, false);
        }
        let a_req = self.requires_grad();
        let b_req = other.requires_grad();
        let a_saved = if b_req { Some(self.to_vec()) } else { None };
        let b_saved = other.to_vec();
        let a_shape = self.shape().to_vec();
        let b_shape = other.shape().to_vec();
        let out_shape_saved = out_shape.clone();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let same_shape = a_shape == b_shape && a_shape == out_shape_saved;
            let ga = if a_req {
                if same_shape {
                    let buf: Vec<f32> = g
                        .iter()
                        .zip(b_saved.iter())
                        .map(|(&gv, &b)| gv / b)
                        .collect();
                    Some(Tensor::from_vec(buf, &a_shape))
                } else {
                    let mut buf = vec![0.0f32; numel(&a_shape)];
                    for_each_broadcast2(&a_shape, &b_shape, &out_shape_saved, |io, ia, ib| {
                        buf[ia] += g[io] / b_saved[ib];
                    });
                    Some(Tensor::from_vec(buf, &a_shape))
                }
            } else {
                None
            };
            let gb = if b_req {
                let av = a_saved.as_ref().unwrap();
                if same_shape {
                    let buf: Vec<f32> = g
                        .iter()
                        .zip(av.iter())
                        .zip(b_saved.iter())
                        .map(|((&gv, &a), &b)| -gv * a / (b * b))
                        .collect();
                    Some(Tensor::from_vec(buf, &b_shape))
                } else {
                    let mut buf = vec![0.0f32; numel(&b_shape)];
                    for_each_broadcast2(&a_shape, &b_shape, &out_shape_saved, |io, ia, ib| {
                        let b = b_saved[ib];
                        buf[ib] += -g[io] * av[ia] / (b * b);
                    });
                    Some(Tensor::from_vec(buf, &b_shape))
                }
            } else {
                None
            };
            vec![ga, gb]
        });
        Self::from_op(
            out,
            out_shape,
            vec![self.clone(), other.clone()],
            backward_fn,
        )
    }

    // --- Unary elementwise ops ---

    /// Elementwise negation `-x`.
    pub fn neg(&self) -> Self {
        let out: Vec<f32> = self.data_read().iter().map(|&v| -v).collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let backward_fn: BackwardFn = Box::new(|grad_out: &Tensor| {
            let gx: Vec<f32> = grad_out.data_read().iter().map(|&v| -v).collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Elementwise absolute value `|x|`.
    pub fn abs(&self) -> Self {
        let x = self.to_vec();
        let out: Vec<f32> = x.iter().map(|&v| v.abs()).collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let gx: Vec<f32> = g
                .iter()
                .zip(x.iter())
                .map(|(&gv, &xv)| {
                    if xv > 0.0 {
                        gv
                    } else if xv < 0.0 {
                        -gv
                    } else {
                        0.0
                    }
                })
                .collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Elementwise power `x^p`.
    pub fn powf(&self, p: f32) -> Self {
        let x = self.to_vec();
        let out: Vec<f32> = x.iter().map(|&v| v.powf(p)).collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let gx: Vec<f32> = if p == 0.0 {
                vec![0.0; g.len()]
            } else {
                g.iter()
                    .zip(x.iter())
                    .map(|(&gv, &xv)| gv * p * xv.powf(p - 1.0))
                    .collect()
            };
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Elementwise square `x * x`.
    pub fn square(&self) -> Self {
        let x = self.to_vec();
        let out: Vec<f32> = x.iter().map(|&v| v * v).collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let gx: Vec<f32> = g
                .iter()
                .zip(x.iter())
                .map(|(&gv, &xv)| 2.0 * xv * gv)
                .collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Elementwise square root `sqrt(x)`.
    pub fn sqrt(&self) -> Self {
        let out: Vec<f32> = self.data_read().iter().map(|&v| v.sqrt()).collect();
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
                .map(|(&gv, &yv)| gv / (2.0 * yv))
                .collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Elementwise reciprocal square root `1 / sqrt(x)`.
    pub fn rsqrt(&self) -> Self {
        let out: Vec<f32> = self.data_read().iter().map(|&v| 1.0 / v.sqrt()).collect();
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
                .map(|(&gv, &yv)| -0.5 * gv * yv * yv * yv)
                .collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Elementwise exponential `exp(x)`.
    pub fn exp(&self) -> Self {
        let out: Vec<f32> = self.data_read().iter().map(|&v| v.exp()).collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let y = out.clone();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let gx: Vec<f32> = g.iter().zip(y.iter()).map(|(&gv, &yv)| gv * yv).collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Elementwise natural logarithm `ln(x)`.
    pub fn ln(&self) -> Self {
        let x = self.to_vec();
        let out: Vec<f32> = x.iter().map(|&v| v.ln()).collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let gx: Vec<f32> = g.iter().zip(x.iter()).map(|(&gv, &xv)| gv / xv).collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Elementwise `ln(1 + x)`.
    pub fn log1p(&self) -> Self {
        let x = self.to_vec();
        let out: Vec<f32> = x.iter().map(|&v| v.ln_1p()).collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let gx: Vec<f32> = g
                .iter()
                .zip(x.iter())
                .map(|(&gv, &xv)| gv / (1.0 + xv))
                .collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Elementwise `floor(x)` (zero gradient almost everywhere).
    pub fn floor(&self) -> Self {
        let out: Vec<f32> = self.data_read().iter().map(|&v| v.floor()).collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let backward_fn: BackwardFn =
            Box::new(|grad_out: &Tensor| vec![Some(Tensor::zeros(grad_out.shape()))]);
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Elementwise `sign(x)` (`+1`, `-1`, or `0`; zero gradient).
    pub fn sign(&self) -> Self {
        let out: Vec<f32> = self
            .data_read()
            .iter()
            .map(|&v| {
                if v > 0.0 {
                    1.0
                } else if v < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            })
            .collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let backward_fn: BackwardFn =
            Box::new(|grad_out: &Tensor| vec![Some(Tensor::zeros(grad_out.shape()))]);
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Elementwise clamp into `[min, max]`.
    pub fn clamp(&self, min: f32, max: f32) -> Self {
        assert!(min <= max, "clamp requires min ({min}) <= max ({max})");
        let x = self.to_vec();
        let out: Vec<f32> = x.iter().map(|&v| v.clamp(min, max)).collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let gx: Vec<f32> = g
                .iter()
                .zip(x.iter())
                .map(|(&gv, &xv)| if xv >= min && xv <= max { gv } else { 0.0 })
                .collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Elementwise lower clamp `max(x, min)`.
    pub fn clamp_min(&self, min: f32) -> Self {
        let x = self.to_vec();
        let out: Vec<f32> = x.iter().map(|&v| v.max(min)).collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let gx: Vec<f32> = g
                .iter()
                .zip(x.iter())
                .map(|(&gv, &xv)| if xv >= min { gv } else { 0.0 })
                .collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Elementwise upper clamp `min(x, max)`.
    pub fn clamp_max(&self, max: f32) -> Self {
        let x = self.to_vec();
        let out: Vec<f32> = x.iter().map(|&v| v.min(max)).collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let gx: Vec<f32> = g
                .iter()
                .zip(x.iter())
                .map(|(&gv, &xv)| if xv <= max { gv } else { 0.0 })
                .collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    // --- Scalar ops ---

    /// Adds a scalar constant `s` to every element.
    pub fn add_scalar(&self, s: f32) -> Self {
        let out: Vec<f32> = self.data_read().iter().map(|&v| v + s).collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let backward_fn: BackwardFn =
            Box::new(|grad_out: &Tensor| vec![Some(grad_out.clone_detached())]);
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Subtracts a scalar constant `s` from every element.
    pub fn sub_scalar(&self, s: f32) -> Self {
        self.add_scalar(-s)
    }

    /// Multiplies every element by scalar constant `s`.
    pub fn mul_scalar(&self, s: f32) -> Self {
        let out: Vec<f32> = self.data_read().iter().map(|&v| v * s).collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let gx: Vec<f32> = grad_out.data_read().iter().map(|&v| v * s).collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }

    /// Divides every element by scalar constant `s`.
    pub fn div_scalar(&self, s: f32) -> Self {
        let inv = 1.0 / s;
        let out: Vec<f32> = self.data_read().iter().map(|&v| v / s).collect();
        let shape = self.shape().to_vec();
        if !Self::should_record(&[self]) {
            return Self::new_leaf(out, shape, false);
        }
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let gx: Vec<f32> = grad_out.data_read().iter().map(|&v| v * inv).collect();
            vec![Some(Tensor::from_vec(gx, grad_out.shape()))]
        });
        Self::from_op(out, shape, vec![self.clone()], backward_fn)
    }
}

// --- Rust Operator Overloading ---

impl Add<&Tensor> for &Tensor {
    type Output = Tensor;
    fn add(self, rhs: &Tensor) -> Tensor {
        Tensor::add(self, rhs)
    }
}

impl Add<Tensor> for Tensor {
    type Output = Tensor;
    fn add(self, rhs: Tensor) -> Tensor {
        Tensor::add(&self, &rhs)
    }
}

impl Add<&Tensor> for Tensor {
    type Output = Tensor;
    fn add(self, rhs: &Tensor) -> Tensor {
        Tensor::add(&self, rhs)
    }
}

impl Add<Tensor> for &Tensor {
    type Output = Tensor;
    fn add(self, rhs: Tensor) -> Tensor {
        Tensor::add(self, &rhs)
    }
}

impl Sub<&Tensor> for &Tensor {
    type Output = Tensor;
    fn sub(self, rhs: &Tensor) -> Tensor {
        Tensor::sub(self, rhs)
    }
}

impl Sub<Tensor> for Tensor {
    type Output = Tensor;
    fn sub(self, rhs: Tensor) -> Tensor {
        Tensor::sub(&self, &rhs)
    }
}

impl Sub<&Tensor> for Tensor {
    type Output = Tensor;
    fn sub(self, rhs: &Tensor) -> Tensor {
        Tensor::sub(&self, rhs)
    }
}

impl Sub<Tensor> for &Tensor {
    type Output = Tensor;
    fn sub(self, rhs: Tensor) -> Tensor {
        Tensor::sub(self, &rhs)
    }
}

impl Mul<&Tensor> for &Tensor {
    type Output = Tensor;
    fn mul(self, rhs: &Tensor) -> Tensor {
        Tensor::mul(self, rhs)
    }
}

impl Mul<Tensor> for Tensor {
    type Output = Tensor;
    fn mul(self, rhs: Tensor) -> Tensor {
        Tensor::mul(&self, &rhs)
    }
}

impl Mul<&Tensor> for Tensor {
    type Output = Tensor;
    fn mul(self, rhs: &Tensor) -> Tensor {
        Tensor::mul(&self, rhs)
    }
}

impl Mul<Tensor> for &Tensor {
    type Output = Tensor;
    fn mul(self, rhs: Tensor) -> Tensor {
        Tensor::mul(self, &rhs)
    }
}

impl Div<&Tensor> for &Tensor {
    type Output = Tensor;
    fn div(self, rhs: &Tensor) -> Tensor {
        Tensor::div(self, rhs)
    }
}

impl Div<Tensor> for Tensor {
    type Output = Tensor;
    fn div(self, rhs: Tensor) -> Tensor {
        Tensor::div(&self, &rhs)
    }
}

impl Div<&Tensor> for Tensor {
    type Output = Tensor;
    fn div(self, rhs: &Tensor) -> Tensor {
        Tensor::div(&self, rhs)
    }
}

impl Div<Tensor> for &Tensor {
    type Output = Tensor;
    fn div(self, rhs: Tensor) -> Tensor {
        Tensor::div(self, &rhs)
    }
}

impl Neg for &Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        Tensor::neg(self)
    }
}

impl Neg for Tensor {
    type Output = Tensor;
    fn neg(self) -> Tensor {
        Tensor::neg(&self)
    }
}
