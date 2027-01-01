//! Neural network primitive ops: `conv1d` (full/grouped/depthwise + dilated), `embedding`,
//! `layer_norm`, and `rms_norm`, all with exact analytical backward passes.

use crate::autograd::BackwardFn;
use crate::shape::numel;
use crate::Tensor;

/// Embedding table lookup: maps `indices` (of shape `idx_shape`) into rows of `weight` (`[V, D]`),
/// returning `[...idx_shape, D]` with exact `scatter_add` backward to `weight`.
pub fn embedding(indices: &[usize], idx_shape: &[usize], weight: &Tensor) -> Tensor {
    Tensor::embedding(indices, idx_shape, weight)
}

impl Tensor {
    /// 1-D convolution: `self` `[B, C_in, T]`, `weight` `[C_out, C_in / groups, K]`, optional
    /// `bias` `[C_out]` -> `[B, C_out, T_out]`.
    ///
    /// Supports `groups = C_in` (depthwise convolution) and arbitrary `dilation >= 1`, `stride >= 1`,
    /// `padding >= 0`, with exact backward passes for input, weight, and bias.
    pub fn conv1d(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    ) -> Self {
        assert_eq!(
            self.ndim(),
            3,
            "conv1d input must be 3-D [B, C_in, T], got {:?}",
            self.shape()
        );
        assert_eq!(
            weight.ndim(),
            3,
            "conv1d weight must be 3-D [C_out, C_in/groups, K], got {:?}",
            weight.shape()
        );
        assert!(stride >= 1, "conv1d stride must be >= 1");
        assert!(dilation >= 1, "conv1d dilation must be >= 1");
        assert!(groups >= 1, "conv1d groups must be >= 1");

        let b_sz = self.shape()[0];
        let c_in = self.shape()[1];
        let t_in = self.shape()[2];

        let c_out = weight.shape()[0];
        let c_in_per_g = weight.shape()[1];
        let k_sz = weight.shape()[2];

        assert!(
            c_in % groups == 0,
            "C_in ({c_in}) must be divisible by groups ({groups})"
        );
        assert!(
            c_out % groups == 0,
            "C_out ({c_out}) must be divisible by groups ({groups})"
        );
        assert_eq!(
            c_in / groups,
            c_in_per_g,
            "weight shape[1] ({c_in_per_g}) != C_in/groups ({})",
            c_in / groups
        );
        if let Some(b) = bias {
            assert_eq!(
                b.shape(),
                &[c_out],
                "conv1d bias must have shape [{c_out}], got {:?}",
                b.shape()
            );
        }

        let eff_k = dilation * (k_sz - 1) + 1;
        let padded_t = t_in + 2 * padding;
        assert!(
            padded_t >= eff_k,
            "conv1d padded input length {padded_t} < effective kernel {eff_k}"
        );
        let t_out = (padded_t - eff_k) / stride + 1;
        let c_out_per_g = c_out / groups;

        let x_data = self.data_read();
        let w_data = weight.data_read();
        let b_data = bias.map(|b| b.to_vec());

        let out_shape = vec![b_sz, c_out, t_out];
        let mut out = vec![0.0f32; b_sz * c_out * t_out];

        for b in 0..b_sz {
            for g in 0..groups {
                for co_rel in 0..c_out_per_g {
                    let co = g * c_out_per_g + co_rel;
                    let out_base = (b * c_out + co) * t_out;
                    if let Some(ref bv) = b_data {
                        let bias_val = bv[co];
                        for dst in &mut out[out_base..out_base + t_out] {
                            *dst = bias_val;
                        }
                    }
                    for ci_rel in 0..c_in_per_g {
                        let ci = g * c_in_per_g + ci_rel;
                        let x_base = (b * c_in + ci) * t_in;
                        let w_base = (co * c_in_per_g + ci_rel) * k_sz;
                        for k in 0..k_sz {
                            let wv = w_data[w_base + k];
                            let k_off = (k * dilation) as isize - padding as isize;
                            for to in 0..t_out {
                                let ti = (to * stride) as isize + k_off;
                                if ti >= 0 && (ti as usize) < t_in {
                                    out[out_base + to] += x_data[x_base + ti as usize] * wv;
                                }
                            }
                        }
                    }
                }
            }
        }
        drop(x_data);
        drop(w_data);

        let mut check_inputs: Vec<&Tensor> = vec![self, weight];
        if let Some(b) = bias {
            check_inputs.push(b);
        }
        if !Self::should_record(&check_inputs) {
            return Self::new_leaf(out, out_shape, false);
        }

        let x_req = self.requires_grad();
        let w_req = weight.requires_grad();
        let b_req = bias.map(|b| b.requires_grad()).unwrap_or(false);
        let has_bias = bias.is_some();

        let x_saved = if w_req { Some(self.to_vec()) } else { None };
        let w_saved = if x_req { Some(weight.to_vec()) } else { None };
        let x_shape = self.shape().to_vec();
        let w_shape = weight.shape().to_vec();

        let mut inputs = vec![self.clone(), weight.clone()];
        if let Some(b) = bias {
            inputs.push(b.clone());
        }

        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let go = grad_out.data_read();

            let gx = if x_req {
                let wv_all = w_saved.as_ref().unwrap();
                let mut grad_x = vec![0.0f32; b_sz * c_in * t_in];
                for b in 0..b_sz {
                    for g in 0..groups {
                        for co_rel in 0..c_out_per_g {
                            let co = g * c_out_per_g + co_rel;
                            let go_base = (b * c_out + co) * t_out;
                            for ci_rel in 0..c_in_per_g {
                                let ci = g * c_in_per_g + ci_rel;
                                let gx_base = (b * c_in + ci) * t_in;
                                let w_base = (co * c_in_per_g + ci_rel) * k_sz;
                                for k in 0..k_sz {
                                    let wv = wv_all[w_base + k];
                                    let k_off = (k * dilation) as isize - padding as isize;
                                    for to in 0..t_out {
                                        let ti = (to * stride) as isize + k_off;
                                        if ti >= 0 && (ti as usize) < t_in {
                                            grad_x[gx_base + ti as usize] += go[go_base + to] * wv;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Some(Tensor::from_vec(grad_x, &x_shape))
            } else {
                None
            };

            let gw = if w_req {
                let xv_all = x_saved.as_ref().unwrap();
                let mut grad_w = vec![0.0f32; c_out * c_in_per_g * k_sz];
                for b in 0..b_sz {
                    for g in 0..groups {
                        for co_rel in 0..c_out_per_g {
                            let co = g * c_out_per_g + co_rel;
                            let go_base = (b * c_out + co) * t_out;
                            for ci_rel in 0..c_in_per_g {
                                let ci = g * c_in_per_g + ci_rel;
                                let x_base = (b * c_in + ci) * t_in;
                                let w_base = (co * c_in_per_g + ci_rel) * k_sz;
                                for k in 0..k_sz {
                                    let k_off = (k * dilation) as isize - padding as isize;
                                    let mut acc = 0.0f32;
                                    for to in 0..t_out {
                                        let ti = (to * stride) as isize + k_off;
                                        if ti >= 0 && (ti as usize) < t_in {
                                            acc += go[go_base + to] * xv_all[x_base + ti as usize];
                                        }
                                    }
                                    grad_w[w_base + k] += acc;
                                }
                            }
                        }
                    }
                }
                Some(Tensor::from_vec(grad_w, &w_shape))
            } else {
                None
            };

            let mut result = vec![gx, gw];
            if has_bias {
                let gb = if b_req {
                    let mut grad_b = vec![0.0f32; c_out];
                    for b in 0..b_sz {
                        for (co, gb_co) in grad_b.iter_mut().enumerate().take(c_out) {
                            let go_base = (b * c_out + co) * t_out;
                            let s: f32 = go[go_base..go_base + t_out].iter().copied().sum();
                            *gb_co += s;
                        }
                    }
                    Some(Tensor::from_vec(grad_b, &[c_out]))
                } else {
                    None
                };
                result.push(gb);
            }
            result
        });

        Self::from_op(out, out_shape, inputs, backward_fn)
    }

    /// Embedding table lookup: maps `indices` (shape `idx_shape`) into rows of `weight` (`[V, D]`),
    /// returning `[...idx_shape, D]` with exact `scatter_add` backward to `weight`.
    pub fn embedding(indices: &[usize], idx_shape: &[usize], weight: &Tensor) -> Self {
        assert_eq!(
            weight.ndim(),
            2,
            "embedding weight must be 2-D [V, D], got {:?}",
            weight.shape()
        );
        assert_eq!(
            indices.len(),
            numel(idx_shape),
            "embedding indices len {} != numel({idx_shape:?})",
            indices.len()
        );
        let vocab = weight.shape()[0];
        let dim = weight.shape()[1];
        let mut out_shape = idx_shape.to_vec();
        out_shape.push(dim);

        let w = weight.data_read();
        let mut out = vec![0.0f32; indices.len() * dim];
        for (i, &idx) in indices.iter().enumerate() {
            assert!(
                idx < vocab,
                "embedding index {idx} out of bounds for vocab size {vocab}"
            );
            out[i * dim..(i + 1) * dim].copy_from_slice(&w[idx * dim..(idx + 1) * dim]);
        }
        drop(w);

        if !Self::should_record(&[weight]) {
            return Self::new_leaf(out, out_shape, false);
        }
        let idx_saved = indices.to_vec();
        let w_shape = weight.shape().to_vec();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let mut gw = vec![0.0f32; vocab * dim];
            for (i, &idx) in idx_saved.iter().enumerate() {
                let src = &g[i * dim..(i + 1) * dim];
                let dst = &mut gw[idx * dim..(idx + 1) * dim];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d += s;
                }
            }
            vec![Some(Tensor::from_vec(gw, &w_shape))]
        });
        Self::from_op(out, out_shape, vec![weight.clone()], backward_fn)
    }

    /// Layer Normalization over the last dimension `D` with optional affine `weight` (`[D]`) and
    /// `bias` (`[D]`), and exact analytical backward pass.
    pub fn layer_norm(&self, weight: Option<&Tensor>, bias: Option<&Tensor>, eps: f32) -> Self {
        assert!(self.ndim() >= 1, "layer_norm requires ndim >= 1");
        let d = *self.shape().last().unwrap();
        assert!(d > 0, "layer_norm requires last dim > 0");
        if let Some(w) = weight {
            assert_eq!(w.shape(), &[d], "layer_norm weight shape mismatch");
        }
        if let Some(b) = bias {
            assert_eq!(b.shape(), &[d], "layer_norm bias shape mismatch");
        }

        let rows = self.numel() / d;
        let x = self.data_read();
        let w_vec = weight.map(|w| w.to_vec());
        let b_vec = bias.map(|b| b.to_vec());

        let mut out = vec![0.0f32; x.len()];
        let mut x_hat = vec![0.0f32; x.len()];
        let mut inv_std = vec![0.0f32; rows];
        let inv_d = 1.0 / (d as f32);

        for (r, istd_slot) in inv_std.iter_mut().enumerate().take(rows) {
            let off = r * d;
            let row = &x[off..off + d];
            let mean = row.iter().copied().sum::<f32>() * inv_d;
            let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_d;
            let istd = 1.0 / (var + eps).sqrt();
            *istd_slot = istd;
            for j in 0..d {
                let xh = (row[j] - mean) * istd;
                x_hat[off + j] = xh;
                let mut y = xh;
                if let Some(ref wv) = w_vec {
                    y *= wv[j];
                }
                if let Some(ref bv) = b_vec {
                    y += bv[j];
                }
                out[off + j] = y;
            }
        }
        drop(x);

        let mut check_inputs: Vec<&Tensor> = vec![self];
        if let Some(w) = weight {
            check_inputs.push(w);
        }
        if let Some(b) = bias {
            check_inputs.push(b);
        }
        let shape = self.shape().to_vec();
        if !Self::should_record(&check_inputs) {
            return Self::new_leaf(out, shape, false);
        }

        let x_req = self.requires_grad();
        let w_req = weight.map(|w| w.requires_grad()).unwrap_or(false);
        let b_req = bias.map(|b| b.requires_grad()).unwrap_or(false);
        let has_w = weight.is_some();
        let has_b = bias.is_some();

        let mut inputs = vec![self.clone()];
        if let Some(w) = weight {
            inputs.push(w.clone());
        }
        if let Some(b) = bias {
            inputs.push(b.clone());
        }

        let shape_saved = shape.clone();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let mut grad_x = if x_req {
                vec![0.0f32; rows * d]
            } else {
                Vec::new()
            };
            let mut grad_w = if w_req { vec![0.0f32; d] } else { Vec::new() };
            let mut grad_b = if b_req { vec![0.0f32; d] } else { Vec::new() };

            for (r, &istd) in inv_std.iter().enumerate().take(rows) {
                let off = r * d;
                let dy = &g[off..off + d];
                let xh = &x_hat[off..off + d];

                if b_req {
                    for j in 0..d {
                        grad_b[j] += dy[j];
                    }
                }
                if w_req {
                    for j in 0..d {
                        grad_w[j] += dy[j] * xh[j];
                    }
                }
                if x_req {
                    let mut sum_dxh = 0.0f32;
                    let mut sum_dxh_xh = 0.0f32;
                    for j in 0..d {
                        let dxh = match w_vec {
                            Some(ref wv) => dy[j] * wv[j],
                            None => dy[j],
                        };
                        sum_dxh += dxh;
                        sum_dxh_xh += dxh * xh[j];
                    }
                    let factor = istd * inv_d;
                    let df = d as f32;
                    for j in 0..d {
                        let dxh = match w_vec {
                            Some(ref wv) => dy[j] * wv[j],
                            None => dy[j],
                        };
                        grad_x[off + j] = factor * (df * dxh - sum_dxh - xh[j] * sum_dxh_xh);
                    }
                }
            }

            let mut res = vec![if x_req {
                Some(Tensor::from_vec(grad_x, &shape_saved))
            } else {
                None
            }];
            if has_w {
                res.push(if w_req {
                    Some(Tensor::from_vec(grad_w, &[d]))
                } else {
                    None
                });
            }
            if has_b {
                res.push(if b_req {
                    Some(Tensor::from_vec(grad_b, &[d]))
                } else {
                    None
                });
            }
            res
        });

        Self::from_op(out, shape, inputs, backward_fn)
    }

    /// Root Mean Square Normalization over the last dimension `D` with optional scale `weight`
    /// (`[D]`) and exact analytical backward pass.
    pub fn rms_norm(&self, weight: Option<&Tensor>, eps: f32) -> Self {
        assert!(self.ndim() >= 1, "rms_norm requires ndim >= 1");
        let d = *self.shape().last().unwrap();
        assert!(d > 0, "rms_norm requires last dim > 0");
        if let Some(w) = weight {
            assert_eq!(w.shape(), &[d], "rms_norm weight shape mismatch");
        }

        let rows = self.numel() / d;
        let x = self.data_read();
        let w_vec = weight.map(|w| w.to_vec());

        let mut out = vec![0.0f32; x.len()];
        let mut x_hat = vec![0.0f32; x.len()];
        let mut inv_rms = vec![0.0f32; rows];
        let inv_d = 1.0 / (d as f32);

        for (r, irms_slot) in inv_rms.iter_mut().enumerate().take(rows) {
            let off = r * d;
            let row = &x[off..off + d];
            let ms = row.iter().map(|&v| v * v).sum::<f32>() * inv_d;
            let irms = 1.0 / (ms + eps).sqrt();
            *irms_slot = irms;
            for j in 0..d {
                let xh = row[j] * irms;
                x_hat[off + j] = xh;
                out[off + j] = match w_vec {
                    Some(ref wv) => xh * wv[j],
                    None => xh,
                };
            }
        }
        drop(x);

        let mut check_inputs: Vec<&Tensor> = vec![self];
        if let Some(w) = weight {
            check_inputs.push(w);
        }
        let shape = self.shape().to_vec();
        if !Self::should_record(&check_inputs) {
            return Self::new_leaf(out, shape, false);
        }

        let x_req = self.requires_grad();
        let w_req = weight.map(|w| w.requires_grad()).unwrap_or(false);
        let has_w = weight.is_some();

        let mut inputs = vec![self.clone()];
        if let Some(w) = weight {
            inputs.push(w.clone());
        }

        let shape_saved = shape.clone();
        let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
            let g = grad_out.data_read();
            let mut grad_x = if x_req {
                vec![0.0f32; rows * d]
            } else {
                Vec::new()
            };
            let mut grad_w = if w_req { vec![0.0f32; d] } else { Vec::new() };

            for (r, &irms) in inv_rms.iter().enumerate().take(rows) {
                let off = r * d;
                let dy = &g[off..off + d];
                let xh = &x_hat[off..off + d];

                if w_req {
                    for j in 0..d {
                        grad_w[j] += dy[j] * xh[j];
                    }
                }
                if x_req {
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        let dxh = match w_vec {
                            Some(ref wv) => dy[j] * wv[j],
                            None => dy[j],
                        };
                        dot += dxh * xh[j];
                    }
                    let mean_dot = dot * inv_d;
                    for j in 0..d {
                        let dxh = match w_vec {
                            Some(ref wv) => dy[j] * wv[j],
                            None => dy[j],
                        };
                        grad_x[off + j] = irms * (dxh - xh[j] * mean_dot);
                    }
                }
            }

            let mut res = vec![if x_req {
                Some(Tensor::from_vec(grad_x, &shape_saved))
            } else {
                None
            }];
            if has_w {
                res.push(if w_req {
                    Some(Tensor::from_vec(grad_w, &[d]))
                } else {
                    None
                });
            }
            res
        });

        Self::from_op(out, shape, inputs, backward_fn)
    }
}
