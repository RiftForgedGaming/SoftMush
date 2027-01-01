//! Lion sign-momentum optimizer (`LionOpt`) with optional sparse top-k row updates.
//!
//! Exact port of `test_optimizer_shootout.py::LionOpt`:
//! single `fp32` momentum state (`4 bytes/param`, `-50%` vs `AdamW`), zero `sqrt`, zero divide.

use std::io;

use softmush_core::{StateDict, Tensor};

use crate::{dedup_params, Optimizer};

/// PyTorch-compatible sign function returning `-1.0`, `0.0`, or `+1.0`.
#[inline]
fn sign_zero(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Lion optimizer with single `fp32` momentum buffer (`4 bytes/param`) and optional
/// `sparse_row_keep < 1.0` top-k row energy masking on 2D matrices with `min(r, c) >= 32`.
#[derive(Debug)]
pub struct LionOpt {
    params: Vec<Tensor>,
    base_lr: f32,
    lr_scale: f32,
    beta1: f32,
    beta2: f32,
    weight_decay: f32,
    sparse_row_keep: f32,
    m: Vec<Vec<f32>>,
    step_count: u64,
}

impl LionOpt {
    /// Creates a `LionOpt` with default `betas = (0.9, 0.99)` and `sparse_row_keep = 1.0`.
    pub fn new(params: Vec<Tensor>, lr: f32, weight_decay: f32) -> Self {
        Self::with_config(params, lr, (0.9, 0.99), weight_decay, 1.0)
    }

    /// Creates a `LionOpt` with explicit `betas`, `weight_decay`, and `sparse_row_keep` in `(0, 1]`.
    pub fn with_config(
        params: Vec<Tensor>,
        lr: f32,
        betas: (f32, f32),
        weight_decay: f32,
        sparse_row_keep: f32,
    ) -> Self {
        let params = dedup_params(params);
        let m = params.iter().map(|p| vec![0.0f32; p.numel()]).collect();
        Self {
            params,
            base_lr: lr,
            lr_scale: 1.0,
            beta1: betas.0,
            beta2: betas.1,
            weight_decay,
            sparse_row_keep,
            m,
            step_count: 0,
        }
    }

    /// Returns the effective learning rate (`base_lr * lr_scale`).
    #[inline]
    pub fn lr(&self) -> f32 {
        self.base_lr * self.lr_scale
    }

    /// Returns `(beta1, beta2)`.
    #[inline]
    pub fn betas(&self) -> (f32, f32) {
        (self.beta1, self.beta2)
    }

    /// Returns the decoupled weight-decay coefficient.
    #[inline]
    pub fn weight_decay(&self) -> f32 {
        self.weight_decay
    }

    /// Returns the `sparse_row_keep` fraction.
    #[inline]
    pub fn sparse_row_keep(&self) -> f32 {
        self.sparse_row_keep
    }

    /// Returns the number of `step()` calls performed so far.
    #[inline]
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    /// Exports optimizer state into a `.smpt`-compatible [`StateDict`].
    pub fn state_dict(&self) -> StateDict {
        let mut sd = StateDict::new();
        sd.set_meta("opt_type", "lion");
        sd.set_meta("step_count", self.step_count.to_string());
        sd.set_meta("num_params", self.params.len().to_string());
        sd.set_meta("lr_scale", self.lr_scale.to_bits().to_string());
        for (i, p) in self.params.iter().enumerate() {
            sd.insert(
                format!("m.{i}"),
                Tensor::from_vec(self.m[i].clone(), p.shape()),
            );
        }
        sd
    }

    /// Restores optimizer state from a [`StateDict`] produced by [`LionOpt::state_dict`].
    pub fn load_state_dict(&mut self, sd: &StateDict) -> io::Result<()> {
        let num_params: usize = sd
            .get_meta("num_params")
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing lion num_params"))?
            .parse()
            .map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("bad num_params: {e}"))
            })?;
        if num_params != self.params.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "lion param count mismatch: checkpoint has {num_params}, optimizer has {}",
                    self.params.len()
                ),
            ));
        }
        if let Some(sc) = sd.get_meta("step_count") {
            self.step_count = sc.parse().map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("bad step_count: {e}"))
            })?;
        }
        if let Some(ls) = sd.get_meta("lr_scale") {
            let bits: u32 = ls.parse().map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("bad lr_scale: {e}"))
            })?;
            self.lr_scale = f32::from_bits(bits);
        }
        for i in 0..self.params.len() {
            let key = format!("m.{i}");
            let mt = sd.get(&key).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, format!("missing tensor {key}"))
            })?;
            if mt.numel() != self.m[i].len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "lion state size mismatch at {key}: {} vs {}",
                        mt.numel(),
                        self.m[i].len()
                    ),
                ));
            }
            self.m[i].copy_from_slice(&mt.data_read());
        }
        Ok(())
    }
}

impl Optimizer for LionOpt {
    fn step(&mut self) {
        let lr = self.base_lr * self.lr_scale;
        let b1 = self.beta1;
        let one_m_b1 = 1.0 - b1;
        let one_m_b2 = 1.0 - self.beta2;
        let wd = self.weight_decay;
        let decay = 1.0 - lr * wd;
        let keep = self.sparse_row_keep;

        for i in 0..self.params.len() {
            let Some(grad) = self.params[i].grad() else {
                continue;
            };
            let shape = self.params[i].shape();
            let g = grad.data_read();
            let m_buf = &mut self.m[i];

            let use_sparse = keep < 0.999 && shape.len() == 2 && shape[0].min(shape[1]) >= 32;

            if use_sparse {
                let rows = shape[0];
                let cols = shape[1];
                let inv_cols = 1.0f32 / cols as f32;
                let mut row_e = vec![0.0f32; rows];
                for (r, re) in row_e.iter_mut().enumerate() {
                    let row_slice = &g[r * cols..(r + 1) * cols];
                    let sum_sq: f32 = row_slice.iter().map(|&v| v * v).sum();
                    *re = sum_sq * inv_cols;
                }
                let k_keep = ((rows as f32 * keep).round() as usize).max(8).min(rows);
                let mut sorted = row_e.clone();
                sorted.sort_by(|a, b| b.total_cmp(a));
                let thresh = sorted[k_keep - 1];

                self.params[i].update_data_no_grad(|p| {
                    for (r, &re) in row_e.iter().enumerate() {
                        let active = re >= thresh;
                        let start = r * cols;
                        let end = start + cols;
                        let p_row = &mut p[start..end];
                        let m_row = &mut m_buf[start..end];
                        let g_row = &g[start..end];
                        if active {
                            for ((pv, mv), &gv) in
                                p_row.iter_mut().zip(m_row.iter_mut()).zip(g_row.iter())
                            {
                                let upd = sign_zero(b1 * (*mv) + one_m_b1 * gv);
                                *mv += one_m_b2 * (gv - *mv);
                                if wd > 0.0 {
                                    *pv *= decay;
                                }
                                *pv -= lr * upd;
                            }
                        } else if wd > 0.0 {
                            for pv in p_row.iter_mut() {
                                *pv *= decay;
                            }
                        }
                    }
                });
            } else {
                self.params[i].update_data_no_grad(|p| {
                    for ((pv, mv), &gv) in p.iter_mut().zip(m_buf.iter_mut()).zip(g.iter()) {
                        let upd = sign_zero(b1 * (*mv) + one_m_b1 * gv);
                        *mv += one_m_b2 * (gv - *mv);
                        if wd > 0.0 {
                            *pv *= decay;
                        }
                        *pv -= lr * upd;
                    }
                });
            }
        }
        self.step_count += 1;
    }

    fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }

    fn set_lr_scale(&mut self, scale: f32) {
        self.lr_scale = scale;
    }

    fn state_bytes(&self) -> usize {
        self.m.iter().map(|b| b.len() * 4).sum()
    }
}
