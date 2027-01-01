//! Adafactor-style row+col factored second-moment RMS optimizer (`FactoredRMSOpt`).
//!
//! Exact port of `test_optimizer_shootout.py::FactoredRMSOpt`:
//! `O(m + n)` optimizer state on 2D matrices (`-95%` to `-99%` state memory vs `AdamW`) with
//! RMS update clipping and decoupled weight decay.

use std::io;

use softmush_core::{StateDict, Tensor};

use crate::{dedup_params, Optimizer};

#[derive(Debug)]
enum SecondMomentState {
    Factored { r: Vec<f32>, c: Vec<f32> },
    Full { v: Vec<f32> },
}

/// Adafactor-style row+col factored RMS optimizer with RMS update clipping (`<= 1.0`) and
/// decoupled weight decay.
#[derive(Debug)]
pub struct FactoredRMSOpt {
    params: Vec<Tensor>,
    base_lr: f32,
    lr_scale: f32,
    beta2: f32,
    weight_decay: f32,
    eps: f32,
    states: Vec<SecondMomentState>,
    step_count: u64,
}

impl FactoredRMSOpt {
    /// Creates a `FactoredRMSOpt` with default `beta2 = 0.99` and `eps = 1e-8`.
    pub fn new(params: Vec<Tensor>, lr: f32, weight_decay: f32) -> Self {
        Self::with_config(params, lr, 0.99, weight_decay, 1e-8)
    }

    /// Creates a `FactoredRMSOpt` with explicit `beta2`, `weight_decay`, and `eps`.
    pub fn with_config(
        params: Vec<Tensor>,
        lr: f32,
        beta2: f32,
        weight_decay: f32,
        eps: f32,
    ) -> Self {
        let params = dedup_params(params);
        let states = params
            .iter()
            .map(|p| {
                let shape = p.shape();
                if shape.len() == 2 && shape[0] > 0 && shape[1] > 0 {
                    SecondMomentState::Factored {
                        r: vec![0.0f32; shape[0]],
                        c: vec![0.0f32; shape[1]],
                    }
                } else {
                    SecondMomentState::Full {
                        v: vec![0.0f32; p.numel()],
                    }
                }
            })
            .collect();
        Self {
            params,
            base_lr: lr,
            lr_scale: 1.0,
            beta2,
            weight_decay,
            eps,
            states,
            step_count: 0,
        }
    }

    /// Returns the effective learning rate (`base_lr * lr_scale`).
    #[inline]
    pub fn lr(&self) -> f32 {
        self.base_lr * self.lr_scale
    }

    /// Returns `beta2`.
    #[inline]
    pub fn beta2(&self) -> f32 {
        self.beta2
    }

    /// Returns the decoupled weight-decay coefficient.
    #[inline]
    pub fn weight_decay(&self) -> f32 {
        self.weight_decay
    }

    /// Returns `eps`.
    #[inline]
    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// Returns the number of `step()` calls performed so far.
    #[inline]
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    /// Exports optimizer state into a `.smpt`-compatible [`StateDict`].
    pub fn state_dict(&self) -> StateDict {
        let mut sd = StateDict::new();
        sd.set_meta("opt_type", "factored_rms");
        sd.set_meta("step_count", self.step_count.to_string());
        sd.set_meta("num_params", self.params.len().to_string());
        sd.set_meta("lr_scale", self.lr_scale.to_bits().to_string());
        for (i, st) in self.states.iter().enumerate() {
            match st {
                SecondMomentState::Factored { r, c } => {
                    sd.insert(format!("r.{i}"), Tensor::from_vec(r.clone(), &[r.len()]));
                    sd.insert(format!("c.{i}"), Tensor::from_vec(c.clone(), &[c.len()]));
                }
                SecondMomentState::Full { v } => {
                    sd.insert(
                        format!("v.{i}"),
                        Tensor::from_vec(v.clone(), self.params[i].shape()),
                    );
                }
            }
        }
        sd
    }

    /// Restores optimizer state from a [`StateDict`] produced by [`FactoredRMSOpt::state_dict`].
    pub fn load_state_dict(&mut self, sd: &StateDict) -> io::Result<()> {
        let num_params: usize = sd
            .get_meta("num_params")
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "missing factored_rms num_params",
                )
            })?
            .parse()
            .map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("bad num_params: {e}"))
            })?;
        if num_params != self.params.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "factored_rms param count mismatch: checkpoint has {num_params}, optimizer has {}",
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

        for (i, st) in self.states.iter_mut().enumerate() {
            match st {
                SecondMomentState::Factored { r, c } => {
                    let rt = sd.get(&format!("r.{i}")).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, format!("missing tensor r.{i}"))
                    })?;
                    let ct = sd.get(&format!("c.{i}")).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, format!("missing tensor c.{i}"))
                    })?;
                    if rt.numel() != r.len() || ct.numel() != c.len() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("factored_rms r/c size mismatch at param {i}"),
                        ));
                    }
                    r.copy_from_slice(&rt.data_read());
                    c.copy_from_slice(&ct.data_read());
                }
                SecondMomentState::Full { v } => {
                    let vt = sd.get(&format!("v.{i}")).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, format!("missing tensor v.{i}"))
                    })?;
                    if vt.numel() != v.len() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("factored_rms v size mismatch at param {i}"),
                        ));
                    }
                    v.copy_from_slice(&vt.data_read());
                }
            }
        }
        Ok(())
    }
}

impl Optimizer for FactoredRMSOpt {
    fn step(&mut self) {
        let lr = self.base_lr * self.lr_scale;
        let b2 = self.beta2;
        let one_m_b2 = 1.0 - b2;
        let wd = self.weight_decay;
        let decay = 1.0 - lr * wd;
        let eps = self.eps;

        for i in 0..self.params.len() {
            let Some(grad) = self.params[i].grad() else {
                continue;
            };
            let n = self.params[i].numel();
            if n == 0 {
                continue;
            }
            let g = grad.data_read();
            let mut upd = vec![0.0f32; n];

            match &mut self.states[i] {
                SecondMomentState::Factored { r, c } => {
                    let rows = r.len();
                    let cols = c.len();
                    let inv_cols = 1.0f32 / cols as f32;
                    let inv_rows = 1.0f32 / rows as f32;
                    let mut col_sum = vec![0.0f32; cols];

                    for (row, rv) in r.iter_mut().enumerate() {
                        let g_row = &g[row * cols..(row + 1) * cols];
                        let mut r_sum = 0.0f32;
                        for (col, &gv) in g_row.iter().enumerate() {
                            let g2 = gv * gv + eps;
                            r_sum += g2;
                            col_sum[col] += g2;
                        }
                        let r_mean_row = r_sum * inv_cols;
                        *rv = b2 * (*rv) + one_m_b2 * r_mean_row;
                    }
                    for (cv, &cs) in c.iter_mut().zip(col_sum.iter()) {
                        let c_mean_col = cs * inv_rows;
                        *cv = b2 * (*cv) + one_m_b2 * c_mean_col;
                    }

                    let r_mean = (r.iter().copied().sum::<f32>() * inv_rows).max(eps);
                    let inv_r_mean = 1.0f32 / r_mean;
                    for (row, &rv) in r.iter().enumerate() {
                        let r_scaled = rv * inv_r_mean;
                        let g_row = &g[row * cols..(row + 1) * cols];
                        let u_row = &mut upd[row * cols..(row + 1) * cols];
                        for ((uv, &gv), &cv) in u_row.iter_mut().zip(g_row.iter()).zip(c.iter()) {
                            let v_hat = r_scaled * cv;
                            *uv = gv / v_hat.sqrt();
                        }
                    }
                }
                SecondMomentState::Full { v } => {
                    for ((uv, &gv), vv) in upd.iter_mut().zip(g.iter()).zip(v.iter_mut()) {
                        let g2 = gv * gv + eps;
                        *vv = b2 * (*vv) + one_m_b2 * g2;
                        *uv = gv / vv.sqrt();
                    }
                }
            }
            drop(g);

            // RMS clipping (prevents Adafactor step explosions)
            let mean_sq: f64 = upd.iter().map(|&u| (u as f64) * (u as f64)).sum::<f64>() / n as f64;
            let rms = (mean_sq.sqrt() as f32).max(1e-6);
            if rms > 1.0 {
                let inv_rms = 1.0f32 / rms;
                for u in &mut upd {
                    *u *= inv_rms;
                }
            }

            self.params[i].update_data_no_grad(|p| {
                if wd > 0.0 {
                    for (pv, &uv) in p.iter_mut().zip(upd.iter()) {
                        *pv = (*pv) * decay - lr * uv;
                    }
                } else {
                    for (pv, &uv) in p.iter_mut().zip(upd.iter()) {
                        *pv -= lr * uv;
                    }
                }
            });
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
        self.states
            .iter()
            .map(|st| match st {
                SecondMomentState::Factored { r, c } => (r.len() + c.len()) * 4,
                SecondMomentState::Full { v } => v.len() * 4,
            })
            .sum()
    }
}
