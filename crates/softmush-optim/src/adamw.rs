//! Decoupled Weight Decay Adam (`AdamW`) matching PyTorch `torch.optim.AdamW`.

use std::io;

use softmush_core::{StateDict, Tensor};

use crate::{dedup_params, Optimizer};

/// AdamW optimizer with decoupled weight decay (`p *= 1 - lr * wd`) and bias-corrected `fp32`
/// first and second moment estimates (`8 bytes/param` state memory).
#[derive(Debug)]
pub struct AdamW {
    params: Vec<Tensor>,
    base_lr: f32,
    lr_scale: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    param_steps: Vec<u64>,
    step_count: u64,
}

impl AdamW {
    /// Creates an `AdamW` optimizer with standard `betas = (0.9, 0.999)` and `eps = 1e-8`.
    pub fn new(params: Vec<Tensor>, lr: f32, weight_decay: f32) -> Self {
        Self::with_betas_eps(params, lr, (0.9, 0.999), 1e-8, weight_decay)
    }

    /// Creates an `AdamW` optimizer with custom `betas` (e.g. `(0.9, 0.95)`) and `eps`.
    pub fn with_betas_eps(
        params: Vec<Tensor>,
        lr: f32,
        betas: (f32, f32),
        eps: f32,
        weight_decay: f32,
    ) -> Self {
        let params = dedup_params(params);
        let m = params.iter().map(|p| vec![0.0f32; p.numel()]).collect();
        let v = params.iter().map(|p| vec![0.0f32; p.numel()]).collect();
        let param_steps = vec![0u64; params.len()];
        Self {
            params,
            base_lr: lr,
            lr_scale: 1.0,
            beta1: betas.0,
            beta2: betas.1,
            eps,
            weight_decay,
            m,
            v,
            param_steps,
            step_count: 0,
        }
    }

    /// Returns the base learning rate (before `lr_scale`).
    #[inline]
    pub fn base_lr(&self) -> f32 {
        self.base_lr
    }

    /// Returns the effective learning rate (`base_lr * lr_scale`).
    #[inline]
    pub fn lr(&self) -> f32 {
        self.base_lr * self.lr_scale
    }

    /// Returns the current learning-rate scale factor.
    #[inline]
    pub fn lr_scale(&self) -> f32 {
        self.lr_scale
    }

    /// Returns `(beta1, beta2)`.
    #[inline]
    pub fn betas(&self) -> (f32, f32) {
        (self.beta1, self.beta2)
    }

    /// Returns `eps`.
    #[inline]
    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// Returns the decoupled weight-decay coefficient.
    #[inline]
    pub fn weight_decay(&self) -> f32 {
        self.weight_decay
    }

    /// Returns the number of `step()` calls performed so far.
    #[inline]
    pub fn step_count(&self) -> u64 {
        self.step_count
    }

    /// Returns the slice of parameters managed by this optimizer.
    #[inline]
    pub fn params(&self) -> &[Tensor] {
        &self.params
    }

    /// Exports optimizer state into a `.smpt`-compatible [`StateDict`].
    pub fn state_dict(&self) -> StateDict {
        let mut sd = StateDict::new();
        sd.set_meta("opt_type", "adamw");
        self.write_prefixed_state("", &mut sd);
        sd
    }

    /// Restores optimizer state from a [`StateDict`] produced by [`AdamW::state_dict`].
    pub fn load_state_dict(&mut self, sd: &StateDict) -> io::Result<()> {
        self.read_prefixed_state("", sd)
    }

    /// Writes `AdamW` state into `sd` under `prefix`.
    pub(crate) fn write_prefixed_state(&self, prefix: &str, sd: &mut StateDict) {
        sd.set_meta(format!("{prefix}step_count"), self.step_count.to_string());
        sd.set_meta(format!("{prefix}num_params"), self.params.len().to_string());
        sd.set_meta(
            format!("{prefix}lr_scale"),
            self.lr_scale.to_bits().to_string(),
        );
        for (i, p) in self.params.iter().enumerate() {
            sd.set_meta(
                format!("{prefix}param_step.{i}"),
                self.param_steps[i].to_string(),
            );
            sd.insert(
                format!("{prefix}m.{i}"),
                Tensor::from_vec(self.m[i].clone(), p.shape()),
            );
            sd.insert(
                format!("{prefix}v.{i}"),
                Tensor::from_vec(self.v[i].clone(), p.shape()),
            );
        }
    }

    /// Restores `AdamW` state from `sd` under `prefix`.
    pub(crate) fn read_prefixed_state(&mut self, prefix: &str, sd: &StateDict) -> io::Result<()> {
        let num_key = format!("{prefix}num_params");
        let num_params: usize = sd
            .get_meta(&num_key)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, format!("missing {num_key}"))
            })?
            .parse()
            .map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("bad {num_key}: {e}"))
            })?;
        if num_params != self.params.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "adamw param count mismatch: checkpoint has {num_params}, optimizer has {}",
                    self.params.len()
                ),
            ));
        }

        if let Some(sc) = sd.get_meta(&format!("{prefix}step_count")) {
            self.step_count = sc.parse().map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("bad step_count: {e}"))
            })?;
        }
        if let Some(ls) = sd.get_meta(&format!("{prefix}lr_scale")) {
            let bits: u32 = ls.parse().map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("bad lr_scale: {e}"))
            })?;
            self.lr_scale = f32::from_bits(bits);
        }

        for i in 0..self.params.len() {
            if let Some(ps) = sd.get_meta(&format!("{prefix}param_step.{i}")) {
                self.param_steps[i] = ps.parse().map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("bad param_step.{i}: {e}"),
                    )
                })?;
            } else {
                self.param_steps[i] = self.step_count;
            }

            let m_key = format!("{prefix}m.{i}");
            let v_key = format!("{prefix}v.{i}");
            let mt = sd.get(&m_key).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("missing tensor {m_key}"),
                )
            })?;
            let vt = sd.get(&v_key).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("missing tensor {v_key}"),
                )
            })?;
            if mt.numel() != self.m[i].len() || vt.numel() != self.v[i].len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "adamw state size mismatch at param {i}: expected {}, got m={} v={}",
                        self.m[i].len(),
                        mt.numel(),
                        vt.numel()
                    ),
                ));
            }
            self.m[i].copy_from_slice(&mt.data_read());
            self.v[i].copy_from_slice(&vt.data_read());
        }
        Ok(())
    }
}

impl Optimizer for AdamW {
    fn step(&mut self) {
        let lr = self.base_lr * self.lr_scale;
        let b1 = self.beta1;
        let b2 = self.beta2;
        let one_m_b1 = 1.0 - b1;
        let one_m_b2 = 1.0 - b2;
        let eps = self.eps;
        let wd = self.weight_decay;
        let decay = 1.0 - lr * wd;

        for i in 0..self.params.len() {
            let Some(grad) = self.params[i].grad() else {
                continue;
            };
            self.param_steps[i] += 1;
            let t = self.param_steps[i] as f64;
            let bc1 = (1.0 - (b1 as f64).powf(t)) as f32;
            let bc2 = (1.0 - (b2 as f64).powf(t)) as f32;
            let step_size = lr / bc1;
            let inv_sqrt_bc2 = 1.0 / bc2.sqrt();

            let g = grad.data_read();
            let m_buf = &mut self.m[i];
            let v_buf = &mut self.v[i];

            self.params[i].update_data_no_grad(|p| {
                for (((pv, &gv), mv), vv) in p
                    .iter_mut()
                    .zip(g.iter())
                    .zip(m_buf.iter_mut())
                    .zip(v_buf.iter_mut())
                {
                    if wd != 0.0 {
                        *pv *= decay;
                    }
                    *mv = b1 * (*mv) + one_m_b1 * gv;
                    *vv = b2 * (*vv) + one_m_b2 * gv * gv;
                    let denom = vv.sqrt() * inv_sqrt_bc2 + eps;
                    *pv -= step_size * (*mv) / denom;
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
        let m_bytes: usize = self.m.iter().map(|b| b.len() * 4).sum();
        let v_bytes: usize = self.v.iter().map(|b| b.len() * 4).sum();
        m_bytes + v_bytes
    }
}
