//! Stochastic Gradient Descent (`Sgd`) with optional classical / Nesterov momentum and weight decay.

use std::io;

use softmush_core::{StateDict, Tensor};

use crate::{dedup_params, Optimizer};

/// Stochastic Gradient Descent optimizer with optional momentum, Nesterov acceleration, and
/// L2 weight decay (matching PyTorch `torch.optim.SGD`).
#[derive(Debug)]
pub struct Sgd {
    params: Vec<Tensor>,
    base_lr: f32,
    lr_scale: f32,
    momentum: f32,
    nesterov: bool,
    weight_decay: f32,
    velocity: Vec<Vec<f32>>,
    step_count: u64,
}

impl Sgd {
    /// Creates a plain `Sgd` optimizer (`momentum = 0.0`, `nesterov = false`, `weight_decay = 0.0`).
    pub fn new(params: Vec<Tensor>, lr: f32) -> Self {
        Self::with_config(params, lr, 0.0, false, 0.0)
    }

    /// Creates an `Sgd` optimizer with explicit `momentum`, `nesterov`, and `weight_decay`.
    ///
    /// # Panics
    /// Panics if `nesterov` is `true` while `momentum <= 0.0`.
    pub fn with_config(
        params: Vec<Tensor>,
        lr: f32,
        momentum: f32,
        nesterov: bool,
        weight_decay: f32,
    ) -> Self {
        assert!(
            !nesterov || momentum > 0.0,
            "Sgd with nesterov=true requires momentum > 0.0"
        );
        let params = dedup_params(params);
        let velocity = if momentum != 0.0 {
            params.iter().map(|p| vec![0.0f32; p.numel()]).collect()
        } else {
            Vec::new()
        };
        Self {
            params,
            base_lr: lr,
            lr_scale: 1.0,
            momentum,
            nesterov,
            weight_decay,
            velocity,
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

    /// Returns the momentum coefficient.
    #[inline]
    pub fn momentum(&self) -> f32 {
        self.momentum
    }

    /// Returns whether Nesterov momentum is enabled.
    #[inline]
    pub fn nesterov(&self) -> bool {
        self.nesterov
    }

    /// Returns the weight-decay coefficient.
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
        sd.set_meta("opt_type", "sgd");
        sd.set_meta("step_count", self.step_count.to_string());
        sd.set_meta("num_params", self.params.len().to_string());
        sd.set_meta("momentum", self.momentum.to_bits().to_string());
        sd.set_meta("nesterov", if self.nesterov { "1" } else { "0" });
        sd.set_meta("weight_decay", self.weight_decay.to_bits().to_string());
        sd.set_meta("lr_scale", self.lr_scale.to_bits().to_string());
        for (i, buf) in self.velocity.iter().enumerate() {
            sd.insert(
                format!("v.{i}"),
                Tensor::from_vec(buf.clone(), self.params[i].shape()),
            );
        }
        sd
    }

    /// Restores optimizer state from a [`StateDict`] produced by [`Sgd::state_dict`].
    pub fn load_state_dict(&mut self, sd: &StateDict) -> io::Result<()> {
        let num_params: usize = sd
            .get_meta("num_params")
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing sgd num_params"))?
            .parse()
            .map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("bad num_params: {e}"))
            })?;
        if num_params != self.params.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "sgd param count mismatch: checkpoint has {num_params}, optimizer has {}",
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

        for (i, buf) in self.velocity.iter_mut().enumerate() {
            let key = format!("v.{i}");
            let t = sd.get(&key).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("missing sgd velocity tensor {key}"),
                )
            })?;
            if t.numel() != buf.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "sgd velocity {key} size mismatch: {} vs {}",
                        t.numel(),
                        buf.len()
                    ),
                ));
            }
            buf.copy_from_slice(&t.data_read());
        }
        Ok(())
    }
}

impl Optimizer for Sgd {
    fn step(&mut self) {
        let lr = self.base_lr * self.lr_scale;
        let mom = self.momentum;
        let wd = self.weight_decay;
        let nesterov = self.nesterov;

        for i in 0..self.params.len() {
            let Some(grad) = self.params[i].grad() else {
                continue;
            };
            let g = grad.data_read();
            if mom != 0.0 {
                let buf = &mut self.velocity[i];
                self.params[i].update_data_no_grad(|p| {
                    for ((pv, &gv), bv) in p.iter_mut().zip(g.iter()).zip(buf.iter_mut()) {
                        let d_p = if wd != 0.0 { gv + wd * (*pv) } else { gv };
                        *bv = mom * (*bv) + d_p;
                        let upd = if nesterov { d_p + mom * (*bv) } else { *bv };
                        *pv -= lr * upd;
                    }
                });
            } else {
                self.params[i].update_data_no_grad(|p| {
                    if wd != 0.0 {
                        for (pv, &gv) in p.iter_mut().zip(g.iter()) {
                            let d_p = gv + wd * (*pv);
                            *pv -= lr * d_p;
                        }
                    } else {
                        for (pv, &gv) in p.iter_mut().zip(g.iter()) {
                            *pv -= lr * gv;
                        }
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
        self.velocity.iter().map(|v| v.len() * 4).sum()
    }
}
