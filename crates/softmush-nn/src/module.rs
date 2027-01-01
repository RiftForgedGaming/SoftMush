//! Core `Module` trait and parameter/buffer management helpers.

use std::collections::HashSet;

use softmush_core::{StateDict, Tensor};

/// A named trainable parameter `(key, tensor)`.
pub type NamedParam = (String, Tensor);

/// A flat list of trainable parameter tensors.
pub type ParamList = Vec<Tensor>;

/// PyTorch-style neural network module abstraction.
///
/// Implementing [`Module::named_parameters`] (and optionally [`Module::named_buffers`] for
/// non-trainable persistent state such as `fire_ema`) automatically provides deduplicated
/// [`Module::parameters`], [`Module::num_parameters`], [`Module::zero_grad`],
/// [`Module::state_dict`], and [`Module::load_state_dict`].
pub trait Module {
    /// Returns all named trainable parameters in deterministic order.
    fn named_parameters(&self) -> Vec<NamedParam>;

    /// Returns all named persistent non-trainable buffers (e.g. `fire_ema`).
    fn named_buffers(&self) -> Vec<NamedParam> {
        Vec::new()
    }

    /// Returns all trainable parameters deduplicated by [`Tensor::id`] so weight-tied parameters
    /// are never duplicated.
    fn parameters(&self) -> ParamList {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for (_, p) in self.named_parameters() {
            if seen.insert(p.id()) {
                out.push(p);
            }
        }
        out
    }

    /// Exports all parameters and persistent buffers as detached tensors into a [`StateDict`].
    fn state_dict(&self) -> StateDict {
        let mut sd = StateDict::new();
        for (name, p) in self.named_parameters() {
            sd.insert(name, p.detach());
        }
        for (name, b) in self.named_buffers() {
            sd.insert(name, b.detach());
        }
        sd
    }

    /// Loads matching parameter and buffer tensors from `sd` in place without recording autograd.
    ///
    /// # Panics
    /// Panics if a matching key in `sd` has a different shape from the target tensor.
    fn load_state_dict(&mut self, sd: &StateDict) {
        let mut seen = HashSet::new();
        for (name, p) in self.named_parameters() {
            if let Some(src) = sd.get(&name) {
                if seen.insert(p.id()) {
                    assert_eq!(
                        p.shape(),
                        src.shape(),
                        "load_state_dict shape mismatch for parameter '{name}': expected {:?}, got {:?}",
                        p.shape(),
                        src.shape()
                    );
                    p.copy_from_slice_no_grad(&src.data_read());
                }
            }
        }
        for (name, b) in self.named_buffers() {
            if let Some(src) = sd.get(&name) {
                assert_eq!(
                    b.shape(),
                    src.shape(),
                    "load_state_dict shape mismatch for buffer '{name}': expected {:?}, got {:?}",
                    b.shape(),
                    src.shape()
                );
                b.copy_from_slice_no_grad(&src.data_read());
            }
        }
    }

    /// Zeroes accumulated gradients on all trainable parameters.
    fn zero_grad(&self) {
        for p in self.parameters() {
            p.zero_grad();
        }
    }

    /// Total number of unique scalar trainable parameters (deduplicated by [`Tensor::id`]).
    fn num_parameters(&self) -> usize {
        self.parameters().iter().map(|p| p.numel()).sum()
    }
}

/// Appends `child`'s named parameters into `dst`, prefixed with `"{prefix}."`.
pub(crate) fn extend_named_params<M: Module>(dst: &mut Vec<NamedParam>, prefix: &str, child: &M) {
    for (k, v) in child.named_parameters() {
        dst.push((format!("{prefix}.{k}"), v));
    }
}
