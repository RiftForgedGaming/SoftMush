//! Reverse-mode autograd thread-local grad guard, node definition, and activation checkpointing.

use std::cell::Cell;

use crate::Tensor;

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Returns `true` if autograd graph construction is currently enabled on this thread.
#[inline]
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(|c| c.get())
}

struct GradGuard {
    prev: bool,
}

impl Drop for GradGuard {
    fn drop(&mut self) {
        GRAD_ENABLED.with(|c| c.set(self.prev));
    }
}

/// Executes `f` with autograd graph construction temporarily disabled on the current thread.
///
/// Nested calls restore the previous state cleanly even on unwind.
pub fn no_grad<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    with_grad_enabled(false, f)
}

/// Executes `f` with autograd graph construction set to `enabled` on the current thread.
pub fn with_grad_enabled<F, R>(enabled: bool, f: F) -> R
where
    F: FnOnce() -> R,
{
    let prev = GRAD_ENABLED.with(|c| c.replace(enabled));
    let _guard = GradGuard { prev };
    f()
}

/// Type-erased reverse-mode VJP closure: maps `grad_output` to optional gradients for each input.
pub(crate) type BackwardFn = Box<dyn Fn(&Tensor) -> Vec<Option<Tensor>> + Send + Sync>;

/// Autograd tape node attached to non-leaf tensors created under `is_grad_enabled() == true`.
pub(crate) struct AutogradNode {
    pub(crate) inputs: Vec<Tensor>,
    pub(crate) backward_fn: BackwardFn,
}

/// Activation checkpointing: runs `f(inputs)` under [`no_grad`] during the forward pass to discard
/// intermediate activations, and recomputes `f` during the backward pass to obtain exact gradients
/// with respect to `inputs`.
///
/// `f` must be deterministic with respect to `inputs`.
pub fn checkpoint<F>(inputs: &[Tensor], f: F) -> Tensor
where
    F: Fn(&[Tensor]) -> Tensor + Send + Sync + 'static,
{
    let out = no_grad(|| f(inputs));
    let any_req = is_grad_enabled() && inputs.iter().any(|t| t.requires_grad());
    if !any_req {
        return out;
    }

    let saved_inputs: Vec<Tensor> = inputs.to_vec();
    let req_flags: Vec<bool> = inputs.iter().map(|t| t.requires_grad()).collect();
    let out_shape = out.shape().to_vec();
    let out_data = out.to_vec();

    let backward_fn: BackwardFn = Box::new(move |grad_out: &Tensor| {
        let detached: Vec<Tensor> = saved_inputs
            .iter()
            .zip(req_flags.iter())
            .map(|(t, &req)| {
                let c = t.detach();
                c.set_requires_grad(req);
                c
            })
            .collect();

        let recomputed = with_grad_enabled(true, || f(&detached));
        recomputed.backward_with_grad(grad_out);
        detached.iter().map(|d| d.grad()).collect()
    });

    Tensor::from_op(out_data, out_shape, inputs.to_vec(), backward_fn)
}
