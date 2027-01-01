//! Core `Tensor` struct, creation methods, data access/mutation, and reverse-mode `backward`.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard};

use crate::autograd::{is_grad_enabled, no_grad, AutogradNode, BackwardFn};
use crate::rng::Rng;
use crate::shape::numel;

static NEXT_TENSOR_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) struct TensorInner {
    pub(crate) id: u64,
    pub(crate) shape: Vec<usize>,
    pub(crate) data: RwLock<Vec<f32>>,
    pub(crate) requires_grad: AtomicBool,
    pub(crate) grad: Mutex<Option<Tensor>>,
    pub(crate) node: Option<AutogradNode>,
}

/// Cloneable, thread-safe (`Send + Sync`) N-D `f32` tensor handle with dynamic reverse-mode
/// autograd.
#[derive(Clone)]
pub struct Tensor {
    pub(crate) inner: Arc<TensorInner>,
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let data = self.data_read();
        let preview: Vec<f32> = data.iter().copied().take(8).collect();
        f.debug_struct("Tensor")
            .field("id", &self.inner.id)
            .field("shape", &self.inner.shape)
            .field("requires_grad", &self.requires_grad())
            .field("data_preview", &preview)
            .finish()
    }
}

impl Tensor {
    /// Internal constructor for a leaf tensor.
    pub(crate) fn new_leaf(data: Vec<f32>, shape: Vec<usize>, requires_grad: bool) -> Self {
        let expected = numel(&shape);
        assert_eq!(
            data.len(),
            expected,
            "data length {} does not match shape {shape:?} (expected {expected})",
            data.len()
        );
        Self {
            inner: Arc::new(TensorInner {
                id: NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed),
                shape,
                data: RwLock::new(data),
                requires_grad: AtomicBool::new(requires_grad),
                grad: Mutex::new(None),
                node: None,
            }),
        }
    }

    /// Internal constructor for an autograd operation output.
    pub(crate) fn from_op(
        data: Vec<f32>,
        shape: Vec<usize>,
        inputs: Vec<Tensor>,
        backward_fn: BackwardFn,
    ) -> Self {
        let expected = numel(&shape);
        assert_eq!(
            data.len(),
            expected,
            "op output data length {} does not match shape {shape:?} (expected {expected})",
            data.len()
        );
        Self {
            inner: Arc::new(TensorInner {
                id: NEXT_TENSOR_ID.fetch_add(1, Ordering::Relaxed),
                shape,
                data: RwLock::new(data),
                requires_grad: AtomicBool::new(true),
                grad: Mutex::new(None),
                node: Some(AutogradNode {
                    inputs,
                    backward_fn,
                }),
            }),
        }
    }

    /// Helper: returns `true` if autograd is enabled and any of `inputs` requires grad.
    #[inline]
    pub(crate) fn should_record(inputs: &[&Tensor]) -> bool {
        is_grad_enabled() && inputs.iter().any(|t| t.requires_grad())
    }

    // --- Creation methods ---

    /// Creates a tensor of zeros with the given shape.
    pub fn zeros(shape: &[usize]) -> Self {
        Self::new_leaf(vec![0.0; numel(shape)], shape.to_vec(), false)
    }

    /// Creates a tensor of ones with the given shape.
    pub fn ones(shape: &[usize]) -> Self {
        Self::new_leaf(vec![1.0; numel(shape)], shape.to_vec(), false)
    }

    /// Creates a tensor filled with `val` of the given shape.
    pub fn full(shape: &[usize], val: f32) -> Self {
        Self::new_leaf(vec![val; numel(shape)], shape.to_vec(), false)
    }

    /// Creates a tensor by copying `data` with the given shape.
    pub fn from_slice(data: &[f32], shape: &[usize]) -> Self {
        Self::new_leaf(data.to_vec(), shape.to_vec(), false)
    }

    /// Creates a tensor from an owned `Vec<f32>` with the given shape.
    pub fn from_vec(data: Vec<f32>, shape: &[usize]) -> Self {
        Self::new_leaf(data, shape.to_vec(), false)
    }

    /// Creates a trainable leaf tensor (`requires_grad = true`) from `data` and `shape`.
    pub fn from_vec_leaf(data: Vec<f32>, shape: &[usize]) -> Self {
        Self::new_leaf(data, shape.to_vec(), true)
    }

    /// Alias for [`Tensor::from_vec_leaf`]: creates a trainable parameter tensor
    /// (`requires_grad = true`).
    pub fn param(data: Vec<f32>, shape: &[usize]) -> Self {
        Self::new_leaf(data, shape.to_vec(), true)
    }

    /// Creates a 0-D scalar tensor (shape `[]`).
    pub fn scalar(val: f32) -> Self {
        Self::new_leaf(vec![val], Vec::new(), false)
    }

    /// Creates a 1-D tensor with values in `[start, end)` spaced by `step`.
    pub fn arange(start: f32, end: f32, step: f32) -> Self {
        assert!(step != 0.0, "arange step must be non-zero");
        let mut data = Vec::new();
        let mut v = start;
        if step > 0.0 {
            while v < end {
                data.push(v);
                v += step;
            }
        } else {
            while v > end {
                data.push(v);
                v += step;
            }
        }
        let len = data.len();
        Self::new_leaf(data, vec![len], false)
    }

    /// Creates a 1-D tensor of `steps` evenly spaced values from `start` to `end` inclusive.
    pub fn linspace(start: f32, end: f32, steps: usize) -> Self {
        let mut data = Vec::with_capacity(steps);
        if steps == 1 {
            data.push(start);
        } else if steps > 1 {
            let denom = (steps - 1) as f32;
            for i in 0..steps {
                let t = i as f32 / denom;
                data.push(start + (end - start) * t);
            }
        }
        Self::new_leaf(data, vec![steps], false)
    }

    /// Creates a 2-D `n x n` identity matrix.
    pub fn eye(n: usize) -> Self {
        let mut data = vec![0.0f32; n * n];
        for i in 0..n {
            data[i * n + i] = 1.0;
        }
        Self::new_leaf(data, vec![n, n], false)
    }

    /// Creates a tensor of shape `shape` with i.i.d. `N(0, 1)` samples from `rng`.
    pub fn randn(shape: &[usize], rng: &mut Rng) -> Self {
        rng.randn(shape)
    }

    /// Creates a tensor of shape `shape` with i.i.d. uniform `[0, 1)` samples from `rng`.
    pub fn rand(shape: &[usize], rng: &mut Rng) -> Self {
        rng.rand(shape)
    }

    /// Creates a tensor of shape `shape` with i.i.d. uniform `[low, high)` samples from `rng`.
    pub fn uniform(shape: &[usize], low: f32, high: f32, rng: &mut Rng) -> Self {
        rng.uniform(shape, low, high)
    }

    /// Creates a tensor of zeros with the same shape as `self`.
    pub fn zeros_like(&self) -> Self {
        Self::zeros(&self.inner.shape)
    }

    /// Creates a tensor of ones with the same shape as `self`.
    pub fn ones_like(&self) -> Self {
        Self::ones(&self.inner.shape)
    }

    // --- Metadata & data access ---

    /// Unique monotonically increasing tensor identifier.
    #[inline]
    pub fn id(&self) -> u64 {
        self.inner.id
    }

    /// Tensor dimensions.
    #[inline]
    pub fn shape(&self) -> &[usize] {
        &self.inner.shape
    }

    /// Number of dimensions (rank).
    #[inline]
    pub fn ndim(&self) -> usize {
        self.inner.shape.len()
    }

    /// Total number of scalar elements.
    #[inline]
    pub fn numel(&self) -> usize {
        numel(&self.inner.shape)
    }

    /// Copies the contiguous underlying `f32` storage into a new `Vec<f32>`.
    pub fn to_vec(&self) -> Vec<f32> {
        self.data_read().clone()
    }

    /// Extracts the single scalar value from a 1-element tensor.
    ///
    /// # Panics
    /// Panics if `self.numel() != 1`.
    pub fn item(&self) -> f32 {
        let data = self.data_read();
        assert_eq!(
            data.len(),
            1,
            "item() requires a 1-element tensor, got shape {:?}",
            self.inner.shape
        );
        data[0]
    }

    /// Acquires a read lock on the underlying contiguous `Vec<f32>`.
    #[inline]
    pub fn data_read(&self) -> RwLockReadGuard<'_, Vec<f32>> {
        self.inner.data.read().expect("tensor data RwLock poisoned")
    }

    /// Overwrites the tensor's data in place from `src` without recording in autograd.
    ///
    /// # Panics
    /// Panics if `src.len() != self.numel()`.
    pub fn copy_from_slice_no_grad(&self, src: &[f32]) {
        let mut data = self
            .inner
            .data
            .write()
            .expect("tensor data RwLock poisoned");
        assert_eq!(
            data.len(),
            src.len(),
            "copy_from_slice_no_grad length mismatch: {} vs {}",
            data.len(),
            src.len()
        );
        data.copy_from_slice(src);
    }

    /// Mutates the tensor's contiguous data slice in place without recording in autograd (used by
    /// optimizers and weight initialization).
    pub fn update_data_no_grad<F: FnOnce(&mut [f32])>(&self, f: F) {
        let mut data = self
            .inner
            .data
            .write()
            .expect("tensor data RwLock poisoned");
        f(&mut data);
    }

    /// Returns a fresh detached leaf tensor containing a copy of `self`'s data
    /// (`requires_grad = false`).
    pub fn clone_detached(&self) -> Self {
        Self::new_leaf(self.to_vec(), self.inner.shape.clone(), false)
    }

    // --- Autograd methods ---

    /// Returns whether gradients are tracked for this tensor.
    #[inline]
    pub fn requires_grad(&self) -> bool {
        self.inner.requires_grad.load(Ordering::Relaxed)
    }

    /// Sets whether gradients are tracked for this tensor.
    #[inline]
    pub fn set_requires_grad(&self, req: bool) {
        self.inner.requires_grad.store(req, Ordering::Relaxed);
    }

    /// Builder-style helper setting `requires_grad` and returning `self`.
    #[inline]
    pub fn with_requires_grad(self, req: bool) -> Self {
        self.set_requires_grad(req);
        self
    }

    /// Returns a detached copy of this tensor (`requires_grad = false`, no autograd history).
    pub fn detach(&self) -> Self {
        self.clone_detached()
    }

    /// Returns the accumulated gradient tensor, if any.
    pub fn grad(&self) -> Option<Tensor> {
        self.inner
            .grad
            .lock()
            .expect("tensor grad Mutex poisoned")
            .clone()
    }

    /// Explicitly sets or clears the stored gradient tensor.
    pub fn set_grad(&self, grad: Option<Tensor>) {
        if let Some(ref g) = grad {
            assert_eq!(
                g.shape(),
                self.shape(),
                "set_grad shape mismatch: {:?} vs {:?}",
                g.shape(),
                self.shape()
            );
        }
        *self.inner.grad.lock().expect("tensor grad Mutex poisoned") = grad;
    }

    /// Clears the accumulated gradient (`grad = None`).
    pub fn zero_grad(&self) {
        *self.inner.grad.lock().expect("tensor grad Mutex poisoned") = None;
    }

    /// Runs reverse-mode automatic differentiation starting from a scalar (1-element) tensor with
    /// initial gradient `1.0`.
    ///
    /// # Panics
    /// Panics if `self.numel() != 1`.
    pub fn backward(&self) {
        assert_eq!(
            self.numel(),
            1,
            "backward() can only be called on a 1-element tensor (got shape {:?}); use backward_with_grad() for non-scalar outputs",
            self.shape()
        );
        self.backward_with_grad(&Tensor::ones(self.shape()));
    }

    /// Runs reverse-mode automatic differentiation starting from `self` with seed gradient
    /// `grad_out`.
    ///
    /// Gradients accumulate into leaf tensors that have `requires_grad() == true`.
    ///
    /// # Panics
    /// Panics if `grad_out.shape() != self.shape()`.
    pub fn backward_with_grad(&self, grad_out: &Tensor) {
        assert_eq!(
            grad_out.shape(),
            self.shape(),
            "backward_with_grad shape mismatch: grad {:?} vs tensor {:?}",
            grad_out.shape(),
            self.shape()
        );
        if !self.requires_grad() && self.inner.node.is_none() {
            return;
        }

        no_grad(|| {
            // Iterative post-order topological sort (safe for arbitrarily deep graphs).
            let mut visited: HashSet<u64> = HashSet::new();
            let mut topo: Vec<Tensor> = Vec::new();
            let mut stack: Vec<(Tensor, bool)> = vec![(self.clone(), false)];

            while let Some((t, expanded)) = stack.pop() {
                if expanded {
                    topo.push(t);
                    continue;
                }
                if !visited.insert(t.id()) {
                    continue;
                }
                stack.push((t.clone(), true));
                if let Some(ref node) = t.inner.node {
                    for inp in &node.inputs {
                        if !visited.contains(&inp.id()) {
                            stack.push((inp.clone(), false));
                        }
                    }
                }
            }

            let mut grads: HashMap<u64, Tensor> = HashMap::new();
            grads.insert(self.id(), grad_out.detach());

            for t in topo.into_iter().rev() {
                let Some(g) = grads.remove(&t.id()) else {
                    continue;
                };

                match t.inner.node {
                    None => {
                        if t.requires_grad() {
                            let mut slot = t.inner.grad.lock().expect("tensor grad Mutex poisoned");
                            match slot.as_ref() {
                                None => *slot = Some(g),
                                Some(existing) => {
                                    let g_data = g.data_read();
                                    existing.update_data_no_grad(|dst| {
                                        for (d, &s) in dst.iter_mut().zip(g_data.iter()) {
                                            *d += s;
                                        }
                                    });
                                }
                            }
                        }
                    }
                    Some(ref node) => {
                        let input_grads = (node.backward_fn)(&g);
                        debug_assert_eq!(
                            input_grads.len(),
                            node.inputs.len(),
                            "backward_fn returned {} grads for {} inputs",
                            input_grads.len(),
                            node.inputs.len()
                        );
                        for (inp, ig_opt) in node.inputs.iter().zip(input_grads.into_iter()) {
                            if let Some(ig) = ig_opt {
                                if !inp.requires_grad() {
                                    continue;
                                }
                                debug_assert_eq!(
                                    ig.shape(),
                                    inp.shape(),
                                    "backward gradient shape {:?} != input shape {:?}",
                                    ig.shape(),
                                    inp.shape()
                                );
                                match grads.get(&inp.id()) {
                                    None => {
                                        grads.insert(inp.id(), ig);
                                    }
                                    Some(existing) => {
                                        let ig_data = ig.data_read();
                                        existing.update_data_no_grad(|dst| {
                                            for (d, &s) in dst.iter_mut().zip(ig_data.iter()) {
                                                *d += s;
                                            }
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
    }
}
