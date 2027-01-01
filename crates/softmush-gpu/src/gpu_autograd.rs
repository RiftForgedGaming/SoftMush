//! On-device arbitrary GPU autograd tape ([`GpuTape`]) for CUDA (`Device::Cuda`).
//!
//! Every forward and backward operator executes directly on VRAM [`GpuTensor`] buffers
//! backed by [`VramPool`] with zero host round-trips during graph construction or backprop.
//! Stale [`GpuVarId`] handles created before [`GpuTape::reset`] are rejected cleanly via a
//! monotonic `generation` counter.
//!
//! This module is 100% safe Rust (`#![deny(unsafe_code)]`) and reuses only the validated
//! `CudaBackend::dev_*` wrappers in [`crate::cuda`].
#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::mem::size_of;

use crate::types::{ActivationKind, BinaryOpKind, GateKind, GpuError, GpuResult};
use crate::vram::{CudaContext, GpuTensor, PooledGpuBuf};

/// Opaque generation-scoped handle referencing a tensor node inside a [`GpuTape`].
///
/// Carrying both `index` and `generation` ensures that any handle retained across
/// [`GpuTape::reset`] is rejected with [`GpuError::InvalidArgument`] instead of aliasing a new
/// node's VRAM buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GpuVarId {
    pub(crate) index: usize,
    pub(crate) generation: u64,
}

impl GpuVarId {
    /// Returns the node index within its originating tape generation.
    #[inline]
    pub const fn index(self) -> usize {
        self.index
    }

    /// Returns the tape generation at which this handle was created.
    #[inline]
    pub const fn generation(self) -> u64 {
        self.generation
    }
}

/// Tape operation record used during reverse-mode backpropagation.
enum TapeOp {
    Leaf,
    Matmul {
        a: GpuVarId,
        b: GpuVarId,
        m: usize,
        k: usize,
        n: usize,
    },
    Add {
        a: GpuVarId,
        b: GpuVarId,
    },
    Sub {
        a: GpuVarId,
        b: GpuVarId,
    },
    Mul {
        a: GpuVarId,
        b: GpuVarId,
    },
    Activation {
        x: GpuVarId,
        kind: ActivationKind,
    },
    GatedMul {
        a: GpuVarId,
        gate: GpuVarId,
        kind: GateKind,
    },
    RmsNorm {
        x: GpuVarId,
        weight: GpuVarId,
        rows: usize,
        d: usize,
        eps: f32,
    },
    Embedding {
        weight: GpuVarId,
        indices: PooledGpuBuf,
        n_tokens: usize,
        vocab_size: usize,
        d: usize,
    },
}

struct TapeNode {
    shape: Vec<usize>,
    numel: usize,
    requires_grad: bool,
    op: TapeOp,
    data: GpuTensor,
    grad: Option<GpuTensor>,
    has_grad: bool,
}

/// Pure shape validator for `matmul(a, b)`: requires 2D `[m, k] @ [k, n]` -> `(m, k, n)`.
pub fn check_matmul_shape(a: &[usize], b: &[usize]) -> GpuResult<(usize, usize, usize)> {
    if a.len() != 2 || b.len() != 2 {
        return Err(GpuError::InvalidArgument(format!(
            "GpuTape::matmul requires 2D tensors, got {a:?} and {b:?}"
        )));
    }
    let (m, k_a) = (a[0], a[1]);
    let (k_b, n) = (b[0], b[1]);
    if k_a != k_b {
        return Err(GpuError::InvalidArgument(format!(
            "GpuTape::matmul inner dim mismatch: {a:?} @ {b:?}"
        )));
    }
    if m == 0 || k_a == 0 || n == 0 {
        return Err(GpuError::InvalidArgument(format!(
            "GpuTape::matmul zero dimension not allowed: {a:?} @ {b:?}"
        )));
    }
    Ok((m, k_a, n))
}

/// Pure shape validator for same-shape elementwise ops (`add`, `sub`, `mul`, `gated_mul`).
pub fn check_same_shape(op_name: &str, a: &[usize], b: &[usize]) -> GpuResult<usize> {
    if a != b {
        return Err(GpuError::InvalidArgument(format!(
            "GpuTape::{op_name} shape mismatch: {a:?} vs {b:?}"
        )));
    }
    checked_numel(a)
}

/// Pure shape validator for `rmsnorm(x, weight, eps)` -> `(rows, d)`.
pub fn check_rmsnorm_shape(x: &[usize], weight: &[usize], eps: f32) -> GpuResult<(usize, usize)> {
    if x.is_empty() {
        return Err(GpuError::InvalidArgument(
            "GpuTape::rmsnorm requires x rank >= 1".into(),
        ));
    }
    if !(eps.is_finite() && eps > 0.0) {
        return Err(GpuError::InvalidArgument(format!(
            "GpuTape::rmsnorm requires finite eps > 0, got {eps}"
        )));
    }
    let d = *x.last().unwrap_or(&0);
    if weight != [d] {
        return Err(GpuError::InvalidArgument(format!(
            "GpuTape::rmsnorm weight shape mismatch: expected [{d}], got {weight:?}"
        )));
    }
    let total = checked_numel(x)?;
    if d == 0 || total == 0 {
        return Err(GpuError::InvalidArgument(format!(
            "GpuTape::rmsnorm zero dimension not allowed: x={x:?}, weight={weight:?}"
        )));
    }
    Ok((total / d, d))
}

/// Pure shape validator for `embedding(weight, n_tokens, vocab_size, d)`.
pub fn check_embedding_shape(
    weight: &[usize],
    indices_bytes: usize,
    n_tokens: usize,
    vocab_size: usize,
    d: usize,
) -> GpuResult<usize> {
    if n_tokens == 0 || vocab_size == 0 || d == 0 {
        return Err(GpuError::InvalidArgument(format!(
            "GpuTape::embedding zero dimension not allowed: n_tokens={n_tokens}, vocab_size={vocab_size}, d={d}"
        )));
    }
    if weight != [vocab_size, d] {
        return Err(GpuError::InvalidArgument(format!(
            "GpuTape::embedding weight shape mismatch: expected [{vocab_size}, {d}], got {weight:?}"
        )));
    }
    let need_bytes = n_tokens
        .checked_mul(size_of::<i64>())
        .ok_or_else(|| GpuError::InvalidArgument("GpuTape::embedding indices overflow".into()))?;
    if indices_bytes < need_bytes {
        return Err(GpuError::InvalidArgument(format!(
            "GpuTape::embedding d_indices too small: got {indices_bytes} bytes, need {need_bytes}"
        )));
    }
    Ok(need_bytes)
}

fn checked_numel(shape: &[usize]) -> GpuResult<usize> {
    let mut total = 1usize;
    for &d in shape {
        total = total.checked_mul(d).ok_or_else(|| {
            GpuError::InvalidArgument(format!("GpuTape shape {shape:?} numel overflow"))
        })?;
    }
    Ok(total)
}

/// On-device reverse-mode autograd tape executing directly on a [`CudaContext`].
///
/// All intermediate forward activations, backward gradients, and diamond/fan-out scratch buffers
/// are allocated from `ctx.pool()` and automatically returned to the pool on [`GpuTape::reset`],
/// achieving zero steady-state `cudaMalloc` calls after warmup.
pub struct GpuTape {
    ctx: CudaContext,
    nodes: Vec<TapeNode>,
    generation: u64,
}

impl std::fmt::Debug for GpuTape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuTape")
            .field("device_index", &self.ctx.device_index())
            .field("generation", &self.generation)
            .field("num_nodes", &self.nodes.len())
            .finish()
    }
}

impl GpuTape {
    /// Creates an empty [`GpuTape`] bound to `ctx`.
    pub fn new(ctx: CudaContext) -> Self {
        Self {
            ctx,
            nodes: Vec::new(),
            generation: 1,
        }
    }

    /// Returns the underlying [`CudaContext`].
    #[inline]
    pub fn ctx(&self) -> &CudaContext {
        &self.ctx
    }

    /// Returns the current tape generation (incremented on every [`Self::reset`]).
    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns the number of live nodes recorded in the current generation.
    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if no nodes are recorded in the current generation.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Records a non-differentiable input leaf (`requires_grad = false`).
    pub fn input(&mut self, data: GpuTensor) -> GpuVarId {
        self.push_leaf(data, false)
    }

    /// Records a parameter leaf with explicit `requires_grad`.
    pub fn param(&mut self, data: GpuTensor, requires_grad: bool) -> GpuVarId {
        self.push_leaf(data, requires_grad)
    }

    fn push_leaf(&mut self, data: GpuTensor, requires_grad: bool) -> GpuVarId {
        let shape = data.shape().to_vec();
        let numel = data.numel();
        let id = GpuVarId {
            index: self.nodes.len(),
            generation: self.generation,
        };
        self.nodes.push(TapeNode {
            shape,
            numel,
            requires_grad,
            op: TapeOp::Leaf,
            data,
            grad: None,
            has_grad: false,
        });
        id
    }

    fn push_op(&mut self, data: GpuTensor, requires_grad: bool, op: TapeOp) -> GpuVarId {
        let shape = data.shape().to_vec();
        let numel = data.numel();
        let id = GpuVarId {
            index: self.nodes.len(),
            generation: self.generation,
        };
        self.nodes.push(TapeNode {
            shape,
            numel,
            requires_grad,
            op,
            data,
            grad: None,
            has_grad: false,
        });
        id
    }

    fn validate_id(&self, id: GpuVarId) -> GpuResult<usize> {
        if id.generation != self.generation {
            return Err(GpuError::InvalidArgument(format!(
                "stale GpuVarId(index={}, gen={}) does not match tape generation {}",
                id.index, id.generation, self.generation
            )));
        }
        if id.index >= self.nodes.len() {
            return Err(GpuError::InvalidArgument(format!(
                "GpuVarId(index={}) out of bounds for tape length {}",
                id.index,
                self.nodes.len()
            )));
        }
        Ok(id.index)
    }

    /// Returns a reference to the forward VRAM [`GpuTensor`] for `id`.
    pub fn data(&self, id: GpuVarId) -> GpuResult<&GpuTensor> {
        let idx = self.validate_id(id)?;
        Ok(&self.nodes[idx].data)
    }

    /// Returns a reference to the accumulated gradient [`GpuTensor`] for `id`, or `None` if the
    /// node has `requires_grad == false` or did not receive a valid gradient during [`Self::backward`].
    pub fn grad(&self, id: GpuVarId) -> GpuResult<Option<&GpuTensor>> {
        let idx = self.validate_id(id)?;
        if self.nodes[idx].has_grad {
            Ok(self.nodes[idx].grad.as_ref())
        } else {
            Ok(None)
        }
    }

    /// Returns the shape slice of node `id`.
    pub fn shape(&self, id: GpuVarId) -> GpuResult<&[usize]> {
        let idx = self.validate_id(id)?;
        Ok(&self.nodes[idx].shape)
    }

    /// Matrix multiply `C[m, n] = A[m, k] @ B[k, n]` entirely in VRAM.
    pub fn matmul(&mut self, a: GpuVarId, b: GpuVarId) -> GpuResult<GpuVarId> {
        let ia = self.validate_id(a)?;
        let ib = self.validate_id(b)?;
        let (m, k, n) = check_matmul_shape(&self.nodes[ia].shape, &self.nodes[ib].shape)?;
        let out = GpuTensor::uninit(&self.ctx, &[m, n])?;
        self.ctx.backend().dev_gemm_f32(
            self.nodes[ia].data.addr(),
            self.nodes[ib].data.addr(),
            out.addr(),
            m,
            k,
            n,
            false,
            false,
            1.0,
            0.0,
            self.ctx.cublas(),
            self.ctx.compute_stream(),
        )?;
        let req = self.nodes[ia].requires_grad || self.nodes[ib].requires_grad;
        Ok(self.push_op(out, req, TapeOp::Matmul { a, b, m, k, n }))
    }

    /// Same-shape elementwise addition `a + b` in VRAM.
    pub fn add(&mut self, a: GpuVarId, b: GpuVarId) -> GpuResult<GpuVarId> {
        let ia = self.validate_id(a)?;
        let ib = self.validate_id(b)?;
        let n = check_same_shape("add", &self.nodes[ia].shape, &self.nodes[ib].shape)?;
        let shape = self.nodes[ia].shape.clone();
        let out = GpuTensor::uninit(&self.ctx, &shape)?;
        self.ctx.backend().dev_binary_op_f32(
            self.nodes[ia].data.addr(),
            self.nodes[ib].data.addr(),
            out.addr(),
            n,
            BinaryOpKind::Add,
            self.ctx.compute_stream(),
        )?;
        let req = self.nodes[ia].requires_grad || self.nodes[ib].requires_grad;
        Ok(self.push_op(out, req, TapeOp::Add { a, b }))
    }

    /// Same-shape elementwise subtraction `a - b` in VRAM.
    pub fn sub(&mut self, a: GpuVarId, b: GpuVarId) -> GpuResult<GpuVarId> {
        let ia = self.validate_id(a)?;
        let ib = self.validate_id(b)?;
        let n = check_same_shape("sub", &self.nodes[ia].shape, &self.nodes[ib].shape)?;
        let shape = self.nodes[ia].shape.clone();
        let out = GpuTensor::uninit(&self.ctx, &shape)?;
        self.ctx.backend().dev_binary_op_f32(
            self.nodes[ia].data.addr(),
            self.nodes[ib].data.addr(),
            out.addr(),
            n,
            BinaryOpKind::Sub,
            self.ctx.compute_stream(),
        )?;
        let req = self.nodes[ia].requires_grad || self.nodes[ib].requires_grad;
        Ok(self.push_op(out, req, TapeOp::Sub { a, b }))
    }

    /// Same-shape elementwise multiplication `a * b` in VRAM.
    pub fn mul(&mut self, a: GpuVarId, b: GpuVarId) -> GpuResult<GpuVarId> {
        let ia = self.validate_id(a)?;
        let ib = self.validate_id(b)?;
        let n = check_same_shape("mul", &self.nodes[ia].shape, &self.nodes[ib].shape)?;
        let shape = self.nodes[ia].shape.clone();
        let out = GpuTensor::uninit(&self.ctx, &shape)?;
        self.ctx.backend().dev_binary_op_f32(
            self.nodes[ia].data.addr(),
            self.nodes[ib].data.addr(),
            out.addr(),
            n,
            BinaryOpKind::Mul,
            self.ctx.compute_stream(),
        )?;
        let req = self.nodes[ia].requires_grad || self.nodes[ib].requires_grad;
        Ok(self.push_op(out, req, TapeOp::Mul { a, b }))
    }

    /// Elementwise unary activation (`ReLU`, `GeluTanh`, `SiLU`, `Sigmoid`, `Tanh`) in VRAM.
    pub fn activation(&mut self, x: GpuVarId, kind: ActivationKind) -> GpuResult<GpuVarId> {
        let ix = self.validate_id(x)?;
        let n = self.nodes[ix].numel;
        if n == 0 {
            return Err(GpuError::InvalidArgument(
                "GpuTape::activation empty tensor not allowed".into(),
            ));
        }
        let shape = self.nodes[ix].shape.clone();
        let out = GpuTensor::uninit(&self.ctx, &shape)?;
        self.ctx.backend().dev_activation_fwd_f32(
            self.nodes[ix].data.addr(),
            out.addr(),
            n,
            kind,
            self.ctx.compute_stream(),
        )?;
        let req = self.nodes[ix].requires_grad;
        Ok(self.push_op(out, req, TapeOp::Activation { x, kind }))
    }

    /// Fused gated elementwise multiplication `gate_fn(gate) * a` (`Sigmoid` / `SiLU`) in VRAM.
    pub fn gated_mul(
        &mut self,
        a: GpuVarId,
        gate: GpuVarId,
        kind: GateKind,
    ) -> GpuResult<GpuVarId> {
        let ia = self.validate_id(a)?;
        let ig = self.validate_id(gate)?;
        let n = check_same_shape("gated_mul", &self.nodes[ia].shape, &self.nodes[ig].shape)?;
        let shape = self.nodes[ia].shape.clone();
        let out = GpuTensor::uninit(&self.ctx, &shape)?;
        self.ctx.backend().dev_gated_mul_fwd_f32(
            self.nodes[ia].data.addr(),
            self.nodes[ig].data.addr(),
            out.addr(),
            n,
            kind,
            self.ctx.compute_stream(),
        )?;
        let req = self.nodes[ia].requires_grad || self.nodes[ig].requires_grad;
        Ok(self.push_op(out, req, TapeOp::GatedMul { a, gate, kind }))
    }

    /// Row-wise RMSNorm over `[..., d]` with learnable affine scale `weight` (`[d]`) in VRAM.
    pub fn rmsnorm(&mut self, x: GpuVarId, weight: GpuVarId, eps: f32) -> GpuResult<GpuVarId> {
        let ix = self.validate_id(x)?;
        let iw = self.validate_id(weight)?;
        let (rows, d) = check_rmsnorm_shape(&self.nodes[ix].shape, &self.nodes[iw].shape, eps)?;
        let shape = self.nodes[ix].shape.clone();
        let out = GpuTensor::uninit(&self.ctx, &shape)?;
        self.ctx.backend().dev_rmsnorm_fwd_f32(
            self.nodes[ix].data.addr(),
            Some(self.nodes[iw].data.addr()),
            out.addr(),
            rows,
            d,
            eps,
            self.ctx.compute_stream(),
        )?;
        let req = self.nodes[ix].requires_grad || self.nodes[iw].requires_grad;
        Ok(self.push_op(
            out,
            req,
            TapeOp::RmsNorm {
                x,
                weight,
                rows,
                d,
                eps,
            },
        ))
    }

    /// Embedding lookup gathering `n_tokens` rows from `weight` (`[vocab_size, d]`) using device
    /// `i64` token indices `d_indices`. Copies `d_indices` device-to-device into a pooled buffer so
    /// the tape remains memory-safe for [`Self::backward`] even if the caller drops `d_indices`.
    pub fn embedding(
        &mut self,
        weight: GpuVarId,
        d_indices: &PooledGpuBuf,
        n_tokens: usize,
        vocab_size: usize,
        d: usize,
    ) -> GpuResult<GpuVarId> {
        let iw = self.validate_id(weight)?;
        let need_bytes = check_embedding_shape(
            &self.nodes[iw].shape,
            d_indices.len_bytes(),
            n_tokens,
            vocab_size,
            d,
        )?;
        let indices_owned = self.ctx.alloc_bytes(need_bytes)?;
        self.ctx.dtod(&indices_owned, d_indices, need_bytes)?;
        let out = GpuTensor::uninit(&self.ctx, &[n_tokens, d])?;
        self.ctx.backend().dev_embedding_fwd_f32(
            self.nodes[iw].data.addr(),
            indices_owned.addr(),
            out.addr(),
            n_tokens,
            vocab_size,
            d,
            self.ctx.compute_stream(),
        )?;
        let req = self.nodes[iw].requires_grad;
        Ok(self.push_op(
            out,
            req,
            TapeOp::Embedding {
                weight,
                indices: indices_owned,
                n_tokens,
                vocab_size,
                d,
            },
        ))
    }

    /// Accumulates `src_buf` into `nodes[target].grad` using the diamond/fan-out rule:
    /// - First write stores directly (device-to-device copy).
    /// - Subsequent writes add into the existing gradient via `dev_binary_op_f32(..., Add)`.
    fn accum_grad_copy(
        ctx: &CudaContext,
        nodes: &mut [TapeNode],
        target_idx: usize,
        src_addr: crate::cuda::DeviceAddr,
    ) -> GpuResult<()> {
        if !nodes[target_idx].requires_grad {
            return Ok(());
        }
        let n = nodes[target_idx].numel;
        if nodes[target_idx].has_grad {
            let dst = nodes[target_idx].grad.as_ref().ok_or_else(|| {
                GpuError::Runtime("missing grad buffer with has_grad=true".into())
            })?;
            ctx.backend().dev_binary_op_f32(
                dst.addr(),
                src_addr,
                dst.addr(),
                n,
                BinaryOpKind::Add,
                ctx.compute_stream(),
            )?;
        } else {
            let dst = match nodes[target_idx].grad.take() {
                Some(g) => g,
                None => GpuTensor::uninit(ctx, &nodes[target_idx].shape)?,
            };
            ctx.backend().raw_dtod(
                dst.addr(),
                src_addr,
                n * size_of::<f32>(),
                ctx.compute_stream(),
            )?;
            nodes[target_idx].grad = Some(dst);
            nodes[target_idx].has_grad = true;
        }
        Ok(())
    }

    /// Accumulates `-src_buf` into `nodes[target].grad`:
    /// - First write zeros `grad` and computes `0 - src`.
    /// - Subsequent writes compute `grad - src`.
    fn accum_grad_neg_copy(
        ctx: &CudaContext,
        nodes: &mut [TapeNode],
        target_idx: usize,
        src_addr: crate::cuda::DeviceAddr,
    ) -> GpuResult<()> {
        if !nodes[target_idx].requires_grad {
            return Ok(());
        }
        let n = nodes[target_idx].numel;
        if !nodes[target_idx].has_grad {
            let dst = match nodes[target_idx].grad.take() {
                Some(g) => g,
                None => GpuTensor::uninit(ctx, &nodes[target_idx].shape)?,
            };
            dst.zero_in_place(ctx)?;
            nodes[target_idx].grad = Some(dst);
            nodes[target_idx].has_grad = true;
        }
        let dst = nodes[target_idx]
            .grad
            .as_ref()
            .ok_or_else(|| GpuError::Runtime("missing grad buffer with has_grad=true".into()))?;
        ctx.backend().dev_binary_op_f32(
            dst.addr(),
            src_addr,
            dst.addr(),
            n,
            BinaryOpKind::Sub,
            ctx.compute_stream(),
        )
    }

    /// Prepares a target gradient buffer for a kernel that writes directly into it:
    /// - On first write (`!has_grad`), returns the node's own gradient buffer (optionally zeroed)
    ///   and marks `has_grad = true`.
    /// - On subsequent writes (`has_grad`), returns a pooled scratch buffer (optionally zeroed)
    ///   to be folded in via [`Self::finish_grad_write`].
    fn begin_grad_write(
        ctx: &CudaContext,
        nodes: &mut [TapeNode],
        target_idx: usize,
        zero_init: bool,
    ) -> GpuResult<(GpuTensor, bool)> {
        if !nodes[target_idx].has_grad {
            let buf = match nodes[target_idx].grad.take() {
                Some(g) => g,
                None => GpuTensor::uninit(ctx, &nodes[target_idx].shape)?,
            };
            if zero_init {
                buf.zero_in_place(ctx)?;
            }
            Ok((buf, false))
        } else {
            let scratch = if zero_init {
                GpuTensor::zeros(ctx, &nodes[target_idx].shape)?
            } else {
                GpuTensor::uninit(ctx, &nodes[target_idx].shape)?
            };
            Ok((scratch, true))
        }
    }

    /// Finishes a gradient write begun by [`Self::begin_grad_write`].
    ///
    /// If `is_scratch` is `false`, stores `buf` directly as `nodes[target_idx].grad` (first write).
    /// If `is_scratch` is `true`, accumulates `buf` into the existing gradient via
    /// `dev_binary_op_f32(..., BinaryOpKind::Add)` and drops `buf` back into `VramPool`.
    fn finish_grad_write(
        ctx: &CudaContext,
        nodes: &mut [TapeNode],
        target_idx: usize,
        buf: GpuTensor,
        is_scratch: bool,
    ) -> GpuResult<()> {
        if is_scratch {
            let n = nodes[target_idx].numel;
            let dst = nodes[target_idx].grad.as_ref().ok_or_else(|| {
                GpuError::Runtime("missing grad buffer with has_grad=true".into())
            })?;
            ctx.backend().dev_binary_op_f32(
                dst.addr(),
                buf.addr(),
                dst.addr(),
                n,
                BinaryOpKind::Add,
                ctx.compute_stream(),
            )?;
            drop(buf);
        } else {
            nodes[target_idx].grad = Some(buf);
            nodes[target_idx].has_grad = true;
        }
        Ok(())
    }

    /// Runs reverse-mode automatic differentiation from scalar `loss` back to all reachable
    /// `requires_grad = true` leaves.
    ///
    /// Rejects stale [`GpuVarId`] handles and non-scalar losses (`numel != 1`).
    pub fn backward(&mut self, loss: GpuVarId) -> GpuResult<()> {
        let loss_idx = self.validate_id(loss)?;
        if self.nodes[loss_idx].numel != 1 {
            return Err(GpuError::InvalidArgument(format!(
                "GpuTape::backward requires scalar loss (numel == 1), got shape {:?}",
                self.nodes[loss_idx].shape
            )));
        }
        if !self.nodes[loss_idx].requires_grad {
            return Ok(());
        }
        // Always accumulate +1.0 into the scalar loss root (handles repeated backward(x) -> 2.0
        // and x*x then backward(x) -> 7.0).
        if !self.nodes[loss_idx].has_grad {
            let one = GpuTensor::upload_f32(&self.ctx, &[1.0f32], &[1])?;
            self.nodes[loss_idx].grad = Some(one);
            self.nodes[loss_idx].has_grad = true;
        } else if matches!(self.nodes[loss_idx].op, TapeOp::Leaf) {
            let one = GpuTensor::upload_f32(&self.ctx, &[1.0f32], &[1])?;
            Self::accum_grad_copy(&self.ctx, &mut self.nodes, loss_idx, one.addr())?;
        }

        let ctx = self.ctx.clone();
        let bk = ctx.backend();
        let stream = ctx.compute_stream();
        let cublas = ctx.cublas();

        for i in (0..=loss_idx).rev() {
            if !self.nodes[i].requires_grad {
                continue;
            }
            if !self.nodes[i].has_grad {
                continue;
            }

            // Temporarily extract op and grad_out so we can mutably borrow parent slots cleanly.
            let grad_out = self.nodes[i].grad.take();
            let op = std::mem::replace(&mut self.nodes[i].op, TapeOp::Leaf);
            let is_non_leaf = !matches!(op, TapeOp::Leaf);

            let res: GpuResult<()> = (|| {
                match op {
                    TapeOp::Leaf => Ok(()),
                    TapeOp::Matmul { a, b, m, k, n } => {
                        let go = grad_out.as_ref().ok_or_else(|| {
                            GpuError::Runtime("missing grad_out in Matmul".into())
                        })?;
                        let a_addr = self.nodes[a.index].data.addr();
                        let b_addr = self.nodes[b.index].data.addr();
                        if self.nodes[a.index].requires_grad {
                            let (ga_buf, is_scratch) =
                                Self::begin_grad_write(&ctx, &mut self.nodes, a.index, false)?;
                            bk.dev_gemm_f32(
                                go.addr(),
                                b_addr,
                                ga_buf.addr(),
                                m,
                                n,
                                k,
                                false,
                                true,
                                1.0,
                                0.0,
                                cublas,
                                stream,
                            )?;
                            Self::finish_grad_write(
                                &ctx,
                                &mut self.nodes,
                                a.index,
                                ga_buf,
                                is_scratch,
                            )?;
                        }
                        if self.nodes[b.index].requires_grad {
                            let (gb_buf, is_scratch) =
                                Self::begin_grad_write(&ctx, &mut self.nodes, b.index, false)?;
                            bk.dev_gemm_f32(
                                a_addr,
                                go.addr(),
                                gb_buf.addr(),
                                k,
                                m,
                                n,
                                true,
                                false,
                                1.0,
                                0.0,
                                cublas,
                                stream,
                            )?;
                            Self::finish_grad_write(
                                &ctx,
                                &mut self.nodes,
                                b.index,
                                gb_buf,
                                is_scratch,
                            )?;
                        }
                        Ok(())
                    }
                    TapeOp::Add { a, b } => {
                        let go = grad_out
                            .as_ref()
                            .ok_or_else(|| GpuError::Runtime("missing grad_out in Add".into()))?;
                        Self::accum_grad_copy(&ctx, &mut self.nodes, a.index, go.addr())?;
                        Self::accum_grad_copy(&ctx, &mut self.nodes, b.index, go.addr())
                    }
                    TapeOp::Sub { a, b } => {
                        let go = grad_out
                            .as_ref()
                            .ok_or_else(|| GpuError::Runtime("missing grad_out in Sub".into()))?;
                        Self::accum_grad_copy(&ctx, &mut self.nodes, a.index, go.addr())?;
                        Self::accum_grad_neg_copy(&ctx, &mut self.nodes, b.index, go.addr())
                    }
                    TapeOp::Mul { a, b } => {
                        let go = grad_out
                            .as_ref()
                            .ok_or_else(|| GpuError::Runtime("missing grad_out in Mul".into()))?;
                        let n = self.nodes[i].numel;
                        let a_addr = self.nodes[a.index].data.addr();
                        let b_addr = self.nodes[b.index].data.addr();
                        if self.nodes[a.index].requires_grad {
                            let (ga_buf, is_scratch) =
                                Self::begin_grad_write(&ctx, &mut self.nodes, a.index, false)?;
                            bk.dev_binary_op_f32(
                                go.addr(),
                                b_addr,
                                ga_buf.addr(),
                                n,
                                BinaryOpKind::Mul,
                                stream,
                            )?;
                            Self::finish_grad_write(
                                &ctx,
                                &mut self.nodes,
                                a.index,
                                ga_buf,
                                is_scratch,
                            )?;
                        }
                        if self.nodes[b.index].requires_grad {
                            let (gb_buf, is_scratch) =
                                Self::begin_grad_write(&ctx, &mut self.nodes, b.index, false)?;
                            bk.dev_binary_op_f32(
                                go.addr(),
                                a_addr,
                                gb_buf.addr(),
                                n,
                                BinaryOpKind::Mul,
                                stream,
                            )?;
                            Self::finish_grad_write(
                                &ctx,
                                &mut self.nodes,
                                b.index,
                                gb_buf,
                                is_scratch,
                            )?;
                        }
                        Ok(())
                    }
                    TapeOp::Activation { x, kind } => {
                        let go = grad_out.as_ref().ok_or_else(|| {
                            GpuError::Runtime("missing grad_out in Activation".into())
                        })?;
                        if self.nodes[x.index].requires_grad {
                            let n = self.nodes[i].numel;
                            let x_addr = self.nodes[x.index].data.addr();
                            let (gx_buf, is_scratch) =
                                Self::begin_grad_write(&ctx, &mut self.nodes, x.index, false)?;
                            bk.dev_activation_bwd_f32(
                                go.addr(),
                                x_addr,
                                gx_buf.addr(),
                                n,
                                kind,
                                stream,
                            )?;
                            Self::finish_grad_write(
                                &ctx,
                                &mut self.nodes,
                                x.index,
                                gx_buf,
                                is_scratch,
                            )?;
                        }
                        Ok(())
                    }
                    TapeOp::GatedMul { a, gate, kind } => {
                        let go = grad_out.as_ref().ok_or_else(|| {
                            GpuError::Runtime("missing grad_out in GatedMul".into())
                        })?;
                        let n = self.nodes[i].numel;
                        let a_addr = self.nodes[a.index].data.addr();
                        let g_addr = self.nodes[gate.index].data.addr();
                        let ga_state = if self.nodes[a.index].requires_grad {
                            Some(Self::begin_grad_write(
                                &ctx,
                                &mut self.nodes,
                                a.index,
                                false,
                            )?)
                        } else {
                            None
                        };
                        let gg_state = if self.nodes[gate.index].requires_grad {
                            Some(Self::begin_grad_write(
                                &ctx,
                                &mut self.nodes,
                                gate.index,
                                false,
                            )?)
                        } else {
                            None
                        };
                        if ga_state.is_some() || gg_state.is_some() {
                            bk.dev_gated_mul_bwd_f32(
                                go.addr(),
                                a_addr,
                                g_addr,
                                ga_state.as_ref().map(|(t, _)| t.addr()),
                                gg_state.as_ref().map(|(t, _)| t.addr()),
                                n,
                                kind,
                                stream,
                            )?;
                            if let Some((buf, is_scratch)) = ga_state {
                                Self::finish_grad_write(
                                    &ctx,
                                    &mut self.nodes,
                                    a.index,
                                    buf,
                                    is_scratch,
                                )?;
                            }
                            if let Some((buf, is_scratch)) = gg_state {
                                Self::finish_grad_write(
                                    &ctx,
                                    &mut self.nodes,
                                    gate.index,
                                    buf,
                                    is_scratch,
                                )?;
                            }
                        }
                        Ok(())
                    }
                    TapeOp::RmsNorm {
                        x,
                        weight,
                        rows,
                        d,
                        eps,
                    } => {
                        let go = grad_out.as_ref().ok_or_else(|| {
                            GpuError::Runtime("missing grad_out in RmsNorm".into())
                        })?;
                        let x_addr = self.nodes[x.index].data.addr();
                        let w_addr = self.nodes[weight.index].data.addr();
                        let gx_state = if self.nodes[x.index].requires_grad {
                            Some(Self::begin_grad_write(
                                &ctx,
                                &mut self.nodes,
                                x.index,
                                false,
                            )?)
                        } else {
                            None
                        };
                        // `sm_cuda_rmsnorm_bwd_f32` accumulates into `grad_w`, so always zero.
                        let gw_state = if self.nodes[weight.index].requires_grad {
                            Some(Self::begin_grad_write(
                                &ctx,
                                &mut self.nodes,
                                weight.index,
                                true,
                            )?)
                        } else {
                            None
                        };
                        if gx_state.is_some() || gw_state.is_some() {
                            bk.dev_rmsnorm_bwd_f32(
                                go.addr(),
                                x_addr,
                                Some(w_addr),
                                gx_state.as_ref().map(|(t, _)| t.addr()),
                                gw_state.as_ref().map(|(t, _)| t.addr()),
                                rows,
                                d,
                                eps,
                                stream,
                            )?;
                            if let Some((buf, is_scratch)) = gx_state {
                                Self::finish_grad_write(
                                    &ctx,
                                    &mut self.nodes,
                                    x.index,
                                    buf,
                                    is_scratch,
                                )?;
                            }
                            if let Some((buf, is_scratch)) = gw_state {
                                Self::finish_grad_write(
                                    &ctx,
                                    &mut self.nodes,
                                    weight.index,
                                    buf,
                                    is_scratch,
                                )?;
                            }
                        }
                        Ok(())
                    }
                    TapeOp::Embedding {
                        weight,
                        ref indices,
                        n_tokens,
                        vocab_size,
                        d,
                    } => {
                        let go = grad_out.as_ref().ok_or_else(|| {
                            GpuError::Runtime("missing grad_out in Embedding".into())
                        })?;
                        if self.nodes[weight.index].requires_grad {
                            // `sm_cuda_embedding_bwd_f32` atomicAdds into `grad_weight`.
                            let (gw_buf, is_scratch) =
                                Self::begin_grad_write(&ctx, &mut self.nodes, weight.index, true)?;
                            bk.dev_embedding_bwd_f32(
                                go.addr(),
                                indices.addr(),
                                gw_buf.addr(),
                                n_tokens,
                                vocab_size,
                                d,
                                stream,
                            )?;
                            Self::finish_grad_write(
                                &ctx,
                                &mut self.nodes,
                                weight.index,
                                gw_buf,
                                is_scratch,
                            )?;
                        }
                        Ok(())
                    }
                }
            })();

            // Restore op; clear non-leaf intermediate adjoints so repeated backward() stays clean.
            self.nodes[i].op = op;
            if is_non_leaf {
                self.nodes[i].grad = None;
                self.nodes[i].has_grad = false;
            } else {
                self.nodes[i].grad = grad_out;
            }
            res?;
        }
        Ok(())
    }

    /// Zero-fills all allocated gradient buffers in place and clears `has_grad` flags.
    pub fn zero_grads(&mut self) -> GpuResult<()> {
        for node in &mut self.nodes {
            if let Some(ref g) = node.grad {
                g.zero_in_place(&self.ctx)?;
            }
            node.has_grad = false;
        }
        Ok(())
    }

    /// Clears all recorded nodes, returns all pooled forward/backward VRAM buffers to
    /// `ctx.pool()`, and increments `generation` so any retained [`GpuVarId`] is rejected cleanly.
    pub fn reset(&mut self) {
        self.nodes.clear();
        self.generation = self.generation.wrapping_add(1);
    }

    /// Applies an in-place VRAM AdamW update to `param` using its accumulated gradient and
    /// caller-owned moment buffers `m` and `v`.
    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step(
        &mut self,
        param: GpuVarId,
        m: &GpuTensor,
        v: &GpuTensor,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        wd: f32,
        step: i32,
    ) -> GpuResult<()> {
        let idx = self.validate_id(param)?;
        let node = &self.nodes[idx];
        let n = node.numel;
        if m.numel() != n || v.numel() != n {
            return Err(GpuError::InvalidArgument(format!(
                "GpuTape::adamw_step state size mismatch: param={n}, m={}, v={}",
                m.numel(),
                v.numel()
            )));
        }
        if !node.has_grad {
            return Err(GpuError::InvalidArgument(format!(
                "GpuTape::adamw_step param(index={}) has no valid gradient",
                param.index
            )));
        }
        let grad = node.grad.as_ref().ok_or_else(|| {
            GpuError::InvalidArgument(format!(
                "GpuTape::adamw_step param(index={}) has no gradient",
                param.index
            ))
        })?;
        self.ctx.backend().dev_adamw_step_f32(
            node.data.addr(),
            grad.addr(),
            m.addr(),
            v.addr(),
            n,
            lr,
            beta1,
            beta2,
            eps,
            wd,
            step,
            self.ctx.compute_stream(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_validators_reject_mismatches() {
        assert_eq!(check_matmul_shape(&[2, 3], &[3, 4]).unwrap(), (2, 3, 4));
        assert!(check_matmul_shape(&[2, 3], &[4, 5]).is_err());
        assert!(check_matmul_shape(&[2, 3, 4], &[4, 5]).is_err());
        assert!(check_matmul_shape(&[0, 3], &[3, 4]).is_err());

        assert_eq!(check_same_shape("add", &[2, 5], &[2, 5]).unwrap(), 10);
        assert!(check_same_shape("add", &[2, 5], &[5, 2]).is_err());

        assert_eq!(check_rmsnorm_shape(&[2, 3, 8], &[8], 1e-5).unwrap(), (6, 8));
        assert!(check_rmsnorm_shape(&[2, 8], &[4], 1e-5).is_err());
        assert!(check_rmsnorm_shape(&[2, 8], &[8], 0.0).is_err());
        assert!(check_rmsnorm_shape(&[], &[], 1e-5).is_err());

        assert_eq!(check_embedding_shape(&[16, 8], 32, 4, 16, 8).unwrap(), 32);
        assert!(check_embedding_shape(&[16, 8], 16, 4, 16, 8).is_err());
        assert!(check_embedding_shape(&[16, 7], 32, 4, 16, 8).is_err());
    }
}
