//! Lightweight static Trace-and-Fuse Graph IR, CPU fused interpreter, and WGSL compute shader
//! codegen.
//!
//! Provides a zero-dependency intermediate representation ([`ComputeGraph`]) constructed via
//! [`GraphBuilder`], automatic maximal single-consumer elementwise fusion
//! ([`ComputeGraph::optimize_fusion`]), exact CPU execution for both unfused and fused plans
//! (`execute_cpu`), and valid `@compute @workgroup_size(256)` WGSL shader generation
//! ([`FusedPlan::emit_wgsl_kernels`]) ready for `wgpu`/`naga` compilation.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::shape::{broadcast_shape, broadcast_strides, compute_strides, numel};
use crate::Tensor;

/// Unique identifier for a node inside a [`ComputeGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub usize);

/// Supported elementwise activation functions in the Graph IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActivationKind {
    /// Rectified linear unit: `max(0, x)`.
    ReLU,
    /// Tanh-approximated GELU: `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`.
    GeluTanh,
    /// Sigmoid Linear Unit (Swish): `x * sigmoid(x)`.
    SiLU,
    /// Logistic sigmoid: `1 / (1 + exp(-x))`.
    Sigmoid,
    /// Hyperbolic tangent: `tanh(x)`.
    Tanh,
}

/// Supported elementwise binary operations in the Graph IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    /// Elementwise addition (`a + b`).
    Add,
    /// Elementwise subtraction (`a - b`).
    Sub,
    /// Elementwise multiplication (`a * b`).
    Mul,
    /// Elementwise division (`a / b`).
    Div,
}

/// Operation descriptor for a single node in a [`ComputeGraph`].
#[derive(Debug, Clone, PartialEq)]
pub enum IrOp {
    /// Graph runtime input tensor identified by `name` and fixed `shape`.
    Input {
        /// Lookup key in the execution input map.
        name: String,
        /// Expected static tensor shape.
        shape: Vec<usize>,
    },
    /// Graph parameter (weight/bias) tensor identified by `name` and fixed `shape`.
    Param {
        /// Lookup key in the execution input map.
        name: String,
        /// Expected static tensor shape.
        shape: Vec<usize>,
    },
    /// Matrix multiplication (`a @ b`) with NumPy-style batch broadcasting.
    MatMul {
        /// Left-hand matrix operand.
        a: NodeId,
        /// Right-hand matrix operand.
        b: NodeId,
    },
    /// Root Mean Square Normalization over the last dimension.
    RmsNorm {
        /// Input activation node.
        x: NodeId,
        /// Optional affine scale parameter node of shape `[D]`.
        weight: Option<NodeId>,
        /// Numerical stability epsilon added to mean square.
        eps: f32,
    },
    /// Layer Normalization over the last dimension.
    LayerNorm {
        /// Input activation node.
        x: NodeId,
        /// Optional affine scale parameter node of shape `[D]`.
        weight: Option<NodeId>,
        /// Optional affine bias parameter node of shape `[D]`.
        bias: Option<NodeId>,
        /// Numerical stability epsilon added to variance.
        eps: f32,
    },
    /// Elementwise unary activation.
    Activation {
        /// Input node.
        x: NodeId,
        /// Activation kind.
        kind: ActivationKind,
    },
    /// Elementwise binary operation with NumPy-style broadcasting.
    Binary {
        /// Left-hand operand.
        a: NodeId,
        /// Right-hand operand.
        b: NodeId,
        /// Binary operation kind.
        op: BinaryOp,
    },
    /// Elementwise gated multiplication (`a * silu(gate)` if `silu`, else `a * gate`).
    GatedMul {
        /// Value operand.
        a: NodeId,
        /// Gate operand.
        gate: NodeId,
        /// Whether to apply `SiLU` to `gate` before multiplying.
        silu: bool,
    },
    /// Elementwise constant scalar multiplication (`x * factor`).
    Scale {
        /// Input node.
        x: NodeId,
        /// Constant scalar multiplier.
        factor: f32,
    },
}

impl IrOp {
    /// Returns `true` if this op is an elementwise op eligible for elementwise kernel fusion.
    #[inline]
    pub fn is_elementwise(&self) -> bool {
        matches!(
            self,
            IrOp::Activation { .. }
                | IrOp::Binary { .. }
                | IrOp::GatedMul { .. }
                | IrOp::Scale { .. }
        )
    }

    /// Returns `true` if this op is a non-compute leaf (`Input` or `Param`).
    #[inline]
    pub fn is_leaf(&self) -> bool {
        matches!(self, IrOp::Input { .. } | IrOp::Param { .. })
    }

    /// Returns all direct operand [`NodeId`]s read by this op in deterministic order.
    pub fn inputs(&self) -> Vec<NodeId> {
        match self {
            IrOp::Input { .. } | IrOp::Param { .. } => Vec::new(),
            IrOp::MatMul { a, b } | IrOp::Binary { a, b, .. } => vec![*a, *b],
            IrOp::GatedMul { a, gate, .. } => vec![*a, *gate],
            IrOp::RmsNorm { x, weight, .. } => {
                let mut v = vec![*x];
                if let Some(w) = weight {
                    v.push(*w);
                }
                v
            }
            IrOp::LayerNorm {
                x, weight, bias, ..
            } => {
                let mut v = vec![*x];
                if let Some(w) = weight {
                    v.push(*w);
                }
                if let Some(b) = bias {
                    v.push(*b);
                }
                v
            }
            IrOp::Activation { x, .. } | IrOp::Scale { x, .. } => vec![*x],
        }
    }
}

/// A typed, shape-inferred node inside a [`ComputeGraph`].
#[derive(Debug, Clone, PartialEq)]
pub struct IrNode {
    /// Node identifier (matches its index in [`ComputeGraph::nodes`]).
    pub id: NodeId,
    /// Operation performed by this node.
    pub op: IrOp,
    /// Inferred static output tensor shape.
    pub shape: Vec<usize>,
}

/// Builder for constructing static [`ComputeGraph`] instances with eager shape inference.
#[derive(Debug, Clone, Default)]
pub struct GraphBuilder {
    nodes: Vec<IrNode>,
}

impl GraphBuilder {
    /// Creates an empty [`GraphBuilder`].
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    /// Returns the inferred static shape of an already-added node.
    ///
    /// # Panics
    /// Panics if `id` does not exist in this builder.
    pub fn node_shape(&self, id: NodeId) -> &[usize] {
        &self.nodes[id.0].shape
    }

    fn push(&mut self, op: IrOp, shape: Vec<usize>) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(IrNode { id, op, shape });
        id
    }

    /// Declares a graph input tensor.
    pub fn input(&mut self, name: impl Into<String>, shape: &[usize]) -> NodeId {
        let shape_vec = shape.to_vec();
        self.push(
            IrOp::Input {
                name: name.into(),
                shape: shape_vec.clone(),
            },
            shape_vec,
        )
    }

    /// Declares a graph parameter tensor.
    pub fn param(&mut self, name: impl Into<String>, shape: &[usize]) -> NodeId {
        let shape_vec = shape.to_vec();
        self.push(
            IrOp::Param {
                name: name.into(),
                shape: shape_vec.clone(),
            },
            shape_vec,
        )
    }

    /// Adds a matrix multiplication node (`a @ b`).
    ///
    /// # Panics
    /// Panics if `a` or `b` have rank `< 2` or incompatible inner/batch dimensions.
    pub fn matmul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let sa = self.node_shape(a).to_vec();
        let sb = self.node_shape(b).to_vec();
        assert!(
            sa.len() >= 2 && sb.len() >= 2,
            "MatMul requires rank >= 2 operands, got {sa:?} and {sb:?}"
        );
        let m = sa[sa.len() - 2];
        let k_a = sa[sa.len() - 1];
        let k_b = sb[sb.len() - 2];
        let n = sb[sb.len() - 1];
        assert_eq!(k_a, k_b, "MatMul inner dimension mismatch: {sa:?} @ {sb:?}");
        let mut out_shape = broadcast_shape(&sa[..sa.len() - 2], &sb[..sb.len() - 2]);
        out_shape.push(m);
        out_shape.push(n);
        self.push(IrOp::MatMul { a, b }, out_shape)
    }

    /// Adds an RMSNorm node over the last dimension of `x`.
    ///
    /// # Panics
    /// Panics if `x` is 0-D or if `weight` shape does not match `[last_dim]`.
    pub fn rms_norm(&mut self, x: NodeId, weight: Option<NodeId>, eps: f32) -> NodeId {
        let sx = self.node_shape(x).to_vec();
        assert!(!sx.is_empty(), "RmsNorm requires rank >= 1 input");
        let d = *sx.last().unwrap();
        if let Some(w) = weight {
            assert_eq!(
                self.node_shape(w),
                &[d],
                "RmsNorm weight shape mismatch: expected [{d}], got {:?}",
                self.node_shape(w)
            );
        }
        self.push(IrOp::RmsNorm { x, weight, eps }, sx)
    }

    /// Adds a LayerNorm node over the last dimension of `x`.
    ///
    /// # Panics
    /// Panics if `x` is 0-D or if `weight`/`bias` shapes do not match `[last_dim]`.
    pub fn layer_norm(
        &mut self,
        x: NodeId,
        weight: Option<NodeId>,
        bias: Option<NodeId>,
        eps: f32,
    ) -> NodeId {
        let sx = self.node_shape(x).to_vec();
        assert!(!sx.is_empty(), "LayerNorm requires rank >= 1 input");
        let d = *sx.last().unwrap();
        if let Some(w) = weight {
            assert_eq!(
                self.node_shape(w),
                &[d],
                "LayerNorm weight shape mismatch: expected [{d}], got {:?}",
                self.node_shape(w)
            );
        }
        if let Some(b) = bias {
            assert_eq!(
                self.node_shape(b),
                &[d],
                "LayerNorm bias shape mismatch: expected [{d}], got {:?}",
                self.node_shape(b)
            );
        }
        self.push(
            IrOp::LayerNorm {
                x,
                weight,
                bias,
                eps,
            },
            sx,
        )
    }

    /// Adds an elementwise activation node.
    pub fn activation(&mut self, x: NodeId, kind: ActivationKind) -> NodeId {
        let sx = self.node_shape(x).to_vec();
        self.push(IrOp::Activation { x, kind }, sx)
    }

    /// Adds an elementwise binary operation node with NumPy-style broadcasting.
    pub fn binary(&mut self, a: NodeId, b: NodeId, op: BinaryOp) -> NodeId {
        let out_shape = broadcast_shape(self.node_shape(a), self.node_shape(b));
        self.push(IrOp::Binary { a, b, op }, out_shape)
    }

    /// Adds an elementwise gated multiplication node (`a * silu(gate)` if `silu`, else `a * gate`).
    pub fn gated_mul(&mut self, a: NodeId, gate: NodeId, silu: bool) -> NodeId {
        let out_shape = broadcast_shape(self.node_shape(a), self.node_shape(gate));
        self.push(IrOp::GatedMul { a, gate, silu }, out_shape)
    }

    /// Adds an elementwise constant scalar multiplication node (`x * factor`).
    pub fn scale(&mut self, x: NodeId, factor: f32) -> NodeId {
        let sx = self.node_shape(x).to_vec();
        self.push(IrOp::Scale { x, factor }, sx)
    }

    /// Finalizes the [`ComputeGraph`] with the specified output [`NodeId`].
    ///
    /// # Panics
    /// Panics if `output` does not exist in this builder.
    pub fn build(self, output: NodeId) -> ComputeGraph {
        assert!(
            output.0 < self.nodes.len(),
            "output NodeId({}) out of range (graph has {} nodes)",
            output.0,
            self.nodes.len()
        );
        ComputeGraph {
            nodes: self.nodes,
            output,
        }
    }
}

/// Summary statistics produced by [`ComputeGraph::optimize_fusion`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusionReport {
    /// Total number of reachable compute ops (excluding `Input`/`Param` leaves) before fusion.
    pub original_ops: usize,
    /// Total number of scheduled compute launches after fusion.
    pub fused_ops: usize,
    /// Number of [`FusedElementwiseKernel`] super-ops formed (each fusing `>= 2` elementwise ops).
    pub fused_kernels: usize,
    /// Number of kernel launches eliminated (`original_ops - fused_ops`).
    pub eliminated_launches: usize,
    /// Bytes of intermediate `f32` tensor buffers no longer materialized to memory.
    pub eliminated_intermediate_bytes: usize,
}

/// Operand source inside a [`FusedElementwiseKernel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusedValueRef {
    /// External input buffer index into [`FusedElementwiseKernel::external_inputs`].
    External(usize),
    /// Intermediate scalar register produced by an earlier op inside [`FusedElementwiseKernel::ops`].
    Local(usize),
}

/// A single scalar operation inside a [`FusedElementwiseKernel`].
#[derive(Debug, Clone, PartialEq)]
pub enum FusedScalarOp {
    /// Unary activation on a scalar register/input.
    Activation {
        /// Input value reference.
        x: FusedValueRef,
        /// Activation kind.
        kind: ActivationKind,
    },
    /// Binary scalar operation.
    Binary {
        /// Left operand reference.
        a: FusedValueRef,
        /// Right operand reference.
        b: FusedValueRef,
        /// Binary operation kind.
        op: BinaryOp,
    },
    /// Gated scalar multiplication (`a * silu(gate)` if `silu`, else `a * gate`).
    GatedMul {
        /// Value operand reference.
        a: FusedValueRef,
        /// Gate operand reference.
        gate: FusedValueRef,
        /// Whether to apply `SiLU` to `gate`.
        silu: bool,
    },
    /// Constant scalar multiplication (`x * factor`).
    Scale {
        /// Input value reference.
        x: FusedValueRef,
        /// Constant scalar multiplier.
        factor: f32,
    },
}

/// A fused super-op combining a maximal single-consumer chain/tree of elementwise ops into a
/// single pass with zero materialized intermediate buffers.
#[derive(Debug, Clone, PartialEq)]
pub struct FusedElementwiseKernel {
    /// Deterministic kernel identifier (used as the WGSL entry-point function name).
    pub name: String,
    /// Graph [`NodeId`] whose value this fused kernel produces.
    pub output_node: NodeId,
    /// Output tensor shape shared by all fused internal operations.
    pub output_shape: Vec<usize>,
    /// External [`NodeId`]s read by this kernel, paired with their static shapes.
    pub external_inputs: Vec<(NodeId, Vec<usize>)>,
    /// Topologically ordered scalar operations; the last op produces the kernel output.
    pub ops: Vec<FusedScalarOp>,
    /// Original graph [`NodeId`]s absorbed into this kernel (in topological order, ending with
    /// `output_node`).
    pub fused_node_ids: Vec<NodeId>,
}

/// A single scheduled execution step inside a [`FusedPlan`].
#[derive(Debug, Clone, PartialEq)]
pub enum PlanStep {
    /// Execute a single unfused graph node (`MatMul`, `RmsNorm`, `LayerNorm`, or standalone op).
    Single(NodeId),
    /// Execute a fused elementwise super-op kernel in one pass.
    FusedElementwise(FusedElementwiseKernel),
}

/// Static computation graph supporting unfused CPU execution and automatic elementwise fusion.
#[derive(Debug, Clone, PartialEq)]
pub struct ComputeGraph {
    nodes: Vec<IrNode>,
    output: NodeId,
}

impl ComputeGraph {
    /// Returns all nodes in topological construction order.
    #[inline]
    pub fn nodes(&self) -> &[IrNode] {
        &self.nodes
    }

    /// Returns the designated graph output [`NodeId`].
    #[inline]
    pub fn output(&self) -> NodeId {
        self.output
    }

    /// Computes reachability mask from `self.output` and per-node consumer counts among reachable
    /// nodes.
    fn reachability_and_consumers(&self) -> (Vec<bool>, Vec<usize>) {
        let n = self.nodes.len();
        let mut reachable = vec![false; n];
        let mut stack = vec![self.output];
        while let Some(id) = stack.pop() {
            if reachable[id.0] {
                continue;
            }
            reachable[id.0] = true;
            for inp in self.nodes[id.0].op.inputs() {
                if !reachable[inp.0] {
                    stack.push(inp);
                }
            }
        }

        let mut consumer_count = vec![0usize; n];
        for node in &self.nodes {
            if !reachable[node.id.0] {
                continue;
            }
            for inp in node.op.inputs() {
                consumer_count[inp.0] += 1;
            }
        }
        (reachable, consumer_count)
    }

    /// Automatically fuses maximal single-consumer elementwise chains (`Binary`, `Activation`,
    /// `GatedMul`, `Scale`) into [`FusedElementwiseKernel`] super-ops, returning both the
    /// executable [`FusedPlan`] and a [`FusionReport`].
    pub fn optimize_fusion(&self) -> (FusedPlan, FusionReport) {
        let n = self.nodes.len();
        let (reachable, consumer_count) = self.reachability_and_consumers();

        let mut assigned = vec![false; n];
        let mut cluster_by_root: BTreeMap<usize, Vec<NodeId>> = BTreeMap::new();

        // Walk reachable nodes in reverse topological order so maximal elementwise chains are
        // rooted at their deepest consumer.
        for idx in (0..n).rev() {
            if !reachable[idx] || assigned[idx] {
                continue;
            }
            let root = &self.nodes[idx];
            if !root.op.is_elementwise() {
                continue;
            }

            let root_shape = &root.shape;
            let mut cluster: Vec<NodeId> = Vec::new();
            let mut stack = vec![root.id];
            while let Some(cur_id) = stack.pop() {
                if assigned[cur_id.0] {
                    continue;
                }
                assigned[cur_id.0] = true;
                cluster.push(cur_id);

                for pred_id in self.nodes[cur_id.0].op.inputs() {
                    let pred = &self.nodes[pred_id.0];
                    if !assigned[pred_id.0]
                        && pred.op.is_elementwise()
                        && pred_id != self.output
                        && consumer_count[pred_id.0] == 1
                        && pred.shape == *root_shape
                    {
                        stack.push(pred_id);
                    }
                }
            }

            if cluster.len() >= 2 {
                cluster.sort();
                cluster_by_root.insert(idx, cluster);
            } else {
                // Single standalone elementwise op: leave as PlanStep::Single.
                assigned[idx] = false;
            }
        }

        // Build topologically ordered FusedPlan steps and tally fusion statistics.
        let mut steps: Vec<PlanStep> = Vec::new();
        let mut original_ops = 0usize;
        let mut fused_kernels = 0usize;
        let mut eliminated_intermediate_bytes = 0usize;

        for idx in 0..n {
            if !reachable[idx] {
                continue;
            }
            let node = &self.nodes[idx];
            if node.op.is_leaf() {
                continue;
            }
            original_ops += 1;

            if let Some(cluster_ids) = cluster_by_root.get(&idx) {
                let kernel_name = format!("fused_ew_{fused_kernels}");
                fused_kernels += 1;

                // Tally intermediate buffers eliminated (all absorbed nodes except the root).
                for &cid in cluster_ids {
                    if cid != node.id {
                        eliminated_intermediate_bytes +=
                            numel(&self.nodes[cid.0].shape) * std::mem::size_of::<f32>();
                    }
                }

                let kernel = self.build_fused_kernel(kernel_name, node.id, cluster_ids);
                steps.push(PlanStep::FusedElementwise(kernel));
            } else if !assigned[idx] {
                steps.push(PlanStep::Single(node.id));
            }
        }

        let fused_ops = steps.len();
        let report = FusionReport {
            original_ops,
            fused_ops,
            fused_kernels,
            eliminated_launches: original_ops.saturating_sub(fused_ops),
            eliminated_intermediate_bytes,
        };
        let plan = FusedPlan {
            nodes: self.nodes.clone(),
            output: self.output,
            steps,
        };
        (plan, report)
    }

    fn build_fused_kernel(
        &self,
        name: String,
        output_node: NodeId,
        cluster_ids: &[NodeId],
    ) -> FusedElementwiseKernel {
        let mut local_index: BTreeMap<NodeId, usize> = BTreeMap::new();
        for (pos, &nid) in cluster_ids.iter().enumerate() {
            local_index.insert(nid, pos);
        }

        let mut external_map: BTreeMap<NodeId, usize> = BTreeMap::new();
        let mut external_inputs: Vec<(NodeId, Vec<usize>)> = Vec::new();
        let mut resolve = |nid: NodeId| -> FusedValueRef {
            if let Some(&loc) = local_index.get(&nid) {
                FusedValueRef::Local(loc)
            } else {
                let ext_idx = *external_map.entry(nid).or_insert_with(|| {
                    let idx = external_inputs.len();
                    external_inputs.push((nid, self.nodes[nid.0].shape.clone()));
                    idx
                });
                FusedValueRef::External(ext_idx)
            }
        };

        let mut ops = Vec::with_capacity(cluster_ids.len());
        for &nid in cluster_ids {
            let scalar_op = match &self.nodes[nid.0].op {
                IrOp::Activation { x, kind } => FusedScalarOp::Activation {
                    x: resolve(*x),
                    kind: *kind,
                },
                IrOp::Binary { a, b, op } => FusedScalarOp::Binary {
                    a: resolve(*a),
                    b: resolve(*b),
                    op: *op,
                },
                IrOp::GatedMul { a, gate, silu } => FusedScalarOp::GatedMul {
                    a: resolve(*a),
                    gate: resolve(*gate),
                    silu: *silu,
                },
                IrOp::Scale { x, factor } => FusedScalarOp::Scale {
                    x: resolve(*x),
                    factor: *factor,
                },
                other => unreachable!("non-elementwise op {other:?} inside FusedElementwiseKernel"),
            };
            ops.push(scalar_op);
        }

        FusedElementwiseKernel {
            name,
            output_node,
            output_shape: self.nodes[output_node.0].shape.clone(),
            external_inputs,
            ops,
            fused_node_ids: cluster_ids.to_vec(),
        }
    }

    /// Executes the unfused computation graph directly on CPU using [`Tensor`] primitives.
    pub fn execute_cpu(&self, inputs: &BTreeMap<String, Tensor>) -> Result<Tensor, String> {
        let (reachable, _) = self.reachability_and_consumers();
        let mut values: Vec<Option<Tensor>> = vec![None; self.nodes.len()];

        for node in &self.nodes {
            if !reachable[node.id.0] {
                continue;
            }
            let out = execute_single_node(node, inputs, &values)?;
            values[node.id.0] = Some(out);
        }

        values[self.output.0]
            .clone()
            .ok_or_else(|| format!("graph output NodeId({}) was not computed", self.output.0))
    }
}

/// Optimized execution plan produced by [`ComputeGraph::optimize_fusion`].
#[derive(Debug, Clone, PartialEq)]
pub struct FusedPlan {
    nodes: Vec<IrNode>,
    output: NodeId,
    steps: Vec<PlanStep>,
}

impl FusedPlan {
    /// Returns the topologically ordered execution steps in this plan.
    #[inline]
    pub fn steps(&self) -> &[PlanStep] {
        &self.steps
    }

    /// Returns the output [`NodeId`] produced by this plan.
    #[inline]
    pub fn output(&self) -> NodeId {
        self.output
    }

    /// Executes the fused plan on CPU, running each [`FusedElementwiseKernel`] in a single pass
    /// with zero intermediate tensor allocations.
    pub fn execute_cpu(&self, inputs: &BTreeMap<String, Tensor>) -> Result<Tensor, String> {
        let mut values: Vec<Option<Tensor>> = vec![None; self.nodes.len()];

        // Populate required Input and Param leaves first.
        for node in &self.nodes {
            if node.op.is_leaf() {
                if let Some(t) = load_leaf_if_present(node, inputs)? {
                    values[node.id.0] = Some(t);
                }
            }
        }

        // Handle trivial graph where the output itself is an Input/Param leaf.
        if self.nodes[self.output.0].op.is_leaf() {
            return execute_single_node(&self.nodes[self.output.0], inputs, &values);
        }

        for step in &self.steps {
            match step {
                PlanStep::Single(nid) => {
                    let node = &self.nodes[nid.0];
                    let out = execute_single_node(node, inputs, &values)?;
                    values[nid.0] = Some(out);
                }
                PlanStep::FusedElementwise(kernel) => {
                    let out = execute_fused_kernel_cpu(kernel, &self.nodes, inputs, &values)?;
                    values[kernel.output_node.0] = Some(out);
                }
            }
        }

        values[self.output.0].clone().ok_or_else(|| {
            format!(
                "fused plan output NodeId({}) was not computed",
                self.output.0
            )
        })
    }

    /// Emits valid `@compute @workgroup_size(256)` WGSL shader source for every
    /// [`FusedElementwiseKernel`] in this plan, returning `(kernel_name, wgsl_source)` pairs.
    pub fn emit_wgsl_kernels(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for step in &self.steps {
            if let PlanStep::FusedElementwise(kernel) = step {
                out.push((kernel.name.clone(), emit_wgsl_for_kernel(kernel)));
            }
        }
        out
    }
}

#[inline]
fn sigmoid_scalar(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

#[inline]
fn eval_activation_scalar(x: f32, kind: ActivationKind) -> f32 {
    match kind {
        ActivationKind::ReLU => x.max(0.0),
        ActivationKind::GeluTanh => {
            const SQRT_2_OVER_PI: f32 = 0.797_884_6;
            const COEFF: f32 = 0.044_715;
            let u = SQRT_2_OVER_PI * (x + COEFF * x * x * x);
            0.5 * x * (1.0 + u.tanh())
        }
        ActivationKind::SiLU => x * sigmoid_scalar(x),
        ActivationKind::Sigmoid => sigmoid_scalar(x),
        ActivationKind::Tanh => x.tanh(),
    }
}

#[inline]
fn eval_binary_scalar(a: f32, b: f32, op: BinaryOp) -> f32 {
    match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
    }
}

fn load_leaf_if_present(
    node: &IrNode,
    inputs: &BTreeMap<String, Tensor>,
) -> Result<Option<Tensor>, String> {
    let (name, expected_shape) = match &node.op {
        IrOp::Input { name, shape } | IrOp::Param { name, shape } => (name, shape),
        _ => return Ok(None),
    };
    let Some(t) = inputs.get(name) else {
        return Ok(None);
    };
    if t.shape() != expected_shape.as_slice() {
        return Err(format!(
            "shape mismatch for '{name}': expected {expected_shape:?}, got {:?}",
            t.shape()
        ));
    }
    Ok(Some(t.clone()))
}

fn get_node_tensor(
    nid: NodeId,
    nodes: Option<&[IrNode]>,
    inputs: &BTreeMap<String, Tensor>,
    values: &[Option<Tensor>],
) -> Result<Tensor, String> {
    if let Some(ref t) = values[nid.0] {
        return Ok(t.clone());
    }
    if let Some(all_nodes) = nodes {
        match &all_nodes[nid.0].op {
            IrOp::Input { name, shape } | IrOp::Param { name, shape } => {
                let t = inputs
                    .get(name)
                    .ok_or_else(|| format!("missing required input/param '{name}'"))?;
                if t.shape() != shape.as_slice() {
                    return Err(format!(
                        "shape mismatch for '{name}': expected {shape:?}, got {:?}",
                        t.shape()
                    ));
                }
                return Ok(t.clone());
            }
            _ => {}
        }
    }
    Err(format!("missing computed value for NodeId({})", nid.0))
}

fn execute_single_node(
    node: &IrNode,
    inputs: &BTreeMap<String, Tensor>,
    values: &[Option<Tensor>],
) -> Result<Tensor, String> {
    let get = |nid: NodeId| -> Result<&Tensor, String> {
        values[nid.0]
            .as_ref()
            .ok_or_else(|| format!("missing computed value for NodeId({})", nid.0))
    };

    match &node.op {
        IrOp::Input { name, shape } | IrOp::Param { name, shape } => {
            let t = inputs
                .get(name)
                .ok_or_else(|| format!("missing required input/param '{name}'"))?;
            if t.shape() != shape.as_slice() {
                return Err(format!(
                    "shape mismatch for '{name}': expected {shape:?}, got {:?}",
                    t.shape()
                ));
            }
            Ok(t.clone())
        }
        IrOp::MatMul { a, b } => Ok(get(*a)?.matmul(get(*b)?)),
        IrOp::RmsNorm { x, weight, eps } => {
            let x_t = get(*x)?;
            let w_t = match weight {
                Some(wid) => Some(get(*wid)?),
                None => None,
            };
            Ok(x_t.rms_norm(w_t, *eps))
        }
        IrOp::LayerNorm {
            x,
            weight,
            bias,
            eps,
        } => {
            let x_t = get(*x)?;
            let w_t = match weight {
                Some(wid) => Some(get(*wid)?),
                None => None,
            };
            let b_t = match bias {
                Some(bid) => Some(get(*bid)?),
                None => None,
            };
            Ok(x_t.layer_norm(w_t, b_t, *eps))
        }
        IrOp::Activation { x, kind } => {
            let xt = get(*x)?;
            Ok(match kind {
                ActivationKind::ReLU => xt.relu(),
                ActivationKind::GeluTanh => xt.gelu(),
                ActivationKind::SiLU => xt.silu(),
                ActivationKind::Sigmoid => xt.sigmoid(),
                ActivationKind::Tanh => xt.tanh(),
            })
        }
        IrOp::Binary { a, b, op } => {
            let at = get(*a)?;
            let bt = get(*b)?;
            Ok(match op {
                BinaryOp::Add => at.add(bt),
                BinaryOp::Sub => at.sub(bt),
                BinaryOp::Mul => at.mul(bt),
                BinaryOp::Div => at.div(bt),
            })
        }
        IrOp::GatedMul { a, gate, silu } => {
            let at = get(*a)?;
            let gt = get(*gate)?;
            if *silu {
                Ok(at.mul(&gt.silu()))
            } else {
                Ok(at.mul(gt))
            }
        }
        IrOp::Scale { x, factor } => Ok(get(*x)?.mul_scalar(*factor)),
    }
}

fn execute_fused_kernel_cpu(
    kernel: &FusedElementwiseKernel,
    nodes: &[IrNode],
    inputs: &BTreeMap<String, Tensor>,
    values: &[Option<Tensor>],
) -> Result<Tensor, String> {
    let out_shape = &kernel.output_shape;
    let out_len = numel(out_shape);

    let mut ext_tensors = Vec::with_capacity(kernel.external_inputs.len());
    for &(nid, _) in &kernel.external_inputs {
        ext_tensors.push(get_node_tensor(nid, Some(nodes), inputs, values)?);
    }

    let ext_guards: Vec<_> = ext_tensors.iter().map(|t| t.data_read()).collect();
    let all_same_shape = kernel.external_inputs.iter().all(|(_, s)| s == out_shape);

    let mut out = vec![0.0f32; out_len];
    let mut regs = vec![0.0f32; kernel.ops.len()];

    if all_same_shape {
        for (idx, dst) in out.iter_mut().enumerate().take(out_len) {
            for (op_idx, op) in kernel.ops.iter().enumerate() {
                let load = |r: FusedValueRef, regs: &[f32]| -> f32 {
                    match r {
                        FusedValueRef::External(ei) => ext_guards[ei][idx],
                        FusedValueRef::Local(li) => regs[li],
                    }
                };
                regs[op_idx] = match *op {
                    FusedScalarOp::Activation { x, kind } => {
                        eval_activation_scalar(load(x, &regs), kind)
                    }
                    FusedScalarOp::Binary { a, b, op } => {
                        eval_binary_scalar(load(a, &regs), load(b, &regs), op)
                    }
                    FusedScalarOp::GatedMul { a, gate, silu } => {
                        let av = load(a, &regs);
                        let gv = load(gate, &regs);
                        if silu {
                            av * (gv * sigmoid_scalar(gv))
                        } else {
                            av * gv
                        }
                    }
                    FusedScalarOp::Scale { x, factor } => load(x, &regs) * factor,
                };
            }
            *dst = *regs.last().unwrap_or(&0.0);
        }
    } else {
        let nd = out_shape.len();
        let ext_strides: Vec<Vec<usize>> = kernel
            .external_inputs
            .iter()
            .map(|(_, s)| broadcast_strides(s, out_shape))
            .collect();
        let mut coords = vec![0usize; nd];
        let mut ext_offsets = vec![0usize; kernel.external_inputs.len()];

        for dst in out.iter_mut().take(out_len) {
            for (op_idx, op) in kernel.ops.iter().enumerate() {
                let load = |r: FusedValueRef, regs: &[f32]| -> f32 {
                    match r {
                        FusedValueRef::External(ei) => ext_guards[ei][ext_offsets[ei]],
                        FusedValueRef::Local(li) => regs[li],
                    }
                };
                regs[op_idx] = match *op {
                    FusedScalarOp::Activation { x, kind } => {
                        eval_activation_scalar(load(x, &regs), kind)
                    }
                    FusedScalarOp::Binary { a, b, op } => {
                        eval_binary_scalar(load(a, &regs), load(b, &regs), op)
                    }
                    FusedScalarOp::GatedMul { a, gate, silu } => {
                        let av = load(a, &regs);
                        let gv = load(gate, &regs);
                        if silu {
                            av * (gv * sigmoid_scalar(gv))
                        } else {
                            av * gv
                        }
                    }
                    FusedScalarOp::Scale { x, factor } => load(x, &regs) * factor,
                };
            }
            *dst = *regs.last().unwrap_or(&0.0);

            // Advance multi-dimensional broadcast coordinates.
            for d in (0..nd).rev() {
                coords[d] += 1;
                for (ei, st) in ext_strides.iter().enumerate() {
                    ext_offsets[ei] += st[d];
                }
                if coords[d] < out_shape[d] {
                    break;
                }
                for (ei, st) in ext_strides.iter().enumerate() {
                    ext_offsets[ei] -= coords[d] * st[d];
                }
                coords[d] = 0;
            }
        }
    }

    Ok(Tensor::from_vec(out, out_shape))
}

/// Formats an `f32` constant as a valid WGSL `f32` literal (e.g. `0.5f`, `2.0f`, `1e-5f`).
fn fmt_wgsl_f32(v: f32) -> String {
    let s = format!("{v:?}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        format!("{s}f")
    } else {
        format!("{s}.0f")
    }
}

/// Generates a WGSL index expression mapping flat `idx` in `out_shape` to the corresponding
/// flat element index in broadcast-compatible `in_shape`.
fn wgsl_broadcast_index_expr(in_shape: &[usize], out_shape: &[usize]) -> String {
    if in_shape == out_shape {
        return "idx".to_string();
    }
    if numel(in_shape) == 1 {
        return "0u".to_string();
    }
    let out_strides = compute_strides(out_shape);
    let in_strides = broadcast_strides(in_shape, out_shape);
    let mut terms = Vec::new();
    for d in 0..out_shape.len() {
        if in_strides[d] == 0 {
            continue;
        }
        let coord = if out_strides[d] == 1 {
            format!("(idx % {}u)", out_shape[d])
        } else {
            format!("((idx / {}u) % {}u)", out_strides[d], out_shape[d])
        };
        if in_strides[d] == 1 {
            terms.push(coord);
        } else {
            terms.push(format!("({coord} * {}u)", in_strides[d]));
        }
    }
    if terms.is_empty() {
        "0u".to_string()
    } else {
        terms.join(" + ")
    }
}

/// Emits a self-contained, valid WGSL `@compute @workgroup_size(256)` shader for `kernel`.
fn emit_wgsl_for_kernel(kernel: &FusedElementwiseKernel) -> String {
    let mut src = String::with_capacity(1024);

    let needs_sigmoid = kernel.ops.iter().any(|op| {
        matches!(
            op,
            FusedScalarOp::Activation {
                kind: ActivationKind::Sigmoid | ActivationKind::SiLU,
                ..
            } | FusedScalarOp::GatedMul { silu: true, .. }
        )
    });
    let needs_silu = kernel.ops.iter().any(|op| {
        matches!(
            op,
            FusedScalarOp::Activation {
                kind: ActivationKind::SiLU,
                ..
            } | FusedScalarOp::GatedMul { silu: true, .. }
        )
    });
    let needs_gelu = kernel.ops.iter().any(|op| {
        matches!(
            op,
            FusedScalarOp::Activation {
                kind: ActivationKind::GeluTanh,
                ..
            }
        )
    });

    let _ = writeln!(
        src,
        "// Auto-generated SoftMush fused elementwise WGSL kernel: {}",
        kernel.name
    );
    let _ = writeln!(src, "struct Params {{");
    let _ = writeln!(src, "    len: u32,");
    let _ = writeln!(src, "}};");
    let _ = writeln!(src);
    let _ = writeln!(src, "@group(0) @binding(0) var<uniform> params: Params;");

    for (i, (nid, shape)) in kernel.external_inputs.iter().enumerate() {
        let binding = i + 1;
        let _ = writeln!(
            src,
            "@group(0) @binding({binding}) var<storage, read> in_{i}: array<f32>; // NodeId({}) shape={shape:?}",
            nid.0
        );
    }
    let out_binding = kernel.external_inputs.len() + 1;
    let _ = writeln!(
        src,
        "@group(0) @binding({out_binding}) var<storage, read_write> out_buf: array<f32>; // NodeId({}) shape={:?}",
        kernel.output_node.0, kernel.output_shape
    );
    let _ = writeln!(src);

    if needs_sigmoid {
        let _ = writeln!(src, "fn sm_sigmoid(x: f32) -> f32 {{");
        let _ = writeln!(src, "    return 1.0f / (1.0f + exp(-x));");
        let _ = writeln!(src, "}}");
        let _ = writeln!(src);
    }
    if needs_silu {
        let _ = writeln!(src, "fn sm_silu(x: f32) -> f32 {{");
        let _ = writeln!(src, "    return x * sm_sigmoid(x);");
        let _ = writeln!(src, "}}");
        let _ = writeln!(src);
    }
    if needs_gelu {
        let _ = writeln!(src, "fn sm_gelu_tanh(x: f32) -> f32 {{");
        let _ = writeln!(
            src,
            "    let u: f32 = 0.7978846f * (x + 0.044715f * x * x * x);"
        );
        let _ = writeln!(src, "    return 0.5f * x * (1.0f + tanh(u));");
        let _ = writeln!(src, "}}");
        let _ = writeln!(src);
    }

    let _ = writeln!(src, "@compute @workgroup_size(256)");
    let _ = writeln!(
        src,
        "fn {}(@builtin(global_invocation_id) gid: vec3<u32>) {{",
        kernel.name
    );
    let _ = writeln!(src, "    let idx: u32 = gid.x;");
    let _ = writeln!(src, "    if (idx >= params.len) {{");
    let _ = writeln!(src, "        return;");
    let _ = writeln!(src, "    }}");

    for (i, (_, shape)) in kernel.external_inputs.iter().enumerate() {
        let idx_expr = wgsl_broadcast_index_expr(shape, &kernel.output_shape);
        let _ = writeln!(src, "    let ext_{i}: f32 = in_{i}[{idx_expr}];");
    }

    let var_name = |r: FusedValueRef| -> String {
        match r {
            FusedValueRef::External(i) => format!("ext_{i}"),
            FusedValueRef::Local(i) => format!("v_{i}"),
        }
    };

    for (op_idx, op) in kernel.ops.iter().enumerate() {
        let expr = match *op {
            FusedScalarOp::Activation { x, kind } => {
                let xv = var_name(x);
                match kind {
                    ActivationKind::ReLU => format!("max({xv}, 0.0f)"),
                    ActivationKind::GeluTanh => format!("sm_gelu_tanh({xv})"),
                    ActivationKind::SiLU => format!("sm_silu({xv})"),
                    ActivationKind::Sigmoid => format!("sm_sigmoid({xv})"),
                    ActivationKind::Tanh => format!("tanh({xv})"),
                }
            }
            FusedScalarOp::Binary { a, b, op } => {
                let av = var_name(a);
                let bv = var_name(b);
                let sym = match op {
                    BinaryOp::Add => "+",
                    BinaryOp::Sub => "-",
                    BinaryOp::Mul => "*",
                    BinaryOp::Div => "/",
                };
                format!("({av} {sym} {bv})")
            }
            FusedScalarOp::GatedMul { a, gate, silu } => {
                let av = var_name(a);
                let gv = var_name(gate);
                if silu {
                    format!("({av} * sm_silu({gv}))")
                } else {
                    format!("({av} * {gv})")
                }
            }
            FusedScalarOp::Scale { x, factor } => {
                let xv = var_name(x);
                format!("({xv} * {})", fmt_wgsl_f32(factor))
            }
        };
        let _ = writeln!(src, "    let v_{op_idx}: f32 = {expr};");
    }

    let last = kernel.ops.len().saturating_sub(1);
    let _ = writeln!(src, "    out_buf[idx] = v_{last};");
    let _ = writeln!(src, "}}");
    src
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rng;

    #[test]
    fn test_transformer_chain_fusion_matches_unfused_and_emits_wgsl() {
        let mut rng = Rng::new(42);
        let (b, t, d, h) = (2usize, 8usize, 16usize, 24usize);

        // Build realistic Transformer block chain:
        // RmsNorm -> MatMul -> GatedMul(silu) -> Scale -> Binary(Add, residual) -> Activation(GeluTanh)
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", &[b, t, d]);
        let rms_w = gb.param("rms_w", &[d]);
        let proj_w = gb.param("proj_w", &[d, h]);
        let gate = gb.input("gate", &[b, t, h]);
        let residual = gb.input("residual", &[b, t, h]);

        let normed = gb.rms_norm(x, Some(rms_w), 1e-5);
        let projected = gb.matmul(normed, proj_w);
        let gated = gb.gated_mul(projected, gate, true);
        let scaled = gb.scale(gated, 0.707_106_77);
        let added = gb.binary(scaled, residual, BinaryOp::Add);
        let out = gb.activation(added, ActivationKind::GeluTanh);
        let graph = gb.build(out);

        let (plan, report) = graph.optimize_fusion();

        // 6 original compute ops: RmsNorm, MatMul, GatedMul, Scale, Binary(Add), Activation(GeluTanh)
        // Fused into 3 steps: RmsNorm, MatMul, FusedElementwiseKernel(4 ops)
        assert_eq!(report.original_ops, 6);
        assert_eq!(report.fused_ops, 3);
        assert_eq!(report.fused_kernels, 1);
        assert_eq!(report.eliminated_launches, 3);
        // 3 intermediate [2, 8, 24] f32 buffers eliminated = 3 * 384 * 4 = 4608 bytes
        assert_eq!(report.eliminated_intermediate_bytes, 3 * (b * t * h) * 4);

        let mut inputs = BTreeMap::new();
        inputs.insert("x".to_string(), rng.randn(&[b, t, d]));
        inputs.insert("rms_w".to_string(), Tensor::ones(&[d]).add_scalar(0.15));
        inputs.insert("proj_w".to_string(), rng.randn(&[d, h]).mul_scalar(0.25));
        inputs.insert("gate".to_string(), rng.randn(&[b, t, h]));
        inputs.insert("residual".to_string(), rng.randn(&[b, t, h]));

        let unfused_out = graph.execute_cpu(&inputs).expect("unfused execute_cpu");
        let fused_out = plan.execute_cpu(&inputs).expect("fused execute_cpu");
        assert_eq!(unfused_out.shape(), &[b, t, h]);
        assert_eq!(fused_out.shape(), &[b, t, h]);

        let max_diff = unfused_out
            .to_vec()
            .iter()
            .zip(fused_out.to_vec().iter())
            .map(|(&u, &f)| (u - f).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-6,
            "fused vs unfused mismatch: max_diff={max_diff:.3e}"
        );

        // Verify WGSL codegen
        let kernels = plan.emit_wgsl_kernels();
        assert_eq!(kernels.len(), 1);
        let (kname, wgsl) = &kernels[0];
        assert_eq!(kname, "fused_ew_0");
        assert!(wgsl.contains("@compute @workgroup_size(256)"));
        assert!(wgsl.contains("@group(0) @binding(0) var<uniform> params: Params;"));
        assert!(wgsl.contains("var<storage, read> in_0: array<f32>;"));
        assert!(wgsl.contains("var<storage, read> in_1: array<f32>;"));
        assert!(wgsl.contains("var<storage, read> in_2: array<f32>;"));
        assert!(wgsl.contains("var<storage, read_write> out_buf: array<f32>;"));
        assert!(wgsl.contains("fn sm_silu(x: f32) -> f32"));
        assert!(wgsl.contains("fn sm_gelu_tanh(x: f32) -> f32"));
        assert!(wgsl.contains("sm_silu("));
        assert!(wgsl.contains("sm_gelu_tanh("));
        assert!(wgsl.contains("out_buf[idx] ="));
    }

    #[test]
    fn test_layernorm_broadcast_bias_and_all_ops_fusion_parity() {
        let mut rng = Rng::new(123);
        let (b, d) = (4usize, 12usize);

        let mut gb = GraphBuilder::new();
        let x = gb.input("x", &[b, d]);
        let ln_w = gb.param("ln_w", &[d]);
        let ln_b = gb.param("ln_b", &[d]);
        let bias = gb.param("bias", &[d]); // broadcast [12] -> [4, 12]
        let denom = gb.input("denom", &[b, d]);

        let ln = gb.layer_norm(x, Some(ln_w), Some(ln_b), 1e-5);
        let b_add = gb.binary(ln, bias, BinaryOp::Add);
        let relu = gb.activation(b_add, ActivationKind::ReLU);
        let sig = gb.activation(relu, ActivationKind::Sigmoid);
        let div = gb.binary(sig, denom, BinaryOp::Div);
        let sub = gb.binary(div, ln, BinaryOp::Sub);
        let out = gb.activation(sub, ActivationKind::Tanh);
        let graph = gb.build(out);

        let (plan, report) = graph.optimize_fusion();
        // 7 compute ops -> LayerNorm + 1 fused kernel of 6 ops (5 launches eliminated!)
        assert_eq!(report.original_ops, 7);
        assert_eq!(report.fused_ops, 2);
        assert_eq!(report.eliminated_launches, 5);
        assert_eq!(report.eliminated_intermediate_bytes, 5 * (b * d) * 4);

        let mut inputs = BTreeMap::new();
        inputs.insert("x".to_string(), rng.randn(&[b, d]));
        inputs.insert("ln_w".to_string(), Tensor::ones(&[d]));
        inputs.insert("ln_b".to_string(), Tensor::zeros(&[d]));
        inputs.insert("bias".to_string(), rng.randn(&[d]));
        inputs.insert("denom".to_string(), rng.rand(&[b, d]).add_scalar(0.5));

        let unfused = graph.execute_cpu(&inputs).unwrap();
        let fused = plan.execute_cpu(&inputs).unwrap();
        let max_diff = unfused
            .to_vec()
            .iter()
            .zip(fused.to_vec().iter())
            .map(|(&u, &f)| (u - f).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "broadcast fused mismatch: {max_diff:.3e}");

        // Ensure WGSL handles the [12] -> [4, 12] broadcast modulo indexing
        let kernels = plan.emit_wgsl_kernels();
        assert_eq!(kernels.len(), 1);
        assert!(kernels[0].1.contains("idx % 12u"));
        assert!(kernels[0].1.contains("max("));
        assert!(kernels[0].1.contains("sm_sigmoid("));
        assert!(kernels[0].1.contains("tanh("));
    }

    #[test]
    fn test_multi_consumer_node_is_not_duplicated_and_stays_materialized() {
        let mut rng = Rng::new(77);
        let mut gb = GraphBuilder::new();
        let x = gb.input("x", &[3, 5]);
        // `shared` has 2 consumers (`left` and `right`), so it must NOT be absorbed into either.
        let shared = gb.activation(x, ActivationKind::SiLU);
        let left = gb.scale(shared, 2.0);
        let right = gb.activation(shared, ActivationKind::Tanh);
        let out = gb.binary(left, right, BinaryOp::Mul);
        let graph = gb.build(out);

        let (plan, report) = graph.optimize_fusion();
        // `shared` stays materialized; `left`, `right`, and `out` all have single/root consumers
        // and fuse into a single kernel reading `shared` as an external input!
        assert_eq!(report.original_ops, 4);
        assert_eq!(report.fused_ops, 2);
        assert_eq!(report.eliminated_launches, 2);

        let mut inputs = BTreeMap::new();
        inputs.insert("x".to_string(), rng.randn(&[3, 5]));
        let unfused = graph.execute_cpu(&inputs).unwrap();
        let fused = plan.execute_cpu(&inputs).unwrap();
        let max_diff = unfused
            .to_vec()
            .iter()
            .zip(fused.to_vec().iter())
            .map(|(&u, &f)| (u - f).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6);
    }
}
