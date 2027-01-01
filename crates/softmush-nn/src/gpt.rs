//! Standard causal Transformer (`CausalMultiHeadAttention`, `DenseGptBlock`, `DenseGPT`).

use softmush_core::{Rng, Tensor};

use crate::layers::{Embedding, LayerNorm, Linear, Mlp};
use crate::module::{extend_named_params, Module, NamedParam};

/// Causal scaled dot-product multi-head self-attention.
#[derive(Debug, Clone)]
pub struct CausalMultiHeadAttention {
    /// Model width.
    pub d_model: usize,
    /// Number of attention heads.
    pub n_heads: usize,
    /// Per-head dimension (`d_model / n_heads`).
    pub head_dim: usize,
    /// Fused Q, K, V projection `d_model -> 3 * d_model`.
    pub qkv_proj: Linear,
    /// Output projection `d_model -> d_model`.
    pub out_proj: Linear,
}

impl CausalMultiHeadAttention {
    /// Creates a causal multi-head self-attention layer.
    pub fn new(d_model: usize, n_heads: usize, rng: &mut Rng) -> Self {
        assert!(
            n_heads > 0 && d_model % n_heads == 0,
            "d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        );
        Self {
            d_model,
            n_heads,
            head_dim: d_model / n_heads,
            qkv_proj: Linear::new_normal(d_model, 3 * d_model, true, 0.02, rng),
            out_proj: Linear::new_normal(d_model, d_model, true, 0.02, rng),
        }
    }

    /// Forward pass on `x` of shape `[B, T, D]`, returning `[B, T, D]`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        assert_eq!(x.ndim(), 3, "CausalMultiHeadAttention expects [B, T, D]");
        let b = x.shape()[0];
        let t = x.shape()[1];
        let d = x.shape()[2];
        assert_eq!(d, self.d_model);

        let qkv = self.qkv_proj.forward(x);
        let parts = qkv.chunk(3, 2);
        let q = parts[0]
            .reshape(&[b, t, self.n_heads, self.head_dim])
            .transpose(1, 2); // [B, H, T, hd]
        let k = parts[1]
            .reshape(&[b, t, self.n_heads, self.head_dim])
            .transpose(1, 2);
        let v = parts[2]
            .reshape(&[b, t, self.n_heads, self.head_dim])
            .transpose(1, 2);

        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let scores = q.matmul(&k.transpose(2, 3)).mul_scalar(scale); // [B, H, T, T]

        // Strict upper-triangular causal mask (future positions j > i masked to -inf)
        let mut future_mask = vec![false; t * t];
        for i in 0..t {
            for j in (i + 1)..t {
                future_mask[i * t + j] = true;
            }
        }
        let masked = scores.masked_fill(&future_mask, &[1, 1, t, t], f32::NEG_INFINITY);
        let attn = masked.softmax(3);
        let out = attn.matmul(&v).transpose(1, 2).reshape(&[b, t, d]);
        self.out_proj.forward(&out)
    }
}

impl Module for CausalMultiHeadAttention {
    fn named_parameters(&self) -> Vec<NamedParam> {
        let mut params = Vec::new();
        extend_named_params(&mut params, "qkv_proj", &self.qkv_proj);
        extend_named_params(&mut params, "out_proj", &self.out_proj);
        params
    }
}

/// Pre-LN causal Transformer block (`LN -> CausalMHA -> Residual -> LN -> GELU MLP -> Residual`).
#[derive(Debug, Clone)]
pub struct DenseGptBlock {
    /// Pre-attention layer norm.
    pub ln1: LayerNorm,
    /// Causal multi-head self-attention.
    pub attn: CausalMultiHeadAttention,
    /// Pre-MLP layer norm.
    pub ln2: LayerNorm,
    /// Feed-forward MLP (`d -> 4*d -> d`).
    pub mlp: Mlp,
}

impl DenseGptBlock {
    /// Creates a `DenseGptBlock` with `4 * d_model` MLP hidden width.
    pub fn new(d_model: usize, n_heads: usize, rng: &mut Rng) -> Self {
        Self {
            ln1: LayerNorm::new(d_model),
            attn: CausalMultiHeadAttention::new(d_model, n_heads, rng),
            ln2: LayerNorm::new(d_model),
            mlp: Mlp::new_normal(d_model, 4 * d_model, true, 0.02, rng),
        }
    }

    /// Forward pass `[B, T, D] -> [B, T, D]`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let x = x + self.attn.forward(&self.ln1.forward(x));
        let h = self.mlp.forward(&self.ln2.forward(&x));
        x + h
    }
}

impl Module for DenseGptBlock {
    fn named_parameters(&self) -> Vec<NamedParam> {
        let mut params = Vec::new();
        extend_named_params(&mut params, "ln1", &self.ln1);
        extend_named_params(&mut params, "attn", &self.attn);
        extend_named_params(&mut params, "ln2", &self.ln2);
        extend_named_params(&mut params, "mlp", &self.mlp);
        params
    }
}

/// Standard causal Transformer language model baseline (`DenseGPT`).
#[derive(Debug, Clone)]
pub struct DenseGPT {
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Model width.
    pub d_model: usize,
    /// Number of attention heads.
    pub n_heads: usize,
    /// Number of Transformer blocks.
    pub n_layers: usize,
    /// Maximum context length.
    pub ctx: usize,
    /// Token embedding table `[vocab_size, d_model]`.
    pub tok: Embedding,
    /// Learned positional embedding table `[ctx, d_model]`.
    pub pos: Embedding,
    /// Stack of causal Transformer blocks.
    pub blocks: Vec<DenseGptBlock>,
    /// Final layer norm.
    pub ln_f: LayerNorm,
    /// Output language-modeling head (weight-tied with `tok.weight`).
    pub head: Linear,
}

impl DenseGPT {
    /// Creates a weight-tied `DenseGPT` language model.
    pub fn new(
        vocab_size: usize,
        d_model: usize,
        n_heads: usize,
        n_layers: usize,
        ctx: usize,
        rng: &mut Rng,
    ) -> Self {
        let tok = Embedding::new_normal(vocab_size, d_model, 0.02, rng);
        let pos = Embedding::new_normal(ctx, d_model, 0.02, rng);
        let blocks = (0..n_layers)
            .map(|_| DenseGptBlock::new(d_model, n_heads, rng))
            .collect();
        let ln_f = LayerNorm::new(d_model);
        let head = Linear {
            in_features: d_model,
            out_features: vocab_size,
            weight: tok.weight.clone(),
            bias: None,
        };
        Self {
            vocab_size,
            d_model,
            n_heads,
            n_layers,
            ctx,
            tok,
            pos,
            blocks,
            ln_f,
            head,
        }
    }

    /// Forward pass taking token indices `idx` of shape `[B, T]`, returning logits `[B, T, V]`.
    pub fn forward(&self, idx: &[usize], shape: &[usize]) -> Tensor {
        assert_eq!(shape.len(), 2, "DenseGPT::forward expects 2-D [B, T] shape");
        let t = shape[1];
        assert!(t <= self.ctx, "sequence len {t} exceeds ctx {}", self.ctx);
        let pos_ids: Vec<usize> = (0..t).collect();
        let mut x = self.tok.forward(idx, shape) + self.pos.forward(&pos_ids, &[1, t]);
        for blk in &self.blocks {
            x = blk.forward(&x);
        }
        self.head.forward(&self.ln_f.forward(&x))
    }
}

impl Module for DenseGPT {
    fn named_parameters(&self) -> Vec<NamedParam> {
        let mut params = Vec::new();
        extend_named_params(&mut params, "tok", &self.tok);
        extend_named_params(&mut params, "pos", &self.pos);
        for (i, blk) in self.blocks.iter().enumerate() {
            extend_named_params(&mut params, &format!("blocks.{i}"), blk);
        }
        extend_named_params(&mut params, "ln_f", &self.ln_f);
        extend_named_params(&mut params, "head", &self.head);
        params
    }
}
