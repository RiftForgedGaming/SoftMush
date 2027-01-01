//! Standard PyTorch-style neural network layers: `Linear`, `Embedding`, `LayerNorm`, `RMSNorm`,
//! `Conv1d`, `Dropout`, `SwiGLU`, and `Mlp`.

use softmush_core::{Rng, Tensor};

use crate::module::{extend_named_params, Module, NamedParam};

/// Affine linear transformation `y = x @ W^T + b`, supporting arbitrary leading batch dimensions
/// `[..., in_features] -> [..., out_features]`.
#[derive(Debug, Clone)]
pub struct Linear {
    /// Input feature dimension.
    pub in_features: usize,
    /// Output feature dimension.
    pub out_features: usize,
    /// Weight matrix of shape `[out_features, in_features]`.
    pub weight: Tensor,
    /// Optional bias vector of shape `[out_features]`.
    pub bias: Option<Tensor>,
}

impl Linear {
    /// Creates a `Linear` layer with PyTorch default Kaiming-uniform initialization
    /// `U(-1/sqrt(in_features), 1/sqrt(in_features))`.
    pub fn new(in_features: usize, out_features: usize, bias: bool, rng: &mut Rng) -> Self {
        assert!(
            in_features > 0 && out_features > 0,
            "Linear dims must be > 0"
        );
        let bound = 1.0 / (in_features as f32).sqrt();
        let weight = rng
            .uniform(&[out_features, in_features], -bound, bound)
            .with_requires_grad(true);
        let bias_t = if bias {
            Some(
                rng.uniform(&[out_features], -bound, bound)
                    .with_requires_grad(true),
            )
        } else {
            None
        };
        Self {
            in_features,
            out_features,
            weight,
            bias: bias_t,
        }
    }

    /// Creates a `Linear` layer with `N(0, std)` weight initialization and zero bias (if enabled).
    pub fn new_normal(
        in_features: usize,
        out_features: usize,
        bias: bool,
        std: f32,
        rng: &mut Rng,
    ) -> Self {
        assert!(
            in_features > 0 && out_features > 0,
            "Linear dims must be > 0"
        );
        let w_data: Vec<f32> = (0..out_features * in_features)
            .map(|_| rng.next_normal() * std)
            .collect();
        let weight = Tensor::param(w_data, &[out_features, in_features]);
        let bias_t = if bias {
            Some(Tensor::zeros(&[out_features]).with_requires_grad(true))
        } else {
            None
        };
        Self {
            in_features,
            out_features,
            weight,
            bias: bias_t,
        }
    }

    /// Creates a `Linear` layer initialized to exact zeros (useful for zero-shock residual heads).
    pub fn zeros(in_features: usize, out_features: usize, bias: bool) -> Self {
        assert!(
            in_features > 0 && out_features > 0,
            "Linear dims must be > 0"
        );
        let weight = Tensor::zeros(&[out_features, in_features]).with_requires_grad(true);
        let bias_t = if bias {
            Some(Tensor::zeros(&[out_features]).with_requires_grad(true))
        } else {
            None
        };
        Self {
            in_features,
            out_features,
            weight,
            bias: bias_t,
        }
    }

    /// Applies `x @ weight^T (+ bias)` over the last dimension of `x`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        assert!(
            x.ndim() >= 1 && *x.shape().last().unwrap() == self.in_features,
            "Linear::forward expected last dim {}, got {:?}",
            self.in_features,
            x.shape()
        );
        let y = x.matmul(&self.weight.t());
        match &self.bias {
            Some(b) => &y + b,
            None => y,
        }
    }
}

impl Module for Linear {
    fn named_parameters(&self) -> Vec<NamedParam> {
        let mut params = vec![("weight".to_string(), self.weight.clone())];
        if let Some(ref b) = self.bias {
            params.push(("bias".to_string(), b.clone()));
        }
        params
    }
}

/// Lookup table mapping discrete integer indices to dense embeddings of size `embedding_dim`.
#[derive(Debug, Clone)]
pub struct Embedding {
    /// Number of rows in the embedding table.
    pub num_embeddings: usize,
    /// Size of each embedding vector.
    pub embedding_dim: usize,
    /// Embedding matrix of shape `[num_embeddings, embedding_dim]`.
    pub weight: Tensor,
}

impl Embedding {
    /// Creates an `Embedding` initialized with `N(0, 1)` (PyTorch default).
    pub fn new(num_embeddings: usize, embedding_dim: usize, rng: &mut Rng) -> Self {
        Self::new_normal(num_embeddings, embedding_dim, 1.0, rng)
    }

    /// Creates an `Embedding` initialized with `N(0, std)`.
    pub fn new_normal(
        num_embeddings: usize,
        embedding_dim: usize,
        std: f32,
        rng: &mut Rng,
    ) -> Self {
        assert!(
            num_embeddings > 0 && embedding_dim > 0,
            "Embedding dims must be > 0"
        );
        let data: Vec<f32> = (0..num_embeddings * embedding_dim)
            .map(|_| rng.next_normal() * std)
            .collect();
        let weight = Tensor::param(data, &[num_embeddings, embedding_dim]);
        Self {
            num_embeddings,
            embedding_dim,
            weight,
        }
    }

    /// Looks up `indices` (of shape `idx_shape`) returning `[...idx_shape, embedding_dim]`.
    pub fn forward(&self, indices: &[usize], idx_shape: &[usize]) -> Tensor {
        Tensor::embedding(indices, idx_shape, &self.weight)
    }
}

impl Module for Embedding {
    fn named_parameters(&self) -> Vec<NamedParam> {
        vec![("weight".to_string(), self.weight.clone())]
    }
}

/// Layer Normalization over the last dimension `normalized_shape`.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    /// Feature dimension normalized across.
    pub normalized_shape: usize,
    /// Numerical stability epsilon (default `1e-5`).
    pub eps: f32,
    /// Affine scale parameter `gamma` of shape `[normalized_shape]`.
    pub weight: Tensor,
    /// Affine shift parameter `beta` of shape `[normalized_shape]`.
    pub bias: Tensor,
}

impl LayerNorm {
    /// Creates a `LayerNorm` with `weight = 1`, `bias = 0`, and `eps = 1e-5`.
    pub fn new(normalized_shape: usize) -> Self {
        Self::with_eps(normalized_shape, 1e-5)
    }

    /// Creates a `LayerNorm` with a custom `eps`.
    pub fn with_eps(normalized_shape: usize, eps: f32) -> Self {
        assert!(normalized_shape > 0, "LayerNorm dim must be > 0");
        Self {
            normalized_shape,
            eps,
            weight: Tensor::ones(&[normalized_shape]).with_requires_grad(true),
            bias: Tensor::zeros(&[normalized_shape]).with_requires_grad(true),
        }
    }

    /// Applies layer normalization over the last dimension of `x`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.layer_norm(Some(&self.weight), Some(&self.bias), self.eps)
    }
}

impl Module for LayerNorm {
    fn named_parameters(&self) -> Vec<NamedParam> {
        vec![
            ("weight".to_string(), self.weight.clone()),
            ("bias".to_string(), self.bias.clone()),
        ]
    }
}

/// Root Mean Square Normalization over the last dimension `normalized_shape`.
#[derive(Debug, Clone)]
pub struct RMSNorm {
    /// Feature dimension normalized across.
    pub normalized_shape: usize,
    /// Numerical stability epsilon (default `1e-6`).
    pub eps: f32,
    /// Scale parameter of shape `[normalized_shape]`.
    pub weight: Tensor,
}

impl RMSNorm {
    /// Creates an `RMSNorm` with `weight = 1` and `eps = 1e-6`.
    pub fn new(normalized_shape: usize) -> Self {
        Self::with_eps(normalized_shape, 1e-6)
    }

    /// Creates an `RMSNorm` with a custom `eps`.
    pub fn with_eps(normalized_shape: usize, eps: f32) -> Self {
        assert!(normalized_shape > 0, "RMSNorm dim must be > 0");
        Self {
            normalized_shape,
            eps,
            weight: Tensor::ones(&[normalized_shape]).with_requires_grad(true),
        }
    }

    /// Applies RMS normalization over the last dimension of `x`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.rms_norm(Some(&self.weight), self.eps)
    }
}

impl Module for RMSNorm {
    fn named_parameters(&self) -> Vec<NamedParam> {
        vec![("weight".to_string(), self.weight.clone())]
    }
}

/// 1-D convolution layer over `[B, C_in, T]` inputs, supporting full, grouped, depthwise
/// (`groups = in_channels`), and dilated convolutions.
#[derive(Debug, Clone)]
pub struct Conv1d {
    /// Number of input channels.
    pub in_channels: usize,
    /// Number of output channels.
    pub out_channels: usize,
    /// Convolution kernel width.
    pub kernel_size: usize,
    /// Stride along the temporal axis.
    pub stride: usize,
    /// Zero-padding added to both sides of the temporal axis.
    pub padding: usize,
    /// Spacing between kernel elements.
    pub dilation: usize,
    /// Number of blocked channel groups (`groups = in_channels` for depthwise).
    pub groups: usize,
    /// Filter tensor of shape `[out_channels, in_channels / groups, kernel_size]`.
    pub weight: Tensor,
    /// Optional bias tensor of shape `[out_channels]`.
    pub bias: Option<Tensor>,
}

impl Conv1d {
    /// Creates a `Conv1d` layer with PyTorch default uniform initialization
    /// `U(-sqrt(k), sqrt(k))` where `k = groups / (in_channels * kernel_size)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
        bias: bool,
        rng: &mut Rng,
    ) -> Self {
        assert!(groups >= 1 && in_channels % groups == 0 && out_channels % groups == 0);
        assert!(kernel_size >= 1 && stride >= 1 && dilation >= 1);
        let c_in_per_g = in_channels / groups;
        let bound = (1.0 / ((c_in_per_g * kernel_size) as f32)).sqrt();
        let weight = rng
            .uniform(&[out_channels, c_in_per_g, kernel_size], -bound, bound)
            .with_requires_grad(true);
        let bias_t = if bias {
            Some(
                rng.uniform(&[out_channels], -bound, bound)
                    .with_requires_grad(true),
            )
        } else {
            None
        };
        Self {
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            weight,
            bias: bias_t,
        }
    }

    /// Applies 1-D convolution to `x` of shape `[B, in_channels, T]`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        x.conv1d(
            &self.weight,
            self.bias.as_ref(),
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
    }
}

impl Module for Conv1d {
    fn named_parameters(&self) -> Vec<NamedParam> {
        let mut params = vec![("weight".to_string(), self.weight.clone())];
        if let Some(ref b) = self.bias {
            params.push(("bias".to_string(), b.clone()));
        }
        params
    }
}

/// Inverted dropout layer.
#[derive(Debug, Clone)]
pub struct Dropout {
    /// Drop probability in `[0.0, 1.0)`.
    pub p: f32,
    /// Whether the layer is in training mode (applies random mask only when `true`).
    pub training: bool,
}

impl Dropout {
    /// Creates a `Dropout` layer in training mode with drop probability `p`.
    pub fn new(p: f32) -> Self {
        assert!(
            (0.0..1.0).contains(&p),
            "Dropout p must be in [0, 1), got {p}"
        );
        Self { p, training: true }
    }

    /// Switches between training and evaluation modes.
    pub fn set_training(&mut self, training: bool) {
        self.training = training;
    }

    /// Applies inverted dropout when `self.training && self.p > 0.0`, otherwise returns `x.clone()`.
    pub fn forward(&self, x: &Tensor, rng: &mut Rng) -> Tensor {
        if !self.training || self.p == 0.0 {
            return x.clone();
        }
        let scale = 1.0 / (1.0 - self.p);
        let n = x.numel();
        let mut mask = Vec::with_capacity(n);
        for _ in 0..n {
            mask.push(if rng.next_f32() >= self.p { scale } else { 0.0 });
        }
        let m = Tensor::from_vec(mask, x.shape());
        x * &m
    }
}

impl Module for Dropout {
    fn named_parameters(&self) -> Vec<NamedParam> {
        Vec::new()
    }
}

/// SwiGLU gated feed-forward block: `w3(silu(u) * v)` where `[u, v] = w12(x).chunk(2, -1)`.
#[derive(Debug, Clone)]
pub struct SwiGLU {
    /// Fused gate+value projection `d -> 2 * hidden` (biasless).
    pub w12: Linear,
    /// Output projection `hidden -> d` (biasless).
    pub w3: Linear,
}

impl SwiGLU {
    /// Creates a `SwiGLU` FFN with hidden width `hidden`.
    pub fn new(d: usize, hidden: usize, rng: &mut Rng) -> Self {
        Self {
            w12: Linear::new(d, 2 * hidden, false, rng),
            w3: Linear::new(hidden, d, false, rng),
        }
    }

    /// Forward pass `w3(silu(u) * v)`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let last = x.ndim() - 1;
        let parts = self.w12.forward(x).chunk(2, last);
        let u = &parts[0];
        let v = &parts[1];
        self.w3.forward(&(u.silu() * v))
    }
}

impl Module for SwiGLU {
    fn named_parameters(&self) -> Vec<NamedParam> {
        let mut params = Vec::new();
        extend_named_params(&mut params, "w12", &self.w12);
        extend_named_params(&mut params, "w3", &self.w3);
        params
    }
}

/// Two-layer GELU MLP: `Linear(d, hidden) -> GELU -> Linear(hidden, d)`.
///
/// Uses PyTorch `nn.Sequential` key names (`0.*` and `2.*`) for direct checkpoint compatibility
/// with `train_progressive_grow.py` and `merge_moe_experts.py`.
#[derive(Debug, Clone)]
pub struct Mlp {
    /// First linear projection `d -> hidden`.
    pub fc1: Linear,
    /// Second linear projection `hidden -> d`.
    pub fc2: Linear,
}

impl Mlp {
    /// Creates an `Mlp` with PyTorch default initialization.
    pub fn new(d: usize, hidden: usize, bias: bool, rng: &mut Rng) -> Self {
        Self {
            fc1: Linear::new(d, hidden, bias, rng),
            fc2: Linear::new(hidden, d, bias, rng),
        }
    }

    /// Creates an `Mlp` with `N(0, std)` weight initialization and zero bias (if enabled).
    pub fn new_normal(d: usize, hidden: usize, bias: bool, std: f32, rng: &mut Rng) -> Self {
        Self {
            fc1: Linear::new_normal(d, hidden, bias, std, rng),
            fc2: Linear::new_normal(hidden, d, bias, std, rng),
        }
    }

    /// Forward pass `fc2(gelu(fc1(x)))`.
    pub fn forward(&self, x: &Tensor) -> Tensor {
        self.fc2.forward(&self.fc1.forward(x).gelu())
    }
}

impl Module for Mlp {
    fn named_parameters(&self) -> Vec<NamedParam> {
        let mut params = Vec::new();
        extend_named_params(&mut params, "0", &self.fc1);
        extend_named_params(&mut params, "2", &self.fc2);
        params
    }
}
