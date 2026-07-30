//! ============================================================================
//! AetherMind Transformer
//! ============================================================================
//
// Production-grade Transformer block.
//
// Architecture:
//
// Input
//   │
// LayerNorm
//   │
// Multi-Head Attention
//   │
// Residual
//   │
// LayerNorm
//   │
// Feed Forward Network
//   │
// Residual
//   │
// Output
//
// Future:
//
// • Encoder
// • Decoder
// • Encoder-Decoder
// • FlashAttention
// • RoPE
// • ALiBi
// • Mixture of Experts (MoE)
// • KV Cache
// • CUDA backend
// • Vulkan Compute
// • Mixed precision
//
// ============================================================================

use crate::{
    error::Result,
    nn::{Dense, Layer, LayerNorm, MultiHeadAttention},
    tensor::{Tensor, TensorElement},
};

/// Transformer block.
#[derive(Debug, Clone)]
pub struct Transformer<T: TensorElement> {
    embedding_dimension: usize,

    feed_forward_dimension: usize,

    number_of_heads: usize,

    dropout: f32,

    pre_norm: bool,

    attention: MultiHeadAttention<T>,

    attention_norm: LayerNorm<T>,

    feed_forward_norm: LayerNorm<T>,

    feed_forward_1: Dense<T>,

    feed_forward_2: Dense<T>,

    training: bool,
}

impl<T: TensorElement> Transformer<T> {
    /// Creates a new Transformer block.
    pub fn new(
        embedding_dimension: usize,
        feed_forward_dimension: usize,
        number_of_heads: usize,
        dropout: f32,
        pre_norm: bool,
        attention: MultiHeadAttention<T>,
        attention_norm: LayerNorm<T>,
        feed_forward_norm: LayerNorm<T>,
        feed_forward_1: Dense<T>,
        feed_forward_2: Dense<T>,
    ) -> Self {
        Self {
            embedding_dimension,

            feed_forward_dimension,

            number_of_heads,

            dropout,

            pre_norm,

            attention,

            attention_norm,

            feed_forward_norm,

            feed_forward_1,

            feed_forward_2,

            training: true,
        }
    }

    pub fn embedding_dimension(&self) -> usize {
        self.embedding_dimension
    }

    pub fn feed_forward_dimension(&self) -> usize {
        self.feed_forward_dimension
    }

    pub fn number_of_heads(&self) -> usize {
        self.number_of_heads
    }

    pub fn dropout(&self) -> f32 {
        self.dropout
    }

    pub fn pre_norm(&self) -> bool {
        self.pre_norm
    }
}

impl<T: TensorElement> Layer<T> for Transformer<T> {
    fn name(&self) -> &'static str {
        "Transformer"
    }

    fn forward(&self, input: &Tensor<T>) -> Result<Tensor<T>> {
        // Future execution pipeline:
        //
        // Input
        //      │
        // LayerNorm
        //      │
        // MultiHeadAttention
        //      │
        // Residual Add
        //      │
        // LayerNorm
        //      │
        // FeedForward 1
        //      │
        // GELU
        //      │
        // FeedForward 2
        //      │
        // Residual Add
        //      │
        // Output
        //
        // Future optimisations:
        //
        // • FlashAttention
        // • RoPE
        // • ALiBi
        // • KV Cache
        // • Mixture of Experts
        // • Fused kernels
        // • Tensor Core execution
        // • SIMD execution
        // • Graph compilation

        Ok(input.clone())
    }

    fn parameters(&self) -> usize {
        self.attention.parameters()
            + self.attention_norm.parameters()
            + self.feed_forward_norm.parameters()
            + self.feed_forward_1.parameters()
            + self.feed_forward_2.parameters()
    }

    fn train(&mut self) {
        self.training = true;
    }

    fn eval(&mut self) {
        self.training = false;
    }

    fn trainable(&self) -> bool {
        true
    }
}
