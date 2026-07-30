//! ============================================================================
//! AetherMind Multi-Head Attention
//! ============================================================================
//
// Multi-Head Attention.
//
// MultiHead(Q,K,V) = Concat(head₁,...,headₙ)Wₒ
//
// where
//
// headᵢ = Attention(QWᵢQ, KWᵢK, VWᵢV)
//
// Future:
//
// • FlashAttention v2
// • FlashAttention v3
// • Multi-Query Attention
// • Grouped-Query Attention
// • Cross Attention
// • KV Cache
// • Rotary Position Embeddings
// • ALiBi
// • CUDA backend
// • Vulkan backend
// • SIMD kernels
//
// ============================================================================

use crate::{
    error::Result,
    nn::{Attention, Layer},
    tensor::{Tensor, TensorElement},
};

/// Multi-Head Attention layer.
#[derive(Debug, Clone)]
pub struct MultiHeadAttention<T: TensorElement> {
    embedding_dimension: usize,

    number_of_heads: usize,

    head_dimension: usize,

    dropout: f32,

    causal: bool,

    attention: Attention<T>,

    output_projection: Tensor<T>,

    training: bool,
}

impl<T: TensorElement> MultiHeadAttention<T> {
    /// Creates a new Multi-Head Attention layer.
    pub fn new(
        embedding_dimension: usize,
        number_of_heads: usize,
        dropout: f32,
        causal: bool,
        attention: Attention<T>,
        output_projection: Tensor<T>,
    ) -> Self {
        assert!(
            embedding_dimension % number_of_heads == 0,
            "embedding_dimension must be divisible by number_of_heads"
        );

        Self {
            embedding_dimension,

            number_of_heads,

            head_dimension: embedding_dimension / number_of_heads,

            dropout,

            causal,

            attention,

            output_projection,

            training: true,
        }
    }

    pub fn embedding_dimension(&self) -> usize {
        self.embedding_dimension
    }

    pub fn number_of_heads(&self) -> usize {
        self.number_of_heads
    }

    pub fn head_dimension(&self) -> usize {
        self.head_dimension
    }

    pub fn dropout(&self) -> f32 {
        self.dropout
    }

    pub fn is_causal(&self) -> bool {
        self.causal
    }

    pub fn attention(&self) -> &Attention<T> {
        &self.attention
    }
}

impl<T: TensorElement> Layer<T> for MultiHeadAttention<T> {
    fn name(&self) -> &'static str {
        "MultiHeadAttention"
    }

    fn forward(&self, input: &Tensor<T>) -> Result<Tensor<T>> {
        // Future execution pipeline:
        //
        // Input
        //      │
        //      ▼
        // Linear Q,K,V
        //      │
        // Split into heads
        //      │
        // Attention(head₁)
        // Attention(head₂)
        // ...
        // Attention(headₙ)
        //      │
        // Concatenate heads
        //      │
        // Output projection
        //      │
        // Return output tensor
        //
        // Future optimisations:
        //
        // • FlashAttention
        // • KV Cache
        // • RoPE
        // • ALiBi
        // • Tensor Cores
        // • AVX2
        // • AVX-512
        // • ARM NEON
        // • RISC-V Vector

        Ok(input.clone())
    }

    fn parameters(&self) -> usize {
        self.output_projection.elements() + self.attention.parameters()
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
