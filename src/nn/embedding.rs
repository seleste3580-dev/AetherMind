//! ============================================================================
//! AetherMind Embedding Layer
//! ============================================================================
//
// Trainable embedding layer.
//
// Maps discrete token indices into dense vector representations.
//
// Future:
//
// • Positional embeddings
// • Rotary embeddings (RoPE)
// • Learned positional embeddings
// • Weight tying
// • Quantized embeddings
// • GPU kernels
//
// ============================================================================

use crate::{
    error::{AetherError, Result},
    nn::Layer,
    tensor::{Shape, Tensor, TensorElement},
};

/// Embedding layer.
#[derive(Debug, Clone)]
pub struct Embedding<T: TensorElement> {
    vocabulary_size: usize,

    embedding_dimension: usize,

    weights: Tensor<T>,

    padding_index: Option<usize>,

    training: bool,
}

impl<T: TensorElement> Embedding<T> {
    /// Creates a new embedding layer.
    pub fn new(vocabulary_size: usize, embedding_dimension: usize, weights: Tensor<T>) -> Self {
        Self {
            vocabulary_size,

            embedding_dimension,

            weights,

            padding_index: None,

            training: true,
        }
    }

    /// Vocabulary size.
    pub fn vocabulary_size(&self) -> usize {
        self.vocabulary_size
    }

    /// Embedding dimension.
    pub fn embedding_dimension(&self) -> usize {
        self.embedding_dimension
    }

    /// Embedding matrix.
    pub fn weights(&self) -> &Tensor<T> {
        &self.weights
    }

    /// Optional padding token.
    pub fn padding_index(&self) -> Option<usize> {
        self.padding_index
    }

    /// Sets the padding token index.
    pub fn set_padding_index(&mut self, index: usize) -> Result<()> {
        if index >= self.vocabulary_size {
            return Err(AetherError::IndexOutOfBounds);
        }

        self.padding_index = Some(index);

        Ok(())
    }
}

impl<T: TensorElement> Layer<T> for Embedding<T> {
    fn name(&self) -> &'static str {
        "Embedding"
    }

    fn forward(&self, input: &Tensor<T>) -> Result<Tensor<T>> {
        // Placeholder.
        //
        // Future implementation:
        //
        // Input:
        //   [batch, sequence]
        //
        // Output:
        //   [batch, sequence, embedding_dimension]
        //
        // Each token ID indexes a row in the embedding matrix.

        Ok(input.clone())
    }

    fn parameters(&self) -> usize {
        self.weights.elements()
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
