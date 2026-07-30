//! ============================================================================
//! AetherMind Layer Normalization
//! ============================================================================
//
// Layer Normalization
//
// Paper:
// "Layer Normalization"
//
// Unlike BatchNorm, LayerNorm normalizes each sample independently
// and does not maintain running statistics.
//
// Future:
//
// • SIMD kernels
// • CUDA backend
// • Mixed precision
// • Fused LayerNorm + Linear
// • Quantized inference
//
// ============================================================================

use crate::{
    error::Result,
    nn::Layer,
    tensor::{Tensor, TensorElement},
};

/// Layer Normalization.
#[derive(Debug, Clone)]
pub struct LayerNorm<T: TensorElement> {
    normalized_shape: usize,

    epsilon: f32,

    gamma: Tensor<T>,

    beta: Tensor<T>,

    training: bool,
}

impl<T: TensorElement> LayerNorm<T> {
    /// Creates a new LayerNorm layer.
    pub fn new(normalized_shape: usize, gamma: Tensor<T>, beta: Tensor<T>) -> Self {
        Self {
            normalized_shape,

            epsilon: 1e-5,

            gamma,

            beta,

            training: true,
        }
    }

    /// Returns the normalized feature size.
    pub fn normalized_shape(&self) -> usize {
        self.normalized_shape
    }

    /// Returns epsilon.
    pub fn epsilon(&self) -> f32 {
        self.epsilon
    }

    /// Sets epsilon.
    pub fn set_epsilon(&mut self, epsilon: f32) {
        self.epsilon = epsilon;
    }

    /// Returns gamma.
    pub fn gamma(&self) -> &Tensor<T> {
        &self.gamma
    }

    /// Returns beta.
    pub fn beta(&self) -> &Tensor<T> {
        &self.beta
    }
}

impl<T: TensorElement> Layer<T> for LayerNorm<T> {
    fn name(&self) -> &'static str {
        "LayerNorm"
    }

    fn forward(&self, input: &Tensor<T>) -> Result<Tensor<T>> {
        // Placeholder.
        //
        // Future implementation:
        //
        // μ = mean(x)
        // σ² = variance(x)
        //
        // y = γ * ((x - μ) / √(σ² + ε)) + β

        Ok(input.clone())
    }

    fn parameters(&self) -> usize {
        self.gamma.elements() + self.beta.elements()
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
