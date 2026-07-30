//! ============================================================================
//! AetherMind Batch Normalization
//! ============================================================================
//
// Batch Normalization layer.
//
// Paper:
// "Batch Normalization: Accelerating Deep Network Training by
// Reducing Internal Covariate Shift"
//
// Future:
//
// • SIMD kernels
// • CUDA backend
// • Distributed BatchNorm
// • Mixed precision
// • Fused BatchNorm + Activation
//
// ============================================================================

use crate::{
    error::Result,
    nn::Layer,
    tensor::{Tensor, TensorElement},
};

/// Batch Normalization layer.
#[derive(Debug, Clone)]
pub struct BatchNorm<T: TensorElement> {
    features: usize,

    epsilon: f32,

    momentum: f32,

    gamma: Tensor<T>,

    beta: Tensor<T>,

    running_mean: Tensor<T>,

    running_variance: Tensor<T>,

    training: bool,
}

impl<T: TensorElement> BatchNorm<T> {
    /// Creates a new BatchNorm layer.
    pub fn new(
        features: usize,
        gamma: Tensor<T>,
        beta: Tensor<T>,
        running_mean: Tensor<T>,
        running_variance: Tensor<T>,
    ) -> Self {
        Self {
            features,

            epsilon: 1e-5,

            momentum: 0.1,

            gamma,

            beta,

            running_mean,

            running_variance,

            training: true,
        }
    }

    /// Number of normalized features.
    pub fn features(&self) -> usize {
        self.features
    }

    /// Numerical stability constant.
    pub fn epsilon(&self) -> f32 {
        self.epsilon
    }

    /// Running statistics momentum.
    pub fn momentum(&self) -> f32 {
        self.momentum
    }

    /// Sets epsilon.
    pub fn set_epsilon(&mut self, epsilon: f32) {
        self.epsilon = epsilon;
    }

    /// Sets momentum.
    pub fn set_momentum(&mut self, momentum: f32) {
        self.momentum = momentum;
    }
}

impl<T: TensorElement> Layer<T> for BatchNorm<T> {
    fn name(&self) -> &'static str {
        "BatchNorm"
    }

    fn forward(&self, input: &Tensor<T>) -> Result<Tensor<T>> {
        // Placeholder.
        //
        // Future implementation:
        //
        // y = γ * ((x - μ) / √(σ² + ε)) + β
        //
        // During training:
        //  • Compute batch mean
        //  • Compute batch variance
        //  • Update running statistics
        //
        // During inference:
        //  • Use running_mean
        //  • Use running_variance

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
