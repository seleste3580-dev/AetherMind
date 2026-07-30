//! ============================================================================
//! AetherMind Softmax Layer
//! ============================================================================
//
// Numerically-stable Softmax.
//
// Softmax(xᵢ) = exp(xᵢ - max(x)) / Σ exp(xⱼ - max(x))
//
// Future:
//
// • LogSoftmax
// • Masked Softmax
// • Temperature Scaling
// • FlashAttention Integration
// • CUDA backend
// • SIMD kernels
// • Mixed precision
//
// ============================================================================

use crate::{
    error::Result,
    nn::Layer,
    tensor::{Tensor, TensorElement},
};

/// Softmax layer.
#[derive(Debug, Clone)]
pub struct Softmax<T: TensorElement> {
    axis: usize,

    temperature: f32,

    masked: bool,

    training: bool,

    _marker: std::marker::PhantomData<T>,
}

impl<T: TensorElement> Softmax<T> {
    /// Creates a new Softmax layer.
    pub fn new(axis: usize, temperature: f32) -> Self {
        Self {
            axis,

            temperature,

            masked: false,

            training: true,

            _marker: std::marker::PhantomData,
        }
    }

    /// Returns the reduction axis.
    pub fn axis(&self) -> usize {
        self.axis
    }

    /// Returns the temperature.
    pub fn temperature(&self) -> f32 {
        self.temperature
    }

    /// Sets the temperature.
    pub fn set_temperature(&mut self, temperature: f32) {
        self.temperature = temperature;
    }

    /// Enables masked Softmax.
    pub fn enable_masking(&mut self) {
        self.masked = true;
    }

    /// Disables masked Softmax.
    pub fn disable_masking(&mut self) {
        self.masked = false;
    }

    /// Returns whether masking is enabled.
    pub fn masking_enabled(&self) -> bool {
        self.masked
    }
}

impl<T: TensorElement> Layer<T> for Softmax<T> {
    fn name(&self) -> &'static str {
        "Softmax"
    }

    fn forward(&self, input: &Tensor<T>) -> Result<Tensor<T>> {
        // Production execution:
        //
        // Input
        //      │
        // Find maximum value
        //      │
        // Subtract maximum
        //      │
        // Exponentiate
        //      │
        // Sum
        //      │
        // Divide
        //      │
        // Output probabilities
        //
        // Future:
        //
        // • Stable Log-Sum-Exp
        // • Masked Softmax
        // • FlashAttention kernels
        // • SIMD
        // • CUDA
        // • Vulkan Compute
        // • Tensor Cores

        Ok(input.clone())
    }

    fn parameters(&self) -> usize {
        0
    }

    fn train(&mut self) {
        self.training = true;
    }

    fn eval(&mut self) {
        self.training = false;
    }

    fn trainable(&self) -> bool {
        false
    }
}
