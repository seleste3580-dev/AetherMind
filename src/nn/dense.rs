//! ============================================================================
//! AetherMind Dense Layer
//! ============================================================================
//
// Fully Connected Neural Layer.
//
// Performs:
//
//      Y = XW + B
//
// Future:
//
// • SIMD kernels
// • Quantized inference
// • Mixed precision
// • GPU backend
//
// ============================================================================

use crate::{error::Result, nn::Layer, tensor::Tensor};

/// Fully connected neural layer.
#[derive(Debug, Clone)]
pub struct Dense<T> {
    input_features: usize,
    output_features: usize,
    weights: Tensor<T>,
    bias: Option<Tensor<T>>,
    training: bool,
}

impl<T> Dense<T>
where
    T: crate::tensor::TensorElement,
{
    /// Creates a new dense layer.
    pub fn new(
        input_features: usize,
        output_features: usize,
        weights: Tensor<T>,
        bias: Option<Tensor<T>>,
    ) -> Self {
        Self {
            input_features,
            output_features,
            weights,
            bias,
            training: true,
        }
    }

    /// Number of input features.
    pub fn input_features(&self) -> usize {
        self.input_features
    }

    /// Number of output features.
    pub fn output_features(&self) -> usize {
        self.output_features
    }

    /// Returns the weights.
    pub fn weights(&self) -> &Tensor<T> {
        &self.weights
    }

    /// Returns the optional bias.
    pub fn bias(&self) -> Option<&Tensor<T>> {
        self.bias.as_ref()
    }
}

impl<T> Layer<T> for Dense<T>
where
    T: crate::tensor::TensorElement,
{
    fn name(&self) -> &'static str {
        "Dense"
    }

    fn forward(&self, _input: &Tensor<T>) -> Result<Tensor<T>> {
        // Placeholder implementation.
        //
        // Matrix multiplication (XW + B) will be added
        // once tensor arithmetic and broadcasting are
        // fully implemented.
        Ok(self.weights.clone())
    }

    fn parameters(&self) -> usize {
        self.weights.elements() + self.bias.as_ref().map(|b| b.elements()).unwrap_or(0)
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
