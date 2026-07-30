//! ============================================================================
//! AetherMind Recurrent Neural Network
//! ============================================================================
//
// Vanilla Recurrent Neural Network.
//
// Computes:
//
//     hₜ = activation(Wₓxₜ + Wₕhₜ₋₁ + b)
//
// Future:
//
// • Multi-layer RNN
// • Bidirectional RNN
// • Variable-length sequences
// • Packed sequences
// • CUDA backend
// • Quantized inference
//
// ============================================================================

use crate::{
    error::Result,
    nn::Layer,
    tensor::{Tensor, TensorElement},
};

/// Vanilla Recurrent Neural Network layer.
#[derive(Debug, Clone)]
pub struct RNN<T: TensorElement> {
    input_size: usize,

    hidden_size: usize,

    num_layers: usize,

    bidirectional: bool,

    bias: bool,

    weights_input: Tensor<T>,

    weights_hidden: Tensor<T>,

    bias_tensor: Option<Tensor<T>>,

    hidden_state: Option<Tensor<T>>,

    training: bool,
}

impl<T: TensorElement> RNN<T> {
    /// Creates a new RNN layer.
    pub fn new(
        input_size: usize,
        hidden_size: usize,
        num_layers: usize,
        bidirectional: bool,
        bias: bool,
        weights_input: Tensor<T>,
        weights_hidden: Tensor<T>,
        bias_tensor: Option<Tensor<T>>,
    ) -> Self {
        Self {
            input_size,

            hidden_size,

            num_layers,

            bidirectional,

            bias,

            weights_input,

            weights_hidden,

            bias_tensor,

            hidden_state: None,

            training: true,
        }
    }

    pub fn input_size(&self) -> usize {
        self.input_size
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn bidirectional(&self) -> bool {
        self.bidirectional
    }

    pub fn has_bias(&self) -> bool {
        self.bias
    }

    pub fn hidden_state(&self) -> Option<&Tensor<T>> {
        self.hidden_state.as_ref()
    }

    pub fn reset_state(&mut self) {
        self.hidden_state = None;
    }
}

impl<T: TensorElement> Layer<T> for RNN<T> {
    fn name(&self) -> &'static str {
        "RNN"
    }

    fn forward(&self, input: &Tensor<T>) -> Result<Tensor<T>> {
        // Placeholder.
        //
        // Input:
        //   [sequence_length, batch_size, input_size]
        //
        // Hidden:
        //   [num_layers, batch_size, hidden_size]
        //
        // Output:
        //   [sequence_length, batch_size, hidden_size]
        //
        // Future implementation:
        // • Multi-layer execution
        // • Bidirectional RNN
        // • Stateful inference
        // • SIMD kernels
        // • GPU backend

        Ok(input.clone())
    }

    fn parameters(&self) -> usize {
        self.weights_input.elements()
            + self.weights_hidden.elements()
            + self.bias_tensor.as_ref().map(|b| b.elements()).unwrap_or(0)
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
