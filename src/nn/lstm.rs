//! ============================================================================
//! AetherMind Long Short-Term Memory
//! ============================================================================
//
// Long Short-Term Memory (LSTM) Layer.
//
// Computes:
//
// iₜ = σ(Wᵢxₜ + Uᵢhₜ₋₁ + bᵢ)
// fₜ = σ(W𝒻xₜ + U𝒻hₜ₋₁ + b𝒻)
// gₜ = tanh(Wgxₜ + Ughₜ₋₁ + bg)
// oₜ = σ(Wₒxₜ + Uₒhₜ₋₁ + bₒ)
//
// cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ
// hₜ = oₜ ⊙ tanh(cₜ)
//
// Future:
//
// • Multi-layer LSTM
// • Bidirectional LSTM
// • Peephole LSTM
// • Projection LSTM
// • cuDNN backend
// • oneDNN backend
// • SIMD kernels
// • Mixed precision
// • Quantized inference
//
// ============================================================================

use crate::{
    error::Result,
    nn::Layer,
    tensor::{Tensor, TensorElement},
};

/// Long Short-Term Memory layer.
#[derive(Debug, Clone)]
pub struct LSTM<T: TensorElement> {
    input_size: usize,

    hidden_size: usize,

    num_layers: usize,

    bidirectional: bool,

    bias: bool,

    input_weights_input: Tensor<T>,
    input_weights_hidden: Tensor<T>,

    forget_weights_input: Tensor<T>,
    forget_weights_hidden: Tensor<T>,

    cell_weights_input: Tensor<T>,
    cell_weights_hidden: Tensor<T>,

    output_weights_input: Tensor<T>,
    output_weights_hidden: Tensor<T>,

    bias_tensor: Option<Tensor<T>>,

    hidden_state: Option<Tensor<T>>,

    cell_state: Option<Tensor<T>>,

    training: bool,
}

impl<T: TensorElement> LSTM<T> {
    /// Creates a new LSTM layer.
    pub fn new(
        input_size: usize,
        hidden_size: usize,
        num_layers: usize,
        bidirectional: bool,
        bias: bool,
        input_weights_input: Tensor<T>,
        input_weights_hidden: Tensor<T>,
        forget_weights_input: Tensor<T>,
        forget_weights_hidden: Tensor<T>,
        cell_weights_input: Tensor<T>,
        cell_weights_hidden: Tensor<T>,
        output_weights_input: Tensor<T>,
        output_weights_hidden: Tensor<T>,
        bias_tensor: Option<Tensor<T>>,
    ) -> Self {
        Self {
            input_size,

            hidden_size,

            num_layers,

            bidirectional,

            bias,

            input_weights_input,
            input_weights_hidden,

            forget_weights_input,
            forget_weights_hidden,

            cell_weights_input,
            cell_weights_hidden,

            output_weights_input,
            output_weights_hidden,

            bias_tensor,

            hidden_state: None,

            cell_state: None,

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

    pub fn cell_state(&self) -> Option<&Tensor<T>> {
        self.cell_state.as_ref()
    }

    pub fn reset_state(&mut self) {
        self.hidden_state = None;
        self.cell_state = None;
    }
}

impl<T: TensorElement> Layer<T> for LSTM<T> {
    fn name(&self) -> &'static str {
        "LSTM"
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
        // Cell:
        //   [num_layers, batch_size, hidden_size]
        //
        // Output:
        //   [sequence_length, batch_size, hidden_size]
        //
        // Future implementation:
        // • Input gate
        // • Forget gate
        // • Cell candidate
        // • Output gate
        // • Stateful execution
        // • Multi-layer execution
        // • Bidirectional execution
        // • SIMD kernels
        // • GPU backend

        Ok(input.clone())
    }

    fn parameters(&self) -> usize {
        self.input_weights_input.elements()
            + self.input_weights_hidden.elements()
            + self.forget_weights_input.elements()
            + self.forget_weights_hidden.elements()
            + self.cell_weights_input.elements()
            + self.cell_weights_hidden.elements()
            + self.output_weights_input.elements()
            + self.output_weights_hidden.elements()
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
