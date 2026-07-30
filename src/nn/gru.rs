//! ============================================================================
//! AetherMind Gated Recurrent Unit
//! ============================================================================
//
// GRU Layer.
//
// Computes:
//
// zₜ = σ(Wz·xₜ + Uz·hₜ₋₁ + bz)
// rₜ = σ(Wr·xₜ + Ur·hₜ₋₁ + br)
// nₜ = tanh(Wn·xₜ + Un·(rₜ ⊙ hₜ₋₁) + bn)
// hₜ = (1 − zₜ) ⊙ nₜ + zₜ ⊙ hₜ₋₁
//
// Future:
//
// • Multi-layer GRU
// • Bidirectional GRU
// • cuDNN backend
// • oneDNN backend
// • Mixed precision
// • Quantized inference
//
// ============================================================================

use crate::{
    error::Result,
    nn::Layer,
    tensor::{Tensor, TensorElement},
};

/// Gated Recurrent Unit.
#[derive(Debug, Clone)]
pub struct GRU<T: TensorElement> {
    input_size: usize,

    hidden_size: usize,

    num_layers: usize,

    bidirectional: bool,

    bias: bool,

    update_weights_input: Tensor<T>,
    update_weights_hidden: Tensor<T>,

    reset_weights_input: Tensor<T>,
    reset_weights_hidden: Tensor<T>,

    candidate_weights_input: Tensor<T>,
    candidate_weights_hidden: Tensor<T>,

    bias_tensor: Option<Tensor<T>>,

    hidden_state: Option<Tensor<T>>,

    training: bool,
}

impl<T: TensorElement> GRU<T> {
    /// Creates a new GRU layer.
    pub fn new(
        input_size: usize,
        hidden_size: usize,
        num_layers: usize,
        bidirectional: bool,
        bias: bool,
        update_weights_input: Tensor<T>,
        update_weights_hidden: Tensor<T>,
        reset_weights_input: Tensor<T>,
        reset_weights_hidden: Tensor<T>,
        candidate_weights_input: Tensor<T>,
        candidate_weights_hidden: Tensor<T>,
        bias_tensor: Option<Tensor<T>>,
    ) -> Self {
        Self {
            input_size,

            hidden_size,

            num_layers,

            bidirectional,

            bias,

            update_weights_input,
            update_weights_hidden,

            reset_weights_input,
            reset_weights_hidden,

            candidate_weights_input,
            candidate_weights_hidden,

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

impl<T: TensorElement> Layer<T> for GRU<T> {
    fn name(&self) -> &'static str {
        "GRU"
    }

    fn forward(&self, input: &Tensor<T>) -> Result<Tensor<T>> {
        // Placeholder.
        //
        // Future implementation:
        //
        // • Update gate
        // • Reset gate
        // • Candidate hidden state
        // • Hidden state update
        // • Multi-layer execution
        // • Bidirectional execution
        // • SIMD kernels
        // • GPU backend

        Ok(input.clone())
    }

    fn parameters(&self) -> usize {
        self.update_weights_input.elements()
            + self.update_weights_hidden.elements()
            + self.reset_weights_input.elements()
            + self.reset_weights_hidden.elements()
            + self.candidate_weights_input.elements()
            + self.candidate_weights_hidden.elements()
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
