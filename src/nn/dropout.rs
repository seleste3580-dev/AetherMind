//! ============================================================================
//! AetherMind Dropout Layer
//! ============================================================================
//
// Randomly drops activations during training.
//
// During inference, Dropout becomes an identity operation.
//
// Future:
//
// • Inverted Dropout
// • Alpha Dropout
// • Spatial Dropout
// • Channel Dropout
// • CUDA kernels
//
// ============================================================================

use crate::{
    error::Result,
    nn::Layer,
    tensor::{Tensor, TensorElement},
};

/// Dropout layer.
#[derive(Debug, Clone)]
pub struct Dropout<T: TensorElement> {
    probability: f32,

    training: bool,

    _marker: std::marker::PhantomData<T>,
}

impl<T: TensorElement> Dropout<T> {
    /// Creates a new Dropout layer.
    pub fn new(probability: f32) -> Self {
        assert!(
            (0.0..=1.0).contains(&probability),
            "dropout probability must be between 0 and 1"
        );

        Self {
            probability,

            training: true,

            _marker: std::marker::PhantomData,
        }
    }

    /// Returns dropout probability.
    pub fn probability(&self) -> f32 {
        self.probability
    }

    /// Returns true if in training mode.
    pub fn is_training(&self) -> bool {
        self.training
    }
}

impl<T: TensorElement> Layer<T> for Dropout<T> {
    fn name(&self) -> &'static str {
        "Dropout"
    }

    fn forward(&self, input: &Tensor<T>) -> Result<Tensor<T>> {
        if !self.training {
            return Ok(input.clone());
        }

        // Placeholder.
        //
        // The actual masking operation will be implemented
        // once the random engine and tensor arithmetic are
        // integrated into the neural runtime.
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
