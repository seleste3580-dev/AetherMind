//! ============================================================================
//! AetherMind Neural Layer
//! ============================================================================
//
// Base abstraction for every neural-network layer.
//
// All trainable and non-trainable neural modules implement this trait.
//
// Future:
//
// • Automatic differentiation
// • Mixed precision
// • Graph compilation
// • Quantization
// • Device dispatch
//
// ============================================================================

use crate::{error::Result, tensor::Tensor};

/// Base trait implemented by every neural layer.
pub trait Layer<T> {
    /// Human-readable layer name.
    fn name(&self) -> &'static str;

    /// Performs forward inference.
    fn forward(&self, input: &Tensor<T>) -> Result<Tensor<T>>;

    /// Returns the number of trainable parameters.
    fn parameters(&self) -> usize {
        0
    }

    /// Switch layer to training mode.
    fn train(&mut self) {}

    /// Switch layer to inference mode.
    fn eval(&mut self) {}

    /// Indicates whether the layer is trainable.
    fn trainable(&self) -> bool {
        true
    }
}
