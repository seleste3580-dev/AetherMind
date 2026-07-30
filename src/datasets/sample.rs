//! ============================================================================
//! AetherMind Dataset Sample
//! ============================================================================
//
// Represents a single sample used for training or inference.
//
// Responsibilities:
//
// • Input features
// • Target labels
// • Metadata
// • Sample identification
//
// Future:
//
// • Multi-modal samples
// • Streaming samples
// • Lazy loading
// • Compression
//
// ============================================================================

use crate::tensor::Tensor;

/// A single dataset sample.
#[derive(Debug, Clone)]
pub struct Sample<T> {

    /// Unique sample identifier.
    id: usize,

    /// Input tensor.
    input: Tensor<T>,

    /// Optional target tensor.
    target: Option<Tensor<T>>,
}

impl<T> Sample<T> {

    /// Creates a new sample.
    pub fn new(
        id: usize,
        input: Tensor<T>,
        target: Option<Tensor<T>>,
    ) -> Self {

        Self {
            id,
            input,
            target,
        }
    }

    /// Returns the sample ID.
    pub fn id(&self) -> usize {

        self.id
    }

    /// Returns the input tensor.
    pub fn input(&self) -> &Tensor<T> {

        &self.input
    }

    /// Returns the target tensor.
    pub fn target(&self) -> Option<&Tensor<T>> {

        self.target.as_ref()
    }

    /// Returns whether this sample has a target.
    pub fn has_target(&self) -> bool {

        self.target.is_some()
    }

    /// Consumes the sample and returns its components.
    pub fn into_parts(
        self,
    ) -> (usize, Tensor<T>, Option<Tensor<T>>) {

        (
            self.id,
            self.input,
            self.target,
        )
    }
}
