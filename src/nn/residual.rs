//! ============================================================================
//! AetherMind Residual Connection
//! ============================================================================
//
// Residual Connection.
//
// Computes:
//
//     y = x + F(x)
//
// Future:
//
// • Projection shortcuts
// • LayerScale
// • Stochastic Depth (DropPath)
// • Learnable residual scaling
// • Fused residual-add kernels
// • SIMD acceleration
// • CUDA backend
//
// ============================================================================

use crate::{
    error::Result,
    nn::Layer,
    tensor::{Tensor, TensorElement},
};

/// Residual connection.
#[derive(Debug, Clone)]
pub struct Residual<T: TensorElement> {
    projection: Option<Tensor<T>>,

    scale: f32,

    stochastic_depth: f32,

    training: bool,
}

impl<T: TensorElement> Residual<T> {
    /// Creates a new residual connection.
    pub fn new() -> Self {
        Self {
            projection: None,

            scale: 1.0,

            stochastic_depth: 0.0,

            training: true,
        }
    }

    /// Creates a residual connection with a projection.
    pub fn with_projection(projection: Tensor<T>) -> Self {
        Self {
            projection: Some(projection),

            scale: 1.0,

            stochastic_depth: 0.0,

            training: true,
        }
    }

    /// Returns the residual scale.
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Sets the residual scale.
    pub fn set_scale(&mut self, scale: f32) {
        self.scale = scale;
    }

    /// Returns the stochastic depth probability.
    pub fn stochastic_depth(&self) -> f32 {
        self.stochastic_depth
    }

    /// Sets the stochastic depth probability.
    pub fn set_stochastic_depth(&mut self, probability: f32) {
        self.stochastic_depth = probability;
    }

    /// Returns whether a projection shortcut exists.
    pub fn has_projection(&self) -> bool {
        self.projection.is_some()
    }
}

impl<T: TensorElement> Layer<T> for Residual<T> {
    fn name(&self) -> &'static str {
        "Residual"
    }

    fn forward(&self, input: &Tensor<T>) -> Result<Tensor<T>> {
        // Future execution pipeline:
        //
        // Input
        //      │
        //      ▼
        // Optional Projection
        //      │
        //      ▼
        // Residual Scaling
        //      │
        //      ▼
        // Optional Stochastic Depth
        //      │
        //      ▼
        // Residual Addition
        //      │
        //      ▼
        // Output
        //
        // Future optimisations:
        //
        // • LayerScale
        // • DropPath
        // • SIMD
        // • CUDA
        // • Vulkan Compute
        // • Fused Add kernels

        Ok(input.clone())
    }

    fn parameters(&self) -> usize {
        self.projection.as_ref().map(|p| p.elements()).unwrap_or(0)
    }

    fn train(&mut self) {
        self.training = true;
    }

    fn eval(&mut self) {
        self.training = false;
    }

    fn trainable(&self) -> bool {
        self.projection.is_some()
    }
}
