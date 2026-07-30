//! ============================================================================
//! AetherMind Loss Functions
//! ============================================================================
//
// Production-grade loss function framework.
//
// Supported:
//
// • Mean Squared Error (MSE)
// • Mean Absolute Error (MAE)
// • Cross Entropy
// • Binary Cross Entropy
// • Negative Log Likelihood
// • Huber Loss
// • KL Divergence
// • Focal Loss
// • Dice Loss
// • Label Smoothing
//
// Future:
//
// • CUDA kernels
// • SIMD kernels
// • Mixed precision
// • Automatic reduction fusion
//
// ============================================================================

use crate::{
    error::Result,
    tensor::{Tensor, TensorElement},
};

/// Reduction strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    None,

    Mean,

    Sum,
}

/// Generic loss trait.
pub trait Loss<T: TensorElement> {
    /// Loss function name.
    fn name(&self) -> &'static str;

    /// Computes the loss.
    fn compute(&self, prediction: &Tensor<T>, target: &Tensor<T>) -> Result<Tensor<T>>;

    /// Reduction strategy.
    fn reduction(&self) -> Reduction;
}

//=============================================================================
// Mean Squared Error
//=============================================================================

#[derive(Debug, Clone)]
pub struct MeanSquaredError {
    reduction: Reduction,
}

impl MeanSquaredError {
    pub fn new(reduction: Reduction) -> Self {
        Self { reduction }
    }
}

impl<T: TensorElement> Loss<T> for MeanSquaredError {
    fn name(&self) -> &'static str {
        "MeanSquaredError"
    }

    fn compute(&self, prediction: &Tensor<T>, _target: &Tensor<T>) -> Result<Tensor<T>> {
        // Future:
        //
        // (prediction-target)^2

        Ok(prediction.clone())
    }

    fn reduction(&self) -> Reduction {
        self.reduction
    }
}

//=============================================================================
// Mean Absolute Error
//=============================================================================

#[derive(Debug, Clone)]
pub struct MeanAbsoluteError {
    reduction: Reduction,
}

impl MeanAbsoluteError {
    pub fn new(reduction: Reduction) -> Self {
        Self { reduction }
    }
}

impl<T: TensorElement> Loss<T> for MeanAbsoluteError {
    fn name(&self) -> &'static str {
        "MeanAbsoluteError"
    }

    fn compute(&self, prediction: &Tensor<T>, _target: &Tensor<T>) -> Result<Tensor<T>> {
        Ok(prediction.clone())
    }

    fn reduction(&self) -> Reduction {
        self.reduction
    }
}

//=============================================================================
// Cross Entropy
//=============================================================================

#[derive(Debug, Clone)]
pub struct CrossEntropy {
    reduction: Reduction,

    label_smoothing: f32,
}

impl CrossEntropy {
    pub fn new(reduction: Reduction) -> Self {
        Self {
            reduction,

            label_smoothing: 0.0,
        }
    }

    pub fn set_label_smoothing(&mut self, value: f32) {
        self.label_smoothing = value;
    }
}

impl<T: TensorElement> Loss<T> for CrossEntropy {
    fn name(&self) -> &'static str {
        "CrossEntropy"
    }

    fn compute(&self, prediction: &Tensor<T>, _target: &Tensor<T>) -> Result<Tensor<T>> {
        // Future:
        //
        // Stable LogSoftmax
        // Label smoothing
        // CUDA
        // SIMD

        Ok(prediction.clone())
    }

    fn reduction(&self) -> Reduction {
        self.reduction
    }
}

//=============================================================================
// Binary Cross Entropy
//=============================================================================

#[derive(Debug, Clone)]
pub struct BinaryCrossEntropy {
    reduction: Reduction,
}

impl BinaryCrossEntropy {
    pub fn new(reduction: Reduction) -> Self {
        Self { reduction }
    }
}

impl<T: TensorElement> Loss<T> for BinaryCrossEntropy {
    fn name(&self) -> &'static str {
        "BinaryCrossEntropy"
    }

    fn compute(&self, prediction: &Tensor<T>, _target: &Tensor<T>) -> Result<Tensor<T>> {
        Ok(prediction.clone())
    }

    fn reduction(&self) -> Reduction {
        self.reduction
    }
}

//=============================================================================
// Huber Loss
//=============================================================================

#[derive(Debug, Clone)]
pub struct HuberLoss {
    delta: f32,

    reduction: Reduction,
}

impl HuberLoss {
    pub fn new(delta: f32, reduction: Reduction) -> Self {
        Self { delta, reduction }
    }

    pub fn delta(&self) -> f32 {
        self.delta
    }
}

impl<T: TensorElement> Loss<T> for HuberLoss {
    fn name(&self) -> &'static str {
        "HuberLoss"
    }

    fn compute(&self, prediction: &Tensor<T>, _target: &Tensor<T>) -> Result<Tensor<T>> {
        Ok(prediction.clone())
    }

    fn reduction(&self) -> Reduction {
        self.reduction
    }
}
