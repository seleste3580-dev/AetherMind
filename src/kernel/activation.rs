//! ============================================================================
//! AetherMind Activation Kernels
//! ============================================================================
//
// Production-grade tensor activation kernels.
//
// Responsibilities:
//
// • Element-wise tensor activation
// • In-place activation
// • Backend-independent implementation
// • Runtime dispatch
//
// Future:
//
// • SIMD acceleration
// • CUDA kernels
// • Vulkan Compute
// • ARM NEON
// • AVX2 / AVX-512
//
// ============================================================================

use crate::{
    error::Result,
    math::{Activation, ELU, Float, GELU, LeakyReLU, ReLU, SiLU, Sigmoid, Tanh},
};

/// Tensor activation kernel.
#[derive(Debug, Default)]
pub struct ActivationKernel;

impl ActivationKernel {
    /// Creates a new activation kernel.
    pub fn new() -> Self {
        Self
    }

    /// Applies an activation to the input tensor.
    pub fn apply<T, A>(&self, input: &[T], output: &mut [T], activation: &A) -> Result<()>
    where
        T: Float,
        A: Activation<T>,
    {
        if input.len() != output.len() {
            return Err(crate::error::Error::InvalidArgument(
                "input and output length mismatch".into(),
            ));
        }

        for (src, dst) in input.iter().zip(output.iter_mut()) {
            *dst = activation.forward(*src);
        }

        Ok(())
    }

    /// Applies an activation in-place.
    pub fn apply_inplace<T, A>(&self, tensor: &mut [T], activation: &A)
    where
        T: Float,
        A: Activation<T>,
    {
        for value in tensor {
            *value = activation.forward(*value);
        }
    }

    /// Applies ReLU.
    pub fn relu<T: Float>(&self, tensor: &mut [T]) {
        self.apply_inplace(tensor, &ReLU);
    }

    /// Applies LeakyReLU.
    pub fn leaky_relu<T: Float>(&self, tensor: &mut [T], alpha: T) {
        let activation = LeakyReLU { alpha };

        self.apply_inplace(tensor, &activation);
    }

    /// Applies Sigmoid.
    pub fn sigmoid<T: Float>(&self, tensor: &mut [T]) {
        self.apply_inplace(tensor, &Sigmoid);
    }

    /// Applies Tanh.
    pub fn tanh<T: Float>(&self, tensor: &mut [T]) {
        self.apply_inplace(tensor, &Tanh);
    }

    /// Applies ELU.
    pub fn elu<T: Float>(&self, tensor: &mut [T], alpha: T) {
        let activation = ELU { alpha };

        self.apply_inplace(tensor, &activation);
    }

    /// Applies SiLU (Swish).
    pub fn silu<T: Float>(&self, tensor: &mut [T]) {
        self.apply_inplace(tensor, &SiLU);
    }

    /// Applies GELU.
    pub fn gelu<T: Float>(&self, tensor: &mut [T]) {
        self.apply_inplace(tensor, &GELU);
    }
}
