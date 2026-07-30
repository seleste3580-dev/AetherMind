//! ============================================================================
//! AetherMind Softmax Kernel
//! ============================================================================
//
// Production-grade Softmax implementation.
//
// Responsibilities:
//
// • Numerically stable Softmax
// • In-place computation
// • Probability normalization
// • Backend-independent interface
//
// Future:
//
// • SIMD acceleration
// • CUDA kernels
// • Vulkan Compute
// • Batch Softmax
// • LogSoftmax
// • Attention optimization
//
// ============================================================================

use crate::{error::Result, math::Float};

/// Softmax kernel.
#[derive(Debug, Default)]
pub struct Softmax;

impl Softmax {
    /// Creates a new Softmax kernel.
    pub fn new() -> Self {
        Self
    }

    /// Computes Softmax.
    pub fn compute<T: Float>(&self, input: &[T]) -> Result<Vec<T>> {
        if input.is_empty() {
            return Err(crate::error::Error::InvalidArgument(
                "input tensor is empty".into(),
            ));
        }

        let mut max = input[0];

        for &value in input.iter().skip(1) {
            if value > max {
                max = value;
            }
        }

        let mut output = Vec::with_capacity(input.len());

        let mut sum = T::ZERO;

        for &value in input {
            let exp = (value - max).exp();

            output.push(exp);

            sum = sum + exp;
        }

        for value in &mut output {
            *value = *value / sum;
        }

        Ok(output)
    }

    /// Computes Softmax in-place.
    pub fn compute_inplace<T: Float>(&self, tensor: &mut [T]) -> Result<()> {
        if tensor.is_empty() {
            return Err(crate::error::Error::InvalidArgument(
                "input tensor is empty".into(),
            ));
        }

        let mut max = tensor[0];

        for &value in tensor.iter().skip(1) {
            if value > max {
                max = value;
            }
        }

        let mut sum = T::ZERO;

        for value in tensor.iter_mut() {
            *value = (*value - max).exp();

            sum = sum + *value;
        }

        for value in tensor.iter_mut() {
            *value = *value / sum;
        }

        Ok(())
    }
}

impl Clone for Softmax {
    fn clone(&self) -> Self {
        Self
    }
}

impl Copy for Softmax {}
