//! ============================================================================
//! AetherMind Pooling Kernel
//! ============================================================================
//
// Production-grade pooling kernel.
//
// Responsibilities:
//
// • Max Pooling
// • Average Pooling
// • Shape validation
// • Backend-independent interface
//
// Future:
//
// • Global pooling
// • Adaptive pooling
// • Stochastic pooling
// • SIMD acceleration
// • CUDA kernels
// • Vulkan Compute
//
// ============================================================================

use crate::{error::Result, math::Float};

/// Supported pooling operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolingType {
    Max,

    Average,
}

/// Pooling kernel.
#[derive(Debug, Clone)]
pub struct Pooling {
    kind: PoolingType,
}

impl Pooling {
    /// Creates a max pooling kernel.
    pub fn max() -> Self {
        Self {
            kind: PoolingType::Max,
        }
    }

    /// Creates an average pooling kernel.
    pub fn average() -> Self {
        Self {
            kind: PoolingType::Average,
        }
    }

    /// Executes pooling.
    pub fn compute<T: Float>(
        &self,
        input: &[T],
        input_height: usize,
        input_width: usize,
        kernel_height: usize,
        kernel_width: usize,
        stride: usize,
    ) -> Result<Vec<T>> {
        if input.len() != input_height * input_width {
            return Err(crate::error::Error::InvalidArgument(
                "invalid input dimensions".into(),
            ));
        }

        let output_height = (input_height - kernel_height) / stride + 1;

        let output_width = (input_width - kernel_width) / stride + 1;

        let mut output = vec![T::ZERO; output_height * output_width];

        for oh in 0..output_height {
            for ow in 0..output_width {
                let mut value = match self.kind {
                    PoolingType::Max => T::MIN,

                    PoolingType::Average => T::ZERO,
                };

                for kh in 0..kernel_height {
                    for kw in 0..kernel_width {
                        let y = oh * stride + kh;

                        let x = ow * stride + kw;

                        let current = input[y * input_width + x];

                        match self.kind {
                            PoolingType::Max => {
                                if current > value {
                                    value = current;
                                }
                            }

                            PoolingType::Average => {
                                value = value + current;
                            }
                        }
                    }
                }

                if self.kind == PoolingType::Average {
                    let area = (kernel_height * kernel_width) as f64;

                    value = value / T::from_f64(area);
                }

                output[oh * output_width + ow] = value;
            }
        }

        Ok(output)
    }
}

impl Default for Pooling {
    fn default() -> Self {
        Self::max()
    }
}
