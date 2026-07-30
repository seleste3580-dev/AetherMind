//! ============================================================================
//! AetherMind Image-to-Column (im2col)
//! ============================================================================
//
// Production-grade im2col transformation.
//
// Responsibilities:
//
// • Convert image tensors to column matrices
// • Support convolution kernels
// • Enable GEMM-based convolution
// • Preserve spatial layout
//
// Future:
//
// • NHWC support
// • SIMD acceleration
// • GPU implementation
// • Multi-channel optimization
// • Dilated convolution
// • Group convolution
//
// ============================================================================

use crate::{error::Result, math::Float};

/// Image-to-column transformation.
#[derive(Debug, Clone, Default)]
pub struct Im2Col;

impl Im2Col {
    /// Creates a new im2col transformer.
    pub fn new() -> Self {
        Self
    }

    /// Performs an im2col transformation.
    ///
    /// Input layout:
    /// - Single image
    /// - Single channel
    /// - Row-major order
    pub fn transform<T: Float>(
        &self,
        input: &[T],
        input_height: usize,
        input_width: usize,
        kernel_height: usize,
        kernel_width: usize,
        stride: usize,
        padding: usize,
    ) -> Result<Vec<T>> {
        if input.len() != input_height * input_width {
            return Err(crate::error::Error::InvalidArgument(
                "invalid input dimensions".into(),
            ));
        }

        let output_height = (input_height + 2 * padding - kernel_height) / stride + 1;

        let output_width = (input_width + 2 * padding - kernel_width) / stride + 1;

        let rows = kernel_height * kernel_width;
        let cols = output_height * output_width;

        let mut output = vec![T::ZERO; rows * cols];

        for oh in 0..output_height {
            for ow in 0..output_width {
                let column = oh * output_width + ow;

                for kh in 0..kernel_height {
                    for kw in 0..kernel_width {
                        let input_y = oh * stride + kh;

                        let input_x = ow * stride + kw;

                        let row = kh * kernel_width + kw;

                        let index = row * cols + column;

                        if input_y >= padding && input_x >= padding {
                            let y = input_y - padding;
                            let x = input_x - padding;

                            if y < input_height && x < input_width {
                                output[index] = input[y * input_width + x];
                            }
                        }
                    }
                }
            }
        }

        Ok(output)
    }
}
