//! ============================================================================
//! AetherMind Convolution Kernel
//! ============================================================================
//
// Production-grade convolution kernel.
//
// Responsibilities:
//
// • 2D convolution
// • Shape validation
// • im2col transformation
// • GEMM-based execution
//
// Future:
//
// • Direct convolution
// • Winograd convolution
// • FFT convolution
// • SIMD acceleration
// • CUDA kernels
// • Vulkan Compute
// • Group convolution
// • Depthwise convolution
//
// ============================================================================

use crate::{
    error::Result,
    kernel::{Gemm, Im2Col},
    math::Float,
};

/// 2D convolution kernel.
#[derive(Debug, Clone)]
pub struct Convolution<T: Float> {
    gemm: Gemm<T>,

    im2col: Im2Col,
}

impl<T: Float> Convolution<T> {
    /// Creates a new convolution kernel.
    pub fn new() -> Self {
        Self {
            gemm: Gemm::new(),

            im2col: Im2Col::new(),
        }
    }

    /// Performs a single-channel 2D convolution.
    ///
    /// Current implementation:
    /// - Single image
    /// - Single input channel
    /// - Single output channel
    ///
    /// Future versions will support:
    /// - Multi-channel input
    /// - Multiple filters
    /// - Batched inference
    /// - Backend dispatch
    ///
    pub fn compute(
        &self,
        input: &[T],
        kernel: &[T],
        input_height: usize,
        input_width: usize,
        kernel_height: usize,
        kernel_width: usize,
        stride: usize,
        padding: usize,
    ) -> Result<Vec<T>> {
        let columns = self.im2col.transform(
            input,
            input_height,
            input_width,
            kernel_height,
            kernel_width,
            stride,
            padding,
        )?;

        let output_height = (input_height + 2 * padding - kernel_height) / stride + 1;

        let output_width = (input_width + 2 * padding - kernel_width) / stride + 1;

        let mut output = vec![T::ZERO; output_height * output_width];

        self.gemm.compute(
            kernel,
            &columns,
            &mut output,
            1,
            output_height * output_width,
            kernel_height * kernel_width,
        )?;

        Ok(output)
    }
}

impl<T: Float> Default for Convolution<T> {
    fn default() -> Self {
        Self::new()
    }
}
