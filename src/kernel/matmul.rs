//! ============================================================================
//! AetherMind Matrix Multiplication
//! ============================================================================
//
// High-level matrix multiplication interface.
//
// Responsibilities:
//
// • Matrix multiplication
// • Shape validation
// • Dispatch to GEMM
// • Backend-independent API
//
// Future:
//
// • Batched matrix multiplication
// • Sparse matrix multiplication
// • Mixed precision
// • Automatic backend selection
// • Tensor Core acceleration
//
// ============================================================================

use crate::{error::Result, kernel::Gemm, math::Float};

/// Matrix multiplication kernel.
#[derive(Debug, Clone)]
pub struct MatMul<T: Float> {
    gemm: Gemm<T>,
}

impl<T: Float> MatMul<T> {
    /// Creates a new matrix multiplication kernel.
    pub fn new() -> Self {
        Self { gemm: Gemm::new() }
    }

    /// Performs matrix multiplication.
    ///
    /// Computes:
    ///
    /// C = A × B
    ///
    pub fn compute(
        &self,
        a: &[T],
        b: &[T],
        rows_a: usize,
        cols_a: usize,
        cols_b: usize,
    ) -> Result<Vec<T>> {
        let mut output = vec![T::ZERO; rows_a * cols_b];

        self.gemm
            .compute(a, b, &mut output, rows_a, cols_b, cols_a)?;

        Ok(output)
    }

    /// Performs in-place matrix multiplication.
    pub fn compute_into(
        &self,
        a: &[T],
        b: &[T],
        output: &mut [T],
        rows_a: usize,
        cols_a: usize,
        cols_b: usize,
    ) -> Result<()> {
        self.gemm.compute(a, b, output, rows_a, cols_b, cols_a)
    }
}

impl<T: Float> Default for MatMul<T> {
    fn default() -> Self {
        Self::new()
    }
}
