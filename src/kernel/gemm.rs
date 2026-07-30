//! ============================================================================
//! AetherMind General Matrix Multiplication (GEMM)
//! ============================================================================
//
// Production-grade GEMM kernel.
//
// Responsibilities:
//
// • Matrix multiplication
// • Alpha/Beta scaling
// • Backend-independent interface
// • High-performance execution
//
// Future:
//
// • BLAS backend
// • AVX2
// • AVX-512
// • ARM NEON
// • CUDA
// • Vulkan Compute
// • Cache blocking
// • Multi-threading
//
// ============================================================================

use crate::{error::Result, math::Float};

/// General Matrix Multiplication kernel.
///
/// Computes:
///
/// C = αAB + βC
///
#[derive(Debug, Clone)]
pub struct Gemm<T: Float> {
    alpha: T,

    beta: T,
}

impl<T: Float> Gemm<T> {
    /// Creates a GEMM kernel.
    pub fn new() -> Self {
        Self {
            alpha: T::ONE,

            beta: T::ZERO,
        }
    }

    /// Sets alpha.
    pub fn alpha(mut self, alpha: T) -> Self {
        self.alpha = alpha;

        self
    }

    /// Sets beta.
    pub fn beta(mut self, beta: T) -> Self {
        self.beta = beta;

        self
    }

    /// Executes GEMM.
    pub fn compute(
        &self,
        a: &[T],
        b: &[T],
        c: &mut [T],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        if a.len() != m * k {
            return Err(crate::error::Error::InvalidArgument(
                "invalid left matrix".into(),
            ));
        }

        if b.len() != k * n {
            return Err(crate::error::Error::InvalidArgument(
                "invalid right matrix".into(),
            ));
        }

        if c.len() != m * n {
            return Err(crate::error::Error::InvalidArgument(
                "invalid output matrix".into(),
            ));
        }

        for i in 0..m {
            for j in 0..n {
                let mut sum = T::ZERO;

                for p in 0..k {
                    sum = sum + a[i * k + p] * b[p * n + j];
                }

                let index = i * n + j;

                c[index] = self.alpha * sum + self.beta * c[index];
            }
        }

        Ok(())
    }
}

impl<T: Float> Default for Gemm<T> {
    fn default() -> Self {
        Self::new()
    }
}
