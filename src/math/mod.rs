//! ============================================================================
//! AetherMind Mathematical Engine
//! ============================================================================
//
// High-performance mathematical primitives.
//
// This module forms the computational backbone of the neural
// inference runtime.
//
// ============================================================================

//=============================================================================
// Submodules
//=============================================================================

pub mod activation;
pub mod linalg;
pub mod matrix;
pub mod numerics;
pub mod random;
pub mod statistics;
pub mod vector;

//=============================================================================
// Public Re-exports
//=============================================================================

pub use activation::*;
pub use linalg::*;
pub use matrix::*;
pub use numerics::*;
pub use random::*;
pub use statistics::*;
pub use vector::*;

/// Floating-point precision used by numerical kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    F32,
    F64,
}

/// Mathematical execution backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathBackend {
    Native,
    Simd,
    Blas,
    Gpu,
}

/// Base trait for mathematical kernels.
pub trait Kernel {
    /// Kernel name.
    fn name(&self) -> &'static str;

    /// Execute the kernel.
    fn execute(&mut self);
}
