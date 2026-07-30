//! ============================================================================
//! AetherMind Computational Kernels
//! ============================================================================
//
// Production-grade computational kernel subsystem.
//
// Responsibilities:
//
// • Numerical kernels
// • Backend-independent execution
// • Runtime dispatch
// • High-performance computation
//
// Available Kernels:
//
// • GEMM
// • Matrix Multiplication
// • Convolution
// • Image-to-Column
// • Pooling
// • Activation
// • Softmax
//
// Future:
//
// • FFT
// • Winograd
// • Sparse Kernels
// • Quantized Kernels
// • Attention Kernels
// • Tensor Contraction
//
// ============================================================================

//=============================================================================
// Modules
//=============================================================================

pub mod activation;
pub mod convolution;
pub mod gemm;
pub mod im2col;
pub mod matmul;
pub mod pooling;
pub mod softmax;

//=============================================================================
// Public Re-Exports
//=============================================================================

pub use activation::*;
pub use convolution::*;
pub use gemm::*;
pub use im2col::*;
pub use matmul::*;
pub use pooling::*;
pub use softmax::*;

//=============================================================================
// Metadata
//=============================================================================

/// Kernel subsystem name.
pub const KERNEL_NAME: &str = "AetherMind Kernel";

/// Kernel subsystem version.
pub const KERNEL_VERSION: &str = env!("CARGO_PKG_VERSION");

//=============================================================================
// Kernel Types
//=============================================================================

/// Supported computational kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelType {
    Gemm,

    MatrixMultiplication,

    Convolution,

    Pooling,

    Activation,

    Softmax,

    ImageToColumn,
}

/// Kernel execution status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelState {
    Ready,

    Running,

    Completed,

    Failed,
}

//=============================================================================
// Kernel Trait
//=============================================================================

use crate::error::Result;

/// Common interface for every computational kernel.
pub trait Kernel {
    /// Kernel name.
    fn name(&self) -> &'static str;

    /// Kernel type.
    fn kernel_type(&self) -> KernelType;

    /// Executes the kernel.
    fn execute(&mut self) -> Result<()>;
}

//=============================================================================
// Kernel Registry
//=============================================================================

#[derive(Debug, Default)]
pub struct KernelRegistry {
    registered: Vec<KernelType>,
}

impl KernelRegistry {
    /// Creates a new registry.
    pub fn new() -> Self {
        Self {
            registered: Vec::new(),
        }
    }

    /// Registers a kernel.
    pub fn register(&mut self, kernel: KernelType) {
        if !self.registered.contains(&kernel) {
            self.registered.push(kernel);
        }
    }

    /// Returns registered kernels.
    pub fn registered(&self) -> &[KernelType] {
        &self.registered
    }

    /// Checks if a kernel has been registered.
    pub fn contains(&self, kernel: KernelType) -> bool {
        self.registered.contains(&kernel)
    }

    /// Returns the number of registered kernels.
    pub fn len(&self) -> usize {
        self.registered.len()
    }

    /// Returns true if no kernels are registered.
    pub fn is_empty(&self) -> bool {
        self.registered.is_empty()
    }

    /// Clears the registry.
    pub fn clear(&mut self) {
        self.registered.clear();
    }
}
