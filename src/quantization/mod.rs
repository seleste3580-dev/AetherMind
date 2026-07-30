//! ============================================================================
//! AetherMind Quantization Subsystem
//! ============================================================================
//
// Production-grade quantization framework.
//
// Responsibilities:
//
// • Fixed-point arithmetic
// • INT8 quantization
// • Calibration
// • Quantization metadata
//
// Future:
//
// • FP16
// • BF16
// • INT4
// • Per-channel quantization
// • Mixed precision
// • Quantized kernel dispatch
//
// ============================================================================

//=============================================================================
// Modules
//=============================================================================

pub mod calibration;
pub mod fixed;
pub mod int8;

//=============================================================================
// Public Re-Exports
//=============================================================================

pub use calibration::*;
pub use fixed::*;
pub use int8::*;

//=============================================================================
// Metadata
//=============================================================================

/// Quantization subsystem name.
pub const QUANTIZATION_NAME: &str = "AetherMind Quantization";

/// Quantization subsystem version.
pub const QUANTIZATION_VERSION: &str = env!("CARGO_PKG_VERSION");

//=============================================================================
// Quantization Types
//=============================================================================

/// Supported quantization schemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizationType {
    None,

    FixedPoint,

    Int8,

    Float16,

    BFloat16,
}

/// Quantization execution state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizationState {
    Ready,

    Calibrating,

    Quantized,

    Error,
}

//=============================================================================
// Quantizer Trait
//=============================================================================

use crate::error::Result;
use crate::tensor::Tensor;

/// Common interface for quantizers.
pub trait Quantizer {
    /// Quantizer name.
    fn name(&self) -> &'static str;

    /// Quantization type.
    fn quantization_type(&self) -> QuantizationType;

    /// Quantizes an FP32 tensor.
    fn quantize(&self, tensor: &Tensor<f32>) -> Result<Int8Tensor>;

    /// Restores an FP32 tensor.
    fn dequantize(&self, tensor: &Int8Tensor) -> Result<Tensor<f32>>;
}

//=============================================================================
// Registry
//=============================================================================

#[derive(Debug, Default)]
pub struct QuantizationRegistry {
    methods: Vec<QuantizationType>,
}

impl QuantizationRegistry {
    /// Creates a registry.
    pub fn new() -> Self {
        Self {
            methods: Vec::new(),
        }
    }

    /// Registers a quantization method.
    pub fn register(&mut self, method: QuantizationType) {
        if !self.methods.contains(&method) {
            self.methods.push(method);
        }
    }

    /// Returns registered methods.
    pub fn registered(&self) -> &[QuantizationType] {
        &self.methods
    }

    /// Returns true if the method exists.
    pub fn contains(&self, method: QuantizationType) -> bool {
        self.methods.contains(&method)
    }

    /// Returns the number of registered methods.
    pub fn len(&self) -> usize {
        self.methods.len()
    }

    /// Returns true if empty.
    pub fn is_empty(&self) -> bool {
        self.methods.is_empty()
    }

    /// Clears the registry.
    pub fn clear(&mut self) {
        self.methods.clear();
    }
}
