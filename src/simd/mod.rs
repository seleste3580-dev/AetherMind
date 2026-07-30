//! ============================================================================
//! AetherMind SIMD Subsystem
//! ============================================================================
//
// Production-grade SIMD acceleration layer.
//
// Responsibilities:
//
// • Architecture abstraction
// • Runtime dispatch
// • Portable fallback
// • Vectorized tensor operations
//
// Future:
//
// • AVX2 / AVX-512
// • ARM NEON
// • ARM SVE
// • RISC-V Vector (RVV)
// • WebAssembly SIMD
//
// ============================================================================

//=============================================================================
// Modules
//=============================================================================

pub mod avx;
pub mod fallback;
pub mod neon;

//=============================================================================
// Public Re-Exports
//=============================================================================

pub use avx::*;
pub use fallback::*;
pub use neon::*;

//=============================================================================
// Metadata
//=============================================================================

/// SIMD subsystem name.
pub const SIMD_NAME: &str = "AetherMind SIMD";

/// SIMD subsystem version.
pub const SIMD_VERSION: &str = env!("CARGO_PKG_VERSION");

//=============================================================================
// SIMD Backend
//=============================================================================

/// Available SIMD backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdBackend {
    Scalar,

    Avx,

    Neon,
}

//=============================================================================
// Runtime Detection
//=============================================================================

/// Returns the best available backend for the current platform.
pub fn best_backend() -> SimdBackend {
    if AvxSimd::is_supported() {
        SimdBackend::Avx
    } else if NeonSimd::is_supported() {
        SimdBackend::Neon
    } else {
        SimdBackend::Scalar
    }
}

//=============================================================================
// High-Level Dispatch
//=============================================================================

/// Element-wise addition.
pub fn add_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
    match best_backend() {
        SimdBackend::Avx => AvxSimd::add_f32(a, b, out),

        SimdBackend::Neon => NeonSimd::add_f32(a, b, out),

        SimdBackend::Scalar => ScalarSimd::add_f32(a, b, out),
    }
}

/// Element-wise multiplication.
pub fn mul_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
    match best_backend() {
        SimdBackend::Avx => AvxSimd::mul_f32(a, b, out),

        SimdBackend::Neon => NeonSimd::mul_f32(a, b, out),

        SimdBackend::Scalar => ScalarSimd::mul_f32(a, b, out),
    }
}

/// Dot product.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    match best_backend() {
        SimdBackend::Avx => AvxSimd::dot_f32(a, b),

        SimdBackend::Neon => NeonSimd::dot_f32(a, b),

        SimdBackend::Scalar => ScalarSimd::dot_f32(a, b),
    }
}
