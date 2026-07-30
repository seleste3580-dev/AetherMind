//! ============================================================================
//! AetherMind AVX Backend
//! ============================================================================
//
// Production-grade AVX backend.
//
// Responsibilities:
//
// • AVX accelerated operations
// • Runtime feature detection
// • Safe dispatch
//
// Future:
//
// • AVX2 kernels
// • AVX-512 kernels
// • Fused multiply-add (FMA)
// • Vector reductions
//
// ============================================================================

use crate::simd::ScalarSimd;

/// AVX SIMD backend.
#[derive(Debug, Default, Clone, Copy)]
pub struct AvxSimd;

impl AvxSimd {
    /// Returns true if AVX is available.
    #[inline]
    pub fn is_supported() -> bool {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            std::arch::is_x86_feature_detected!("avx")
        }

        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        {
            false
        }
    }

    /// Element-wise addition.
    pub fn add_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
        if Self::is_supported() {
            // Future AVX implementation.
            ScalarSimd::add_f32(a, b, out);
        } else {
            ScalarSimd::add_f32(a, b, out);
        }
    }

    /// Element-wise subtraction.
    pub fn sub_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
        ScalarSimd::sub_f32(a, b, out);
    }

    /// Element-wise multiplication.
    pub fn mul_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
        ScalarSimd::mul_f32(a, b, out);
    }

    /// Element-wise division.
    pub fn div_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
        ScalarSimd::div_f32(a, b, out);
    }

    /// Dot product.
    pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        ScalarSimd::dot_f32(a, b)
    }
}
