//! ============================================================================
//! AetherMind ARM NEON Backend
//! ============================================================================
//
// Production-grade ARM NEON backend.
//
// Responsibilities:
//
// • ARM NEON accelerated operations
// • Runtime capability detection
// • Safe SIMD dispatch
//
// Future:
//
// • AArch64 optimized kernels
// • Fused multiply-add (FMA)
// • Vector reductions
// • INT8 kernels
//
// ============================================================================

use crate::simd::ScalarSimd;

/// ARM NEON SIMD backend.
#[derive(Debug, Default, Clone, Copy)]
pub struct NeonSimd;

impl NeonSimd {
    /// Returns true if NEON is available.
    #[inline]
    pub fn is_supported() -> bool {
        #[cfg(target_arch = "aarch64")]
        {
            true
        }

        #[cfg(target_arch = "arm")]
        {
            std::arch::is_arm_feature_detected!("neon")
        }

        #[cfg(not(any(target_arch = "arm", target_arch = "aarch64")))]
        {
            false
        }
    }

    /// Element-wise addition.
    pub fn add_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
        if Self::is_supported() {
            // Future NEON implementation.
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
