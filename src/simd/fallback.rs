//! ============================================================================
//! AetherMind Portable SIMD Fallback
//! ============================================================================
//
// Production-grade scalar implementation.
//
// Responsibilities:
//
// • Portable vector operations
// • Reference implementation
// • Fallback when SIMD is unavailable
//
// Future:
//
// • Auto-vectorization
// • Loop unrolling
// • Architecture-specific optimizations
//
// ============================================================================

/// Scalar SIMD fallback implementation.
#[derive(Debug, Default, Clone, Copy)]
pub struct ScalarSimd;

impl ScalarSimd {
    /// Element-wise addition.
    pub fn add_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), out.len());

        for ((x, y), z) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
            *z = *x + *y;
        }
    }

    /// Element-wise subtraction.
    pub fn sub_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), out.len());

        for ((x, y), z) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
            *z = *x - *y;
        }
    }

    /// Element-wise multiplication.
    pub fn mul_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), out.len());

        for ((x, y), z) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
            *z = *x * *y;
        }
    }

    /// Element-wise division.
    pub fn div_f32(a: &[f32], b: &[f32], out: &mut [f32]) {
        assert_eq!(a.len(), b.len());
        assert_eq!(a.len(), out.len());

        for ((x, y), z) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
            *z = *x / *y;
        }
    }

    /// Dot product.
    pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());

        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }
}
