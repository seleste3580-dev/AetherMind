//! ============================================================================
//! AetherMind Helper Utilities
//! ============================================================================
//
// Production-grade utility helpers.
//
// Responsibilities:
//
// • Generic utility functions
// • Numeric helpers
// • Slice validation
// • Common reusable utilities
//
// Future:
//
// • SIMD-aware helpers
// • Tensor validation
// • Shape utilities
// • Alignment utilities
//
// ============================================================================

/// Clamps a value to the inclusive range [min, max].
#[inline]
pub fn clamp<T>(value: T, min: T, max: T) -> T
where
    T: PartialOrd + Copy,
{
    if value < min {
        min
    } else if value > max {
        max
    } else {
        value
    }
}

/// Returns true if two floating-point values are approximately equal.
#[inline]
pub fn approx_eq(a: f32, b: f32, epsilon: f32) -> bool {
    (a - b).abs() <= epsilon
}

/// Returns true if a slice is empty.
#[inline]
pub fn is_empty<T>(slice: &[T]) -> bool {
    slice.is_empty()
}

/// Returns true if two slices have identical lengths.
#[inline]
pub fn same_length<A, B>(lhs: &[A], rhs: &[B]) -> bool {
    lhs.len() == rhs.len()
}

/// Computes the product of all dimensions in a tensor shape.
pub fn element_count(shape: &[usize]) -> usize {
    shape.iter().copied().product()
}

/// Returns true if a tensor shape contains a zero dimension.
pub fn has_zero_dimension(shape: &[usize]) -> bool {
    shape.iter().any(|&d| d == 0)
}

/// Returns true if a shape is valid.
pub fn validate_shape(shape: &[usize]) -> bool {
    !shape.is_empty() && !has_zero_dimension(shape)
}
