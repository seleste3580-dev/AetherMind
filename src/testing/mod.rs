//! ============================================================================
//! AetherMind Testing Subsystem
//! ============================================================================
//
// Production-grade testing infrastructure.
//
// Responsibilities:
//
// • Shared testing utilities
// • Test fixtures
// • Common assertions
// • Benchmark helpers
//
// Future:
//
// • Random tensor generation
// • Property-based testing
// • Numerical tolerance helpers
// • Performance validation
// • Regression testing
//
// ============================================================================

//=============================================================================
// Metadata
//=============================================================================

/// Testing subsystem name.
pub const TESTING_NAME: &str = "AetherMind Testing";

/// Testing subsystem version.
pub const TESTING_VERSION: &str =
    env!("CARGO_PKG_VERSION");

//=============================================================================
// Floating-Point Helpers
//=============================================================================

/// Returns true if two floating-point values are approximately equal.
#[inline]
pub fn approx_eq(
    a: f32,
    b: f32,
    epsilon: f32,
) -> bool {

    (a - b).abs() <= epsilon
}

/// Returns true if two slices are approximately equal.
pub fn slice_approx_eq(
    lhs: &[f32],
    rhs: &[f32],
    epsilon: f32,
) -> bool {

    if lhs.len() != rhs.len() {
        return false;
    }

    lhs.iter()
        .zip(rhs.iter())
        .all(|(a, b)| approx_eq(*a, *b, epsilon))
}

//=============================================================================
// Test Constants
//=============================================================================

/// Default floating-point tolerance.
pub const DEFAULT_EPSILON: f32 = 1.0e-6;

/// Large tensor test size.
pub const LARGE_TEST_SIZE: usize = 1024;

/// Medium tensor test size.
pub const MEDIUM_TEST_SIZE: usize = 256;

/// Small tensor test size.
pub const SMALL_TEST_SIZE: usize = 32;
