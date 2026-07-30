//! ============================================================================
//! AetherMind Utility Macros
//! ============================================================================
//
// Production-grade utility macros.
//
// Responsibilities:
//
// • Common assertions
// • Debug utilities
// • Error checking
// • Boilerplate reduction
//
// Future:
//
// • Tensor construction macros
// • Shape validation macros
// • SIMD dispatch helpers
//
// ============================================================================

/// Ensures that two slices have the same length.
#[macro_export]
macro_rules! assert_same_length {
    ($lhs:expr, $rhs:expr) => {
        assert_eq!(
            $lhs.len(),
            $rhs.len(),
            "Slice length mismatch: {} != {}",
            $lhs.len(),
            $rhs.len()
        );
    };
}

/// Ensures that a condition is true.
#[macro_export]
macro_rules! ensure {
    ($condition:expr, $message:expr) => {
        if !$condition {
            panic!("{}", $message);
        }
    };
}

/// Prints only in debug builds.
#[macro_export]
macro_rules! debug_log {
    ($($arg:tt)*) => {
        #[cfg(debug_assertions)]
        {
            println!($($arg)*);
        }
    };
}

/// Measures the execution time of a block.
#[macro_export]
macro_rules! time_block {
    ($name:expr, $block:block) => {{
        let __timer = ::std::time::Instant::now();
        let __result = { $block };
        println!("[{}] elapsed: {:?}", $name, __timer.elapsed());
        __result
    }};
}
