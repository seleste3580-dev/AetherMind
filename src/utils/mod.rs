//! ============================================================================
//! AetherMind Utility Subsystem
//! ============================================================================
//
// Production-grade utility layer.
//
// Responsibilities:
//
// • Shared helper functions
// • Reusable macros
// • Common utilities
// • Cross-module support
//
// Future:
//
// • Filesystem utilities
// • String utilities
// • Random number utilities
// • Memory utilities
//
// ============================================================================

//=============================================================================
// Modules
//=============================================================================

pub mod helpers;
pub mod macros;

//=============================================================================
// Public Re-Exports
//=============================================================================

pub use helpers::*;

// The macros in macros.rs are exported crate-wide using #[macro_export],
// so they do not need to be re-exported here.

//=============================================================================
// Metadata
//=============================================================================

/// Utility subsystem name.
pub const UTILS_NAME: &str = "AetherMind Utilities";

/// Utility subsystem version.
pub const UTILS_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Returns the subsystem version.
#[inline]
pub fn version() -> &'static str {
    UTILS_VERSION
}
