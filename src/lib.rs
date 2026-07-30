//! =============================================================================
//! AetherMind
//! =============================================================================
//!
//! AetherMind is a production-grade neural inference runtime written entirely
//! in Rust.
//!
//! The framework is designed for:
//!
//! • Embedded AI
//! • Robotics
//! • Edge Computing
//! • High Performance Computing
//! • Real-Time Inference
//! • CPU Inference
//! • Quantized Neural Networks
//! • Research
//!
//! -----------------------------------------------------------------------------
//! Design Goals
//! -----------------------------------------------------------------------------
//!
//! • Zero-cost abstractions
//! • Type safety
//! • Memory safety
//! • Modular architecture
//! • High performance
//! • Deterministic execution
//! • Extensible backend system
//! • Production-grade APIs
//!
//! =============================================================================

#![forbid(unsafe_code)]
#![warn(missing_docs, rust_2018_idioms, unreachable_pub)]
#![allow(clippy::module_name_repetitions)]

//=============================================================================
// Public Modules
//=============================================================================

pub mod config;
pub mod error;
pub mod prelude;
pub mod version;

pub mod backend;
pub mod compiler;
pub mod core;
pub mod graph;
pub mod io;
pub mod kernel;
pub mod logging;
pub mod math;
pub mod memory;
pub mod nn;
pub mod optimizer;
pub mod profiler;
pub mod quantization;
pub mod runtime;
pub mod scheduler;
pub mod serialization;
pub mod simd;
pub mod telemetry;
pub mod tensor;
pub mod utils;

//=============================================================================
// Public Re-exports
//=============================================================================

pub use config::{Backend, Config, ConfigBuilder, ExecutionMode, Precision};

pub use error::{AetherError, Result};

pub use version::{FRAMEWORK, PACKAGE, VERSION, VersionInfo};

//=============================================================================
// Framework Information
//=============================================================================

/// Returns the current framework version.
#[must_use]
pub fn version() -> &'static str {
    VERSION
}

/// Returns the framework name.
#[must_use]
pub fn framework() -> &'static str {
    FRAMEWORK
}
