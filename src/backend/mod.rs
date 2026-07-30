//! ============================================================================
//! AetherMind Backend Subsystem
//! ============================================================================
//
// Production-grade hardware abstraction layer.
//
// Responsibilities:
//
// • Backend selection
// • Device management
// • Execution dispatch
// • Hardware abstraction
//
// Supported:
//
// • Native CPU
// • GPU
// • Embedded
//
// Future:
//
// • Multi-device execution
// • Distributed execution
// • TPU support
// • FPGA support
// • NPU support
//
// ============================================================================

//=============================================================================
// Modules
//=============================================================================

pub mod cpu;
pub mod embedded;
pub mod gpu;

//=============================================================================
// Public Re-Exports
//=============================================================================

pub use cpu::*;
pub use embedded::*;
pub use gpu::*;

//=============================================================================
// Metadata
//=============================================================================

/// Backend subsystem version.
pub const BACKEND_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Backend subsystem name.
pub const BACKEND_NAME: &str = "AetherMind Backend";

//=============================================================================
// Backend Types
//=============================================================================

/// Supported execution backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendType {
    Cpu,

    Gpu,

    Embedded,
}

/// Backend execution state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendState {
    Uninitialized,

    Ready,

    Running,

    Stopped,

    Error,
}

//=============================================================================
// Backend Trait
//=============================================================================

use crate::error::Result;

/// Common interface implemented by every execution backend.
pub trait Backend {
    /// Backend name.
    fn name(&self) -> &'static str;

    /// Backend type.
    fn backend_type(&self) -> BackendType;

    /// Initializes the backend.
    fn initialize(&mut self) -> Result<()>;

    /// Executes queued work.
    fn execute(&mut self) -> Result<()>;

    /// Shuts down the backend.
    fn shutdown(&mut self);

    /// Returns whether the backend is initialized.
    fn is_initialized(&self) -> bool;
}

//=============================================================================
// Backend Manager
//=============================================================================

#[derive(Debug)]
pub struct BackendManager {
    active: BackendType,
}

impl BackendManager {
    /// Creates a new backend manager.
    pub fn new() -> Self {
        Self {
            active: BackendType::Cpu,
        }
    }

    /// Selects the active backend.
    pub fn set_backend(&mut self, backend: BackendType) {
        self.active = backend;
    }

    /// Returns the active backend.
    pub fn backend(&self) -> BackendType {
        self.active
    }
}

impl Default for BackendManager {
    fn default() -> Self {
        Self::new()
    }
}
