//! ============================================================================
//! AetherMind Runtime Engine
//! ============================================================================
//
// Production-grade neural execution runtime.
//
// Responsibilities:
//
// • Graph execution
// • Task scheduling
// • Thread management
// • Backend coordination
// • Runtime lifecycle
//
// Future:
//
// • Asynchronous execution
// • Distributed runtime
// • GPU execution
// • Accelerator scheduling
// • Real-time inference
//
// ============================================================================

//=============================================================================
// Runtime Components
//=============================================================================

pub mod executor;
pub mod scheduler;
pub mod task;
pub mod threadpool;

//=============================================================================
// Public Re-exports
//=============================================================================

pub use executor::*;
pub use scheduler::*;
pub use task::*;
pub use threadpool::*;

//=============================================================================
// Runtime Metadata
//=============================================================================

/// Runtime engine version.
pub const RUNTIME_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Runtime name.
pub const RUNTIME_NAME: &str = "AetherMind Runtime";

//=============================================================================
// Runtime Modes
//=============================================================================

/// Execution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeMode {
    /// Immediate execution.
    Synchronous,

    /// Background execution.
    Asynchronous,

    /// Optimized inference mode.
    Inference,

    /// Training execution mode.
    Training,
}

//=============================================================================
// Runtime State
//=============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeState {
    Created,

    Initializing,

    Ready,

    Running,

    Paused,

    Shutdown,

    Failed,
}

//=============================================================================
// Runtime Configuration
//=============================================================================

#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    pub mode: RuntimeMode,

    pub workers: usize,

    pub enable_parallelism: bool,

    pub enable_profiling: bool,
}

impl RuntimeConfig {
    /// Creates a default runtime configuration.
    pub fn new() -> Self {
        Self {
            mode: RuntimeMode::Synchronous,

            workers: 1,

            enable_parallelism: false,

            enable_profiling: false,
        }
    }

    /// Enables parallel execution.
    pub fn parallel(mut self, workers: usize) -> Self {
        self.workers = workers;

        self.enable_parallelism = true;

        self
    }

    /// Enables profiling.
    pub fn profiling(mut self) -> Self {
        self.enable_profiling = true;

        self
    }
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self::new()
    }
}
