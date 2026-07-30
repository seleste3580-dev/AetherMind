//! ============================================================================
//! AetherMind Core
//! ============================================================================
//!
//! This module defines the central execution architecture of AetherMind.
//!
//! Every subsystem of the framework communicates through the Core.
//!
//! Responsibilities
//! ----------------
//! • Runtime initialization
//! • Device discovery
//! • Execution context
//! • Backend registration
//! • Session management
//! • Graph execution
//! • Memory coordination
//! • Scheduler integration
//!
//! ============================================================================

//=============================================================================
// Submodules
//=============================================================================

pub mod context;
pub mod device;
pub mod engine;
pub mod executor;
pub mod runtime;
pub mod session;

//=============================================================================
// Public Re-exports
//=============================================================================

pub use context::ExecutionContext;
pub use device::{Device, DeviceType};
pub use engine::Engine;
pub use executor::Executor;
pub use runtime::Runtime;
pub use session::{Session, SessionBuilder};

/// Core version.
pub const CORE_VERSION: &str = "0.1.0";

/// Maximum supported tensor rank.
///
/// This value may be increased in future versions.
pub const MAX_TENSOR_RANK: usize = 32;

/// Maximum graph depth.
pub const MAX_GRAPH_DEPTH: usize = 65_536;

/// Runtime state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeState {
    Created,
    Initializing,
    Ready,
    Running,
    Paused,
    Stopped,
    Shutdown,
}

/// Global engine status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngineStatus {
    Offline,
    Idle,
    Busy,
    Error,
}

/// Execution statistics.
#[derive(Debug, Default, Clone)]
pub struct RuntimeStatistics {
    pub sessions_created: u64,
    pub graphs_executed: u64,
    pub tensors_allocated: u64,
    pub kernels_launched: u64,
    pub execution_time_ns: u128,
}

/// Trait implemented by every executable subsystem.
pub trait Executable {
    type Output;

    fn initialize(&mut self);

    fn execute(&mut self) -> Self::Output;

    fn shutdown(&mut self);
}

/// Trait for every runtime service.
pub trait Service {
    /// Service name.
    fn name(&self) -> &'static str;

    /// Initialize service.
    fn initialize(&mut self);

    /// Shutdown service.
    fn shutdown(&mut self);
}

/// Every backend implements this trait.
pub trait Backend {
    fn backend_name(&self) -> &'static str;

    fn initialize(&mut self);

    fn shutdown(&mut self);

    fn available(&self) -> bool;
}
