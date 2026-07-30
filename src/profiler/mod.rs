//! ============================================================================
//! AetherMind Profiler Subsystem
//! ============================================================================
//
// Production-grade profiling framework.
//
// Responsibilities:
//
// • High-resolution timing
// • Benchmark execution
// • Performance profiling
// • Runtime analysis
//
// Future:
//
// • Flame graphs
// • CPU profiling
// • Memory profiling
// • Hardware performance counters
// • Call graph generation
//
// ============================================================================

//=============================================================================
// Modules
//=============================================================================

pub mod benchmark;
pub mod timer;

//=============================================================================
// Public Re-Exports
//=============================================================================

pub use benchmark::*;
pub use timer::*;

//=============================================================================
// Metadata
//=============================================================================

/// Profiler subsystem name.
pub const PROFILER_NAME: &str = "AetherMind Profiler";

/// Profiler subsystem version.
pub const PROFILER_VERSION: &str = env!("CARGO_PKG_VERSION");

//=============================================================================
// Profiler State
//=============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfilerState {
    Idle,

    Running,

    Stopped,
}

//=============================================================================
// Profiler Trait
//=============================================================================

/// Common profiler interface.
pub trait Profiler {
    /// Starts profiling.
    fn start(&mut self);

    /// Stops profiling.
    fn stop(&mut self);

    /// Resets profiling state.
    fn reset(&mut self);

    /// Returns the profiler state.
    fn state(&self) -> ProfilerState;
}

//=============================================================================
// Default Profiler
//=============================================================================

#[derive(Debug)]
pub struct DefaultProfiler {
    state: ProfilerState,

    timer: Timer,
}

impl DefaultProfiler {
    /// Creates a new profiler.
    pub fn new() -> Self {
        Self {
            state: ProfilerState::Idle,

            timer: Timer::new(),
        }
    }

    /// Returns the elapsed profiling time.
    pub fn elapsed(&self) -> std::time::Duration {
        self.timer.elapsed()
    }
}

impl Default for DefaultProfiler {
    fn default() -> Self {
        Self::new()
    }
}

impl Profiler for DefaultProfiler {
    fn start(&mut self) {
        self.timer.restart();
        self.state = ProfilerState::Running;
    }

    fn stop(&mut self) {
        self.state = ProfilerState::Stopped;
    }

    fn reset(&mut self) {
        self.timer.restart();
        self.state = ProfilerState::Idle;
    }

    fn state(&self) -> ProfilerState {
        self.state
    }
}
