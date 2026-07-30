//! ============================================================================
//! AetherMind Runtime
//! ============================================================================
//
// High-level runtime responsible for:
//
// • Engine lifecycle
// • Context management
// • Device initialization
// • Runtime startup
// • Runtime shutdown
//
// ============================================================================

use crate::{
    config::Config,
    core::{Engine, EngineStatus, ExecutionContext, RuntimeState},
    error::Result,
};

/// Primary runtime.
///
/// Applications typically create one Runtime and reuse it
/// throughout the application's lifetime.
pub struct Runtime {
    engine: Engine,
}

impl Runtime {
    /// Creates a runtime using the provided configuration.
    pub fn new(config: Config) -> Self {
        let context = ExecutionContext::new(config);
        let engine = Engine::new(context);

        Self { engine }
    }

    /// Starts the runtime.
    pub fn initialize(&mut self) -> Result<()> {
        self.engine
            .context_mut()
            .set_state(RuntimeState::Initializing);

        self.engine.initialize()?;

        self.engine.context_mut().set_state(RuntimeState::Ready);

        Ok(())
    }

    /// Begins execution.
    pub fn start(&mut self) {
        self.engine.context_mut().set_state(RuntimeState::Running);
    }

    /// Pause execution.
    pub fn pause(&mut self) {
        self.engine.context_mut().set_state(RuntimeState::Paused);
    }

    /// Resume execution.
    pub fn resume(&mut self) {
        self.engine.context_mut().set_state(RuntimeState::Running);
    }

    /// Stop execution.
    pub fn stop(&mut self) {
        self.engine.context_mut().set_state(RuntimeState::Stopped);
    }

    /// Shutdown runtime.
    pub fn shutdown(&mut self) -> Result<()> {
        self.engine.shutdown()?;

        self.engine.context_mut().set_state(RuntimeState::Shutdown);

        Ok(())
    }

    /// Returns the engine.
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// Returns a mutable engine reference.
    pub fn engine_mut(&mut self) -> &mut Engine {
        &mut self.engine
    }

    /// Returns runtime state.
    pub fn state(&self) -> RuntimeState {
        self.engine.context().state()
    }

    /// Returns engine status.
    pub fn status(&self) -> EngineStatus {
        self.engine.status()
    }

    /// Is runtime running?
    pub fn is_running(&self) -> bool {
        matches!(self.state(), RuntimeState::Running)
    }

    /// Is runtime ready?
    pub fn is_ready(&self) -> bool {
        matches!(self.state(), RuntimeState::Ready)
    }
}

impl Default for Runtime {
    fn default() -> Self {
        Self::new(Config::default())
    }
}
