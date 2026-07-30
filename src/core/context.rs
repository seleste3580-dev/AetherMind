//! ============================================================================
//! AetherMind Execution Context
//! ============================================================================
//!
//! The ExecutionContext owns all state required for executing
//! inference sessions.
//!
//! Every subsystem receives a mutable reference to the context.
//!
//! ============================================================================

use crate::{
    config::Config,
    core::{RuntimeState, RuntimeStatistics},
};

use std::sync::{Arc, Mutex};

/// Unique session identifier.
pub type SessionId = u64;

/// Global execution context.
///
/// This structure is intentionally lightweight and
/// thread-safe so it can be shared across runtime services.
#[derive(Debug)]
pub struct ExecutionContext {
    config: Config,
    session_id: SessionId,
    state: RuntimeState,
    statistics: Arc<Mutex<RuntimeStatistics>>,
}

impl ExecutionContext {
    /// Creates a new execution context.
    #[must_use]
    pub fn new(config: Config) -> Self {
        Self {
            config,
            session_id: 0,
            state: RuntimeState::Created,
            statistics: Arc::new(Mutex::new(RuntimeStatistics::default())),
        }
    }

    /// Returns the current runtime configuration.
    #[must_use]
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Returns the active session ID.
    #[must_use]
    pub fn session_id(&self) -> SessionId {
        self.session_id
    }

    /// Sets the active session ID.
    pub fn set_session_id(&mut self, id: SessionId) {
        self.session_id = id;
    }

    /// Returns the runtime state.
    #[must_use]
    pub fn state(&self) -> RuntimeState {
        self.state
    }

    /// Updates the runtime state.
    pub fn set_state(&mut self, state: RuntimeState) {
        self.state = state;
    }

    /// Returns shared runtime statistics.
    #[must_use]
    pub fn statistics(&self) -> Arc<Mutex<RuntimeStatistics>> {
        Arc::clone(&self.statistics)
    }

    /// Resets all runtime statistics.
    pub fn reset_statistics(&self) {
        let mut stats = self.statistics.lock().unwrap();
        *stats = RuntimeStatistics::default();
    }

    /// Increments the graph execution counter.
    pub fn increment_graphs(&self) {
        let mut stats = self.statistics.lock().unwrap();
        stats.graphs_executed += 1;
    }

    /// Increments the kernel execution counter.
    pub fn increment_kernels(&self) {
        let mut stats = self.statistics.lock().unwrap();
        stats.kernels_launched += 1;
    }

    /// Increments the tensor allocation counter.
    pub fn increment_allocations(&self) {
        let mut stats = self.statistics.lock().unwrap();
        stats.tensors_allocated += 1;
    }

    /// Increments the session counter.
    pub fn increment_sessions(&self) {
        let mut stats = self.statistics.lock().unwrap();
        stats.sessions_created += 1;
    }
}

impl Default for ExecutionContext {
    fn default() -> Self {
        Self::new(Config::default())
    }
}
