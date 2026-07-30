//! ============================================================================
//! AetherMind Session
//! ============================================================================
//
// A Session represents a single execution environment.
//
// Future responsibilities:
//
// • Model ownership
// • Tensor lifetime management
// • Graph execution
// • Memory arenas
// • Profiling
// • Session statistics
//
// ============================================================================

use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use crate::{
    config::Config,
    core::{ExecutionContext, RuntimeState},
};

/// Global session counter.
static SESSION_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Session identifier.
pub type SessionId = u64;

/// Builder for Session.
#[derive(Debug)]
pub struct SessionBuilder {
    config: Config,
}

impl SessionBuilder {
    /// Creates a new builder.
    pub fn new() -> Self {
        Self {
            config: Config::default(),
        }
    }

    /// Override the runtime configuration.
    pub fn config(mut self, config: Config) -> Self {
        self.config = config;
        self
    }

    /// Build a new session.
    pub fn build(self) -> Session {
        Session::new(self.config)
    }
}

impl Default for SessionBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Runtime session.
#[derive(Debug)]
pub struct Session {
    id: SessionId,
    created_at: Instant,
    context: ExecutionContext,
    active: bool,
    ref_count: Arc<AtomicU64>,
}

impl Session {
    /// Creates a new session.
    pub fn new(config: Config) -> Self {
        let id = SESSION_COUNTER.fetch_add(1, Ordering::SeqCst);

        let mut context = ExecutionContext::new(config);
        context.set_session_id(id);

        Self {
            id,
            created_at: Instant::now(),
            context,
            active: false,
            ref_count: Arc::new(AtomicU64::new(1)),
        }
    }

    /// Session identifier.
    pub fn id(&self) -> SessionId {
        self.id
    }

    /// Returns the execution context.
    pub fn context(&self) -> &ExecutionContext {
        &self.context
    }

    /// Returns a mutable execution context.
    pub fn context_mut(&mut self) -> &mut ExecutionContext {
        &mut self.context
    }

    /// Activate the session.
    pub fn activate(&mut self) {
        self.active = true;
        self.context.set_state(RuntimeState::Running);
    }

    /// Deactivate the session.
    pub fn deactivate(&mut self) {
        self.active = false;
        self.context.set_state(RuntimeState::Stopped);
    }

    /// Returns true if active.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Session uptime.
    pub fn uptime(&self) -> std::time::Duration {
        self.created_at.elapsed()
    }

    /// Increase reference count.
    pub fn retain(&self) {
        self.ref_count.fetch_add(1, Ordering::SeqCst);
    }

    /// Decrease reference count.
    pub fn release(&self) {
        self.ref_count.fetch_sub(1, Ordering::SeqCst);
    }

    /// Current reference count.
    pub fn references(&self) -> u64 {
        self.ref_count.load(Ordering::SeqCst)
    }
}
