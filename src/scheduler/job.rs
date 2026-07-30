//! ============================================================================
//! AetherMind Scheduler Job
//! ============================================================================
//
// Production-grade scheduler job.
//
// Responsibilities:
//
// • Job representation
// • Priority management
// • Job state tracking
// • Execution metadata
//
// Future:
//
// • Job dependencies
// • Cancellation
// • Timeouts
// • Resource requirements
//
// ============================================================================

use core::cmp::Ordering;

/// Job priority.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum JobPriority {
    Low,

    Normal,

    High,

    Critical,
}

/// Job execution state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobState {
    Pending,

    Running,

    Completed,

    Failed,

    Cancelled,
}

/// Scheduler job.
#[derive(Debug, Clone)]
pub struct Job {
    id: u64,

    name: String,

    priority: JobPriority,

    state: JobState,
}

impl Job {
    /// Creates a new job.
    pub fn new(id: u64, name: impl Into<String>, priority: JobPriority) -> Self {
        Self {
            id,

            name: name.into(),

            priority,

            state: JobState::Pending,
        }
    }

    /// Returns the job ID.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Returns the job name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the priority.
    pub fn priority(&self) -> JobPriority {
        self.priority
    }

    /// Returns the current state.
    pub fn state(&self) -> JobState {
        self.state
    }

    /// Updates the job state.
    pub fn set_state(&mut self, state: JobState) {
        self.state = state;
    }
}

impl PartialEq for Job {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for Job {}

impl PartialOrd for Job {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Job {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| self.id.cmp(&other.id))
    }
}
