//! ============================================================================
//! AetherMind Scheduler Subsystem
//! ============================================================================
//
// Production-grade task scheduler.
//
// Responsibilities:
//
// • Job scheduling
// • Priority queues
// • Task dispatch
// • Execution coordination
//
// Future:
//
// • Work stealing
// • NUMA-aware scheduling
// • Distributed scheduling
// • Real-time scheduling
// • Dependency graphs
//
// ============================================================================

//=============================================================================
// Modules
//=============================================================================

pub mod job;
pub mod queue;

//=============================================================================
// Public Re-Exports
//=============================================================================

pub use job::*;
pub use queue::*;

//=============================================================================
// Metadata
//=============================================================================

/// Scheduler subsystem name.
pub const SCHEDULER_NAME: &str = "AetherMind Scheduler";

/// Scheduler subsystem version.
pub const SCHEDULER_VERSION: &str = env!("CARGO_PKG_VERSION");

//=============================================================================
// Scheduler State
//=============================================================================

/// Scheduler execution state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedulerState {
    Idle,

    Running,

    Paused,

    Stopped,
}

//=============================================================================
// Scheduler Trait
//=============================================================================

/// Common scheduler interface.
pub trait Scheduler {
    /// Starts the scheduler.
    fn start(&mut self);

    /// Stops the scheduler.
    fn stop(&mut self);

    /// Returns the scheduler state.
    fn state(&self) -> SchedulerState;

    /// Adds a job.
    fn submit(&mut self, job: Job);

    /// Executes the next available job.
    fn next_job(&mut self) -> Option<Job>;
}

//=============================================================================
// Default Scheduler
//=============================================================================

#[derive(Debug, Default)]
pub struct DefaultScheduler {
    state: SchedulerState,

    queue: JobQueue,
}

impl DefaultScheduler {
    /// Creates a scheduler.
    pub fn new() -> Self {
        Self {
            state: SchedulerState::Idle,

            queue: JobQueue::new(),
        }
    }
}

impl Scheduler for DefaultScheduler {
    fn start(&mut self) {
        self.state = SchedulerState::Running;
    }

    fn stop(&mut self) {
        self.state = SchedulerState::Stopped;
    }

    fn state(&self) -> SchedulerState {
        self.state
    }

    fn submit(&mut self, job: Job) {
        self.queue.push(job);
    }

    fn next_job(&mut self) -> Option<Job> {
        self.queue.pop()
    }
}
