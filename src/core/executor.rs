//! ============================================================================
//! AetherMind Executor
//! ============================================================================
//
// The Executor schedules and executes workloads submitted to the
// AetherMind runtime.
//
// Future capabilities:
//
// • Dependency scheduling
// • Kernel dispatch
// • Parallel execution
// • Work stealing
// • Graph execution
// • Profiling hooks
//
// ============================================================================

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};

use crate::{
    core::{Executable, ExecutionContext},
    error::Result,
};

/// Execution priority.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    Low,
    Normal,
    High,
    Critical,
}

/// A single executable task.
pub struct Task {
    id: u64,

    priority: Priority,

    job: Box<dyn Executable<Output = Result<()>> + Send>,
}

impl Task {
    pub fn new(
        id: u64,
        priority: Priority,
        job: Box<dyn Executable<Output = Result<()>> + Send>,
    ) -> Self {
        Self { id, priority, job }
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn priority(&self) -> Priority {
        self.priority
    }
}

/// Production Executor.
pub struct Executor {
    queue: Arc<Mutex<VecDeque<Task>>>,

    completed: u64,

    failed: u64,
}

impl Executor {
    /// Creates a new executor.
    pub fn new() -> Self {
        Self {
            queue: Arc::new(Mutex::new(VecDeque::new())),

            completed: 0,

            failed: 0,
        }
    }

    /// Submit a task.
    pub fn submit(&self, task: Task) {
        self.queue.lock().unwrap().push_back(task);
    }

    /// Number of queued tasks.
    pub fn len(&self) -> usize {
        self.queue.lock().unwrap().len()
    }

    /// Queue empty?
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Execute one task.
    pub fn execute_next(&mut self, _context: &mut ExecutionContext) -> Result<()> {
        let mut queue = self.queue.lock().unwrap();

        if let Some(mut task) = queue.pop_front() {
            task.job.initialize();

            match task.job.execute() {
                Ok(_) => {
                    self.completed += 1;
                }

                Err(e) => {
                    self.failed += 1;

                    return Err(e);
                }
            }

            task.job.shutdown();
        }

        Ok(())
    }

    /// Execute until queue is empty.
    pub fn execute_all(&mut self, context: &mut ExecutionContext) -> Result<()> {
        while !self.is_empty() {
            self.execute_next(context)?;
        }

        Ok(())
    }

    pub fn completed(&self) -> u64 {
        self.completed
    }

    pub fn failed(&self) -> u64 {
        self.failed
    }
}

impl Default for Executor {
    fn default() -> Self {
        Self::new()
    }
}
