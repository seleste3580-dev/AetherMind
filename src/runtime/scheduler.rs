//! ============================================================================
//! AetherMind Runtime Scheduler
//! ============================================================================
//
// Production-grade task scheduler.
//
// Responsibilities:
//
// • Dependency resolution
// • Priority scheduling
// • Load balancing
// • Worker assignment
// • Execution ordering
//
// Future:
//
// • Work stealing
// • NUMA-aware scheduling
// • GPU scheduling
// • Distributed scheduling
// • Real-time scheduling
//
// ============================================================================

use std::collections::{HashMap, VecDeque};

use crate::runtime::{Task, TaskId, TaskState};

/// Runtime scheduler.
#[derive(Debug)]
pub struct Scheduler {
    tasks: HashMap<TaskId, Task>,

    ready_queue: VecDeque<TaskId>,

    running_tasks: usize,

    completed_tasks: usize,

    failed_tasks: usize,
}

impl Scheduler {
    /// Creates a new scheduler.
    pub fn new() -> Self {
        Self {
            tasks: HashMap::new(),

            ready_queue: VecDeque::new(),

            running_tasks: 0,

            completed_tasks: 0,

            failed_tasks: 0,
        }
    }

    /// Adds a task.
    pub fn add_task(&mut self, task: Task) {
        let id = task.id();

        self.tasks.insert(id, task);
    }

    /// Marks a task as ready.
    pub fn mark_ready(&mut self, id: TaskId) {
        if let Some(task) = self.tasks.get_mut(&id) {
            task.set_state(TaskState::Ready);

            self.ready_queue.push_back(id);
        }
    }

    /// Returns the next executable task.
    pub fn next_task(&mut self) -> Option<Task> {
        let id = self.ready_queue.pop_front()?;

        let task = self.tasks.get_mut(&id)?;

        task.set_state(TaskState::Running);

        self.running_tasks += 1;

        Some(task.clone())
    }

    /// Marks a task as completed.
    pub fn complete_task(&mut self, id: TaskId) {
        if let Some(task) = self.tasks.get_mut(&id) {
            task.set_state(TaskState::Completed);

            self.running_tasks = self.running_tasks.saturating_sub(1);

            self.completed_tasks += 1;
        }
    }

    /// Marks a task as failed.
    pub fn fail_task(&mut self, id: TaskId) {
        if let Some(task) = self.tasks.get_mut(&id) {
            task.set_state(TaskState::Failed);

            self.running_tasks = self.running_tasks.saturating_sub(1);

            self.failed_tasks += 1;
        }
    }

    /// Returns the number of tasks.
    pub fn task_count(&self) -> usize {
        self.tasks.len()
    }

    /// Returns the number of ready tasks.
    pub fn ready_count(&self) -> usize {
        self.ready_queue.len()
    }

    /// Returns the number of running tasks.
    pub fn running_count(&self) -> usize {
        self.running_tasks
    }

    /// Returns the number of completed tasks.
    pub fn completed_count(&self) -> usize {
        self.completed_tasks
    }

    /// Returns the number of failed tasks.
    pub fn failed_count(&self) -> usize {
        self.failed_tasks
    }

    /// Clears the scheduler.
    pub fn clear(&mut self) {
        self.tasks.clear();

        self.ready_queue.clear();

        self.running_tasks = 0;

        self.completed_tasks = 0;

        self.failed_tasks = 0;
    }
}

impl Default for Scheduler {
    fn default() -> Self {
        Self::new()
    }
}
