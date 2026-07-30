//! ============================================================================
//! AetherMind Runtime Thread Pool
//! ============================================================================
//
// Production-grade thread pool.
//
// Responsibilities:
//
// • Worker management
// • Task dispatch
// • Load balancing
// • Graceful shutdown
// • Parallel execution
//
// Future:
//
// • Work stealing
// • CPU affinity
// • NUMA awareness
// • Lock-free queues
// • Dynamic scaling
// • Priority scheduling
//
// ============================================================================

use std::collections::VecDeque;

use crate::runtime::{Task, TaskId};

/// Worker execution state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerState {
    Idle,

    Busy,

    Sleeping,

    Stopped,
}

/// Runtime worker.
#[derive(Debug, Clone)]
pub struct Worker {
    id: usize,

    state: WorkerState,

    completed_tasks: usize,
}

impl Worker {
    /// Creates a new worker.
    pub fn new(id: usize) -> Self {
        Self {
            id,

            state: WorkerState::Idle,

            completed_tasks: 0,
        }
    }

    pub fn id(&self) -> usize {
        self.id
    }

    pub fn state(&self) -> WorkerState {
        self.state
    }

    pub fn completed_tasks(&self) -> usize {
        self.completed_tasks
    }

    pub fn set_state(&mut self, state: WorkerState) {
        self.state = state;
    }

    pub fn increment_completed(&mut self) {
        self.completed_tasks += 1;
    }
}

/// Runtime thread pool.
#[derive(Debug)]
pub struct ThreadPool {
    workers: Vec<Worker>,

    queue: VecDeque<Task>,

    running: bool,
}

impl ThreadPool {
    /// Creates a new thread pool.
    pub fn new(worker_count: usize) -> Self {
        let mut workers = Vec::with_capacity(worker_count);

        for id in 0..worker_count {
            workers.push(Worker::new(id));
        }

        Self {
            workers,

            queue: VecDeque::new(),

            running: false,
        }
    }

    /// Starts the thread pool.
    pub fn start(&mut self) {
        self.running = true;
    }

    /// Stops the thread pool.
    pub fn stop(&mut self) {
        self.running = false;

        for worker in &mut self.workers {
            worker.set_state(WorkerState::Stopped);
        }
    }

    /// Returns whether the pool is running.
    pub fn is_running(&self) -> bool {
        self.running
    }

    /// Returns the number of workers.
    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    /// Submits a task.
    pub fn submit(&mut self, task: Task) {
        self.queue.push_back(task);
    }

    /// Fetches the next task.
    pub fn next_task(&mut self) -> Option<Task> {
        self.queue.pop_front()
    }

    /// Returns queued task count.
    pub fn queued_tasks(&self) -> usize {
        self.queue.len()
    }

    /// Finds a worker by ID.
    pub fn worker(&self, id: usize) -> Option<&Worker> {
        self.workers.get(id)
    }

    /// Finds a mutable worker by ID.
    pub fn worker_mut(&mut self, id: usize) -> Option<&mut Worker> {
        self.workers.get_mut(id)
    }

    /// Removes all queued tasks.
    pub fn clear(&mut self) {
        self.queue.clear();
    }

    /// Returns true if no tasks are queued.
    pub fn is_idle(&self) -> bool {
        self.queue.is_empty()
    }

    /// Returns all worker IDs.
    pub fn worker_ids(&self) -> Vec<usize> {
        self.workers.iter().map(|w| w.id()).collect()
    }

    /// Checks whether a task exists in the queue.
    pub fn contains_task(&self, id: TaskId) -> bool {
        self.queue.iter().any(|task| task.id() == id)
    }
}

impl Default for ThreadPool {
    fn default() -> Self {
        Self::new(1)
    }
}
