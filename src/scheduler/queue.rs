//! ============================================================================
//! AetherMind Scheduler Queue
//! ============================================================================
//
// Production-grade priority job queue.
//
// Responsibilities:
//
// • Job storage
// • Priority scheduling
// • Queue management
// • Job dispatch
//
// Future:
//
// • Lock-free queue
// • Work stealing
// • Multi-producer/multi-consumer
// • Delayed jobs
//
// ============================================================================

use std::collections::BinaryHeap;

use crate::scheduler::Job;

/// Priority scheduler queue.
#[derive(Debug, Default)]
pub struct JobQueue {
    jobs: BinaryHeap<Job>,
}

impl JobQueue {
    /// Creates an empty queue.
    pub fn new() -> Self {
        Self {
            jobs: BinaryHeap::new(),
        }
    }

    /// Pushes a job into the queue.
    pub fn push(&mut self, job: Job) {
        self.jobs.push(job);
    }

    /// Pops the highest-priority job.
    pub fn pop(&mut self) -> Option<Job> {
        self.jobs.pop()
    }

    /// Returns a reference to the next job.
    pub fn peek(&self) -> Option<&Job> {
        self.jobs.peek()
    }

    /// Returns the number of queued jobs.
    pub fn len(&self) -> usize {
        self.jobs.len()
    }

    /// Returns true if the queue is empty.
    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    /// Removes all jobs.
    pub fn clear(&mut self) {
        self.jobs.clear();
    }

    /// Returns an iterator over the queued jobs.
    pub fn iter(&self) -> impl Iterator<Item = &Job> {
        self.jobs.iter()
    }
}
