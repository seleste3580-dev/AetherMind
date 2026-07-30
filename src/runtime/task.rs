//! ============================================================================
//! AetherMind Runtime Task
//! ============================================================================
//
// Runtime task abstraction.
//
// Responsibilities:
//
// • Graph operation execution
// • Dependency tracking
// • Scheduling metadata
// • Priority management
// • Execution state
//
// Future:
//
// • Work stealing
// • Task migration
// • Distributed scheduling
// • GPU task dispatch
// • NUMA awareness
//
// ============================================================================

use crate::graph::NodeId;

/// Runtime task identifier.
pub type TaskId = u64;

/// Execution priority.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    Low,

    Normal,

    High,

    Critical,
}

/// Runtime task state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskState {
    Pending,

    Ready,

    Running,

    Completed,

    Cancelled,

    Failed,
}

/// Runtime task.
#[derive(Debug, Clone)]
pub struct Task {
    id: TaskId,

    node: NodeId,

    priority: Priority,

    dependencies: Vec<TaskId>,

    state: TaskState,
}

impl Task {
    /// Creates a new task.
    pub fn new(id: TaskId, node: NodeId) -> Self {
        Self {
            id,

            node,

            priority: Priority::Normal,

            dependencies: Vec::new(),

            state: TaskState::Pending,
        }
    }

    /// Returns task ID.
    pub fn id(&self) -> TaskId {
        self.id
    }

    /// Returns associated graph node.
    pub fn node(&self) -> NodeId {
        self.node
    }

    /// Returns priority.
    pub fn priority(&self) -> Priority {
        self.priority
    }

    /// Sets priority.
    pub fn set_priority(&mut self, priority: Priority) {
        self.priority = priority;
    }

    /// Returns execution state.
    pub fn state(&self) -> TaskState {
        self.state
    }

    /// Sets execution state.
    pub fn set_state(&mut self, state: TaskState) {
        self.state = state;
    }

    /// Adds a dependency.
    pub fn add_dependency(&mut self, task: TaskId) {
        self.dependencies.push(task);
    }

    /// Returns task dependencies.
    pub fn dependencies(&self) -> &[TaskId] {
        &self.dependencies
    }

    /// Returns true if dependencies exist.
    pub fn has_dependencies(&self) -> bool {
        !self.dependencies.is_empty()
    }

    /// Returns true if task is ready.
    pub fn is_ready(&self) -> bool {
        matches!(self.state, TaskState::Ready)
    }

    /// Returns true if task has completed.
    pub fn is_completed(&self) -> bool {
        matches!(self.state, TaskState::Completed)
    }
}
