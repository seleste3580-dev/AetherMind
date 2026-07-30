//! ============================================================================
//! AetherMind Computational Graph Node
//! ============================================================================
//
// Graph nodes represent operations, tensors and constants inside the
// computational graph.
//
// Future:
//
// • Automatic Differentiation
// • Operator Fusion
// • Static Graph
// • Dynamic Graph
// • JIT Compilation
// • CUDA Graphs
// • Vulkan Graphs
//
// ============================================================================

use crate::tensor::{Tensor, TensorElement};

/// Unique identifier for graph nodes.
pub type NodeId = u64;

/// Node execution state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeState {
    Created,

    Ready,

    Running,

    Completed,

    Failed,
}

/// Operation performed by a graph node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Operation {
    Input,

    Constant,

    Variable,

    Add,

    Subtract,

    Multiply,

    Divide,

    MatrixMultiply,

    Convolution,

    Activation,

    Reduction,

    Custom(String),
}

/// Graph node.
#[derive(Debug, Clone)]
pub struct Node<T: TensorElement> {
    id: NodeId,

    name: String,

    operation: Operation,

    inputs: Vec<NodeId>,

    outputs: Vec<NodeId>,

    tensor: Option<Tensor<T>>,

    state: NodeState,
}

impl<T: TensorElement> Node<T> {
    /// Creates a new graph node.
    pub fn new(id: NodeId, name: impl Into<String>, operation: Operation) -> Self {
        Self {
            id,

            name: name.into(),

            operation,

            inputs: Vec::new(),

            outputs: Vec::new(),

            tensor: None,

            state: NodeState::Created,
        }
    }

    pub fn id(&self) -> NodeId {
        self.id
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn operation(&self) -> &Operation {
        &self.operation
    }

    pub fn state(&self) -> NodeState {
        self.state
    }

    pub fn set_state(&mut self, state: NodeState) {
        self.state = state;
    }

    pub fn inputs(&self) -> &[NodeId] {
        &self.inputs
    }

    pub fn outputs(&self) -> &[NodeId] {
        &self.outputs
    }

    pub fn add_input(&mut self, node: NodeId) {
        self.inputs.push(node);
    }

    pub fn add_output(&mut self, node: NodeId) {
        self.outputs.push(node);
    }

    pub fn tensor(&self) -> Option<&Tensor<T>> {
        self.tensor.as_ref()
    }

    pub fn set_tensor(&mut self, tensor: Tensor<T>) {
        self.tensor = Some(tensor);
    }

    pub fn clear_tensor(&mut self) {
        self.tensor = None;
    }
}
