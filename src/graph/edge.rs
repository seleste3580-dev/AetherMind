//! ============================================================================
//! AetherMind Computational Graph Edge
//! ============================================================================
//
// Graph edges represent directed connections between graph nodes.
//
// Responsibilities:
//
// • Tensor flow
// • Dependency tracking
// • Execution ordering
// • Gradient propagation
//
// Future:
//
// • Tensor alias analysis
// • Memory reuse
// • Pipeline execution
// • Distributed graphs
// • Graph partitioning
//
// ============================================================================

use crate::graph::node::NodeId;

/// Unique identifier for graph edges.
pub type EdgeId = u64;

/// Type of graph edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeType {
    Data,

    Control,

    Gradient,
}

/// Computational graph edge.
#[derive(Debug, Clone)]
pub struct Edge {
    id: EdgeId,

    source: NodeId,

    destination: NodeId,

    edge_type: EdgeType,

    enabled: bool,
}

impl Edge {
    /// Creates a new graph edge.
    pub fn new(id: EdgeId, source: NodeId, destination: NodeId, edge_type: EdgeType) -> Self {
        Self {
            id,

            source,

            destination,

            edge_type,

            enabled: true,
        }
    }

    /// Returns the edge identifier.
    pub fn id(&self) -> EdgeId {
        self.id
    }

    /// Returns the source node.
    pub fn source(&self) -> NodeId {
        self.source
    }

    /// Returns the destination node.
    pub fn destination(&self) -> NodeId {
        self.destination
    }

    /// Returns the edge type.
    pub fn edge_type(&self) -> EdgeType {
        self.edge_type
    }

    /// Returns whether the edge is enabled.
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Enables the edge.
    pub fn enable(&mut self) {
        self.enabled = true;
    }

    /// Disables the edge.
    pub fn disable(&mut self) {
        self.enabled = false;
    }

    /// Returns true if this is a data edge.
    pub fn is_data(&self) -> bool {
        matches!(self.edge_type, EdgeType::Data)
    }

    /// Returns true if this is a control edge.
    pub fn is_control(&self) -> bool {
        matches!(self.edge_type, EdgeType::Control)
    }

    /// Returns true if this is a gradient edge.
    pub fn is_gradient(&self) -> bool {
        matches!(self.edge_type, EdgeType::Gradient)
    }
}
