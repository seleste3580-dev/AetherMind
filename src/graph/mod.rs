//! ============================================================================
//! AetherMind Computational Graph Framework
//! ============================================================================
//
// Production-grade computational graph engine.
//
// This module provides:
//
// • Graph construction
// • Node management
// • Edge management
// • Graph optimization
// • Execution scheduling
//
// Future:
//
// • Automatic Differentiation
// • Static Graph Compiler
// • Dynamic Execution
// • Distributed Graphs
// • CUDA Graphs
// • Vulkan Graphs
// • Graph Serialization
//
// ============================================================================

//=============================================================================
// Modules
//=============================================================================

pub mod edge;
pub mod graph;
pub mod node;
pub mod optimizer;

//=============================================================================
// Public Re-Exports
//=============================================================================

pub use edge::*;
pub use graph::*;
pub use node::*;
pub use optimizer::*;

/// Graph subsystem version.
pub const GRAPH_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Graph engine name.
pub const GRAPH_ENGINE: &str = "AetherMind Graph";

/// Graph execution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    Eager,

    Lazy,

    Static,

    Dynamic,
}

/// Graph optimization stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimizationStage {
    None,

    Basic,

    Intermediate,

    Aggressive,
}

/// Graph execution backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphBackend {
    Native,

    Simd,

    Cuda,

    Vulkan,

    Metal,

    OpenCL,
}

/// Graph state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphState {
    Empty,

    Building,

    Optimized,

    Ready,

    Executing,

    Finished,

    Failed,
}
