//! ============================================================================
//! AetherMind Optimization Subsystem
//! ============================================================================
//
// Production-grade optimization algorithms.
//
// Responsibilities:
//
// • Parameter optimization
// • Learning rate management
// • Optimizer abstraction
// • Runtime optimizer dispatch
//
// Supported:
//
// • SGD
// • RMSProp
// • Adam
//
// Future:
//
// • AdamW
// • AdaGrad
// • AdaDelta
// • LAMB
// • Lion
// • Optimizer scheduling
//
// ============================================================================

//=============================================================================
// Modules
//=============================================================================

pub mod adam;
pub mod rmsprop;
pub mod sgd;

//=============================================================================
// Public Re-Exports
//=============================================================================

pub use adam::*;
pub use rmsprop::*;
pub use sgd::*;

//=============================================================================
// Metadata
//=============================================================================

/// Optimizer subsystem name.
pub const OPTIMIZER_NAME: &str = "AetherMind Optimizer";

/// Optimizer subsystem version.
pub const OPTIMIZER_VERSION: &str = env!("CARGO_PKG_VERSION");

//=============================================================================
// Optimizer Types
//=============================================================================

/// Supported optimizers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimizerType {
    SGD,

    RMSProp,

    Adam,
}

/// Optimizer execution state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimizerState {
    Ready,

    Running,

    Finished,

    Error,
}

//=============================================================================
// Optimizer Trait
//=============================================================================

use crate::{error::Result, math::Float};

/// Common interface implemented by every optimizer.
pub trait Optimizer<T: Float> {
    /// Optimizer name.
    fn name(&self) -> &'static str;

    /// Optimizer type.
    fn optimizer_type(&self) -> OptimizerType;

    /// Performs one optimization step.
    fn step(&mut self, parameters: &mut [T], gradients: &[T]) -> Result<()>;

    /// Resets internal optimizer state.
    fn reset(&mut self);
}

//=============================================================================
// Optimizer Registry
//=============================================================================

#[derive(Debug, Default)]
pub struct OptimizerRegistry {
    optimizers: Vec<OptimizerType>,
}

impl OptimizerRegistry {
    /// Creates a new registry.
    pub fn new() -> Self {
        Self {
            optimizers: Vec::new(),
        }
    }

    /// Registers an optimizer.
    pub fn register(&mut self, optimizer: OptimizerType) {
        if !self.optimizers.contains(&optimizer) {
            self.optimizers.push(optimizer);
        }
    }

    /// Returns all registered optimizers.
    pub fn registered(&self) -> &[OptimizerType] {
        &self.optimizers
    }

    /// Returns true if the optimizer exists.
    pub fn contains(&self, optimizer: OptimizerType) -> bool {
        self.optimizers.contains(&optimizer)
    }

    /// Returns the number of registered optimizers.
    pub fn len(&self) -> usize {
        self.optimizers.len()
    }

    /// Returns true if no optimizers are registered.
    pub fn is_empty(&self) -> bool {
        self.optimizers.is_empty()
    }

    /// Removes every registered optimizer.
    pub fn clear(&mut self) {
        self.optimizers.clear();
    }
}
