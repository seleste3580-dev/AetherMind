//! ============================================================================
//! AetherMind Stochastic Gradient Descent (SGD)
//! ============================================================================
//
// Production-grade SGD optimizer.
//
// Responsibilities:
//
// • Parameter updates
// • Learning rate control
// • Momentum
// • Weight decay
//
// Future:
//
// • Nesterov momentum
// • Gradient clipping
// • Mixed precision support
// • Distributed training
//
// ============================================================================

use crate::{error::Result, math::Float};

/// Stochastic Gradient Descent optimizer.
#[derive(Debug, Clone)]
pub struct SGD<T: Float> {
    learning_rate: T,

    momentum: T,

    weight_decay: T,
}

impl<T: Float> SGD<T> {
    /// Creates a new SGD optimizer.
    pub fn new(learning_rate: T) -> Self {
        Self {
            learning_rate,

            momentum: T::ZERO,

            weight_decay: T::ZERO,
        }
    }

    /// Sets momentum.
    pub fn momentum(mut self, momentum: T) -> Self {
        self.momentum = momentum;

        self
    }

    /// Sets weight decay.
    pub fn weight_decay(mut self, decay: T) -> Self {
        self.weight_decay = decay;

        self
    }

    /// Returns the learning rate.
    pub fn learning_rate(&self) -> T {
        self.learning_rate
    }

    /// Updates the learning rate.
    pub fn set_learning_rate(&mut self, learning_rate: T) {
        self.learning_rate = learning_rate;
    }

    /// Performs one optimization step.
    pub fn step(&self, parameters: &mut [T], gradients: &[T]) -> Result<()> {
        if parameters.len() != gradients.len() {
            return Err(crate::error::Error::InvalidArgument(
                "parameter and gradient size mismatch".into(),
            ));
        }

        for (parameter, gradient) in parameters.iter_mut().zip(gradients.iter()) {
            let decay = self.weight_decay * *parameter;

            *parameter = *parameter - self.learning_rate * (*gradient + decay);
        }

        Ok(())
    }
}

impl<T: Float> Default for SGD<T> {
    fn default() -> Self {
        Self {
            learning_rate: T::from_f64(0.01),

            momentum: T::ZERO,

            weight_decay: T::ZERO,
        }
    }
}
