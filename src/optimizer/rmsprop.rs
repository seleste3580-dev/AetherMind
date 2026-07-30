//! ============================================================================
//! AetherMind RMSProp Optimizer
//! ============================================================================
//
// Production-grade RMSProp optimizer.
//
// Responsibilities:
//
// • Adaptive learning rates
// • Running average of squared gradients
// • Weight decay
// • Numerical stability
//
// Future:
//
// • Centered RMSProp
// • Gradient clipping
// • Mixed precision
// • Distributed optimization
//
// ============================================================================

use crate::{error::Result, math::Float};

/// RMSProp optimizer.
#[derive(Debug, Clone)]
pub struct RMSProp<T: Float> {
    learning_rate: T,

    alpha: T,

    epsilon: T,

    weight_decay: T,

    square_avg: Vec<T>,
}

impl<T: Float> RMSProp<T> {
    /// Creates a new RMSProp optimizer.
    pub fn new(learning_rate: T) -> Self {
        Self {
            learning_rate,

            alpha: T::from_f64(0.99),

            epsilon: T::from_f64(1e-8),

            weight_decay: T::ZERO,

            square_avg: Vec::new(),
        }
    }

    /// Performs one optimization step.
    pub fn step(&mut self, parameters: &mut [T], gradients: &[T]) -> Result<()> {
        if parameters.len() != gradients.len() {
            return Err(crate::error::Error::InvalidArgument(
                "parameter and gradient size mismatch".into(),
            ));
        }

        if self.square_avg.len() != parameters.len() {
            self.square_avg = vec![T::ZERO; parameters.len()];
        }

        for i in 0..parameters.len() {
            let grad = gradients[i] + self.weight_decay * parameters[i];

            self.square_avg[i] =
                self.alpha * self.square_avg[i] + (T::ONE - self.alpha) * grad * grad;

            let denom = self.square_avg[i].sqrt() + self.epsilon;

            parameters[i] = parameters[i] - self.learning_rate * grad / denom;
        }

        Ok(())
    }

    /// Sets alpha.
    pub fn alpha(mut self, alpha: T) -> Self {
        self.alpha = alpha;

        self
    }

    /// Sets epsilon.
    pub fn epsilon(mut self, epsilon: T) -> Self {
        self.epsilon = epsilon;

        self
    }

    /// Sets weight decay.
    pub fn weight_decay(mut self, decay: T) -> Self {
        self.weight_decay = decay;

        self
    }
}

impl<T: Float> Default for RMSProp<T> {
    fn default() -> Self {
        Self::new(T::from_f64(0.001))
    }
}
