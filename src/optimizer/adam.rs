//! ============================================================================
//! AetherMind Adam Optimizer
//! ============================================================================
//
// Production-grade Adam optimizer.
//
// Responsibilities:
//
// • Adaptive learning rates
// • First moment estimation
// • Second moment estimation
// • Bias correction
// • Weight decay
//
// Future:
//
// • AdamW
// • AMSGrad
// • Mixed precision
// • Gradient clipping
// • Distributed optimization
//
// ============================================================================

use crate::{error::Result, math::Float};

/// Adam optimizer.
#[derive(Debug, Clone)]
pub struct Adam<T: Float> {
    learning_rate: T,

    beta1: T,

    beta2: T,

    epsilon: T,

    weight_decay: T,

    timestep: usize,

    first_moment: Vec<T>,

    second_moment: Vec<T>,
}

impl<T: Float> Adam<T> {
    /// Creates a new Adam optimizer.
    pub fn new(learning_rate: T) -> Self {
        Self {
            learning_rate,

            beta1: T::from_f64(0.9),

            beta2: T::from_f64(0.999),

            epsilon: T::from_f64(1e-8),

            weight_decay: T::ZERO,

            timestep: 0,

            first_moment: Vec::new(),

            second_moment: Vec::new(),
        }
    }

    /// Performs one optimization step.
    pub fn step(&mut self, parameters: &mut [T], gradients: &[T]) -> Result<()> {
        if parameters.len() != gradients.len() {
            return Err(crate::error::Error::InvalidArgument(
                "parameter and gradient size mismatch".into(),
            ));
        }

        if self.first_moment.len() != parameters.len() {
            self.first_moment = vec![T::ZERO; parameters.len()];

            self.second_moment = vec![T::ZERO; parameters.len()];
        }

        self.timestep += 1;

        let t = self.timestep as f64;

        let beta1_correction = T::ONE - self.beta1.powf(t);

        let beta2_correction = T::ONE - self.beta2.powf(t);

        for i in 0..parameters.len() {
            let gradient = gradients[i] + self.weight_decay * parameters[i];

            self.first_moment[i] =
                self.beta1 * self.first_moment[i] + (T::ONE - self.beta1) * gradient;

            self.second_moment[i] =
                self.beta2 * self.second_moment[i] + (T::ONE - self.beta2) * gradient * gradient;

            let m_hat = self.first_moment[i] / beta1_correction;

            let v_hat = self.second_moment[i] / beta2_correction;

            parameters[i] =
                parameters[i] - self.learning_rate * m_hat / (v_hat.sqrt() + self.epsilon);
        }

        Ok(())
    }

    /// Sets beta1.
    pub fn beta1(mut self, beta1: T) -> Self {
        self.beta1 = beta1;

        self
    }

    /// Sets beta2.
    pub fn beta2(mut self, beta2: T) -> Self {
        self.beta2 = beta2;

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

    /// Returns the current optimization step.
    pub fn timestep(&self) -> usize {
        self.timestep
    }
}

impl<T: Float> Default for Adam<T> {
    fn default() -> Self {
        Self::new(T::from_f64(0.001))
    }
}
