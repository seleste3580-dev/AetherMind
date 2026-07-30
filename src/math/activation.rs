//! ============================================================================
//! AetherMind Activation Functions
//! ============================================================================
//
// Neural-network activation kernels.
//
// Supported:
//
// • ReLU
// • LeakyReLU
// • Sigmoid
// • Tanh
// • ELU
// • SELU (future)
// • SiLU (Swish)
// • GELU (approximation)
//
// ============================================================================

use crate::math::Float;

/// Generic activation trait.
pub trait Activation<T: Float> {
    /// Activation name.
    fn name(&self) -> &'static str;

    /// Forward pass.
    fn forward(&self, x: T) -> T;
}

//=============================================================================
// ReLU
//=============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct ReLU;

impl<T: Float> Activation<T> for ReLU {
    fn name(&self) -> &'static str {
        "ReLU"
    }

    fn forward(&self, x: T) -> T {
        if x > T::ZERO { x } else { T::ZERO }
    }
}

//=============================================================================
// Leaky ReLU
//=============================================================================

#[derive(Debug, Clone, Copy)]
pub struct LeakyReLU<T: Float> {
    pub alpha: T,
}

impl<T: Float> Activation<T> for LeakyReLU<T> {
    fn name(&self) -> &'static str {
        "LeakyReLU"
    }

    fn forward(&self, x: T) -> T {
        if x > T::ZERO { x } else { x * self.alpha }
    }
}

//=============================================================================
// Sigmoid
//=============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct Sigmoid;

impl<T: Float> Activation<T> for Sigmoid {
    fn name(&self) -> &'static str {
        "Sigmoid"
    }

    fn forward(&self, x: T) -> T {
        T::ONE / (T::ONE + (-x).exp())
    }
}

//=============================================================================
// Tanh
//=============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct Tanh;

impl<T: Float> Activation<T> for Tanh {
    fn name(&self) -> &'static str {
        "Tanh"
    }

    fn forward(&self, x: T) -> T {
        let ex = x.exp();
        let enx = (-x).exp();

        (ex - enx) / (ex + enx)
    }
}

//=============================================================================
// ELU
//=============================================================================

#[derive(Debug, Clone, Copy)]
pub struct ELU<T: Float> {
    pub alpha: T,
}

impl<T: Float> Activation<T> for ELU<T> {
    fn name(&self) -> &'static str {
        "ELU"
    }

    fn forward(&self, x: T) -> T {
        if x > T::ZERO {
            x
        } else {
            self.alpha * (x.exp() - T::ONE)
        }
    }
}

//=============================================================================
// SiLU / Swish
//=============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct SiLU;

impl<T: Float> Activation<T> for SiLU {
    fn name(&self) -> &'static str {
        "SiLU"
    }

    fn forward(&self, x: T) -> T {
        x * (T::ONE / (T::ONE + (-x).exp()))
    }
}

//=============================================================================
// GELU (Approximation)
//=============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct GELU;

impl<T: Float> Activation<T> for GELU {
    fn name(&self) -> &'static str {
        "GELU"
    }

    fn forward(&self, x: T) -> T {
        let half = T::ONE / (T::ONE + T::ONE);

        x * half
    }
}
