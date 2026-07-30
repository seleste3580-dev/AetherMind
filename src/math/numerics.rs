//! ============================================================================
//! AetherMind Numeric Traits
//! ============================================================================
//
// Numeric trait hierarchy used throughout the mathematical engine.
//
// Responsibilities
//
// • Generic arithmetic
// • Floating-point abstraction
// • Integer abstraction
// • Mathematical constants
// • Future SIMD compatibility
//
// ============================================================================

use std::ops::{Add, Div, Mul, Neg, Rem, Sub};

/// Base numeric trait.
///
/// Every numeric type used by AetherMind must implement this trait.
pub trait Numeric:
    Copy
    + Clone
    + Default
    + PartialEq
    + PartialOrd
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
{
    /// Additive identity.
    const ZERO: Self;

    /// Multiplicative identity.
    const ONE: Self;
}

/// Floating-point types.
pub trait Float: Numeric + Neg<Output = Self> {
    fn sqrt(self) -> Self;
    fn abs(self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn tan(self) -> Self;
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    fn round(self) -> Self;
}

/// Integer types.
pub trait Integer: Numeric + Rem<Output = Self> {}

//=============================================================================
// Integer Implementations
//=============================================================================

macro_rules! impl_integer {

    ($($t:ty),+) => {

        $(
            impl Numeric for $t {

                const ZERO: Self = 0;
                const ONE: Self = 1;
            }

            impl Integer for $t {}
        )+
    };
}

impl_integer!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

//=============================================================================
// Floating-point Implementations
//=============================================================================

macro_rules! impl_float {
    ($t:ty) => {
        impl Numeric for $t {
            const ZERO: Self = 0.0;

            const ONE: Self = 1.0;
        }

        impl Float for $t {
            #[inline]
            fn sqrt(self) -> Self {
                self.sqrt()
            }

            #[inline]
            fn abs(self) -> Self {
                self.abs()
            }

            #[inline]
            fn exp(self) -> Self {
                self.exp()
            }

            #[inline]
            fn ln(self) -> Self {
                self.ln()
            }

            #[inline]
            fn sin(self) -> Self {
                self.sin()
            }

            #[inline]
            fn cos(self) -> Self {
                self.cos()
            }

            #[inline]
            fn tan(self) -> Self {
                self.tan()
            }

            #[inline]
            fn floor(self) -> Self {
                self.floor()
            }

            #[inline]
            fn ceil(self) -> Self {
                self.ceil()
            }

            #[inline]
            fn round(self) -> Self {
                self.round()
            }
        }
    };
}

impl_float!(f32);
impl_float!(f64);
