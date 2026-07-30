//! ============================================================================
//! AetherMind Fixed-Point Arithmetic
//! ============================================================================
//
// Production-grade fixed-point arithmetic.
//
// Responsibilities:
//
// • Fixed-point representation
// • Integer arithmetic
// • Embedded inference
// • Deterministic computation
//
// Future:
//
// • Q7
// • Q15
// • Q31
// • Saturating arithmetic
// • SIMD acceleration
//
// ============================================================================

use core::ops::{Add, Div, Mul, Sub};

/// Generic fixed-point number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fixed<const FRACTIONAL_BITS: usize> {
    raw: i32,
}

impl<const FRACTIONAL_BITS: usize> Fixed<FRACTIONAL_BITS> {
    /// Creates from raw representation.
    pub const fn from_raw(raw: i32) -> Self {
        Self { raw }
    }

    /// Converts from integer.
    pub const fn from_i32(value: i32) -> Self {
        Self {
            raw: value << FRACTIONAL_BITS,
        }
    }

    /// Returns raw storage.
    pub const fn raw(&self) -> i32 {
        self.raw
    }

    /// Converts to integer.
    pub const fn to_i32(self) -> i32 {
        self.raw >> FRACTIONAL_BITS
    }

    /// Converts to f32.
    pub fn to_f32(self) -> f32 {
        self.raw as f32 / ((1u32 << FRACTIONAL_BITS) as f32)
    }

    /// Creates from f32.
    pub fn from_f32(value: f32) -> Self {
        Self {
            raw: (value * ((1u32 << FRACTIONAL_BITS) as f32)) as i32,
        }
    }
}

impl<const FRACTIONAL_BITS: usize> Add for Fixed<FRACTIONAL_BITS> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            raw: self.raw + rhs.raw,
        }
    }
}

impl<const FRACTIONAL_BITS: usize> Sub for Fixed<FRACTIONAL_BITS> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self {
            raw: self.raw - rhs.raw,
        }
    }
}

impl<const FRACTIONAL_BITS: usize> Mul for Fixed<FRACTIONAL_BITS> {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        let value = ((self.raw as i64 * rhs.raw as i64) >> FRACTIONAL_BITS) as i32;

        Self { raw: value }
    }
}

impl<const FRACTIONAL_BITS: usize> Div for Fixed<FRACTIONAL_BITS> {
    type Output = Self;

    fn div(self, rhs: Self) -> Self {
        let value = (((self.raw as i64) << FRACTIONAL_BITS) / rhs.raw as i64) as i32;

        Self { raw: value }
    }
}

/// Common aliases.
pub type Q7 = Fixed<7>;
pub type Q15 = Fixed<15>;
pub type Q31 = Fixed<31>;
