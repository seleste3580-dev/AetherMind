//! ============================================================================
//! AetherMind Random Number Engine
//! ============================================================================
//
// Production-ready deterministic random number generator.
//
// Responsibilities
//
// • Deterministic seeds
// • Uniform distributions
// • Floating-point generation
// • Integer generation
// • Weight initialization
//
// Future
//
// • PCG64
// • ChaCha20
// • Hardware RNG
// • Secure entropy
// • Normal distribution
// • Xavier initialization
// • He initialization
//
// ============================================================================

use crate::math::Float;

/// Deterministic pseudo-random number generator.
///
/// Current implementation uses xorshift64.
/// Future versions may support multiple algorithms.
#[derive(Debug, Clone)]
pub struct Random {
    state: u64,
}

impl Random {
    /// Creates a new generator.
    pub fn new(seed: u64) -> Self {
        let seed = if seed == 0 { 0x4d595df4d0f33173 } else { seed };

        Self { state: seed }
    }

    /// Returns current seed.
    pub fn state(&self) -> u64 {
        self.state
    }

    /// Generates a random u64.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;

        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;

        self.state = x;

        x
    }

    /// Generates a random usize.
    #[inline]
    pub fn next_usize(&mut self) -> usize {
        self.next_u64() as usize
    }

    /// Generates a random boolean.
    #[inline]
    pub fn next_bool(&mut self) -> bool {
        self.next_u64() & 1 == 1
    }

    /// Generates a random value in [0, max).
    pub fn gen_range(&mut self, max: usize) -> usize {
        if max == 0 {
            return 0;
        }

        self.next_usize() % max
    }
}

/// Floating-point random generation.
pub trait RandomFloat<T: Float> {
    /// Uniform value in [0,1].
    fn next_unit(&mut self) -> T;
}

impl RandomFloat<f32> for Random {
    fn next_unit(&mut self) -> f32 {
        let value = self.next_u64();

        (value as f32) / (u64::MAX as f32)
    }
}

impl RandomFloat<f64> for Random {
    fn next_unit(&mut self) -> f64 {
        let value = self.next_u64();

        (value as f64) / (u64::MAX as f64)
    }
}
