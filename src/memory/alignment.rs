//! ============================================================================
//! AetherMind Memory Alignment
//! ============================================================================
//
// Memory alignment utilities.
//
// Responsibilities:
//
// • Address alignment
// • Alignment validation
// • Power-of-two checking
// • Page alignment
//
// Future:
//
// • Huge page alignment
// • Cache-line alignment
// • SIMD alignment
// • GPU alignment
//
// ============================================================================

/// Common alignment constants.
pub const ALIGN_8: usize = 8;
pub const ALIGN_16: usize = 16;
pub const ALIGN_32: usize = 32;
pub const ALIGN_64: usize = 64;
pub const PAGE_SIZE: usize = 4096;
pub const CACHE_LINE_SIZE: usize = 64;

/// Returns true if an alignment is a power of two.
pub fn is_power_of_two(alignment: usize) -> bool {
    alignment != 0 && (alignment & (alignment - 1)) == 0
}

/// Returns true if a value is correctly aligned.
pub fn is_aligned(value: usize, alignment: usize) -> bool {
    if !is_power_of_two(alignment) {
        return false;
    }

    (value & (alignment - 1)) == 0
}

/// Aligns a value upwards.
pub fn align_up(value: usize, alignment: usize) -> usize {
    debug_assert!(is_power_of_two(alignment));

    (value + alignment - 1) & !(alignment - 1)
}

/// Aligns a value downwards.
pub fn align_down(value: usize, alignment: usize) -> usize {
    debug_assert!(is_power_of_two(alignment));

    value & !(alignment - 1)
}

/// Aligns a value to the nearest page boundary.
pub fn align_page(value: usize) -> usize {
    align_up(value, PAGE_SIZE)
}

/// Returns padding required for alignment.
pub fn padding(value: usize, alignment: usize) -> usize {
    align_up(value, alignment) - value
}

/// Alignment descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Alignment {
    value: usize,
}

impl Alignment {
    /// Creates a validated alignment.
    pub fn new(value: usize) -> Option<Self> {
        if is_power_of_two(value) {
            Some(Self { value })
        } else {
            None
        }
    }

    /// Returns the alignment value.
    pub fn value(&self) -> usize {
        self.value
    }

    /// Aligns a size.
    pub fn align(&self, size: usize) -> usize {
        align_up(size, self.value)
    }

    /// Checks whether a value is aligned.
    pub fn check(&self, address: usize) -> bool {
        is_aligned(address, self.value)
    }
}

impl Default for Alignment {
    fn default() -> Self {
        Self { value: ALIGN_64 }
    }
}
