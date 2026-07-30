//! ============================================================================
//! AetherMind Arena Allocator
//! ============================================================================
//
// Production-grade arena allocator.
//
// Responsibilities:
//
// • Fast linear allocation
// • Temporary object storage
// • Graph execution memory
// • Tensor workspace allocation
//
// Future:
//
// • Thread-local arenas
// • Lock-free arenas
// • NUMA-aware arenas
// • GPU arena allocation
// • Automatic arena growth
//
// ============================================================================

use crate::{
    error::Result,
    memory::{Allocation, AllocationId, MemoryKind},
};

/// Arena allocator.
#[derive(Debug)]
pub struct Arena {
    allocations: Vec<Allocation>,

    capacity: usize,

    used: usize,

    next_id: AllocationId,
}

impl Arena {
    /// Creates a new arena.
    pub fn new(capacity: usize) -> Self {
        Self {
            allocations: Vec::new(),

            capacity,

            used: 0,

            next_id: 1,
        }
    }

    /// Allocates memory from the arena.
    pub fn allocate(
        &mut self,
        size: usize,
        alignment: usize,
        kind: MemoryKind,
    ) -> Result<Allocation> {
        if self.used + size > self.capacity {
            // Future:
            // Automatic arena expansion.

            return Err(crate::error::Error::OutOfMemory);
        }

        let allocation = Allocation::new(self.next_id, size, alignment, kind);

        self.next_id += 1;

        self.used += size;

        self.allocations.push(allocation.clone());

        Ok(allocation)
    }

    /// Resets the arena.
    pub fn reset(&mut self) {
        self.allocations.clear();

        self.used = 0;
    }

    /// Returns used bytes.
    pub fn used(&self) -> usize {
        self.used
    }

    /// Returns arena capacity.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns remaining capacity.
    pub fn remaining(&self) -> usize {
        self.capacity.saturating_sub(self.used)
    }

    /// Returns allocation count.
    pub fn allocation_count(&self) -> usize {
        self.allocations.len()
    }

    /// Returns true if the arena is empty.
    pub fn is_empty(&self) -> bool {
        self.allocations.is_empty()
    }

    /// Returns true if the arena is full.
    pub fn is_full(&self) -> bool {
        self.used >= self.capacity
    }
}

impl Default for Arena {
    fn default() -> Self {
        Self::new(1024 * 1024)
    }
}
