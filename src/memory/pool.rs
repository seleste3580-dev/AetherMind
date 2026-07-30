//! ============================================================================
//! AetherMind Memory Pool
//! ============================================================================
//
// Production-grade memory pool.
//
// Responsibilities:
//
// • Memory block reuse
// • Allocation recycling
// • Fragmentation reduction
// • Pool statistics
//
// Future:
//
// • Lock-free pools
// • NUMA-aware pools
// • Device memory pools
// • Huge-page pools
// • Adaptive pool resizing
//
// ============================================================================

use std::collections::VecDeque;

use crate::{
    error::Result,
    memory::{Allocation, AllocationId, MemoryKind},
};

/// Memory pool.
#[derive(Debug)]
pub struct MemoryPool {
    free_blocks: VecDeque<Allocation>,

    active_blocks: usize,

    reused_blocks: usize,

    next_id: AllocationId,
}

impl MemoryPool {
    /// Creates an empty memory pool.
    pub fn new() -> Self {
        Self {
            free_blocks: VecDeque::new(),

            active_blocks: 0,

            reused_blocks: 0,

            next_id: 1,
        }
    }

    /// Allocates a block from the pool.
    pub fn allocate(
        &mut self,
        size: usize,
        alignment: usize,
        kind: MemoryKind,
    ) -> Result<Allocation> {
        if let Some(block) = self.free_blocks.pop_front() {
            self.active_blocks += 1;

            self.reused_blocks += 1;

            return Ok(block);
        }

        let allocation = Allocation::new(self.next_id, size, alignment, kind);

        self.next_id += 1;

        self.active_blocks += 1;

        Ok(allocation)
    }

    /// Returns a block to the pool.
    pub fn release(&mut self, allocation: Allocation) {
        self.active_blocks = self.active_blocks.saturating_sub(1);

        self.free_blocks.push_back(allocation);
    }

    /// Returns the number of active blocks.
    pub fn active_blocks(&self) -> usize {
        self.active_blocks
    }

    /// Returns the number of cached blocks.
    pub fn cached_blocks(&self) -> usize {
        self.free_blocks.len()
    }

    /// Returns the number of reused allocations.
    pub fn reused_blocks(&self) -> usize {
        self.reused_blocks
    }

    /// Clears all cached blocks.
    pub fn clear(&mut self) {
        self.free_blocks.clear();
    }

    /// Returns true if the pool is empty.
    pub fn is_empty(&self) -> bool {
        self.free_blocks.is_empty()
    }
}

impl Default for MemoryPool {
    fn default() -> Self {
        Self::new()
    }
}
