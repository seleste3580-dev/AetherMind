//! ============================================================================
//! AetherMind Memory Allocator
//! ============================================================================
//
// Production-grade memory allocation framework.
//
// Responsibilities:
//
// • Host memory allocation
// • Device memory abstraction
// • Allocation tracking
// • Memory alignment
// • Allocation statistics
//
// Future:
//
// • CUDA allocator
// • Vulkan allocator
// • Metal allocator
// • NUMA-aware allocation
// • Huge page support
// • Zero-copy buffers
//
// ============================================================================

use crate::error::Result;

/// Unique allocation identifier.
pub type AllocationId = u64;

/// Supported memory locations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryKind {
    Host,

    Device,

    Unified,
}

/// Allocation metadata.
#[derive(Debug, Clone)]
pub struct Allocation {
    id: AllocationId,

    size: usize,

    alignment: usize,

    kind: MemoryKind,
}

impl Allocation {
    /// Creates a new allocation descriptor.
    pub fn new(id: AllocationId, size: usize, alignment: usize, kind: MemoryKind) -> Self {
        Self {
            id,

            size,

            alignment,

            kind,
        }
    }

    pub fn id(&self) -> AllocationId {
        self.id
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn alignment(&self) -> usize {
        self.alignment
    }

    pub fn kind(&self) -> MemoryKind {
        self.kind
    }
}

/// Memory allocator.
#[derive(Debug)]
pub struct Allocator {
    next_id: AllocationId,

    allocations: usize,

    allocated_bytes: usize,
}

impl Allocator {
    /// Creates a new allocator.
    pub fn new() -> Self {
        Self {
            next_id: 1,

            allocations: 0,

            allocated_bytes: 0,
        }
    }

    /// Allocates memory metadata.
    pub fn allocate(
        &mut self,
        size: usize,
        alignment: usize,
        kind: MemoryKind,
    ) -> Result<Allocation> {
        let allocation = Allocation::new(self.next_id, size, alignment, kind);

        self.next_id += 1;
        self.allocations += 1;
        self.allocated_bytes += size;

        Ok(allocation)
    }

    /// Releases an allocation.
    pub fn deallocate(&mut self, allocation: &Allocation) {
        self.allocations = self.allocations.saturating_sub(1);

        self.allocated_bytes = self.allocated_bytes.saturating_sub(allocation.size());
    }

    /// Returns the number of active allocations.
    pub fn allocation_count(&self) -> usize {
        self.allocations
    }

    /// Returns the total allocated bytes.
    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    /// Resets allocator statistics.
    pub fn reset(&mut self) {
        self.allocations = 0;
        self.allocated_bytes = 0;
    }
}

impl Default for Allocator {
    fn default() -> Self {
        Self::new()
    }
}
