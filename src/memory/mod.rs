//! ============================================================================
//! AetherMind Memory Management
//! ============================================================================
//
// Production-grade memory subsystem.
//
// Responsibilities:
//
// • Memory allocation
// • Memory pools
// • Arena allocation
// • Memory caching
// • Memory alignment
// • Allocation statistics
//
// Future:
//
// • GPU memory
// • Unified Memory
// • NUMA-aware allocation
// • Huge Pages
// • Lock-free allocators
// • Zero-copy buffers
//
// ============================================================================

//=============================================================================
// Modules
//=============================================================================

pub mod alignment;
pub mod allocator;
pub mod arena;
pub mod cache;
pub mod pool;

//=============================================================================
// Public Re-Exports
//=============================================================================

pub use alignment::*;
pub use allocator::*;
pub use arena::*;
pub use cache::*;
pub use pool::*;

//=============================================================================
// Metadata
//=============================================================================

/// Memory subsystem version.
pub const MEMORY_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Memory subsystem name.
pub const MEMORY_ENGINE: &str = "AetherMind Memory";

//=============================================================================
// Memory Statistics
//=============================================================================

#[derive(Debug, Clone, Default)]
pub struct MemoryStatistics {
    pub allocated_bytes: usize,

    pub active_allocations: usize,

    pub pooled_blocks: usize,

    pub arena_usage: usize,

    pub cache_hits: usize,

    pub cache_misses: usize,
}

impl MemoryStatistics {
    /// Total cache accesses.
    pub fn cache_accesses(&self) -> usize {
        self.cache_hits + self.cache_misses
    }

    /// Cache hit rate.
    pub fn cache_hit_rate(&self) -> f64 {
        let total = self.cache_accesses();

        if total == 0 {
            return 0.0;
        }

        self.cache_hits as f64 / total as f64
    }
}

//=============================================================================
// Memory Configuration
//=============================================================================

#[derive(Debug, Clone)]
pub struct MemoryConfig {
    pub default_alignment: usize,

    pub enable_pooling: bool,

    pub enable_cache: bool,

    pub enable_tracking: bool,

    pub arena_capacity: usize,
}

impl MemoryConfig {
    /// Creates the default configuration.
    pub fn new() -> Self {
        Self {
            default_alignment: ALIGN_64,

            enable_pooling: true,

            enable_cache: true,

            enable_tracking: true,

            arena_capacity: 1024 * 1024,
        }
    }

    /// Enables or disables pooling.
    pub fn pooling(mut self, enabled: bool) -> Self {
        self.enable_pooling = enabled;

        self
    }

    /// Enables or disables cache.
    pub fn cache(mut self, enabled: bool) -> Self {
        self.enable_cache = enabled;

        self
    }

    /// Enables or disables allocation tracking.
    pub fn tracking(mut self, enabled: bool) -> Self {
        self.enable_tracking = enabled;

        self
    }

    /// Sets the arena capacity.
    pub fn arena_capacity(mut self, capacity: usize) -> Self {
        self.arena_capacity = capacity;

        self
    }
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self::new()
    }
}
