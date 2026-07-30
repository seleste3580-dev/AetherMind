//! ============================================================================
//! AetherMind Memory Cache
//! ============================================================================
//
// Production-grade cache.
//
// Responsibilities:
//
// • Cache allocation metadata
// • Fast lookup
// • Reduce repeated allocations
// • Cache statistics
//
// Future:
//
// • LRU eviction
// • LFU eviction
// • Lock-free cache
// • Multi-level cache
// • Persistent cache
//
// ============================================================================

use std::collections::HashMap;

use crate::memory::{Allocation, AllocationId};

/// Cache statistics.
#[derive(Debug, Clone, Default)]
pub struct CacheStatistics {
    pub hits: usize,

    pub misses: usize,

    pub insertions: usize,

    pub evictions: usize,
}

impl CacheStatistics {
    /// Returns total cache accesses.
    pub fn accesses(&self) -> usize {
        self.hits + self.misses
    }

    /// Returns cache hit rate.
    pub fn hit_rate(&self) -> f64 {
        let accesses = self.accesses();

        if accesses == 0 {
            return 0.0;
        }

        self.hits as f64 / accesses as f64
    }
}

/// Allocation cache.
#[derive(Debug)]
pub struct MemoryCache {
    entries: HashMap<AllocationId, Allocation>,

    capacity: usize,

    stats: CacheStatistics,
}

impl MemoryCache {
    /// Creates a new cache.
    pub fn new(capacity: usize) -> Self {
        Self {
            entries: HashMap::with_capacity(capacity),

            capacity,

            stats: CacheStatistics::default(),
        }
    }

    /// Inserts an allocation.
    pub fn insert(&mut self, allocation: Allocation) {
        if self.entries.len() >= self.capacity {
            if let Some(key) = self.entries.keys().next().copied() {
                self.entries.remove(&key);

                self.stats.evictions += 1;
            }
        }

        self.stats.insertions += 1;

        self.entries.insert(allocation.id(), allocation);
    }

    /// Retrieves an allocation.
    pub fn get(&mut self, id: AllocationId) -> Option<&Allocation> {
        if self.entries.contains_key(&id) {
            self.stats.hits += 1;
        } else {
            self.stats.misses += 1;
        }

        self.entries.get(&id)
    }

    /// Removes an allocation.
    pub fn remove(&mut self, id: AllocationId) -> Option<Allocation> {
        self.entries.remove(&id)
    }

    /// Clears the cache.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Returns cache size.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns true if the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns cache capacity.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns cache statistics.
    pub fn statistics(&self) -> &CacheStatistics {
        &self.stats
    }
}

impl Default for MemoryCache {
    fn default() -> Self {
        Self::new(1024)
    }
}
