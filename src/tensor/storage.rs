//! ============================================================================
//! AetherMind Storage
//! ============================================================================
//
// Low-level tensor storage.
//
// This module abstracts memory ownership from Tensor.
//
// Future implementations:
//
// • Arena allocation
// • Shared memory
// • Memory pools
// • Memory mapping
// • GPU memory
// • Embedded SRAM
// • Flash storage
//
// ============================================================================

use std::{
    ops::{Index, IndexMut},
    sync::Arc,
};

use crate::{
    error::{AetherError, Result},
    tensor::TensorElement,
};

/// Shared storage buffer.
#[derive(Clone)]
pub struct Storage<T: TensorElement> {
    data: Arc<Vec<T>>,
}

impl<T: TensorElement> Storage<T> {
    /// Creates storage with capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            data: Arc::new(Vec::with_capacity(capacity)),
        }
    }

    /// Creates storage from a vector.
    pub fn from_vec(data: Vec<T>) -> Self {
        Self {
            data: Arc::new(data),
        }
    }

    /// Creates zero-initialized storage.
    pub fn zeros(len: usize) -> Self {
        Self {
            data: Arc::new(vec![T::default(); len]),
        }
    }

    /// Length.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Empty?
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Capacity.
    pub fn capacity(&self) -> usize {
        self.data.capacity()
    }

    /// Returns slice.
    pub fn as_slice(&self) -> &[T] {
        self.data.as_slice()
    }

    /// Returns mutable slice.
    ///
    /// Performs copy-on-write if required.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        Arc::make_mut(&mut self.data).as_mut_slice()
    }

    /// Push element.
    pub fn push(&mut self, value: T) {
        Arc::make_mut(&mut self.data).push(value);
    }

    /// Resize storage.
    pub fn resize(&mut self, size: usize, value: T) {
        Arc::make_mut(&mut self.data).resize(size, value);
    }

    /// Clears storage.
    pub fn clear(&mut self) {
        Arc::make_mut(&mut self.data).clear();
    }

    /// Returns true if buffer is uniquely owned.
    pub fn is_unique(&self) -> bool {
        Arc::strong_count(&self.data) == 1
    }

    /// Number of shared owners.
    pub fn ref_count(&self) -> usize {
        Arc::strong_count(&self.data)
    }

    /// Safe element access.
    pub fn get(&self, index: usize) -> Result<&T> {
        self.data.get(index).ok_or(AetherError::IndexOutOfBounds)
    }

    /// Safe mutable access.
    pub fn get_mut(&mut self, index: usize) -> Result<&mut T> {
        Arc::make_mut(&mut self.data)
            .get_mut(index)
            .ok_or(AetherError::IndexOutOfBounds)
    }
}

impl<T: TensorElement> Index<usize> for Storage<T> {
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}

impl<T: TensorElement> IndexMut<usize> for Storage<T> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut Arc::make_mut(&mut self.data)[index]
    }
}

impl<T: TensorElement> std::fmt::Debug for Storage<T>
where
    T: std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Storage")
            .field("len", &self.len())
            .field("capacity", &self.capacity())
            .field("ref_count", &self.ref_count())
            .finish()
    }
}
