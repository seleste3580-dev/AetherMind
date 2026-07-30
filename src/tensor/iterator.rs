//! ============================================================================
//! AetherMind Tensor Iterator
//! ============================================================================
//
// High-performance iterator over tensor storage.
//
// Future capabilities:
//
// • SIMD-aware iteration
// • Parallel chunking
// • Cache-friendly traversal
// • Strided iteration
// • Window iteration
//
// ============================================================================

use crate::tensor::{Storage, TensorElement};

/// Immutable tensor iterator.
pub struct TensorIterator<'a, T: TensorElement> {
    storage: &'a Storage<T>,
    position: usize,
}

impl<'a, T: TensorElement> TensorIterator<'a, T> {
    /// Creates a new iterator.
    pub fn new(storage: &'a Storage<T>) -> Self {
        Self {
            storage,
            position: 0,
        }
    }

    /// Remaining elements.
    pub fn remaining(&self) -> usize {
        self.storage.len().saturating_sub(self.position)
    }

    /// Current iterator position.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Returns true if iteration is complete.
    pub fn finished(&self) -> bool {
        self.position >= self.storage.len()
    }

    /// Reset iterator.
    pub fn reset(&mut self) {
        self.position = 0;
    }

    /// Skip elements.
    pub fn skip(&mut self, count: usize) {
        self.position = usize::min(self.position + count, self.storage.len());
    }
}

impl<'a, T: TensorElement> Iterator for TensorIterator<'a, T> {
    type Item = &'a T;

    fn next(&mut self) -> Option<Self::Item> {
        if self.position >= self.storage.len() {
            return None;
        }

        let value = &self.storage[self.position];
        self.position += 1;

        Some(value)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.remaining();
        (remaining, Some(remaining))
    }
}

impl<'a, T: TensorElement> ExactSizeIterator for TensorIterator<'a, T> {}

impl<'a, T: TensorElement> std::iter::FusedIterator for TensorIterator<'a, T> {}

/// Mutable tensor iterator.
pub struct TensorIteratorMut<'a, T: TensorElement> {
    inner: std::slice::IterMut<'a, T>,
}

impl<'a, T: TensorElement> TensorIteratorMut<'a, T> {
    /// Creates a mutable iterator.
    pub fn new(storage: &'a mut Storage<T>) -> Self {
        Self {
            inner: storage.as_mut_slice().iter_mut(),
        }
    }
}

impl<'a, T: TensorElement> Iterator for TensorIteratorMut<'a, T> {
    type Item = &'a mut T;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<'a, T: TensorElement> ExactSizeIterator for TensorIteratorMut<'a, T> {}

impl<'a, T: TensorElement> std::iter::FusedIterator for TensorIteratorMut<'a, T> {}
