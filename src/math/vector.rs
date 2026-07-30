//! ============================================================================
//! AetherMind Vector
//! ============================================================================
//
// High-performance generic vector.
//
// Future capabilities:
//
// • SIMD acceleration
// • Parallel operations
// • BLAS integration
// • Quantized vectors
// • Sparse vectors
//
// ============================================================================

use std::ops::{Add, Div, Index, IndexMut, Mul, Sub};

use crate::{
    error::{AetherError, Result},
    tensor::TensorElement,
};

/// Generic mathematical vector.
#[derive(Clone, Debug, PartialEq)]
pub struct Vector<T: TensorElement> {
    data: Vec<T>,
}

impl<T: TensorElement> Vector<T> {
    /// Creates an empty vector.
    pub fn new() -> Self {
        Self { data: Vec::new() }
    }

    /// Creates a vector with capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            data: Vec::with_capacity(capacity),
        }
    }

    /// Creates a vector from raw data.
    pub fn from_vec(data: Vec<T>) -> Self {
        Self { data }
    }

    /// Returns the vector length.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns true if empty.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Push an element.
    pub fn push(&mut self, value: T) {
        self.data.push(value);
    }

    /// Pop an element.
    pub fn pop(&mut self) -> Option<T> {
        self.data.pop()
    }

    /// Returns immutable slice.
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Returns mutable slice.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Safe indexing.
    pub fn get(&self, index: usize) -> Result<&T> {
        self.data.get(index).ok_or(AetherError::IndexOutOfBounds)
    }

    /// Safe mutable indexing.
    pub fn get_mut(&mut self, index: usize) -> Result<&mut T> {
        self.data
            .get_mut(index)
            .ok_or(AetherError::IndexOutOfBounds)
    }

    /// Clears the vector.
    pub fn clear(&mut self) {
        self.data.clear();
    }

    /// Reserves additional capacity.
    pub fn reserve(&mut self, additional: usize) {
        self.data.reserve(additional);
    }
}

impl<T: TensorElement> Default for Vector<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: TensorElement> Index<usize> for Vector<T> {
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        &self.data[index]
    }
}

impl<T: TensorElement> IndexMut<usize> for Vector<T> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.data[index]
    }
}

/// Trait defining common vector operations.
pub trait VectorOps<T: TensorElement> {
    fn add(&self, rhs: &Self) -> Result<Self>
    where
        Self: Sized;

    fn sub(&self, rhs: &Self) -> Result<Self>
    where
        Self: Sized;

    fn mul_scalar(&self, scalar: T) -> Self
    where
        Self: Sized;

    fn div_scalar(&self, scalar: T) -> Self
    where
        Self: Sized;
}
