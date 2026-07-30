//! ============================================================================
//! AetherMind Tensor Indexing
//! ============================================================================
//
// Multi-dimensional tensor indexing.
//
// Responsibilities
//
// • Coordinate validation
// • Bounds checking
// • Linear offset conversion
// • Iterator compatibility
//
// ============================================================================

use std::{fmt, ops::Index};

use crate::{
    error::{AetherError, Result},
    tensor::{MemoryLayout, Shape},
};

/// Errors related to tensor indexing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorIndexError {
    RankMismatch,
    OutOfBounds,
}

impl fmt::Display for TensorIndexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RankMismatch => write!(f, "tensor rank mismatch"),

            Self::OutOfBounds => write!(f, "tensor index out of bounds"),
        }
    }
}

impl std::error::Error for TensorIndexError {}

/// Represents a multidimensional tensor coordinate.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct TensorIndex {
    coordinates: Vec<usize>,
}

impl TensorIndex {
    /// Creates a new tensor index.
    pub fn new<I>(coords: I) -> Self
    where
        I: Into<Vec<usize>>,
    {
        Self {
            coordinates: coords.into(),
        }
    }

    /// Returns the tensor rank.
    pub fn rank(&self) -> usize {
        self.coordinates.len()
    }

    /// Returns the coordinates.
    pub fn coordinates(&self) -> &[usize] {
        &self.coordinates
    }

    /// Validate against a shape.
    pub fn validate(&self, shape: &Shape) -> Result<()> {
        if self.rank() != shape.rank() {
            return Err(AetherError::DimensionMismatch);
        }

        for (index, dim) in self.coordinates.iter().zip(shape.dims()) {
            if *index >= *dim {
                return Err(AetherError::IndexOutOfBounds);
            }
        }

        Ok(())
    }

    /// Converts this index into a linear offset.
    pub fn offset(&self, layout: &MemoryLayout) -> Result<usize> {
        layout.offset(&self.coordinates)
    }

    /// Push a new coordinate.
    pub fn push(&mut self, value: usize) {
        self.coordinates.push(value);
    }

    /// Remove the final coordinate.
    pub fn pop(&mut self) -> Option<usize> {
        self.coordinates.pop()
    }

    /// Returns true if empty.
    pub fn is_empty(&self) -> bool {
        self.coordinates.is_empty()
    }
}

impl<const N: usize> From<[usize; N]> for TensorIndex {
    fn from(value: [usize; N]) -> Self {
        Self::new(value.to_vec())
    }
}

impl From<Vec<usize>> for TensorIndex {
    fn from(value: Vec<usize>) -> Self {
        Self::new(value)
    }
}

impl Index<usize> for TensorIndex {
    type Output = usize;

    fn index(&self, index: usize) -> &Self::Output {
        &self.coordinates[index]
    }
}

impl fmt::Debug for TensorIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("TensorIndex")
            .field(&self.coordinates)
            .finish()
    }
}

impl fmt::Display for TensorIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "(")?;

        for (i, value) in self.coordinates.iter().enumerate() {
            write!(f, "{value}")?;

            if i + 1 != self.coordinates.len() {
                write!(f, ", ")?;
            }
        }

        write!(f, ")")
    }
}
