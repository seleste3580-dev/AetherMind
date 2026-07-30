//! ============================================================================
//! AetherMind Shape
//! ============================================================================
//
// Represents the dimensions of a tensor.
//
// Examples
//
// [4]
// [3,224,224]
// [1,3,640,640]
// [32,128,768]
//
// ============================================================================

use std::{fmt, ops::Index};

use crate::error::{AetherError, Result};

/// Maximum tensor dimensions.
pub const MAX_RANK: usize = 32;

/// Tensor shape.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: Vec<usize>,
}

impl Shape {
    /// Creates a shape.
    pub fn new<D: Into<Vec<usize>>>(dims: D) -> Result<Self> {
        let dims = dims.into();

        if dims.is_empty() {
            return Err(AetherError::InvalidShape);
        }

        if dims.len() > MAX_RANK {
            return Err(AetherError::InvalidDimension);
        }

        if dims.iter().any(|d| *d == 0) {
            return Err(AetherError::InvalidDimension);
        }

        Ok(Self { dims })
    }

    /// Rank.
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Total elements.
    pub fn elements(&self) -> usize {
        self.dims.iter().product()
    }

    /// Returns dimensions.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Empty?
    pub fn is_scalar(&self) -> bool {
        self.rank() == 1 && self.dims[0] == 1
    }

    /// Returns true if identical.
    pub fn compatible(&self, other: &Self) -> bool {
        self.dims == other.dims
    }

    /// Compute row-major strides.
    pub fn strides(&self) -> Vec<usize> {
        let mut strides = vec![0; self.rank()];

        let mut stride = 1;

        for i in (0..self.rank()).rev() {
            strides[i] = stride;

            stride *= self.dims[i];
        }

        strides
    }

    /// Append dimension.
    pub fn push(&mut self, value: usize) -> Result<()> {
        if self.rank() >= MAX_RANK {
            return Err(AetherError::InvalidDimension);
        }

        self.dims.push(value);

        Ok(())
    }

    /// Remove last dimension.
    pub fn pop(&mut self) -> Option<usize> {
        self.dims.pop()
    }
}

impl Index<usize> for Shape {
    type Output = usize;

    fn index(&self, index: usize) -> &Self::Output {
        &self.dims[index]
    }
}

impl fmt::Debug for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Shape{:?}", self.dims)
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "(")?;

        for (i, d) in self.dims.iter().enumerate() {
            write!(f, "{d}")?;

            if i + 1 != self.rank() {
                write!(f, ", ")?;
            }
        }

        write!(f, ")")
    }
}

impl From<Vec<usize>> for Shape {
    fn from(v: Vec<usize>) -> Self {
        Shape::new(v).expect("Invalid Shape")
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(v: [usize; N]) -> Self {
        Shape::new(v.to_vec()).expect("Invalid Shape")
    }
}
