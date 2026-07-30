//! ============================================================================
//! AetherMind Tensor Memory Layout
//! ============================================================================
//
// Responsible for:
//
// • Memory ordering
// • Stride computation
// • Offset calculation
// • Tensor traversal
// • Contiguity checks
//
// ============================================================================

use crate::{
    error::{AetherError, Result},
    tensor::{Order, Shape},
};

/// Tensor memory layout.
///
/// A layout describes how multidimensional tensor coordinates
/// are mapped onto a one-dimensional storage buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryLayout {
    shape: Shape,

    order: Order,

    strides: Vec<usize>,
}

impl MemoryLayout {
    /// Creates a row-major layout.
    pub fn row_major(shape: Shape) -> Self {
        let strides = compute_row_major(shape.dims());

        Self {
            shape,
            order: Order::RowMajor,
            strides,
        }
    }

    /// Creates a column-major layout.
    pub fn column_major(shape: Shape) -> Self {
        let strides = compute_column_major(shape.dims());

        Self {
            shape,
            order: Order::ColumnMajor,
            strides,
        }
    }

    /// Returns the shape.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns the strides.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// Returns the memory order.
    pub fn order(&self) -> Order {
        self.order
    }

    /// Computes the linear offset from multidimensional indices.
    pub fn offset(&self, indices: &[usize]) -> Result<usize> {
        if indices.len() != self.shape.rank() {
            return Err(AetherError::DimensionMismatch);
        }

        let mut offset = 0;

        for ((index, dimension), stride) in indices
            .iter()
            .zip(self.shape.dims())
            .zip(self.strides.iter())
        {
            if *index >= *dimension {
                return Err(AetherError::IndexOutOfBounds);
            }

            offset += index * stride;
        }

        Ok(offset)
    }

    /// Returns true if the tensor is contiguous.
    pub fn is_contiguous(&self) -> bool {
        match self.order {
            Order::RowMajor => self.strides == compute_row_major(self.shape.dims()),

            Order::ColumnMajor => self.strides == compute_column_major(self.shape.dims()),
        }
    }

    /// Total number of addressable elements.
    pub fn elements(&self) -> usize {
        self.shape.elements()
    }
}

/// Computes row-major strides.
fn compute_row_major(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![0; dims.len()];

    let mut stride = 1;

    for i in (0..dims.len()).rev() {
        strides[i] = stride;

        stride *= dims[i];
    }

    strides
}

/// Computes column-major strides.
fn compute_column_major(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![0; dims.len()];

    let mut stride = 1;

    for i in 0..dims.len() {
        strides[i] = stride;

        stride *= dims[i];
    }

    strides
}
