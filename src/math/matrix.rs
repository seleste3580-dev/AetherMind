//! ============================================================================
//! AetherMind Matrix
//! ============================================================================
//
// High-performance dense matrix.
//
// Future:
//
// • SIMD kernels
// • BLAS acceleration
// • GPU storage
// • Sparse matrices
// • Block matrices
// • Quantized matrices
//
// ============================================================================

use std::ops::{Index, IndexMut};

use crate::{
    error::{AetherError, Result},
    math::Vector,
    tensor::TensorElement,
};

/// Dense matrix stored in row-major order.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix<T: TensorElement> {
    rows: usize,
    cols: usize,
    data: Vec<T>,
}

impl<T: TensorElement> Matrix<T> {
    /// Creates a new matrix filled with default values.
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![T::default(); rows * cols],
        }
    }

    /// Creates a matrix from raw data.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<T>) -> Result<Self> {
        if data.len() != rows * cols {
            return Err(AetherError::DimensionMismatch);
        }

        Ok(Self { rows, cols, data })
    }

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Matrix dimensions.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Total number of elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns immutable storage.
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Returns mutable storage.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Safe element access.
    pub fn get(&self, row: usize, col: usize) -> Result<&T> {
        if row >= self.rows || col >= self.cols {
            return Err(AetherError::IndexOutOfBounds);
        }

        Ok(&self.data[row * self.cols + col])
    }

    /// Safe mutable element access.
    pub fn get_mut(&mut self, row: usize, col: usize) -> Result<&mut T> {
        if row >= self.rows || col >= self.cols {
            return Err(AetherError::IndexOutOfBounds);
        }

        Ok(&mut self.data[row * self.cols + col])
    }

    /// Returns a copy of a row.
    pub fn row(&self, row: usize) -> Result<Vector<T>> {
        if row >= self.rows {
            return Err(AetherError::IndexOutOfBounds);
        }

        let start = row * self.cols;
        let end = start + self.cols;

        Ok(Vector::from_vec(self.data[start..end].to_vec()))
    }

    /// Returns a copy of a column.
    pub fn column(&self, col: usize) -> Result<Vector<T>> {
        if col >= self.cols {
            return Err(AetherError::IndexOutOfBounds);
        }

        let mut values = Vec::with_capacity(self.rows);

        for row in 0..self.rows {
            values.push(self.data[row * self.cols + col]);
        }

        Ok(Vector::from_vec(values))
    }

    /// Returns true if square.
    pub fn is_square(&self) -> bool {
        self.rows == self.cols
    }
}

impl<T: TensorElement> Index<(usize, usize)> for Matrix<T> {
    type Output = T;

    fn index(&self, index: (usize, usize)) -> &Self::Output {
        &self.data[index.0 * self.cols + index.1]
    }
}

impl<T: TensorElement> IndexMut<(usize, usize)> for Matrix<T> {
    fn index_mut(&mut self, index: (usize, usize)) -> &mut Self::Output {
        &mut self.data[index.0 * self.cols + index.1]
    }
}

impl<T: TensorElement> Default for Matrix<T> {
    fn default() -> Self {
        Self::new(0, 0)
    }
}
