//! ============================================================================
//! AetherMind Linear Algebra Engine
//! ============================================================================
//
// High-performance linear algebra.
//
// Responsibilities
//
// • Dot products
// • Matrix multiplication
// • Matrix transpose
// • Vector norms
// • Future decompositions
// • Backend dispatch
//
// ============================================================================

use crate::{
    error::{Error, Result},
    math::{Float, Matrix, Vector},
    tensor::TensorElement,
};

/// Linear algebra backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinalgBackend {
    Native,
    Simd,
    Blas,
    Gpu,
}

/// Computes the dot product of two vectors.
pub fn dot<T>(lhs: &Vector<T>, rhs: &Vector<T>) -> Result<T>
where
    T: Float + TensorElement,
{
    if lhs.len() != rhs.len() {
        return Err(Error::DimensionMismatch);
    }

    let mut sum = T::ZERO;

    for i in 0..lhs.len() {
        sum = sum + lhs[i] * rhs[i];
    }

    Ok(sum)
}

/// Computes the squared Euclidean norm.
pub fn norm_squared<T>(vector: &Vector<T>) -> T
where
    T: Float + TensorElement,
{
    let mut sum = T::ZERO;

    for value in vector.as_slice() {
        sum = sum + (*value * *value);
    }

    sum
}

/// Computes the Euclidean norm.
pub fn norm<T>(vector: &Vector<T>) -> T
where
    T: Float + TensorElement,
{
    norm_squared(vector).sqrt()
}

/// Matrix transpose.
pub fn transpose<T>(matrix: &Matrix<T>) -> Matrix<T>
where
    T: Float + TensorElement,
{
    let mut result = Matrix::new(matrix.cols(), matrix.rows());

    for r in 0..matrix.rows() {
        for c in 0..matrix.cols() {
            result[(c, r)] = matrix[(r, c)];
        }
    }

    result
}

/// Matrix multiplication.
///
/// Computes:
///
/// C = A × B
pub fn matmul<T>(lhs: &Matrix<T>, rhs: &Matrix<T>) -> Result<Matrix<T>>
where
    T: Float + TensorElement,
{
    if lhs.cols() != rhs.rows() {
        return Err(Error::DimensionMismatch);
    }

    let mut output = Matrix::new(lhs.rows(), rhs.cols());

    for r in 0..lhs.rows() {
        for c in 0..rhs.cols() {
            let mut sum = T::ZERO;

            for k in 0..lhs.cols() {
                sum = sum + lhs[(r, k)] * rhs[(k, c)];
            }

            output[(r, c)] = sum;
        }
    }

    Ok(output)
}
