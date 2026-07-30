//! ============================================================================
//! AetherMind Statistics
//! ============================================================================
//
// High-performance statistical algorithms.
//
// Responsibilities
//
// • Mean
// • Variance
// • Standard deviation
// • Min / Max
// • Sum
// • Covariance (future)
// • Correlation (future)
//
// ============================================================================

use crate::math::{Float, Vector};

/// Computes the sum of all elements.
pub fn sum<T>(vector: &Vector<T>) -> T
where
    T: Float,
{
    let mut total = T::ZERO;

    for value in vector.as_slice() {
        total = total + *value;
    }

    total
}

/// Computes the arithmetic mean.
pub fn mean<T>(vector: &Vector<T>) -> T
where
    T: Float + From<f32>,
{
    if vector.is_empty() {
        return T::ZERO;
    }

    sum(vector) / T::from(vector.len() as f32)
}

/// Computes the minimum element.
pub fn min<T>(vector: &Vector<T>) -> Option<T>
where
    T: Float,
{
    let mut iter = vector.as_slice().iter();

    let mut current = *iter.next()?;

    for value in iter {
        if *value < current {
            current = *value;
        }
    }

    Some(current)
}

/// Computes the maximum element.
pub fn max<T>(vector: &Vector<T>) -> Option<T>
where
    T: Float,
{
    let mut iter = vector.as_slice().iter();

    let mut current = *iter.next()?;

    for value in iter {
        if *value > current {
            current = *value;
        }
    }

    Some(current)
}

/// Computes the population variance.
pub fn variance<T>(vector: &Vector<T>) -> T
where
    T: Float + From<f32>,
{
    if vector.is_empty() {
        return T::ZERO;
    }

    let avg = mean(vector);

    let mut total = T::ZERO;

    for value in vector.as_slice() {
        let diff = *value - avg;

        total = total + diff * diff;
    }

    total / T::from(vector.len() as f32)
}

/// Computes the population standard deviation.
pub fn std_dev<T>(vector: &Vector<T>) -> T
where
    T: Float + From<f32>,
{
    variance(vector).sqrt()
}
