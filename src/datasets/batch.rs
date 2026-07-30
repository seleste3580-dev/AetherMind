//! ============================================================================
//! AetherMind Dataset Batch
//! ============================================================================
//
// Production-grade mini-batch representation.
//
// Responsibilities:
//
// • Batch storage
// • Batch iteration
// • Batch metadata
// • Sample grouping
//
// Future:
//
// • Pinned memory
// • Zero-copy batches
// • Asynchronous loading
// • Distributed batches
//
// ============================================================================

use crate::datasets::Sample;

/// Represents a mini-batch of dataset samples.
#[derive(Debug, Clone)]
pub struct Batch<T> {

    samples: Vec<Sample<T>>,
}

impl<T> Batch<T> {

    /// Creates an empty batch.
    pub fn new() -> Self {

        Self {

            samples: Vec::new(),
        }
    }

    /// Creates a batch from samples.
    pub fn from_samples(
        samples: Vec<Sample<T>>,
    ) -> Self {

        Self {

            samples,
        }
    }

    /// Adds a sample to the batch.
    pub fn push(
        &mut self,
        sample: Sample<T>,
    ) {

        self.samples.push(sample);
    }

    /// Returns all samples.
    pub fn samples(
        &self,
    ) -> &[Sample<T>] {

        &self.samples
    }

    /// Returns the number of samples.
    pub fn len(
        &self,
    ) -> usize {

        self.samples.len()
    }

    /// Returns true if the batch is empty.
    pub fn is_empty(
        &self,
    ) -> bool {

        self.samples.is_empty()
    }

    /// Returns an iterator over the samples.
    pub fn iter(
        &self,
    ) -> std::slice::Iter<'_, Sample<T>> {

        self.samples.iter()
    }

    /// Consumes the batch and returns the samples.
    pub fn into_samples(
        self,
    ) -> Vec<Sample<T>> {

        self.samples
    }
}

impl<T> Default for Batch<T> {

    fn default() -> Self {

        Self::new()
    }
}

impl<T> IntoIterator for Batch<T> {

    type Item = Sample<T>;

    type IntoIter = std::vec::IntoIter<Sample<T>>;

    fn into_iter(
        self,
    ) -> Self::IntoIter {

        self.samples.into_iter()
    }
}
