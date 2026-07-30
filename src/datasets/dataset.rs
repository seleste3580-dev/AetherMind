//! ============================================================================
//! AetherMind Dataset Abstraction
//! ============================================================================
//
// Production-grade dataset interface.
//
// Responsibilities:
//
// • Dataset abstraction
// • Sample access
// • Dataset metadata
// • Random access
//
// Future:
//
// • Streaming datasets
// • Distributed datasets
// • Memory-mapped datasets
// • Remote datasets
//
// ============================================================================

use crate::datasets::Sample;

/// Represents a dataset of samples.
pub trait Dataset {

    /// Type of data stored by the dataset.
    type Element;

    /// Returns the total number of samples.
    fn len(&self) -> usize;

    /// Returns true if the dataset is empty.
    fn is_empty(&self) -> bool {

        self.len() == 0
    }

    /// Retrieves a sample by index.
    fn sample(
        &self,
        index: usize,
    ) -> Option<Sample<Self::Element>>;

    /// Returns the dataset name.
    fn name(
        &self,
    ) -> &'static str {

        "Unnamed Dataset"
    }

    /// Returns the dataset version.
    fn version(
        &self,
    ) -> &'static str {

        "1.0"
    }
}

/// In-memory dataset implementation.
#[derive(Debug, Clone)]
pub struct InMemoryDataset<T> {

    name: String,

    samples: Vec<Sample<T>>,
}

impl<T: Clone> InMemoryDataset<T> {

    /// Creates a new dataset.
    pub fn new(
        name: impl Into<String>,
    ) -> Self {

        Self {

            name: name.into(),

            samples: Vec::new(),
        }
    }

    /// Adds a sample.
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
}

impl<T: Clone> Dataset for InMemoryDataset<T> {

    type Element = T;

    fn len(
        &self,
    ) -> usize {

        self.samples.len()
    }

    fn sample(
        &self,
        index: usize,
    ) -> Option<Sample<Self::Element>> {

        self.samples.get(index).cloned()
    }

    fn name(
        &self,
    ) -> &'static str {

        // Future: support owned metadata.
        "InMemoryDataset"
    }
}
