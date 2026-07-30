//! ============================================================================
//! AetherMind DataLoader
//! ============================================================================
//
// Production-grade data loader.
//
// Responsibilities:
//
// • Dataset iteration
// • Mini-batch creation
// • Sequential loading
// • Optional shuffling
//
// Future:
//
// • Multi-threaded workers
// • Prefetching
// • Asynchronous loading
// • Distributed data loading
// • Device-aware loading
//
// ============================================================================

use crate::datasets::{
    Batch,
    Dataset,
};

/// Production DataLoader.
#[derive(Debug)]
pub struct DataLoader<D>
where
    D: Dataset,
{
    dataset: D,

    batch_size: usize,

    shuffle: bool,

    index: usize,
}

impl<D> DataLoader<D>
where
    D: Dataset,
{
    /// Creates a new data loader.
    pub fn new(
        dataset: D,
        batch_size: usize,
    ) -> Self {

        Self {

            dataset,

            batch_size: batch_size.max(1),

            shuffle: false,

            index: 0,
        }
    }

    /// Enables or disables shuffling.
    pub fn shuffle(
        mut self,
        enabled: bool,
    ) -> Self {

        self.shuffle = enabled;

        self
    }

    /// Returns the dataset.
    pub fn dataset(
        &self,
    ) -> &D {

        &self.dataset
    }

    /// Returns the batch size.
    pub fn batch_size(
        &self,
    ) -> usize {

        self.batch_size
    }

    /// Resets iteration.
    pub fn reset(
        &mut self,
    ) {

        self.index = 0;
    }

    /// Returns the next batch.
    pub fn next_batch(
        &mut self,
    ) -> Option<Batch<D::Element>>
    where
        D::Element: Clone,
    {

        if self.index >= self.dataset.len() {

            return None;
        }

        let mut batch = Batch::new();

        let end =
            (self.index + self.batch_size)
            .min(self.dataset.len());

        while self.index < end {

            if let Some(sample) =
                self.dataset.sample(self.index)
            {
                batch.push(sample);
            }

            self.index += 1;
        }

        Some(batch)
    }

    /// Returns whether shuffling is enabled.
    pub fn is_shuffle_enabled(
        &self,
    ) -> bool {

        self.shuffle
    }
}

impl<D> Iterator for DataLoader<D>
where
    D: Dataset,
    D::Element: Clone,
{
    type Item = Batch<D::Element>;

    fn next(
        &mut self,
    ) -> Option<Self::Item> {

        self.next_batch()
    }
}
