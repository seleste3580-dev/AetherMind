//! ============================================================================
//! AetherMind Dataset Transformations
//! ============================================================================
//
// Production-grade transformation pipeline.
//
// Responsibilities:
//
// • Data preprocessing
// • Data augmentation
// • Transformation chaining
// • User-defined transforms
//
// Future:
//
// • Image resizing
// • Random crop
// • Horizontal flip
// • Normalization
// • Audio preprocessing
// • Tokenization
// • GPU transforms
//
// ============================================================================

/// A transformation applied to a dataset element.
pub trait Transform<T> {

    /// Applies the transformation.
    fn apply(
        &self,
        input: T,
    ) -> T;
}

/// Transformation pipeline.
#[derive(Default)]
pub struct TransformPipeline<T> {

    transforms: Vec<Box<dyn Transform<T>>>,
}

impl<T> TransformPipeline<T> {

    /// Creates an empty pipeline.
    pub fn new() -> Self {

        Self {

            transforms: Vec::new(),
        }
    }

    /// Adds a transformation.
    pub fn add<U>(
        &mut self,
        transform: U,
    )
    where
        U: Transform<T> + 'static,
    {

        self.transforms.push(Box::new(transform));
    }

    /// Applies every transformation in order.
    pub fn apply(
        &self,
        mut input: T,
    ) -> T {

        for transform in &self.transforms {

            input = transform.apply(input);
        }

        input
    }

    /// Returns the number of transforms.
    pub fn len(
        &self,
    ) -> usize {

        self.transforms.len()
    }

    /// Returns true if the pipeline is empty.
    pub fn is_empty(
        &self,
    ) -> bool {

        self.transforms.is_empty()
    }

    /// Removes every transform.
    pub fn clear(
        &mut self,
    ) {

        self.transforms.clear();
    }
}

/// Identity transform.
///
/// Returns the input unchanged.
#[derive(Debug, Clone, Copy, Default)]
pub struct Identity;

impl<T> Transform<T> for Identity {

    fn apply(
        &self,
        input: T,
    ) -> T {

        input
    }
}
