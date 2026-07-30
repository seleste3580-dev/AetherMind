//! ============================================================================
//! AetherMind Tensor View
//! ============================================================================
//
// TensorView provides a non-owning view into tensor storage.
//
// Future features:
//
// • Zero-copy slicing
// • Broadcasting
// • Window operations
// • Reshape
// • Transpose
// • Channel views
// • Batch views
//
// ============================================================================

use std::{marker::PhantomData, sync::Arc};

use crate::{
    error::{AetherError, Result},
    tensor::{MemoryLayout, Shape, Storage, TensorElement, TensorIndex},
};

/// Non-owning tensor view.
#[derive(Clone)]
pub struct TensorView<T: TensorElement> {
    storage: Arc<Storage<T>>,

    shape: Shape,

    layout: MemoryLayout,

    offset: usize,

    _marker: PhantomData<T>,
}

impl<T: TensorElement> TensorView<T> {
    /// Creates a new tensor view.
    pub fn new(
        storage: Arc<Storage<T>>,
        shape: Shape,
        layout: MemoryLayout,
        offset: usize,
    ) -> Self {
        Self {
            storage,

            shape,

            layout,

            offset,

            _marker: PhantomData,
        }
    }

    /// Returns the tensor shape.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns the layout.
    pub fn layout(&self) -> &MemoryLayout {
        &self.layout
    }

    /// Returns the storage.
    pub fn storage(&self) -> &Storage<T> {
        self.storage.as_ref()
    }

    /// Starting offset.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Reads an element.
    pub fn get(&self, index: &TensorIndex) -> Result<&T> {
        index.validate(&self.shape)?;

        let linear = self.layout.offset(index.coordinates())? + self.offset;

        self.storage.get(linear)
    }

    /// Returns total elements.
    pub fn elements(&self) -> usize {
        self.shape.elements()
    }

    /// Returns true if contiguous.
    pub fn is_contiguous(&self) -> bool {
        self.layout.is_contiguous()
    }

    /// Creates a reshaped view.
    ///
    /// The total number of elements must remain identical.
    pub fn reshape(&self, shape: Shape) -> Result<Self> {
        if shape.elements() != self.shape.elements() {
            return Err(AetherError::DimensionMismatch);
        }

        Ok(Self {
            storage: Arc::clone(&self.storage),

            layout: MemoryLayout::row_major(shape.clone()),

            shape,

            offset: self.offset,

            _marker: PhantomData,
        })
    }
}

impl<T> std::fmt::Debug for TensorView<T>
where
    T: TensorElement,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TensorView")
            .field("shape", &self.shape)
            .field("offset", &self.offset)
            .field("elements", &self.elements())
            .finish()
    }
}
