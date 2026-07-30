//! ============================================================================
//! AetherMind Tensor
//! ============================================================================
//
// Production-grade generic tensor implementation.
//
// Future features:
//
// • SIMD kernels
// • Broadcasting
// • Views
// • Quantization
// • Memory pools
// • GPU storage
// • Automatic differentiation
//
// ============================================================================

use std::sync::Arc;

use crate::{
    error::{AetherError, Result},
    tensor::{
        MemoryLayout, Shape, Storage, TensorElement, TensorIndex, TensorIterator, TensorView,
    },
};

/// Generic N-dimensional tensor.
#[derive(Clone)]
pub struct Tensor<T: TensorElement> {
    storage: Arc<Storage<T>>,
    shape: Shape,
    layout: MemoryLayout,
}

impl<T: TensorElement> Tensor<T> {
    /// Creates a zero-initialised tensor.
    pub fn zeros(shape: Shape) -> Self {
        let storage = Storage::zeros(shape.elements());

        Self {
            storage: Arc::new(storage),
            layout: MemoryLayout::row_major(shape.clone()),
            shape,
        }
    }

    /// Creates a tensor from raw values.
    pub fn from_vec(shape: Shape, data: Vec<T>) -> Result<Self> {
        if data.len() != shape.elements() {
            return Err(AetherError::DimensionMismatch);
        }

        Ok(Self {
            storage: Arc::new(Storage::from_vec(data)),
            layout: MemoryLayout::row_major(shape.clone()),
            shape,
        })
    }

    /// Shape.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Tensor rank.
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    /// Total elements.
    pub fn elements(&self) -> usize {
        self.shape.elements()
    }

    /// Memory layout.
    pub fn layout(&self) -> &MemoryLayout {
        &self.layout
    }

    /// Immutable access.
    pub fn get(&self, index: TensorIndex) -> Result<&T> {
        let offset = index.offset(&self.layout)?;
        self.storage.get(offset)
    }

    /// Returns a tensor view.
    pub fn view(&self) -> TensorView<T> {
        TensorView::new(
            Arc::clone(&self.storage),
            self.shape.clone(),
            self.layout.clone(),
            0,
        )
    }

    /// Returns an iterator.
    pub fn iter(&self) -> TensorIterator<'_, T> {
        TensorIterator::new(self.storage.as_ref())
    }

    /// Returns the backing storage.
    pub fn storage(&self) -> &Storage<T> {
        self.storage.as_ref()
    }

    /// Returns true if stored contiguously.
    pub fn is_contiguous(&self) -> bool {
        self.layout.is_contiguous()
    }

    /// Reshape without changing data.
    pub fn reshape(&mut self, shape: Shape) -> Result<()> {
        if shape.elements() != self.elements() {
            return Err(AetherError::DimensionMismatch);
        }

        self.layout = MemoryLayout::row_major(shape.clone());
        self.shape = shape;

        Ok(())
    }
}

impl<T> std::fmt::Debug for Tensor<T>
where
    T: TensorElement,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor")
            .field("shape", &self.shape)
            .field("elements", &self.elements())
            .field("contiguous", &self.is_contiguous())
            .finish()
    }
}
