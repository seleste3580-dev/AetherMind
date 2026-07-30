//! ============================================================================
//! AetherMind Tensor Module
//! ============================================================================
//!
//! This module provides the fundamental tensor abstraction used
//! throughout the AetherMind runtime.
//!
//! Features
//! --------
//! • Generic tensor implementation
//! • Compile-time dimensions
//! • Memory layouts
//! • Tensor views
//! • Indexing
//! • Broadcasting (future)
//! • Shape inference
//! • Zero-copy slicing (future)
//!
//! ============================================================================

//=============================================================================
// Submodules
//=============================================================================

pub mod index;
pub mod iterator;
pub mod layout;
pub mod shape;
pub mod storage;
pub mod tensor;
pub mod view;

//=============================================================================
// Public Re-exports
//=============================================================================

pub use index::{TensorIndex, TensorIndexError};
pub use iterator::TensorIterator;
pub use layout::MemoryLayout;
pub use shape::Shape;
pub use storage::Storage;
pub use tensor::Tensor;
pub use view::TensorView;

/// Maximum number of dimensions supported.
///
/// Chosen to comfortably exceed common neural-network workloads
/// while keeping implementations straightforward.
pub const MAX_DIMS: usize = 32;

/// Tensor storage order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    /// Row-major (C-style)
    RowMajor,

    /// Column-major (Fortran-style)
    ColumnMajor,
}

/// Primitive element types supported by the tensor system.
///
/// Additional formats (e.g. bfloat16, float8) can be added
/// as the framework evolves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementType {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F32,
    F64,
}

/// Trait implemented by all tensor element types.
pub trait TensorElement: Copy + Clone + Default + Send + Sync + 'static {
    /// Returns the runtime element type.
    fn element_type() -> ElementType;
}

macro_rules! impl_tensor_element {
    ($t:ty, $kind:expr) => {
        impl TensorElement for $t {
            #[inline]
            fn element_type() -> ElementType {
                $kind
            }
        }
    };
}

impl_tensor_element!(bool, ElementType::Bool);
impl_tensor_element!(i8, ElementType::I8);
impl_tensor_element!(u8, ElementType::U8);
impl_tensor_element!(i16, ElementType::I16);
impl_tensor_element!(u16, ElementType::U16);
impl_tensor_element!(i32, ElementType::I32);
impl_tensor_element!(u32, ElementType::U32);
impl_tensor_element!(i64, ElementType::I64);
impl_tensor_element!(u64, ElementType::U64);
impl_tensor_element!(f32, ElementType::F32);
impl_tensor_element!(f64, ElementType::F64);
