//! ============================================================================
//! AetherMind Serialization Subsystem
//! ============================================================================
//
// Production-grade serialization framework.
//
// Responsibilities:
//
// • Model serialization
// • Weight serialization
// • Training checkpoints
// • Version compatibility
//
// Future:
//
// • Binary .aether format
// • ONNX import/export
// • TorchScript support
// • TensorFlow support
// • Compression
// • Encryption
// • Memory-mapped loading
//
// ============================================================================

//=============================================================================
// Modules
//=============================================================================

pub mod checkpoint;
pub mod model;
pub mod weights;

//=============================================================================
// Public Re-Exports
//=============================================================================

pub use checkpoint::*;
pub use model::*;
pub use weights::*;

//=============================================================================
// Metadata
//=============================================================================

/// Serialization subsystem name.
pub const SERIALIZATION_NAME: &str = "AetherMind Serialization";

/// Serialization subsystem version.
pub const SERIALIZATION_VERSION: &str = env!("CARGO_PKG_VERSION");

//=============================================================================
// Serialization Format
//=============================================================================

/// Supported serialization formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SerializationFormat {
    /// Native AetherMind binary format.
    Aether,

    /// JSON representation.
    Json,

    /// Binary blob.
    Binary,
}

/// Serialization state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SerializationState {
    Ready,

    Saving,

    Loading,

    Failed,
}

//=============================================================================
// Serializable Trait
//=============================================================================

use crate::error::Result;
use std::path::Path;

/// Trait implemented by serializable objects.
pub trait Serializable: Sized {
    /// Saves the object.
    fn save(&self, path: impl AsRef<Path>) -> Result<()>;

    /// Loads an object.
    fn load(path: impl AsRef<Path>) -> Result<Self>;
}

//=============================================================================
// Registry
//=============================================================================

#[derive(Debug, Default)]
pub struct SerializationRegistry {
    formats: Vec<SerializationFormat>,
}

impl SerializationRegistry {
    /// Creates a new registry.
    pub fn new() -> Self {
        Self {
            formats: Vec::new(),
        }
    }

    /// Registers a serialization format.
    pub fn register(&mut self, format: SerializationFormat) {
        if !self.formats.contains(&format) {
            self.formats.push(format);
        }
    }

    /// Returns registered formats.
    pub fn registered(&self) -> &[SerializationFormat] {
        &self.formats
    }

    /// Returns true if the format is registered.
    pub fn contains(&self, format: SerializationFormat) -> bool {
        self.formats.contains(&format)
    }

    /// Returns the number of registered formats.
    pub fn len(&self) -> usize {
        self.formats.len()
    }

    /// Returns true if empty.
    pub fn is_empty(&self) -> bool {
        self.formats.is_empty()
    }

    /// Clears the registry.
    pub fn clear(&mut self) {
        self.formats.clear();
    }
}
