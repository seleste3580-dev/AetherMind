//! ============================================================================
//! AetherMind Input / Output Subsystem
//! ============================================================================
//
// Production-grade I/O framework.
//
// Responsibilities:
//
// • Model file I/O
// • Dataset file I/O
// • Binary serialization support
// • Text serialization support
// • File metadata
//
// Future:
//
// • Async I/O
// • Memory-mapped files
// • Remote storage
// • Streaming datasets
// • ONNX import/export
// • HDF5 support
// • NPZ support
//
// ============================================================================

use crate::error::Result;
use std::path::Path;

//=============================================================================
// Metadata
//=============================================================================

/// I/O subsystem name.
pub const IO_NAME: &str = "AetherMind IO";

/// I/O subsystem version.
pub const IO_VERSION: &str = env!("CARGO_PKG_VERSION");

//=============================================================================
// File Types
//=============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileType {
    Binary,

    Json,

    Model,

    Checkpoint,

    Dataset,

    Weights,

    Unknown,
}

//=============================================================================
// I/O State
//=============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoState {
    Ready,

    Reading,

    Writing,

    Closed,

    Error,
}

//=============================================================================
// Reader Trait
//=============================================================================

pub trait Reader {
    type Output;

    fn read(&mut self, path: impl AsRef<Path>) -> Result<Self::Output>;
}

//=============================================================================
// Writer Trait
//=============================================================================

pub trait Writer {
    type Input;

    fn write(&mut self, path: impl AsRef<Path>, value: &Self::Input) -> Result<()>;
}

//=============================================================================
// Registry
//=============================================================================

#[derive(Debug, Default)]
pub struct IoRegistry {
    supported: Vec<FileType>,
}

impl IoRegistry {
    /// Creates an empty registry.
    pub fn new() -> Self {
        Self {
            supported: Vec::new(),
        }
    }

    /// Registers a supported file type.
    pub fn register(&mut self, file_type: FileType) {
        if !self.supported.contains(&file_type) {
            self.supported.push(file_type);
        }
    }

    /// Returns supported file types.
    pub fn supported(&self) -> &[FileType] {
        &self.supported
    }

    /// Returns true if supported.
    pub fn contains(&self, file_type: FileType) -> bool {
        self.supported.contains(&file_type)
    }

    /// Returns number of registered types.
    pub fn len(&self) -> usize {
        self.supported.len()
    }

    /// Returns true if empty.
    pub fn is_empty(&self) -> bool {
        self.supported.is_empty()
    }

    /// Clears the registry.
    pub fn clear(&mut self) {
        self.supported.clear();
    }
}
