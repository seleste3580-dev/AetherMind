//! ============================================================================
//! AetherMind Dataset Subsystem
//! ============================================================================
//
// Production-grade data pipeline.
//
// Responsibilities:
//
// • Dataset abstraction
// • Sample management
// • Batch creation
// • Data loading
// • Data transformations
//
// Future:
//
// • Image datasets
// • Audio datasets
// • Text datasets
// • Streaming datasets
// • Distributed datasets
// • Remote datasets
//
// ============================================================================

//=============================================================================
// Modules
//=============================================================================

pub mod batch;
pub mod dataloader;
pub mod dataset;
pub mod sample;
pub mod transform;

//=============================================================================
// Public Re-Exports
//=============================================================================

pub use batch::*;
pub use dataloader::*;
pub use dataset::*;
pub use sample::*;
pub use transform::*;

//=============================================================================
// Metadata
//=============================================================================

/// Dataset subsystem name.
pub const DATASETS_NAME: &str = "AetherMind Datasets";

/// Dataset subsystem version.
pub const DATASETS_VERSION: &str = env!("CARGO_PKG_VERSION");

//=============================================================================
// Dataset Types
//=============================================================================

/// Supported dataset categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DatasetType {

    Image,

    Text,

    Audio,

    Video,

    Tabular,

    TimeSeries,

    Custom,
}

/// Dataset loading state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DatasetState {

    Unloaded,

    Loading,

    Ready,

    Error,
}

//=============================================================================
// Dataset Information
//=============================================================================

#[derive(Debug, Clone)]
pub struct DatasetInfo {

    pub name: String,

    pub version: String,

    pub samples: usize,

    pub dataset_type: DatasetType,
}

impl DatasetInfo {

    /// Creates dataset metadata.
    pub fn new(
        name: impl Into<String>,
        version: impl Into<String>,
        samples: usize,
        dataset_type: DatasetType,
    ) -> Self {

        Self {

            name: name.into(),

            version: version.into(),

            samples,

            dataset_type,
        }
    }
}
