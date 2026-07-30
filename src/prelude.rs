//! ============================================================================
//! AetherMind Prelude
//! ----------------------------------------------------------------------------
//!
//! The prelude re-exports the most commonly used types,
//! traits and utilities so applications can simply:
//
//! use aethermind::prelude::*;
//!
//! ============================================================================

//------------------------------------------------------------
// Core Result & Errors
//------------------------------------------------------------

pub use crate::error::{AetherError, Result};

//------------------------------------------------------------
// Runtime Configuration
//------------------------------------------------------------

pub use crate::config::{Backend, Config, ConfigBuilder, ExecutionMode, Precision};

//------------------------------------------------------------
// Version Information
//------------------------------------------------------------

pub use crate::version::{FRAMEWORK, PACKAGE, VERSION, VersionInfo};

//------------------------------------------------------------
// Standard Library Re-exports
//------------------------------------------------------------

pub use std::sync::{Arc, Mutex, RwLock};

pub use std::collections::{HashMap, HashSet, VecDeque};

pub use std::time::{Duration, Instant};

pub use std::path::{Path, PathBuf};

pub use std::fmt::{Debug, Display};

//------------------------------------------------------------
// Frequently Used Traits
//------------------------------------------------------------

pub use std::clone::Clone;
pub use std::default::Default;
pub use std::marker::Copy;

//------------------------------------------------------------
// Future Public APIs
//------------------------------------------------------------
//
// Tensor
// Matrix
// Graph
// Runtime
// Memory
// Layers
// Optimizers
// Kernels
//
// These exports will be enabled as their modules are implemented.
//
// pub use crate::tensor::*;
// pub use crate::math::*;
// pub use crate::runtime::*;
// pub use crate::graph::*;
// pub use crate::nn::*;
