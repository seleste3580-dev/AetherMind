//! ============================================================================
//! AetherMind Configuration System
//! ----------------------------------------------------------------------------
//!
//! Central runtime configuration.
//!
//! Design Goals
//! ------------
//! • Strong typing
//! • Immutable after build
//! • Builder Pattern
//! • Future-proof
//! • Thread-safe
//! • Minimal runtime overhead
//! ============================================================================

use core::num::NonZeroUsize;

/// Runtime execution backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    Embedded,
    Auto,
}

/// Floating point precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    F16,
    F32,
    F64,
}

/// Runtime execution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    Sequential,
    Parallel,
}

/// Main runtime configuration.
///
/// This structure is immutable after creation.
#[derive(Debug, Clone)]
pub struct Config {
    pub backend: Backend,
    pub precision: Precision,
    pub execution: ExecutionMode,
    pub max_threads: NonZeroUsize,
    pub enable_simd: bool,
    pub enable_profiling: bool,
    pub enable_logging: bool,
    pub deterministic: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            backend: Backend::Auto,
            precision: Precision::F32,
            execution: ExecutionMode::Sequential,
            max_threads: NonZeroUsize::new(1).unwrap(),
            enable_simd: true,
            enable_profiling: false,
            enable_logging: true,
            deterministic: true,
        }
    }
}

/// Builder for Config.
#[derive(Debug)]
pub struct ConfigBuilder {
    config: Config,
}

impl ConfigBuilder {
    pub fn new() -> Self {
        Self {
            config: Config::default(),
        }
    }

    pub fn backend(mut self, backend: Backend) -> Self {
        self.config.backend = backend;
        self
    }

    pub fn precision(mut self, precision: Precision) -> Self {
        self.config.precision = precision;
        self
    }

    pub fn execution(mut self, mode: ExecutionMode) -> Self {
        self.config.execution = mode;
        self
    }

    pub fn threads(mut self, threads: usize) -> Self {
        if let Some(value) = NonZeroUsize::new(threads) {
            self.config.max_threads = value;
        }
        self
    }

    pub fn simd(mut self, enabled: bool) -> Self {
        self.config.enable_simd = enabled;
        self
    }

    pub fn profiling(mut self, enabled: bool) -> Self {
        self.config.enable_profiling = enabled;
        self
    }

    pub fn logging(mut self, enabled: bool) -> Self {
        self.config.enable_logging = enabled;
        self
    }

    pub fn deterministic(mut self, enabled: bool) -> Self {
        self.config.deterministic = enabled;
        self
    }

    pub fn build(self) -> Config {
        self.config
    }
}
