//! ============================================================================
//! AetherMind Logging Subsystem
//! ============================================================================
//
// Production-grade logging framework.
//
// Responsibilities:
//
// • Structured logging
// • Log level filtering
// • Runtime diagnostics
// • Logging abstraction
//
// Future:
//
// • Async logging
// • File logging
// • JSON logging
// • Remote logging
// • Log rotation
//
// ============================================================================

//=============================================================================
// Modules
//=============================================================================

pub mod logger;

//=============================================================================
// Public Re-Exports
//=============================================================================

pub use logger::*;

//=============================================================================
// Metadata
//=============================================================================

/// Logging subsystem name.
pub const LOGGING_NAME: &str = "AetherMind Logging";

/// Logging subsystem version.
pub const LOGGING_VERSION: &str = env!("CARGO_PKG_VERSION");

//=============================================================================
// Logging State
//=============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoggingState {
    Disabled,

    Enabled,
}

//=============================================================================
// Logger Trait
//=============================================================================

/// Common logging interface.
pub trait Logging {
    /// Logs a message.
    fn log(&self, level: LogLevel, message: impl AsRef<str>);

    /// Returns the current log level.
    fn level(&self) -> LogLevel;

    /// Updates the log level.
    fn set_level(&mut self, level: LogLevel);
}

//=============================================================================
// Default Logging
//=============================================================================

#[derive(Debug)]
pub struct DefaultLogging {
    logger: Logger,

    state: LoggingState,
}

impl DefaultLogging {
    /// Creates a new logging instance.
    pub fn new() -> Self {
        Self {
            logger: Logger::default(),

            state: LoggingState::Enabled,
        }
    }

    /// Returns the current logging state.
    pub fn state(&self) -> LoggingState {
        self.state
    }

    /// Enables logging.
    pub fn enable(&mut self) {
        self.state = LoggingState::Enabled;
    }

    /// Disables logging.
    pub fn disable(&mut self) {
        self.state = LoggingState::Disabled;
    }
}

impl Default for DefaultLogging {
    fn default() -> Self {
        Self::new()
    }
}

impl Logging for DefaultLogging {
    fn log(&self, level: LogLevel, message: impl AsRef<str>) {
        if self.state == LoggingState::Enabled {
            self.logger.log(level, message);
        }
    }

    fn level(&self) -> LogLevel {
        self.logger.level()
    }

    fn set_level(&mut self, level: LogLevel) {
        self.logger.set_level(level);
    }
}
