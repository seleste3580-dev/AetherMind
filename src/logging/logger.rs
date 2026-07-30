//! ============================================================================
//! AetherMind Logger
//! ============================================================================
//
// Production-grade logging.
//
// Responsibilities:
//
// • Structured logging
// • Log levels
// • Timestamped messages
// • Console output
//
// Future:
//
// • File logging
// • Async logging
// • JSON logs
// • Remote logging
//
// ============================================================================

use std::time::SystemTime;

/// Logging level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LogLevel {
    Trace,

    Debug,

    Info,

    Warn,

    Error,
}

/// Logger.
#[derive(Debug, Clone)]
pub struct Logger {
    level: LogLevel,
}

impl Logger {
    /// Creates a new logger.
    pub fn new(level: LogLevel) -> Self {
        Self { level }
    }

    /// Returns the configured log level.
    pub fn level(&self) -> LogLevel {
        self.level
    }

    /// Updates the log level.
    pub fn set_level(&mut self, level: LogLevel) {
        self.level = level;
    }

    /// Logs a message.
    pub fn log(&self, level: LogLevel, message: impl AsRef<str>) {
        if level >= self.level {
            println!(
                "[{:?}] {:?}: {}",
                SystemTime::now(),
                level,
                message.as_ref(),
            );
        }
    }

    pub fn trace(&self, message: impl AsRef<str>) {
        self.log(LogLevel::Trace, message);
    }

    pub fn debug(&self, message: impl AsRef<str>) {
        self.log(LogLevel::Debug, message);
    }

    pub fn info(&self, message: impl AsRef<str>) {
        self.log(LogLevel::Info, message);
    }

    pub fn warn(&self, message: impl AsRef<str>) {
        self.log(LogLevel::Warn, message);
    }

    pub fn error(&self, message: impl AsRef<str>) {
        self.log(LogLevel::Error, message);
    }
}

impl Default for Logger {
    fn default() -> Self {
        Self::new(LogLevel::Info)
    }
}
