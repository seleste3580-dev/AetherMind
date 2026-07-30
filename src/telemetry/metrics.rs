//! ============================================================================
//! AetherMind Telemetry Metrics
//! ============================================================================
//
// Production-grade telemetry metrics.
//
// Responsibilities:
//
// • Runtime metrics
// • Performance counters
// • Memory statistics
// • Timing information
//
// Future:
//
// • Prometheus exporter
// • OpenTelemetry integration
// • JSON metrics
// • Distributed telemetry
//
// ============================================================================

use std::time::{Duration, Instant};

/// Runtime metrics.
#[derive(Debug, Clone)]
pub struct Metrics {
    start_time: Instant,

    operations: u64,

    bytes_processed: u64,
}

impl Metrics {
    /// Creates a new metrics collector.
    pub fn new() -> Self {
        Self {
            start_time: Instant::now(),

            operations: 0,

            bytes_processed: 0,
        }
    }

    /// Records one operation.
    pub fn record_operation(&mut self) {
        self.operations += 1;
    }

    /// Records processed bytes.
    pub fn record_bytes(&mut self, bytes: u64) {
        self.bytes_processed += bytes;
    }

    /// Returns total operations.
    pub fn operations(&self) -> u64 {
        self.operations
    }

    /// Returns processed bytes.
    pub fn bytes_processed(&self) -> u64 {
        self.bytes_processed
    }

    /// Returns uptime.
    pub fn uptime(&self) -> Duration {
        self.start_time.elapsed()
    }

    /// Resets metrics.
    pub fn reset(&mut self) {
        self.start_time = Instant::now();
        self.operations = 0;
        self.bytes_processed = 0;
    }
}

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}
