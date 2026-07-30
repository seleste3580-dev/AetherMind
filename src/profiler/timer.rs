//! ============================================================================
//! AetherMind High-Resolution Timer
//! ============================================================================
//
// Production-grade timing utility.
//
// Responsibilities:
//
// • High-resolution timing
// • Elapsed time measurement
// • Performance profiling
//
// Future:
//
// • CPU cycle counters
// • Platform-specific timers
// • Hardware performance counters
//
// ============================================================================

use std::time::{Duration, Instant};

/// High-resolution timer.
#[derive(Debug, Clone)]
pub struct Timer {
    start: Instant,
}

impl Timer {
    /// Creates and starts a timer.
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
        }
    }

    /// Restarts the timer.
    pub fn restart(&mut self) {
        self.start = Instant::now();
    }

    /// Returns the elapsed duration.
    pub fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }

    /// Returns elapsed nanoseconds.
    pub fn elapsed_ns(&self) -> u128 {
        self.elapsed().as_nanos()
    }

    /// Returns elapsed microseconds.
    pub fn elapsed_us(&self) -> u128 {
        self.elapsed().as_micros()
    }

    /// Returns elapsed milliseconds.
    pub fn elapsed_ms(&self) -> u128 {
        self.elapsed().as_millis()
    }

    /// Returns elapsed seconds.
    pub fn elapsed_secs(&self) -> f64 {
        self.elapsed().as_secs_f64()
    }
}

impl Default for Timer {
    fn default() -> Self {
        Self::new()
    }
}
