//! ============================================================================
//! AetherMind Benchmark Framework
//! ============================================================================
//
// Production-grade benchmarking.
//
// Responsibilities:
//
// • Function benchmarking
// • Execution timing
// • Performance reporting
//
// Future:
//
// • Statistical benchmarking
// • Warm-up iterations
// • Percentiles
// • Throughput measurement
//
// ============================================================================

use std::time::Duration;

use crate::profiler::Timer;

/// Benchmark result.
#[derive(Debug, Clone)]
pub struct BenchmarkResult {
    name: String,

    duration: Duration,
}

impl BenchmarkResult {
    /// Returns the benchmark name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the measured duration.
    pub fn duration(&self) -> Duration {
        self.duration
    }
}

/// Benchmark runner.
#[derive(Debug, Default)]
pub struct Benchmark;

impl Benchmark {
    /// Runs a benchmark.
    pub fn run<F>(name: impl Into<String>, mut function: F) -> BenchmarkResult
    where
        F: FnMut(),
    {
        let timer = Timer::new();

        function();

        BenchmarkResult {
            name: name.into(),

            duration: timer.elapsed(),
        }
    }
}
