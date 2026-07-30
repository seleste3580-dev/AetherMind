//! ============================================================================
//! AetherMind Telemetry Subsystem
//! ============================================================================
//
// Production-grade telemetry framework.
//
// Responsibilities:
//
// • Runtime metrics
// • Performance monitoring
// • Resource statistics
// • Telemetry abstraction
//
// Future:
//
// • Prometheus exporter
// • OpenTelemetry integration
// • Distributed telemetry
// • Event tracing
//
// ============================================================================

//=============================================================================
// Modules
//=============================================================================

pub mod metrics;

//=============================================================================
// Public Re-Exports
//=============================================================================

pub use metrics::*;

//=============================================================================
// Metadata
//=============================================================================

/// Telemetry subsystem name.
pub const TELEMETRY_NAME: &str = "AetherMind Telemetry";

/// Telemetry subsystem version.
pub const TELEMETRY_VERSION: &str = env!("CARGO_PKG_VERSION");

//=============================================================================
// Telemetry State
//=============================================================================

/// Telemetry collector state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TelemetryState {
    Disabled,

    Enabled,

    Collecting,
}

//=============================================================================
// Telemetry Trait
//=============================================================================

/// Common telemetry interface.
pub trait Telemetry {
    /// Starts telemetry collection.
    fn start(&mut self);

    /// Stops telemetry collection.
    fn stop(&mut self);

    /// Resets collected metrics.
    fn reset(&mut self);

    /// Returns the telemetry state.
    fn state(&self) -> TelemetryState;

    /// Returns the collected metrics.
    fn metrics(&self) -> &Metrics;
}

//=============================================================================
// Default Telemetry
//=============================================================================

#[derive(Debug, Default)]
pub struct DefaultTelemetry {
    state: TelemetryState,

    metrics: Metrics,
}

impl DefaultTelemetry {
    /// Creates a new telemetry collector.
    pub fn new() -> Self {
        Self {
            state: TelemetryState::Disabled,

            metrics: Metrics::new(),
        }
    }
}

impl Telemetry for DefaultTelemetry {
    fn start(&mut self) {
        self.state = TelemetryState::Collecting;
    }

    fn stop(&mut self) {
        self.state = TelemetryState::Disabled;
    }

    fn reset(&mut self) {
        self.metrics.reset();
    }

    fn state(&self) -> TelemetryState {
        self.state
    }

    fn metrics(&self) -> &Metrics {
        &self.metrics
    }
}
