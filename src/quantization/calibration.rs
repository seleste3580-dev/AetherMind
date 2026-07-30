//! ============================================================================
//! AetherMind Quantization Calibration
//! ============================================================================
//
// Production-grade quantization calibration.
//
// Responsibilities:
//
// • Tensor range analysis
// • Scale computation
// • Zero-point computation
// • Calibration statistics
//
// Future:
//
// • KL-divergence calibration
// • Percentile calibration
// • Histogram calibration
// • Per-channel calibration
// • Dynamic calibration
//
// ============================================================================

use crate::tensor::Tensor;

/// Quantization parameters.
#[derive(Debug, Clone, Copy)]
pub struct QuantizationParameters {
    /// Quantization scale.
    pub scale: f32,

    /// Quantization zero point.
    pub zero_point: i8,

    /// Minimum observed value.
    pub min: f32,

    /// Maximum observed value.
    pub max: f32,
}

impl QuantizationParameters {
    /// Computes parameters from a floating-point tensor.
    pub fn from_tensor(tensor: &Tensor<f32>) -> Self {
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;

        for &value in tensor.data() {
            if value < min {
                min = value;
            }

            if value > max {
                max = value;
            }
        }

        let range = (max - min).max(f32::EPSILON);

        let scale = range / 255.0;

        let zero_point = (-min / scale).round().clamp(0.0, 255.0) as i32 - 128;

        Self {
            scale,

            zero_point: zero_point.clamp(-128, 127) as i8,

            min,

            max,
        }
    }
}

/// Calibration engine.
#[derive(Debug, Default)]
pub struct CalibrationEngine {
    parameters: Option<QuantizationParameters>,
}

impl CalibrationEngine {
    /// Creates a new calibration engine.
    pub fn new() -> Self {
        Self { parameters: None }
    }

    /// Calibrates a tensor.
    pub fn calibrate(&mut self, tensor: &Tensor<f32>) {
        self.parameters = Some(QuantizationParameters::from_tensor(tensor));
    }

    /// Returns calibration parameters.
    pub fn parameters(&self) -> Option<QuantizationParameters> {
        self.parameters
    }

    /// Returns true if calibration has been performed.
    pub fn is_calibrated(&self) -> bool {
        self.parameters.is_some()
    }

    /// Resets calibration.
    pub fn reset(&mut self) {
        self.parameters = None;
    }
}
