//! ============================================================================
//! AetherMind INT8 Quantization
//! ============================================================================
//
// Production-grade INT8 quantization.
//
// Responsibilities:
//
// • INT8 tensor representation
// • Affine quantization
// • Dequantization
// • Scale / zero-point management
//
// Future:
//
// • Per-channel quantization
// • Symmetric quantization
// • Dynamic quantization
// • Vectorized kernels
// • Hardware acceleration
//
// ============================================================================

use crate::tensor::Tensor;

/// Quantized INT8 tensor.
#[derive(Debug, Clone)]
pub struct Int8Tensor {
    data: Vec<i8>,

    shape: Vec<usize>,

    scale: f32,

    zero_point: i8,
}

impl Int8Tensor {
    /// Creates an empty tensor.
    pub fn new(shape: Vec<usize>, scale: f32, zero_point: i8) -> Self {
        let elements = shape.iter().product();

        Self {
            data: vec![0; elements],

            shape,

            scale,

            zero_point,
        }
    }

    /// Quantizes an f32 tensor.
    pub fn quantize(tensor: &Tensor<f32>, scale: f32, zero_point: i8) -> Self {
        let mut data = Vec::with_capacity(tensor.data().len());

        for &value in tensor.data() {
            let q = (value / scale).round() as i32 + zero_point as i32;

            data.push(q.clamp(-128, 127) as i8);
        }

        Self {
            data,

            shape: tensor.shape().to_vec(),

            scale,

            zero_point,
        }
    }

    /// Dequantizes to an f32 tensor.
    pub fn dequantize(&self) -> Tensor<f32> {
        let data = self
            .data
            .iter()
            .map(|&x| (x as f32 - self.zero_point as f32) * self.scale)
            .collect();

        Tensor::from_vec(data, self.shape.clone())
    }

    /// Returns the raw INT8 values.
    pub fn data(&self) -> &[i8] {
        &self.data
    }

    /// Returns the tensor shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the quantization scale.
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Returns the zero point.
    pub fn zero_point(&self) -> i8 {
        self.zero_point
    }
}
