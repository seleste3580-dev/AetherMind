//! ============================================================================
//! AetherMind Neural Network Module
//! ============================================================================
//
// Production-grade neural network framework.
//
// This module provides:
//
// • Dense layers
// • Convolutional layers
// • Recurrent layers
// • Transformer layers
// • Attention mechanisms
// • Normalization layers
// • Embedding layers
// • Loss functions
// • Residual connections
//
// Future:
//
// • Diffusion models
// • Graph Neural Networks
// • Capsule Networks
// • Mixture-of-Experts
// • Reinforcement Learning
//
// ============================================================================

//=============================================================================
// Core Traits
//=============================================================================

pub mod layer;

//=============================================================================
// Feed Forward
//=============================================================================

pub mod dense;
pub mod dropout;

//=============================================================================
// Normalization
//=============================================================================

pub mod batchnorm;
pub mod layernorm;

//=============================================================================
// Embeddings
//=============================================================================

pub mod embedding;

//=============================================================================
// Convolution
//=============================================================================

pub mod conv1d;
pub mod conv2d;
pub mod conv3d;
pub mod depthwise;

//=============================================================================
// Recurrent Networks
//=============================================================================

pub mod gru;
pub mod lstm;
pub mod rnn;

//=============================================================================
// Transformer Components
//=============================================================================

pub mod attention;
pub mod multihead_attention;
pub mod residual;
pub mod softmax;
pub mod transformer;

//=============================================================================
// Training
//=============================================================================

pub mod loss;

//=============================================================================
// Public Re-exports
//=============================================================================

pub use attention::*;
pub use batchnorm::*;
pub use conv1d::*;
pub use conv2d::*;
pub use conv3d::*;
pub use dense::*;
pub use depthwise::*;
pub use dropout::*;
pub use embedding::*;
pub use gru::*;
pub use layer::*;
pub use layernorm::*;
pub use loss::*;
pub use lstm::*;
pub use multihead_attention::*;
pub use residual::*;
pub use rnn::*;
pub use softmax::*;
pub use transformer::*;

/// Current neural module version.
pub const NN_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Neural framework name.
pub const FRAMEWORK_NAME: &str = "AetherMind";

/// Neural framework author.
pub const FRAMEWORK_AUTHOR: &str = env!("CARGO_PKG_AUTHORS");

/// Supported execution backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Native,

    Simd,

    Cuda,

    Vulkan,

    Metal,

    OpenCL,
}

/// Supported numerical precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    FP16,

    BF16,

    FP32,

    FP64,

    INT8,

    INT4,
}

/// Execution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    Training,

    Inference,
}
