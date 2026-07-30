//! ============================================================================
//! AetherMind
//! ----------------------------------------------------------------------------
//! Production-grade error definitions.
//!
//! All public APIs return `Result<T, Error>`.
//!
//! ============================================================================

use core::fmt;

/// Standard result type used throughout AetherMind.
pub type Result<T> = core::result::Result<T, Error>;

/// Main error type used throughout the framework.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    InvalidArgument(String),

    InvalidShape,

    InvalidDimension,

    DimensionMismatch,

    InvalidStride,

    InvalidLayout,

    IndexOutOfBounds,

    AllocationFailure,

    OutOfMemory,

    BufferOverflow,

    ArithmeticOverflow,

    DivideByZero,

    InvalidOperation,

    InvalidDataType,

    UnsupportedOperation,

    InvalidConfiguration,

    BackendUnavailable,

    DeviceUnavailable,

    GraphCycleDetected,

    KernelFailure,

    SerializationFailure,

    DeserializationFailure,

    InvalidWeights,

    QuantizationFailure,

    RuntimeFailure,

    SchedulerFailure,

    Timeout,

    Io,

    Unknown,
}

/// Backwards-compatible alias.
pub type AetherError = Error;

impl fmt::Display for Error {
    fn fmt(
        &self,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        match self {
            Self::InvalidArgument(msg) => {
                write!(f, "invalid argument: {msg}")
            }

            Self::InvalidShape => {
                write!(f, "invalid tensor shape")
            }

            Self::InvalidDimension => {
                write!(f, "invalid dimension")
            }

            Self::DimensionMismatch => {
                write!(f, "tensor dimensions do not match")
            }

            Self::InvalidStride => {
                write!(f, "invalid tensor stride")
            }

            Self::InvalidLayout => {
                write!(f, "invalid tensor layout")
            }

            Self::IndexOutOfBounds => {
                write!(f, "index out of bounds")
            }

            Self::AllocationFailure => {
                write!(f, "memory allocation failed")
            }

            Self::OutOfMemory => {
                write!(f, "out of memory")
            }

            Self::BufferOverflow => {
                write!(f, "buffer overflow")
            }

            Self::ArithmeticOverflow => {
                write!(f, "arithmetic overflow")
            }

            Self::DivideByZero => {
                write!(f, "division by zero")
            }

            Self::InvalidOperation => {
                write!(f, "invalid operation")
            }

            Self::InvalidDataType => {
                write!(f, "invalid data type")
            }

            Self::UnsupportedOperation => {
                write!(f, "unsupported operation")
            }

            Self::InvalidConfiguration => {
                write!(f, "invalid configuration")
            }

            Self::BackendUnavailable => {
                write!(f, "backend unavailable")
            }

            Self::DeviceUnavailable => {
                write!(f, "device unavailable")
            }

            Self::GraphCycleDetected => {
                write!(f, "graph cycle detected")
            }

            Self::KernelFailure => {
                write!(f, "kernel failure")
            }

            Self::SerializationFailure => {
                write!(f, "serialization failure")
            }

            Self::DeserializationFailure => {
                write!(f, "deserialization failure")
            }

            Self::InvalidWeights => {
                write!(f, "invalid weights")
            }

            Self::QuantizationFailure => {
                write!(f, "quantization failure")
            }

            Self::RuntimeFailure => {
                write!(f, "runtime failure")
            }

            Self::SchedulerFailure => {
                write!(f, "scheduler failure")
            }

            Self::Timeout => {
                write!(f, "timeout")
            }

            Self::Io => {
                write!(f, "I/O error")
            }

            Self::Unknown => {
                write!(f, "unknown error")
            }
        }
    }
}

impl std::error::Error for Error {}
