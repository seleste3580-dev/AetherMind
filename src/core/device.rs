//! ============================================================================
//! AetherMind Device Abstraction
//! ============================================================================
//!
//! Defines the execution devices supported by the runtime.
//!
//! Every computation is executed on a Device.
//!
//! ============================================================================

use crate::error::Result;

/// Physical execution target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceType {
    Cpu,
    Embedded,
    Gpu,
    Accelerator,
    Remote,
}

/// Health state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceStatus {
    Offline,
    Initializing,
    Ready,
    Busy,
    Error,
}

/// Hardware capabilities.
#[derive(Debug, Clone)]
pub struct DeviceCapabilities {
    pub simd: bool,
    pub fp16: bool,
    pub fp32: bool,
    pub fp64: bool,
    pub int8: bool,
    pub threads: usize,
    pub memory_bytes: u64,
}

/// Every execution device implements this trait.
pub trait Device {
    /// Device name.
    fn name(&self) -> &'static str;

    /// Vendor.
    fn vendor(&self) -> &'static str;

    /// Device type.
    fn device_type(&self) -> DeviceType;

    /// Hardware capabilities.
    fn capabilities(&self) -> &DeviceCapabilities;

    /// Current status.
    fn status(&self) -> DeviceStatus;

    /// Initialize hardware.
    fn initialize(&mut self) -> Result<()>;

    /// Shutdown device.
    fn shutdown(&mut self) -> Result<()>;

    /// Synchronize outstanding work.
    fn synchronize(&self) -> Result<()>;
}

/// Generic CPU implementation.
#[derive(Debug)]
pub struct CpuDevice {
    name: &'static str,
    vendor: &'static str,
    status: DeviceStatus,
    capabilities: DeviceCapabilities,
}

impl CpuDevice {
    #[must_use]
    pub fn new() -> Self {
        Self {
            name: "Generic CPU",
            vendor: "AetherMind",
            status: DeviceStatus::Offline,
            capabilities: DeviceCapabilities {
                simd: true,
                fp16: true,
                fp32: true,
                fp64: true,
                int8: true,
                threads: std::thread::available_parallelism()
                    .map(|v| v.get())
                    .unwrap_or(1),
                memory_bytes: 0,
            },
        }
    }
}

impl Device for CpuDevice {
    fn name(&self) -> &'static str {
        self.name
    }

    fn vendor(&self) -> &'static str {
        self.vendor
    }

    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }

    fn capabilities(&self) -> &DeviceCapabilities {
        &self.capabilities
    }

    fn status(&self) -> DeviceStatus {
        self.status
    }

    fn initialize(&mut self) -> Result<()> {
        self.status = DeviceStatus::Ready;
        Ok(())
    }

    fn shutdown(&mut self) -> Result<()> {
        self.status = DeviceStatus::Offline;
        Ok(())
    }

    fn synchronize(&self) -> Result<()> {
        Ok(())
    }
}

impl Default for CpuDevice {
    fn default() -> Self {
        Self::new()
    }
}
