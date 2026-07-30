//! ============================================================================
//! AetherMind Engine
//! ============================================================================
//
// The Engine is the heart of the AetherMind runtime.
//
// Responsibilities
//
// • Runtime lifecycle
// • Device management
// • Service registration
// • Session management
// • Statistics
// • Backend coordination
//
// ============================================================================

use std::collections::HashMap;

use crate::{
    core::{Backend, Device, EngineStatus, ExecutionContext, RuntimeStatistics, Service},
    error::Result,
};

/// Main execution engine.
pub struct Engine {
    context: ExecutionContext,

    status: EngineStatus,

    devices: HashMap<String, Box<dyn Device>>,

    backends: HashMap<String, Box<dyn Backend>>,

    services: HashMap<String, Box<dyn Service>>,

    statistics: RuntimeStatistics,
}

impl Engine {
    /// Create a new engine.
    pub fn new(context: ExecutionContext) -> Self {
        Self {
            context,

            status: EngineStatus::Offline,

            devices: HashMap::new(),

            backends: HashMap::new(),

            services: HashMap::new(),

            statistics: RuntimeStatistics::default(),
        }
    }

    //---------------------------------------------------------
    // Status
    //---------------------------------------------------------

    pub fn status(&self) -> EngineStatus {
        self.status
    }

    //---------------------------------------------------------
    // Context
    //---------------------------------------------------------

    pub fn context(&self) -> &ExecutionContext {
        &self.context
    }

    pub fn context_mut(&mut self) -> &mut ExecutionContext {
        &mut self.context
    }

    //---------------------------------------------------------
    // Devices
    //---------------------------------------------------------

    pub fn register_device<D>(&mut self, device: D)
    where
        D: Device + 'static,
    {
        self.devices.insert(device.name().into(), Box::new(device));
    }

    pub fn unregister_device(&mut self, name: &str) {
        self.devices.remove(name);
    }

    pub fn device_count(&self) -> usize {
        self.devices.len()
    }

    //---------------------------------------------------------
    // Services
    //---------------------------------------------------------

    pub fn register_service<S>(&mut self, service: S)
    where
        S: Service + 'static,
    {
        self.services
            .insert(service.name().into(), Box::new(service));
    }

    pub fn service_count(&self) -> usize {
        self.services.len()
    }

    //---------------------------------------------------------
    // Backends
    //---------------------------------------------------------

    pub fn register_backend<B>(&mut self, backend: B)
    where
        B: Backend + 'static,
    {
        self.backends
            .insert(backend.backend_name().into(), Box::new(backend));
    }

    pub fn backend_count(&self) -> usize {
        self.backends.len()
    }

    //---------------------------------------------------------
    // Lifecycle
    //---------------------------------------------------------

    pub fn initialize(&mut self) -> Result<()> {
        self.status = EngineStatus::Busy;

        for device in self.devices.values_mut() {
            device.initialize()?;
        }

        for backend in self.backends.values_mut() {
            backend.initialize();
        }

        for service in self.services.values_mut() {
            service.initialize();
        }

        self.status = EngineStatus::Idle;

        Ok(())
    }

    pub fn shutdown(&mut self) -> Result<()> {
        for service in self.services.values_mut() {
            service.shutdown();
        }

        for backend in self.backends.values_mut() {
            backend.shutdown();
        }

        for device in self.devices.values_mut() {
            device.shutdown()?;
        }

        self.status = EngineStatus::Offline;

        Ok(())
    }

    //---------------------------------------------------------
    // Statistics
    //---------------------------------------------------------

    pub fn statistics(&self) -> &RuntimeStatistics {
        &self.statistics
    }
}
