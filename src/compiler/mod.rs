//! ============================================================================
//! AetherMind Compiler
//! ============================================================================
//
// Production-grade compiler subsystem.
//
// Responsibilities:
//
// • Parse computational graphs
// • Lower graphs into IR
// • Optimize IR
// • Generate execution plans
// • Prepare backend execution
//
// Future:
//
// • LLVM backend
// • MLIR backend
// • CUDA code generation
// • Vulkan Compute
// • AOT compilation
// • JIT compilation
//
// ============================================================================

//=============================================================================
// Compiler Modules
//=============================================================================

pub mod ir;
pub mod lowering;
pub mod parser;
pub mod passes;

//=============================================================================
// Public Re-Exports
//=============================================================================

pub use ir::*;
pub use lowering::*;
pub use parser::*;
pub use passes::*;

//=============================================================================
// Metadata
//=============================================================================

/// Compiler version.
pub const COMPILER_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Compiler name.
pub const COMPILER_NAME: &str = "AetherMind Compiler";

//=============================================================================
// Compilation Target
//=============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompilationTarget {
    Native,

    Simd,

    LLVM,

    CUDA,

    Vulkan,

    Metal,

    OpenCL,

    WASM,
}

//=============================================================================
// Compiler State
//=============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompilerState {
    Idle,

    Parsing,

    Lowering,

    Optimizing,

    CodeGeneration,

    Finished,

    Failed,
}

//=============================================================================
// Compiler Configuration
//=============================================================================

#[derive(Debug, Clone)]
pub struct CompilerConfig {
    pub optimization: OptimizationLevel,

    pub target: CompilationTarget,

    pub debug_symbols: bool,

    pub verify_ir: bool,

    pub enable_statistics: bool,
}

impl CompilerConfig {
    /// Creates the default compiler configuration.
    pub fn new() -> Self {
        Self {
            optimization: OptimizationLevel::Standard,

            target: CompilationTarget::Native,

            debug_symbols: false,

            verify_ir: true,

            enable_statistics: true,
        }
    }

    /// Sets the optimization level.
    pub fn optimization(mut self, level: OptimizationLevel) -> Self {
        self.optimization = level;

        self
    }

    /// Sets the compilation target.
    pub fn target(mut self, target: CompilationTarget) -> Self {
        self.target = target;

        self
    }

    /// Enables debug symbols.
    pub fn debug(mut self, enabled: bool) -> Self {
        self.debug_symbols = enabled;

        self
    }

    /// Enables or disables IR verification.
    pub fn verify_ir(mut self, enabled: bool) -> Self {
        self.verify_ir = enabled;

        self
    }

    /// Enables compiler statistics.
    pub fn statistics(mut self, enabled: bool) -> Self {
        self.enable_statistics = enabled;

        self
    }
}

impl Default for CompilerConfig {
    fn default() -> Self {
        Self::new()
    }
}
