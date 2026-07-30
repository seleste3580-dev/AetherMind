//! ============================================================================
//! AetherMind
//! ----------------------------------------------------------------------------
//! Build and Version Information
//!
//! This module exposes compile-time metadata for diagnostics,
//! telemetry, debugging, and reproducible builds.
//!
//! ============================================================================

use core::fmt;

/// Framework name.
pub const FRAMEWORK: &str = "AetherMind";

/// Semantic Version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Package name.
pub const PACKAGE: &str = env!("CARGO_PKG_NAME");

/// Package authors.
pub const AUTHORS: &str = env!("CARGO_PKG_AUTHORS");

/// Package description.
pub const DESCRIPTION: &str = env!("CARGO_PKG_DESCRIPTION");

/// Current compilation target.
pub const TARGET_ARCH: &str = std::env::consts::ARCH;

/// Current operating system.
pub const TARGET_OS: &str = std::env::consts::OS;

/// Build profile.
#[cfg(debug_assertions)]
pub const BUILD_PROFILE: &str = "debug";

#[cfg(not(debug_assertions))]
pub const BUILD_PROFILE: &str = "release";

/// Version information.
#[derive(Debug, Clone)]
pub struct VersionInfo {
    pub framework: &'static str,
    pub version: &'static str,
    pub package: &'static str,
    pub authors: &'static str,
    pub description: &'static str,
    pub target_arch: &'static str,
    pub target_os: &'static str,
    pub build_profile: &'static str,
}

impl VersionInfo {
    /// Returns compile-time metadata.
    pub fn current() -> Self {
        Self {
            framework: FRAMEWORK,
            version: VERSION,
            package: PACKAGE,
            authors: AUTHORS,
            description: DESCRIPTION,
            target_arch: TARGET_ARCH,
            target_os: TARGET_OS,
            build_profile: BUILD_PROFILE,
        }
    }
}

impl fmt::Display for VersionInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Framework      : {}", self.framework)?;
        writeln!(f, "Version        : {}", self.version)?;
        writeln!(f, "Package        : {}", self.package)?;
        writeln!(f, "Description    : {}", self.description)?;
        writeln!(f, "Authors        : {}", self.authors)?;
        writeln!(f, "Architecture   : {}", self.target_arch)?;
        writeln!(f, "Operating Sys. : {}", self.target_os)?;
        writeln!(f, "Build Profile  : {}", self.build_profile)
    }
}

/// Prints version information.
pub fn print_version() {
    println!("{}", VersionInfo::current());
}
