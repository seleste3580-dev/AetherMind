# AetherMind

AetherMind is an experimental neural network and machine learning framework written entirely in Rust.

The long-term goal of the project is to provide a modern, modular framework for building and executing machine learning models while exploring efficient implementations of tensors, computational graphs, optimization algorithms, numerical kernels, scheduling, memory management, and hardware acceleration.

## Current Status

⚠️ This project is under active development.

The API is unstable and many components are still being implemented and integrated. Breaking changes are expected.

Current work includes:

- Tensor system
- Mathematical utilities
- Neural network layers
- Optimizers
- Computational graph
- Runtime
- Memory management
- Compiler infrastructure
- Dataset handling
- Serialization
- Quantization
- Logging and profiling
- SIMD support

Compilation is currently in progress as the various subsystems are being integrated.

## Project Structure

```
src/
├── backend/
├── compiler/
├── core/
├── datasets/
├── graph/
├── io/
├── kernel/
├── logging/
├── math/
├── memory/
├── nn/
├── optimizer/
├── profiler/
├── quantization/
├── runtime/
├── scheduler/
├── serialization/
├── simd/
├── telemetry/
├── tensor/
├── testing/
└── utils/
```

## Goals

- Modular architecture
- Generic tensor implementation
- Hardware abstraction
- CPU optimization
- Future GPU support
- Extensible compiler pipeline
- Learning-oriented codebase

## License

Licensed under the MIT License.
