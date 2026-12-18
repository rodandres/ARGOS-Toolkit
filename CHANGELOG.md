# Changelog

All notable changes to **ARGOS Toolkit** (`argos-toolkit`) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-17

### Added
- **Core Simulation Engine (`argos.core`)**:
  - Multi-spacecraft, multi-rate `Simulation` orchestrator with independent per-spacecraft `Spacecraft` containers.
  - Phase-based `MissionManager` finite-state machine supporting conditional `MissionPhase` transitions.
- **Propagators & Solvers (`argos.propagators`, `argos.solvers`, `argos._cpp`)**:
  - 6-DOF translational (Relative Two-Body, CR3BP) and rotational (rigid-body quaternion) propagators.
  - Unified `solve()` dispatcher supporting `NATIVE_RK45`, `SCIPY_RK45`, and compiled C++17 `CPP_RK45`.
- **C++17 Acceleration & SDK (`cpp/argos`, `argos.cpp`)**:
  - Compiled pybind11 C++17 module (`argos._cpp`) accelerating RK45 integration, dynamics models, `RCSThrusterBank`, sensors, GNC laws, and mission transitions.
  - Pluggable C++ GNC SDK and dynamic shared-library loader for custom compiled user algorithms.
- **GNC, Hardware, Maneuvers & Faults**:
  - Modular `SensorBase` pipeline with `Accelerometer`, `Gyroscope`, absolute sensors, and configurable error models (bias, white noise, random walk, saturation, quantization).
  - `RCSThruster` PWM / bang-bang force and torque actuator model.
  - Extensible `NavigationBase`, `GuidanceBase`, `ControllerBase`, and `ControlAllocatorBase` interfaces with built-in ideal/constant/PD/allocator laws.
  - `ImpulsiveManeuver` scheduled instant $\Delta v$ execution.
  - `FaultManager`, `FaultEvent`, `FaultInjector`, and sensor/actuator `FaultMode` library.
- **Reference Frames & Math (`argos.frames`, `argos.math`, `argos.general`)**:
  - Rigid transform graph (`TransformsManager`), scalar-last quaternion utilities, and chunked NPZ/CSV `SimulationHistory` storage.
- **Cislunar Astrodynamics (`argos.cislunar_astrodynamics`)**:
  - Standalone CR3BP equations of motion, Jacobi constant, Lagrange points, Jacobian, STM propagation, differential correction, and Lyapunov/Halo orbit-family continuation.
- **Visualization (`argos.visualization`)**:
  - Matplotlib plotting utilities for 2D/3D trajectories, attitude & state variables, GNC telemetry, and CR3BP orbit families.
- **Packaging, CI/CD & Documentation**:
  - Python 3.11–3.14 support via `scikit-build-core` and `cibuildwheel` release workflow.
  - Automated `ruff` linting/formatting and cross-platform `pytest` CI workflows.
  - Full MkDocs Material documentation site with user guides, component catalog, runnable examples, benchmarks, roadmap, citation, and auto-generated API reference.
