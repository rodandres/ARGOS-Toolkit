<span class="argos-kicker">API REFERENCE <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">AUTO-GENERATED</span></span>

# API Reference

The API reference is generated directly from the ARGOS Toolkit source code and its NumPy-style docstrings via `mkdocstrings`.

## Package Map by Architectural Layer

| Layer | Package | Purpose |
|---|---|---|
| **L0: Foundations** | [`argos.frames`](frames.md) | Immutable `Frame` definitions and per-spacecraft rigid `TransformsManager` |
| **L0: Foundations** | [`argos.math` & `general_tools`](math_and_tools.md) | Quaternion/Euler/DCM conversions, attitude error, history lookup & SLERP |
| **L0: Foundations** | [`argos.environments`](environments.md) | `EnvironmentBase` and `ClassicalEnvironment` perturbation models |
| **L0: Foundations** | [`argos.maneuvers`](maneuvers.md) | `ImpulsiveManeuver` scheduled instant delta-v definitions |
| **L0: Foundations** | [`argos.cislunar_astrodynamics`](cislunar_astrodynamics.md) | Standalone CR3BP equations, STM, differential correction & continuation |
| **L1: Data & Numerics** | [`argos.general`](general.md) | Shared `@dataclass(slots=True)` DTOs, chunked `SimulationHistory`, constants |
| **L1: Data & Numerics** | [`argos.solvers`](solvers.md) | Unified `solve()` dispatcher (`CPP_RK45`, `NATIVE_RK45`, `SCIPY_RK45`) |
| **L1: Data & Numerics** | [`argos.cpp`](cpp.md) | C++17 GNC/Transition plugin compiler, SDK paths, and Python wrappers |
| **L2: Subsystems** | [`argos.faults`](faults.md) | `FaultMode`, `FaultEvent`, `FaultInjector`, `FaultManager`, sensor/RCS faults |
| **L2: Subsystems** | [`argos.sensors`](sensors.md) | `SensorBase`, error models, `Accelerometer`, `Gyroscope`, `AbsoluteSensor` |
| **L2: Subsystems** | [`argos.actuators`](actuators.md) | `ActuatorBase` and `RCSThruster` (PWM / bang-bang, C++ `RCSThrusterBank`) |
| **L2: Subsystems** | [`argos.navigation`](navigation.md) | `NavigationBase`, `IdealNavigation`, `CustomNavigation` |
| **L2: Subsystems** | [`argos.guidance`](guidance.md) | `GuidanceBase`, `ConstantReferenceGuidance`, `CustomGuidanceLaw` |
| **L2: Subsystems** | [`argos.controllers`](controllers.md) | `ControllerBase`, PD controllers, `ControlAllocatorBase`, RCS allocators |
| **L2: Subsystems** | [`argos.propagators`](propagators.md) | Native translational/rotational propagators and EOM functions |
| **L3: Orchestration** | [`argos.core`](core.md) | `Simulation`, `Spacecraft`, `MissionManager`, and built-in C++ transitions |
| **L3: Output** | [`argos.visualization`](visualization.md) | Matplotlib trajectory, attitude, GNC, state, and CR3BP plotting utilities |

!!! note "Regenerating API Stubs"
    Run `python scripts/generate_api_docs.py` from the repository root whenever you add or move Python modules under `src/argos/`. The script only refreshes `docs/api/*.md` and leaves `mkdocs.yml` and `docs/index.md` untouched.
