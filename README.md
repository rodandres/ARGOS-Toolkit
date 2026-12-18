<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/argos-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/argos-logo-light.svg">
    <img alt="ARGOS Toolkit" src="docs/assets/argos-logo-light.svg" width="360">
  </picture>
</p>

# ARGOS Toolkit

**ARGOS Toolkit** (*Aerospace Research for GNC Operational Scenarios*) is a modular **Python & C++17** framework for **6-DOF spacecraft simulation, Guidance, Navigation, and Control (GNC) research, fault injection, and cislunar astrodynamics**.

The toolkit is built around a **mission-oriented simulation architecture**, where spacecraft, physical hardware models, GNC algorithms, numerical propagators, mission phases, impulsive maneuvers, and fault events can be assembled and executed within a unified multi-spacecraft environment.

---

[![Tests & Lint](https://github.com/rodandres/ARGOS-GNC-Toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/rodandres/ARGOS-GNC-Toolkit/actions/workflows/tests.yml)
[![Docs Build](https://github.com/rodandres/ARGOS-GNC-Toolkit/actions/workflows/docs.yml/badge.svg)](https://rodandres.github.io/ARGOS-GNC-Toolkit/)
[![PyPI version](https://img.shields.io/pypi/v/argos-gnc)](https://pypi.org/project/argos-gnc/)
[![Python](https://img.shields.io/badge/Python-3.11%20%E2%80%93%203.14-blue)](https://www.python.org/)
[![C++17](https://img.shields.io/badge/Backend-C%2B%2B17%20%2F%20pybind11-00599C)](https://rodandres.github.io/ARGOS-GNC-Toolkit/guides/python_and_cpp/)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue)](LICENSE)
[![Citation](https://img.shields.io/badge/Citation-CITATION.cff-informational)](CITATION.cff)

---

## Documentation

Full documentation is hosted at **[rodandres.github.io/ARGOS-GNC-Toolkit](https://rodandres.github.io/ARGOS-GNC-Toolkit/)**:

| Section | Description |
| :--- | :--- |
| **[Getting Started](https://rodandres.github.io/ARGOS-GNC-Toolkit/guides/getting_started/)** | Installation, prerequisites, and your first 6-DOF spacecraft simulation. |
| **[How ARGOS Works](https://rodandres.github.io/ARGOS-GNC-Toolkit/guides/architecture_and_workflow/)** | Tick loop, multi-rate GNC timing, SI units, quaternions, and reference frames. |
| **[Using Python & C++](https://rodandres.github.io/ARGOS-GNC-Toolkit/guides/python_and_cpp/)** | Transparent C++17 acceleration (`argos._cpp`) and custom C++ GNC SDK plugins. |
| **[Built-in Components](https://rodandres.github.io/ARGOS-GNC-Toolkit/components/)** | Catalog of propagators, sensors, RCS thrusters, GNC laws, transitions, and faults. |
| **[Runnable Examples](https://rodandres.github.io/ARGOS-GNC-Toolkit/examples/)** | Complete Python scripts, notebooks, and output plots for Examples 1–6 & CR3BP. |
| **[Benchmarks & Performance](https://rodandres.github.io/ARGOS-GNC-Toolkit/guides/benchmarks/)** | Chunked NPZ memory benchmarks and Python vs. C++17 runtime profiles. |
| **[API Reference](https://rodandres.github.io/ARGOS-GNC-Toolkit/api/)** | Auto-generated module-by-module API documentation (`mkdocstrings`). |
| **[Future Work & Limitations](https://rodandres.github.io/ARGOS-GNC-Toolkit/project/roadmap_and_limitations/)** | Current `v0.1.0` boundaries and phased roadmap (`v0.2.0` – `v0.4.0`). |
| **[Contributing](https://rodandres.github.io/ARGOS-GNC-Toolkit/project/contributing/)** | Developer setup, `ruff` / `pytest` / `mkdocs` workflow, and architectural invariants. |
| **[Citation & Publications](https://rodandres.github.io/ARGOS-GNC-Toolkit/project/citation_and_publications/)** | BibTeX, `CITATION.cff`, creator profile, and foundational references. |

---

## Why ARGOS?

Spacecraft GNC research requires combining orbital & attitude dynamics, sensors, estimation, guidance, control, actuation, numerical integration, mission state machines, fault injection, and telemetry post-processing.

Instead of rebuilding simulation infrastructure for every study, ARGOS provides a **mission-oriented architecture** in which a spacecraft can transition dynamically across distinct `MissionPhase` configurations—each with its own GNC laws, propagators, and update rates:

```text
Mission Phase 1 (e.g., Coast / Acquisition)
    ├── Navigation · Guidance · Control · Allocation · Propagation
    │
    ▼  Transition Condition (time, state, relative range, or custom C++/Python guard)
Mission Phase 2 (e.g., Approach / Pointing)
    ├── Navigation · Guidance · Control · Allocation · Propagation
    │
    ▼  Transition Condition
Mission Phase 3 (e.g., Proximity / Safe Mode)
```

---

## Core Architecture & Capabilities

- **Multi-Spacecraft, Multi-Rate Simulation (`argos.core`)**: Run one or more independent `Spacecraft` instances in a shared `Simulation` with independent master/propagation/GNC rates and inter-spacecraft state awareness.
- **Mission Phase FSM (`MissionManager`)**: Swap active GNC laws, propagators, and update intervals on the fly via conditional `MissionPhase` transitions.
- **6-DOF Propagation & Solvers (`argos.propagators`, `argos.solvers`)**: Relative Two-Body, Earth–Moon CR3BP, and rigid-body scalar-last quaternion rotational dynamics integrated with `CPP_RK45`, `NATIVE_RK45`, or `SCIPY_RK45`.
- **Transparent C++17 Acceleration (`cpp/argos`, `argos.cpp`)**: Compiled pybind11 hot paths (`argos._cpp`) accelerate RK45 integration, `RCSThrusterBank` PWM/fault evaluation, sensor banks, built-in GNC laws, and mission transitions—plus a dynamic C++ GNC SDK for custom compiled user algorithms.
- **Hardware, Maneuvers & Fault Injection (`argos.sensors`, `argos.actuators`, `argos.maneuvers`, `argos.faults`)**: `Accelerometer`, `Gyroscope`, absolute sensors with configurable error models, PWM/bang-bang `RCSThruster`s, scheduled `ImpulsiveManeuver`s, and event-driven `FaultManager` fault injection.
- **Cislunar Astrodynamics (`argos.cislunar_astrodynamics`)**: Standalone CR3BP equations of motion, Jacobi constant, Lagrange points, Jacobian, STM propagation, differential correction, and Lyapunov/Halo/NRHO orbit-family continuation.
- **Chunked Telemetry & Visualization (`argos.general`, `argos.visualization`)**: Low-memory chunked NPZ/CSV `SimulationHistory` (7.6× lower peak RAM) and dark-themed Matplotlib plotters for 2D/3D trajectories, attitude, GNC outputs, and CR3BP families.

---

## Installation

ARGOS requires **Python 3.11 – 3.14** (plus a **C++17 compiler** and **CMake 3.18+** when building from source).

### Install from PyPI

```bash
pip install argos-gnc
```

> **Note:** The PyPI distribution name is `argos-gnc`; once installed, import the package as `import argos`.

### Clone & Install from Source (Editable Mode)

```bash
git clone https://github.com/rodandres/ARGOS-GNC-Toolkit.git
cd ARGOS-GNC-Toolkit
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .
```

### Development & Documentation Dependencies

```bash
python -m pip install -e ".[dev,docs]"
```

After editing C++17 files under `cpp/argos/` or `CMakeLists.txt`, rebuild the `argos._cpp` extension:

```bash
python -m pip install -e . --no-build-isolation
```

Verify the installation:

```bash
python -c "import argos, argos._cpp; print(argos.__file__)"
```

---

## Quick Start & Examples

Runnable Python scripts (`examples/py/`) and Jupyter notebooks (`examples/ipynb/`) walk through every major feature of the toolkit:

| Example | Topic | Docs Page |
| :--- | :--- | :--- |
| **Example 1** | 3-axis Attitude GNC (Sensors → Nav → Guid → PD → RCS Allocation) | [View Guide & Plots](https://rodandres.github.io/ARGOS-GNC-Toolkit/examples/example_1/) |
| **Example 2** | Multi-Spacecraft 2-Body Translational Simulation | [View Guide & Plots](https://rodandres.github.io/ARGOS-GNC-Toolkit/examples/example_2/) |
| **Example 3** | Earth–Moon CR3BP Trajectory Propagation | [View Guide & Plots](https://rodandres.github.io/ARGOS-GNC-Toolkit/examples/example_3/) |
| **Example 4** | Multi-Phase Mission & Conditional Transitions | [View Guide & Plots](https://rodandres.github.io/ARGOS-GNC-Toolkit/examples/example_4/) |
| **Example 5** | Actuator Fault Injection & Impulsive Maneuvers | [View Guide & Plots](https://rodandres.github.io/ARGOS-GNC-Toolkit/examples/example_5/) |
| **Example 6** | Compiled C++17 GNC Pipeline & Custom C++ Transitions | [View Guide & Plots](https://rodandres.github.io/ARGOS-GNC-Toolkit/examples/example_6/) |
| **CR3BP Continuation** | Earth–Moon $L_2$ Lyapunov & Halo / NRHO Orbit Families | [View Guide & Plots](https://rodandres.github.io/ARGOS-GNC-Toolkit/examples/cr3bp_continuation/) |

Run any example directly from the repository root:

```bash
python examples/py/example_1.py
```

---

## Project Structure

```text
ARGOS-GNC-Toolkit/
├── src/argos/
│   ├── core/                     # Simulation, Spacecraft, MissionManager, Transitions
│   ├── general/                  # DTOs, chunked NPZ/CSV SimulationHistory, constants
│   ├── frames/                   # Immutable Frame definitions & TransformsManager
│   ├── propagators/              # Translational/rotational propagators & EOMs
│   ├── solvers/                  # Unified solve() (CPP_RK45, NATIVE_RK45, SCIPY_RK45)
│   ├── cpp/                      # C++ GNC SDK wrappers & dynamic plugin loader
│   ├── environments/              # Space environment & disturbance torque models
│   ├── sensors/                  # SensorBase, IMU (Accelerometer, Gyroscope), error models
│   ├── actuators/                # ActuatorBase & PWM/bang-bang RCSThruster
│   ├── navigation/               # NavigationBase & estimation laws
│   ├── guidance/                 # GuidanceBase & reference laws
│   ├── controllers/              # ControllerBase (PD) & ControlAllocatorBase
│   ├── faults/                   # FaultManager, FaultEvent, FaultInjector, FaultModes
│   ├── maneuvers/                # Scheduled ImpulsiveManeuver definitions
│   ├── cislunar_astrodynamics/   # CR3BP, STM, differential correction, Halo continuation
│   └── visualization/            # Trajectory, state, GNC, and CR3BP Matplotlib plots
├── cpp/argos/                    # C++17 RK45, dynamics, RCSThrusterBank, pybind11 bindings
├── examples/                     # Runnable Python scripts (py/) and notebooks (ipynb/)
├── tests/                        # Unit, C++ parity, import, and integration test suites
├── docs/                         # MkDocs Material documentation source
├── scripts/                      # API docs & example plot generation scripts
├── pyproject.toml                # scikit-build-core, ruff, pytest, and package metadata
├── mkdocs.yml                    # Documentation site configuration
├── CITATION.cff                  # Academic citation metadata
├── CHANGELOG.md                  # Release history
├── CONTRIBUTING.md               # Developer & community contribution guide
└── LICENSE                       # Apache License 2.0
```

---

## Testing, Linting & Local Docs

```bash
# Run the full automated test suite
MPLBACKEND=Agg pytest -q

# Check code style and formatting
ruff check src tests
ruff format --check src tests

# Build and preview the documentation locally
mkdocs build --strict
mkdocs serve
```

---

## Future Work & Current Limitations

ARGOS `v0.1.0` is a research and engineering simulation framework (not flight-qualified software). Planned releases (`v0.2.0` – `v0.4.0`) expand the platform with:

- **Time/Epoch & Ephemerides (`v0.2.0`):** `UTC`/`TAI`/`TT`/`TDB` `Epoch` system, Earth/Moon body datums, celestial frames (`ECI`/`ECEF`/`LVLH`), Analytical + SPICE (`argos-gnc[spice]`) ephemerides, and stop conditions.
- **High-Fidelity Environments & Standards (`v0.3.0`):** Dual Python + C++17 gravity harmonics (J₂–J₄, spherical harmonics), N-body gravity, SRP with eclipses, atmospheric drag, gravity-gradient/magnetic torques, CCSDS OEM/AEM I/O, and GMAT cross-validation.
- **MBSE, FDIR & Hardware (`v0.4.0`):** Eclipse Capella round-trip MBSE bridge (`argos-gnc[capella]`), onboard `FDIRBase` module, Reaction Wheels, Star Trackers, and variable-mass finite burns.

Read the full breakdown in **[Future Work & Current Limitations](https://rodandres.github.io/ARGOS-GNC-Toolkit/project/roadmap_and_limitations/)**.

---

## Contributing

Community feedback, bug reports, feature proposals, algorithm discussions, and documentation improvements are warmly welcomed via [GitHub Issues](https://github.com/rodandres/ARGOS-GNC-Toolkit/issues). Before opening a Pull Request for a major feature or architectural change, please open an issue first to align on design and scope.

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and the **[Contributing Guide](https://rodandres.github.io/ARGOS-GNC-Toolkit/project/contributing/)** for full local setup, C++17 build instructions, and architectural conventions.

---

## Citation & Author

If you use ARGOS Toolkit in your research or publications, please cite it using [`CITATION.cff`](CITATION.cff) or the BibTeX entry below (full references and publication links are listed on the **[Citation & Publications](https://rodandres.github.io/ARGOS-GNC-Toolkit/project/citation_and_publications/)** page):

```bibtex
@software{rodriguez_acosta_2026_argos,
  author       = {Rodríguez Acosta, Andrés Felipe},
  title        = {{ARGOS Toolkit: Aerospace Research for GNC Operational Scenarios}},
  version      = {0.1.0},
  year         = {2026},
  publisher    = {GitHub},
  url          = {https://github.com/rodandres/ARGOS-GNC-Toolkit},
  license      = {Apache-2.0}
}
```

**Author:** **Andrés Felipe Rodríguez Acosta** — Aerospace Engineering student focused on spacecraft GNC, cislunar astrodynamics, RPOD, MBSE, electronics, and rocketry.
- Website: [rodandres.github.io](https://rodandres.github.io/)
- LinkedIn: [Andrés Felipe Rodríguez Acosta](https://www.linkedin.com/in/andr%C3%A9s-felipe-rodr%C3%ADguez-acosta-8a2b761a7/)

---

## License

Copyright 2026 Andrés Felipe Rodríguez Acosta — ARGOS Toolkit (Aerospace Research for GNC Operational Scenarios).

Licensed under the **Apache License, Version 2.0**. See [`LICENSE`](LICENSE) or the **[License documentation page](https://rodandres.github.io/ARGOS-GNC-Toolkit/project/license/)** for full terms and the AI-assisted development disclosure.
