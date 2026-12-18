<span class="argos-kicker">PROJECT <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">ROADMAP &amp; SCOPE</span></span>

# Future Work & Current Limitations

ARGOS Toolkit (`v0.1.0`) provides a validated, high-performance foundation for **6-DOF GNC simulation**, **mission-phase state machines**, and **fault injection**. While the current release focuses primarily on **astrodynamics and spacecraft GNC** (orbital mechanics, rigid-body attitude control, and cislunar CR3BP), the underlying architecture is intended to grow to support GNC experimentation across other aerospace domains. Because ARGOS is an actively evolving platform, it is equally important to be transparent about **what is not yet implemented** and **where the project is headed next**.

---

## Current Limitations (`v0.1.0`)

The table below summarizes the main modeling, architectural, and integration boundaries in the current release:

| Area | Current State (`v0.1.0`) | Current Limitation |
| :--- | :--- | :--- |
| **Time & Epochs** | Relative simulation clock `t` [s] starting at `0.0` | No absolute UTC/TAI/TT/TDB `Epoch` object or leap-second calendar conversions yet. |
| **Reference Frames** | Rigid transform graph (`TransformsManager`) with body/inertial/sensor frames | No epoch-dependent celestial frames (`ECI`/`GCRF` $\leftrightarrow$ `ECEF`/`ITRF`, `MCI` $\leftrightarrow$ `MCMF`, `LVLH`/`RTN`, or ephemeris-tied CR3BP synodic transforms). |
| **Ephemerides** | Analytical circular Earth–Moon CR3BP parameters | No planetary ephemeris subsystem (analytical or NASA/NAIF SPICE DE440/DE441 kernels). |
| **Space Environments & Perturbations** | `ClassicalEnvironment` abstraction & basic disturbance torque hooks | No built-in zonal/tesseral gravity harmonics ($J_2$–$J_4$, EGM/GRAIL), $N$-body third-body gravity, Solar Radiation Pressure (SRP) with eclipse shadows, atmospheric drag, gravity-gradient torque, or magnetic dipole torque yet. |
| **Spacecraft Mass Properties** | Constant mass $m$ and inertia tensor $\mathbf{I}$ per spacecraft | No variable-mass depletion (Tsiolkovsky propellant consumption) or time-varying inertia/CoM shifts during finite burns. |
| **Hardware Library** | `RCSThruster` (PWM/bang-bang), `Accelerometer`, `Gyroscope`, and absolute state sensors | No built-in `ReactionWheel`, `Magnetorquer`, finite-burn `MainEngine`, `StarTracker` (with sun-exclusion cone), `SunSensor`, or optical/LOS navigation sensors yet. |
| **Broader Aerospace Domains** | Modular 6-DOF core (`NEWTON` force-only propagator + extensible `EnvironmentBase`, `PropagatorBase`, `ActuatorBase`, and `SensorBase` hooks) | Current built-in physics models focus on astrodynamics; built-in environments and models for additional aerospace domains are planned for future expansion. |
| **FDIR** | Fault injection (`FaultManager`, `FaultEvent`, `FaultMode`) | No dedicated onboard Fault Detection, Isolation, and Recovery (`FDIRBase`) stage wired into the GNC loop yet. |
| **Simulation Control & Logging** | Fixed `max_sim_time` stop criterion; full chunked NPZ/CSV history | No user-defined premature `StopCondition` callbacks (e.g., docking capture, impact, fuel exhaustion) and no selective telemetry channel filtering yet. |
| **MBSE & External Tooling** | Conceptual MBSE-aligned abstractions (`MissionPhase`, `Spacecraft`, etc.) | No automated Eclipse Capella import/export bridge, CCSDS OEM/AEM file I/O, or GMAT script/ephemeris cross-validation suite yet. |
| **Flight Readiness** | Research & engineering simulation framework | Not certified or qualified as flight software; intended for GNC research, prototyping, and trade studies. |

---

## Development Roadmap

Planned expansions follow a **phased dual-backend architecture**: performance-critical physical models are prototyped and unit-tested in Python first, then ported to compiled **C++17 (`argos._cpp`)** with mandatory numerical parity tests (`< 1e-12` relative tolerance). Core `argos-toolkit` stays lightweight, while external integrations live behind optional extras (`argos-toolkit[spice]`, `argos-toolkit[capella]`, `argos-toolkit[interactive]`).

### Release `v0.2.0` — Epochs, Datums, Celestial Frames & Ephemerides

- **Time & Epoch System (`argos.time` / `Epoch`)**: Calendar UTC/ISO-8601, Julian Date (`JD`), Modified Julian Date (`MJD`), J2000 seconds, and `UTC` $\leftrightarrow$ `TAI` $\leftrightarrow$ `TT` $\leftrightarrow$ `TDB` conversions linked to `Simulation(epoch_start=...)`.
- **Celestial Body Datums**: Immutable `BodyDatum` definitions (and matching C++ structs) for Earth (WGS84/EGM2008), Moon (IAU/GRAIL), Sun, and major planets.
- **Standard Astrodynamics Frames**: Epoch-dependent `ECI` $\leftrightarrow$ `ECEF`, `MCI` $\leftrightarrow$ `MCMF`, `LVLH`/`RTN` for RPOD, and dimensional $\leftrightarrow$ dimensionless ephemeris-tied CR3BP synodic transforms.
- **Pluggable Ephemerides (`argos.ephemerides`)**:
  - Zero-dependency `AnalyticalEphemeris` (Sun, Earth, Moon) for out-of-the-box trade studies.
  - Optional `SpiceEphemeris` (`argos-toolkit[spice]`) wrapping `spiceypy` with NASA/NAIF DE440/DE441 kernels.
  - Pre-sampled C++17 Chebyshev polynomial ephemeris cache for zero-GIL `CPP_RK45` propagation.
- **Simulation Engine Ergonomics**: Premature `StopCondition` callables, selective history channel logging for fast Monte Carlo campaigns, component name uniqueness validation, and $O(1)$ `FaultManager` lookup indexing.

### Release `v0.3.0` — Full Environments, Perturbations & Industry Interoperability

- **Modular `CompositeEnvironment` (Python + C++17)**: Composable `ForceModel` and `TorqueModel` plugins with full perturbation logging in `SimulationHistory`.
- **Translational Perturbations**:
  - Gravity harmonics ($J_2$–$J_4$ and general spherical harmonics $(n, m)$ for Earth and Moon).
  - $N$-body third-body gravity (Sun, Moon, Earth, Jupiter) using Battin's $f(q)$ formulation.
  - Solar Radiation Pressure (cannonball and multi-facet box-wing) with cylindrical and conical umbra/penumbra eclipse models.
  - LEO atmospheric drag (exponential and optional Harris–Priester / NRLMSISE-00).
- **Rotational Perturbation Torques**: Gravity-gradient torque, SRP torque (CoP–CoM offset), magnetic dipole torque (tilted-dipole / IGRF), and aerodynamic drag torque.
- **CCSDS & GMAT Interoperability (`argos.integrations`)**:
  - Read/write **CCSDS OEM** (Orbit Ephemeris Message) and **CCSDS AEM** (Attitude Ephemeris Message) files for interoperability with GMAT, STK, Orekit, and FreeFlyer.
  - GMAT `.script` generator and automated **GMAT numerical cross-validation suite** (`tests/validation/`) publishing formal accuracy benchmarks.
- **Advanced Visualization**: Dedicated RCS duty-cycle timelines, sensor vs. truth $3\sigma$ plots, vertical mission-phase & fault-event overlays, direct NPZ plotting, and optional interactive 3D Plotly viewer (`argos-toolkit[interactive]`).

### Release `v0.4.0` — Capella MBSE Round-Trip Bridge, FDIR & Expanded Hardware

- **Eclipse Capella MBSE Integration (`argos-toolkit[capella]`)**:
  - Versioned intermediate `MissionModelSpec` schema supporting both direct `.aird`/`.capella` parsing (`capellambse`) and **Python4Capella** exports.
  - **Capella $\rightarrow$ ARGOS**: Map Physical Components & Property Values to `Spacecraft`, `Sensor`, and `RCSThruster`; Mode/State Machines to `MissionManager` & `MissionPhase`; FMEA failure modes to `FaultEvent`.
  - **ARGOS $\rightarrow$ Capella**: Export structured post-simulation KPIs (pointing accuracy, $\Delta v$ budget, settling time, propellant usage, fault margins) into Verification Reports keyed by Capella Requirement IDs.
- **Onboard FDIR Module (`argos.fdir`)**: `FDIRBase` hooked between Navigation and Guidance/Allocation, with residual-based detectors and actuator reconfiguration examples.
- **Expanded Hardware & Fault Models**: `ReactionWheel`, `Magnetorquer`, finite-burn `MainEngine` (with variable mass depletion), `StarTracker`, `SunSensor`, `OpticalNavigationSensor` (LOS/bearing angles for RPOD), thruster coupling groups, and expanded fault modes (stuck-on, partial degradation, drift, intermittent dropout, saturation).

---

## Release Phasing Summary

| Target Release | Primary Milestones |
| :--- | :--- |
| **`v0.1.0`** *(Current)* | 6-DOF GNC core, C++17 acceleration & SDK, CR3BP continuation, CI/CD, binary wheels, polished documentation. |
| **`v0.2.0`** | Epochs & time scales, celestial body datums & frames, Analytical + SPICE ephemerides, Stop Conditions & selective logging. |
| **`v0.3.0`** | Full Python + C++17 space environments & perturbations, CCSDS OEM/AEM & GMAT cross-validation, advanced plotters. |
| **`v0.4.0`** | Capella MBSE round-trip bridge, FDIR subsystem, Reaction Wheels, Star Trackers, and variable-mass finite burns. |
