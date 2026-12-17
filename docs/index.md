<span class="argos-kicker">ARGOS TOOLKIT <span class="argos-kicker-sep">//</span> <span class="argos-kicker-sub">SPACECRAFT GNC &amp; ASTRODYNAMICS</span></span>

# Welcome to ARGOS Toolkit

**ARGOS** (*Aerospace Research for GNC Operational Scenarios*) is a modular Python simulation library with built-in C++17 acceleration for **6-DOF spacecraft Guidance, Navigation, and Control (GNC)**, **multi-phase mission design**, **fault injection**, and **cislunar astrodynamics**.

Whether you are testing a new attitude controller, simulating a multi-spacecraft rendezvous, injecting thruster failures, or computing Earth–Moon Halo and Near-Rectilinear Halo Orbits (NRHOs), ARGOS lets you assemble complete missions from clean, interchangeable building blocks.

<div class="argos-kpi-grid">
  <div class="argos-kpi">
    <span class="argos-kpi__label">Dynamics</span>
    <span class="argos-kpi__value argos-kpi__value--accent">Full 6-DOF</span>
  </div>
  <div class="argos-kpi">
    <span class="argos-kpi__label">Orbit Models</span>
    <span class="argos-kpi__value">2-Body &amp; CR3BP</span>
  </div>
  <div class="argos-kpi">
    <span class="argos-kpi__label">Performance</span>
    <span class="argos-kpi__value argos-kpi__value--variant">Python + C++17</span>
  </div>
  <div class="argos-kpi">
    <span class="argos-kpi__label">Unit System</span>
    <span class="argos-kpi__value">Strict SI</span>
  </div>
</div>

[Get Started](guides/getting_started.md){ .md-button .md-button--primary }
[Built-in Components](components/index.md){ .md-button }
[Browse Examples](examples/index.md){ .md-button }

---

## Key Features

- **Mission-Oriented Design**: Split a mission into multiple phases (`MissionPhase`), such as coasting, approach, docking, or safe mode, each with its own GNC algorithms, propagators, and update rates.
- **Multi-Spacecraft Scenarios**: Simulate chaser and target vehicles together in the same `Simulation`, even when they run at different time steps.
- **Ready-to-Use Hardware & GNC Library**: Drop in built-in `RCSThruster` banks, IMUs (`Accelerometer`, `Gyroscope`), sensor error models, PD controllers, RCS allocators, impulsive maneuvers, and fault modes.
- **Fast by Default, Easy to Customize**: Built-in propagators, GNC stages, thruster banks, and transitions run in compiled C++17 automatically, while you can plug in custom Python functions or custom C++17 plugins at any stage.
- **Cislunar Astrodynamics**: Compute Earth–Moon Lagrange points, Jacobi constants, Lyapunov families, and 3D Halo / NRHO orbits, then propagate them directly in a full 6-DOF simulation.

---

## How a Simulation Fits Together

```mermaid
flowchart LR
    ENV["01 // ENVIRONMENT<br/>Space Environment"] --> SIM["02 // SIMULATION<br/>One or More Spacecraft"]
    SIM --> MM["03 // MISSION PHASES<br/>Transitions &amp; Maneuvers"]
    MM --> GNC["04 // GNC LOOP<br/>Sensors → Nav → Guid → Ctrl → Alloc → Actuators"]
    GNC --> PROP["05 // PROPAGATION<br/>Orbital &amp; Attitude Motion"]
    PROP --> PLOT["06 // RESULTS<br/>CSV / NPZ &amp; Plots"]
    PROP -.->|"True State &amp; Faults"| GNC
```

---

## Explore the Documentation

<div class="argos-card-grid">
  <div class="argos-card">
    <span class="argos-kicker">01 // FIRST STEPS</span>
    <h3>Getting Started</h3>
    <p>Install ARGOS and run your first orbital simulation step-by-step in just a few minutes.</p>
    <a href="guides/getting_started/">Start Here →</a>
  </div>
  <div class="argos-card">
    <span class="argos-kicker">02 // CONCEPTS</span>
    <h3>How ARGOS Works</h3>
    <p>Learn the main workflow, multi-rate timing, SI units, quaternion conventions, and reference frames.</p>
    <a href="guides/architecture_and_workflow/">Read the Guide →</a>
  </div>
  <div class="argos-card">
    <span class="argos-kicker">03 // CATALOG</span>
    <h3>Built-in Components</h3>
    <p>Browse all ready-to-use thrusters, sensors, controllers, propagators, transitions, and fault modes.</p>
    <a href="components/">Browse Components →</a>
  </div>
  <div class="argos-card">
    <span class="argos-kicker">04 // TUTORIALS</span>
    <h3>Runnable Examples</h3>
    <p>Follow complete Python scripts and Jupyter notebooks for attitude control, CR3BP, faults, and C++ plugins.</p>
    <a href="examples/">View Examples →</a>
  </div>
</div>

---

## Quick Installation

```bash
git clone https://github.com/rodandres/ARGOS-Toolkit.git
cd ARGOS-Toolkit
pip install -e .
```

Ready to build your first spacecraft? Head to **[Getting Started](guides/getting_started.md)**.
