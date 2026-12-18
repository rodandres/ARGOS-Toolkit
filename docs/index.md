<div class="argos-hero-logo">
  <img src="assets/argos-logo-light.svg" alt="ARGOS Toolkit" class="argos-hero-logo__light">
  <img src="assets/argos-logo-dark.svg" alt="ARGOS Toolkit" class="argos-hero-logo__dark">
</div>

<span class="argos-kicker">ARGOS TOOLKIT <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">AEROSPACE GNC SIMULATION FRAMEWORK</span></span>

# Welcome to ARGOS Toolkit

**ARGOS** (*Aerospace Research for GNC Operational Scenarios*) is a modular Python simulation framework with built-in C++17 acceleration for **6-DOF Guidance, Navigation, and Control (GNC)**, **multi-phase mission design**, and **fault injection**.

Currently focused on **spacecraft GNC and astrodynamics** (including orbital mechanics, rigid-body attitude control, and cislunar CR3BP missions), ARGOS is built on a modular, domain-agnostic 6-DOF core intended to grow and support GNC experimentation across other aerospace domains.

<div class="argos-kpi-grid">
  <div class="argos-kpi">
    <span class="argos-kpi__label">Architecture</span>
    <span class="argos-kpi__value argos-kpi__value--accent">Modular 6-DOF</span>
  </div>
  <div class="argos-kpi">
    <span class="argos-kpi__label">Current Focus</span>
    <span class="argos-kpi__value">GNC &amp; Astrodynamics</span>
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

- **Extensible 6-DOF Core**: Currently tailored for astrodynamics and spacecraft GNC, with clean base interfaces for environments, propagators, sensors, and actuators designed to support GNC experimentation across broader aerospace domains as the toolkit grows.
- **Mission-Oriented Design**: Split any mission into multiple phases (`MissionPhase`), each with its own GNC algorithms, propagators, and update rates.
- **Multi-Vehicle Scenarios**: Simulate multiple interacting vehicles together in the same `Simulation`, even when they run at different time steps.
- **Ready-to-Use Hardware & GNC Library**: Start quickly with built-in IMUs (`Accelerometer`, `Gyroscope`), sensor error models, `RCSThruster` banks, PD controllers, allocators, impulsive maneuvers, and fault modes.
- **Fast by Default, Easy to Customize**: Built-in propagators, GNC stages, actuator banks, and transitions run in compiled C++17 automatically, while you can plug in custom Python functions or custom C++17 plugins at any stage.
- **Built-in Orbital & Cislunar Astrodynamics**: Includes Two-Body and Earth-Moon CR3BP dynamics, Lagrange points, Jacobi constants, and Lyapunov / Halo / NRHO orbit-family continuation.

---

## How a Simulation Fits Together

```mermaid
flowchart TD
    ENV["<b>Environment</b><br/>Physical Environment &amp; Perturbations"] --> SIM["<b>Simulation</b><br/>One or More Vehicles"]
    SIM --> MM["<b>Mission Phases</b><br/>Transitions &amp; Maneuvers"]
    MM --> GNC["<b>GNC Loop</b><br/>Sensors → Nav → Guid → Ctrl → Alloc → Actuators"]
    GNC --> PROP["<b>Propagation</b><br/>6-DOF Translational &amp; Rotational Motion"]
    PROP -.->|"True State &amp; Faults"| GNC
    PROP --> PLOT["<b>Results</b><br/>CSV / NPZ &amp; Plots"]
```

---

## Explore the Documentation

<div class="argos-card-grid">
  <div class="argos-card">
    <span class="argos-kicker">FIRST STEPS</span>
    <h3>Getting Started</h3>
    <p>Install ARGOS and run your first orbital simulation step-by-step in just a few minutes.</p>
    <a href="guides/getting_started/">Start Here →</a>
  </div>
  <div class="argos-card">
    <span class="argos-kicker">CONCEPTS</span>
    <h3>How ARGOS Works</h3>
    <p>Learn the main workflow, multi-rate timing, SI units, quaternion conventions, and reference frames.</p>
    <a href="guides/architecture_and_workflow/">Read the Guide →</a>
  </div>
  <div class="argos-card">
    <span class="argos-kicker">CATALOG</span>
    <h3>Built-in Components</h3>
    <p>Browse all ready-to-use thrusters, sensors, controllers, propagators, transitions, and fault modes.</p>
    <a href="components/">Browse Components →</a>
  </div>
  <div class="argos-card">
    <span class="argos-kicker">TUTORIALS</span>
    <h3>Runnable Examples</h3>
    <p>Follow complete Python scripts and Jupyter notebooks for attitude control, CR3BP, faults, and C++ plugins.</p>
    <a href="examples/">View Examples →</a>
  </div>
</div>

---

## Quick Installation

```bash
pip install argos-gnc
```

Or install from source in editable mode:

```bash
git clone https://github.com/rodandres/ARGOS-GNC-Toolkit.git
cd ARGOS-GNC-Toolkit
pip install -e .
```

Ready to build your first spacecraft? Head to **[Getting Started](guides/getting_started.md)**.

---

## Project, Community & Citation

- **[Benchmarks & Performance](guides/benchmarks.md)** — Memory architecture and Python vs. C++17 runtime profiles.
- **[Future Work & Limitations](project/roadmap_and_limitations.md)** — Current `v0.1.0` scope and phased roadmap (`v0.2.0` – `v0.4.0`).
- **[Contributing](project/contributing.md)** — Developer setup, C++17 builds, `ruff`, `pytest`, and architectural conventions.
- **[Citation & Related Publications](project/citation_and_publications.md)** — How to cite ARGOS (`CITATION.cff` / BibTeX) and foundational references.
- **[License](project/license.md)** — Apache License 2.0 terms and AI-assisted development disclosure.
