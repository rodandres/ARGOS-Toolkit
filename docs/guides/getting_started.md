<span class="argos-kicker">USER GUIDE <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">GETTING STARTED</span></span>

# Getting Started

This guide walks you through installing ARGOS Toolkit and running your first 6-DOF aerospace simulation step by step.

---

## Installation

### Requirements

Make sure you have the following installed on your machine:

- **Python 3.11 – 3.14**
- **A C++17 compiler** (`g++`, `clang++`, or MSVC) and **CMake 3.18+** *(only required when building from source; prebuilt binary wheels on PyPI include the compiled `argos._cpp` engine)*

### Install from PyPI

```bash
pip install argos-gnc
```

!!! tip
    The PyPI package name is `argos-gnc`, and the Python import name is `argos` (`import argos`).

### Install from Source

We recommend creating a dedicated virtual environment and installing ARGOS with `pip`:

```bash
git clone https://github.com/rodandres/ARGOS-GNC-Toolkit.git
cd ARGOS-GNC-Toolkit
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -e .
```

To verify that ARGOS installed properly, run:

```bash
python -c "import argos; print('ARGOS is ready!')"
```

---

## Your First Simulation

Every ARGOS simulation follows the same intuitive pattern:

1. Create an **Environment** and a **Simulation**.
2. Choose how your spacecraft moves (**Propagator**) and what hardware it carries (**Sensors** and **Actuators**).
3. Group your models into a **MissionPhase** and hand it to a **MissionManager**.
4. Add your **Spacecraft** with its initial orbit or attitude.
5. Call `sim.simulate()` and plot the results.

Below, we build a complete 2-hour Low Earth Orbit (LEO) simulation one block at a time, just like in a Jupyter notebook. The same five-step workflow applies across all ARGOS scenarios and custom dynamics models.

### Step 1: Set Up the Environment and Simulation

First, import NumPy, create a [`ClassicalEnvironment`](../api/environments.md) to provide the physical context, and initialize the [`Simulation`](../api/core.md) orchestrator with your desired duration in seconds (strict SI units).

```python
import numpy as np

from argos.core.simulation import Simulation
from argos.environments.environments import ClassicalEnvironment

env = ClassicalEnvironment()
sim = Simulation(max_sim_time=2 * 3600, environment=env, verbose=True)
```

### Step 2: Configure the Orbital Propagator and Sensor

Next, choose how the satellite's position and velocity evolve using [`NativeTranslationalPropagator`](../api/propagators.md). Here we select Earth two-body gravity (`orbital_model="REL2BP"`) integrated with the compiled C++17 solver (`integration_method="CPP_RK45"`).

We also attach an [`AbsoluteSensor`](../api/sensors.md) sampled at `1 / dt` Hz so the navigation block can read the spacecraft's state on every step.

```python
from argos.propagators.native_propagator import NativeTranslationalPropagator
from argos.sensors.generic_sensor import AbsoluteSensor

dt = 10.0  # time step in seconds

propagator = NativeTranslationalPropagator(
    orbital_model="REL2BP",
    integration_method="CPP_RK45",
)
sensors = [AbsoluteSensor(sample_rate_freq=1.0 / dt, verbose=False)]
```

### Step 3: Define a Mission Phase and Mission Manager

In ARGOS, dynamics models, GNC laws, and update rates live inside a [`MissionPhase`](../api/general.md). Here we pair our propagator with [`IdealNavigation`](../api/navigation.md) and pass the phase to a [`MissionManager`](../api/core.md).

```python
from argos.core.mission_manager import MissionManager
from argos.general.dataclasses import MissionPhase
from argos.navigation.basic_laws import IdealNavigation

orbit_phase = MissionPhase(
    name="LEO Coast",
    navigation=IdealNavigation(),
    translational_model=propagator,
    dt_nav=dt,
    dt_propagation=dt,
)
mission_manager = MissionManager(initial_phase=orbit_phase)
```

### Step 4: Add the Spacecraft

Now register your spacecraft on the simulation using [`Simulation.add_spacecraft()`](../api/core.md) with its initial position (meters) and velocity (meters per second).

```python
sim.add_spacecraft(
    name="Sat_1",
    initial_position=np.array([7000e3, 0.0, 0.0]),
    initial_velocity=np.array([0.0, 7.5e3, 0.0]),
    sensors=sensors,
    mission_manager=mission_manager,
)
```

### Step 5: Run the Simulation and Plot the 3D Orbit

Call `sim.simulate()` to execute the scenario and obtain a [`SimulationHistoryMetadata`](../api/general.md) handle, then visualize the 3D trajectory around Earth with [`plot_trajectory_3d`](../api/visualization.md).

```python
from argos.visualization.trajectories import plot_trajectory_3d

metadata = sim.simulate()
plot_trajectory_3d(["Sat_1"], metadata, body="Earth", show=True)
```

---

## Where to Go Next

- Read **[How ARGOS Works](architecture_and_workflow.md)** to understand multi-rate timing, SI units, quaternions, and reference frames.
- Browse **[Built-in Components](../components/index.md)** to see all ready-to-use thrusters, sensors, controllers, and fault modes.
- Try **[Example 1: Attitude Control](../examples/example_1.md)** to add RCS thrusters and closed-loop 3-axis attitude control.
