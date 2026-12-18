<span class="argos-kicker">EXAMPLE 02 <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">MULTI-SPACECRAFT ORBITS</span></span>

# Example 2: Multi-Spacecraft Translational Simulation

This example demonstrates a simulation containing two spacecraft with independent translational propagators and navigation laws. SC1 is configured with SC2 as its target, illustrating the multi-spacecraft structure and access to the target state.

!!! info "Run This Example Locally"
    Download or open the source files directly: [Python script (`example_2.py`)](https://github.com/rodandres/ARGOS-GNC-Toolkit/blob/main/examples/py/example_2.py) · [Jupyter notebook (`example_2.ipynb`)](https://github.com/rodandres/ARGOS-GNC-Toolkit/blob/main/examples/ipynb/example_2.ipynb).

### Notes and repository setup

Initial imports and repository path configuration used by the example.

```python
import numpy as np
```

## General Simulation Setup

ARGOS can work with multiple spacecraft at a time; however, before defining any spacecraft, we need to define a common simulation setup.

### Environment

The environment object provides the simulation environment in which the spacecraft dynamics are evaluated.

```python
# Define the environment
from argos.environments.environments import ClassicalEnvironment

env = ClassicalEnvironment()
```

### Simulation setup

The `Simulation` object defines the overall simulation horizon and environment. This works as a central orchestrator for each spacecraft that will be added to the sim.

*Note: All the units in the simulations are in the International Metric System.*

```python
from argos.core.simulation import Simulation

sim = Simulation(max_sim_time=3*60*60,                 
                 environment= env,                 
                 verbose = True
)
```

## Spacecraft 2 - Creation - SC2

As seen in the first example, several things need to be defined depending on the level of detail desired. In this case, as we just want a translational (orbital dynamics) propagator, no actuators will be defined.

However, we will define an absolute sensor and a mission manager.

As this is a basic case, where there is just translational motion, no other GNC or phases will be defined. This translational motion could be propagated under different dynamic equations, the most common being the basic two-body relative problem, which can be used by setting `orbital_model="REL2BP"`.

```python
from argos.propagators.native_propagator import NativeTranslationalPropagator
from argos.sensors.generic_sensor import AbsoluteSensor

translational_propagator_SC2 = NativeTranslationalPropagator(orbital_model="REL2BP", integration_method="CPP_RK45")

dt_SC2 = 5  # Time step for Spacecraft 2 (target) in seconds

sensors_SC2 = [AbsoluteSensor(1/dt_SC2, verbose=False)]
```

```python
from argos.navigation.basic_laws import IdealNavigation
from argos.general.dataclasses import MissionPhase
from argos.core.mission_manager import MissionManager

nav_law_SC2 = IdealNavigation()

phase_SC2 = MissionPhase(
    name="Phase 1 - SC2",
    navigation=nav_law_SC2,
    dt_nav=dt_SC2,
    dt_propagation=dt_SC2,
    translational_model=translational_propagator_SC2
)

mission_manager_SC2 = MissionManager(
    initial_phase=phase_SC2
)
```

We now define the initial conditions of a spacecraft in LEO, and we add the spacecraft to the simulation.

```python
initial_position_SC2 = np.array([0, 7000e3, 0])  # Initial position in meters
initial_velocity_SC2 = np.array([7.5e3, 0, 0])

sim.add_spacecraft(
    name="SC2",
    initial_position=initial_position_SC2,
    initial_velocity=initial_velocity_SC2,
    sensors=sensors_SC2,
    mission_manager=mission_manager_SC2,
)
```

## Spacecraft 1 - Creation - SC1

We will create a spacecraft similarly to Spacecraft 2, with the only difference being that we will set SC2 as the target of SC1.

```python
translational_propagator_SC1 = NativeTranslationalPropagator(orbital_model="REL2BP", integration_method="CPP_RK45")

dt_SC1 = 10  # Time step for Spacecraft 1 (chaser) in seconds

sensors_SC1 = [AbsoluteSensor(1/dt_SC1, verbose=False)]

nav_law_SC1 = IdealNavigation()

phase_SC1 = MissionPhase(
    name="Phase 1 - SC1",
    navigation=nav_law_SC1,
    dt_nav=dt_SC1,
    dt_propagation=dt_SC1,
    translational_model=translational_propagator_SC1
)

mission_manager_SC1 = MissionManager(
    initial_phase=phase_SC1
) 


initial_position_SC1 = np.array([7000e3, 0, 3500e3])  # Initial position in meters
initial_velocity_SC1 = np.array([0, 7.5e3, 0])

sim.add_spacecraft(
    name="SC1",
    initial_position=initial_position_SC1,
    initial_velocity=initial_velocity_SC1,
    sensors=sensors_SC1,
    mission_manager=mission_manager_SC1,
    target_name="SC2"
)
```

## Simulation execution and results

We can now simulate and use some built-in functions to graph the results.

Note how the ideal navigation correctly identifies the target position.

```python
# We can now simulate
metadata = sim.simulate()
```

```python
from argos.visualization.trajectories import (
    plot_trajectory,
    plot_trajectory_3d,
    plot_trajectory_xy,
    plot_trajectory_xz,
    plot_trajectory_yz,
)

plot_trajectory_xy(["SC1", "SC2"], metadata, show=True, body="Earth")
plot_trajectory_xz(["SC1", "SC2"], metadata, show=True, body="Earth")
plot_trajectory_yz(["SC1", "SC2"], metadata, show=True, body="Earth")
plot_trajectory_3d(["SC1", "SC2"], metadata, show=True, body="Earth")
plot_trajectory(["SC1", "SC2"], metadata, show=True, body="Earth")


from argos.visualization.gnc import plot_state_comparison
plot_state_comparison(["SC1", "SC2"], metadata, show=True)
```

---

## Sample Output

![3D multi-spacecraft trajectory around Earth in Example 2](../assets/examples/example_2_trajectory_3d.png)

![State comparison between SC1 and SC2 in Example 2](../assets/examples/example_2_state_comparison.png)
