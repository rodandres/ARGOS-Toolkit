<span class="argos-kicker">EXAMPLE 03 <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">CISLUNAR PROPAGATION</span></span>

# Example 3: CR3BP Trajectory Propagation

This example demonstrates translational propagation using the Circular Restricted Three-Body Problem (CR3BP), with the simulation initialized using normalized CR3BP quantities and converted to SI units.

!!! info "Run This Example Locally"
    Download or open the source files directly: [Python script (`example_3.py`)](https://github.com/rodandres/ARGOS-GNC-Toolkit/blob/main/examples/py/example_3.py) · [Jupyter notebook (`example_3.ipynb`)](https://github.com/rodandres/ARGOS-GNC-Toolkit/blob/main/examples/ipynb/example_3.ipynb).

## Notes and Setup

```python
import numpy as np
```

As we are working with the CR3BP, it is usually expressed in normalized units. However, as the toolkit uses SI units, we need to define the corresponding factors to make the respective conversions between units.

```python
MU = 1.215e-2
TIME_FACTOR_SEC = 27.321661 / (2.0 * np.pi) * 24 * 3600  # Characteristic time unit [s] from sidereal lunar month
LENGTH_FACTOR = 384400.0e3
```

## General Simulation Setup

We start the simulation setup similarly to the previous examples.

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

sim = Simulation(max_sim_time=0.75952417*2 * TIME_FACTOR_SEC * 10,                 
                 environment= env,                 
                 verbose = True
)
```

## Spacecraft Creation

Similar to the second example, we will define an absolute sensor and a mission manager with a single phase.

As this is a basic case, where there is just translational motion, no other GNC or phases will be defined. This translational motion could be propagated under different dynamic equations. In this case, we will use the `CR3BP` method.

```python
from argos.propagators.native_propagator import NativeTranslationalPropagator
from argos.sensors.generic_sensor import AbsoluteSensor

translational_propagator = NativeTranslationalPropagator(orbital_model="CR3BP", integration_method="CPP_RK45")

dt = 5e-4 * TIME_FACTOR_SEC 

sensors = [AbsoluteSensor(1/dt, verbose=False)]
```

```python
from argos.navigation.basic_laws import IdealNavigation
from argos.general.dataclasses import MissionPhase
from argos.core.mission_manager import MissionManager

nav_law = IdealNavigation()

phase = MissionPhase(
    name="Phase 1",
    navigation=nav_law,    
    dt_nav=dt,
    dt_propagation=dt,
    translational_model=translational_propagator
)

mission_manager = MissionManager(
    initial_phase=phase
)
```

We now define the initial conditions for an NRHO orbit and add the spacecraft to the simulation.

```python
initial_position = np.array([1.02262383, 0, -0.18250869]) * LENGTH_FACTOR # Initial position in meters
initial_velocity = np.array([0, -0.10456466, 0]) * LENGTH_FACTOR / TIME_FACTOR_SEC # Initial velocity in meters per second

sim.add_spacecraft(
    name="SC",
    initial_position=initial_position,
    initial_velocity=initial_velocity,
    sensors=sensors,
    mission_manager=mission_manager,
)
```

## Simulation execution and results

We can now simulate and use some built-in functions to graph the results.

```python
# We can now simulate
result = sim.simulate()
```

```python
from argos.visualization.trajectories import *

plot_trajectory("SC", result, show=True, body="Moon",body_position=np.array([(1-MU)*LENGTH_FACTOR, 0.0, 0.0]),)

from argos.visualization.state_variables import plot_position

plot_position("SC", result)
```

---

## Sample Output

![Earth-Moon CR3BP trajectory around the Moon in Example 3](../assets/examples/example_3_cr3bp_trajectory.png)

![Spacecraft position evolution in the CR3BP rotating frame in Example 3](../assets/examples/example_3_position.png)
