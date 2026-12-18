<span class="argos-kicker">EXAMPLE 04 <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">MULTI-PHASE MISSION</span></span>

# Example 4: Mission Phase Transition and Attitude Control

This example demonstrates a multi-phase mission. The spacecraft begins in a translational phase and transitions to a phase containing guidance, navigation, attitude control, RCS actuation, and high-rate rotational/translational propagation.

!!! info "Run This Example Locally"
    Download or open the source files directly: [Python script (`example_4.py`)](https://github.com/rodandres/ARGOS-GNC-Toolkit/blob/main/examples/py/example_4.py) · [Jupyter notebook (`example_4.ipynb`)](https://github.com/rodandres/ARGOS-GNC-Toolkit/blob/main/examples/ipynb/example_4.ipynb).

### Notes and repository setup

Initial imports and repository path configuration used by the example.

```python
import numpy as np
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

sim_max_time = 60*15

sim = Simulation(max_sim_time=sim_max_time,
                 environment= env,
                 verbose = True
)
```

## Spacecraft Creation

We will begin by creating a spacecraft similar to the first example, with thrusters, but with two absolute sensors, each with a different refresh time, so each phase can use a different one.

```python
from argos.sensors.generic_sensor import AbsoluteSensor

# Update times
dt_phase_1 = 20.0  # Propagation update every 20 seconds

sensors = [
    AbsoluteSensor(sample_rate_freq=1.0 / dt_phase_1, verbose=False),
    AbsoluteSensor(sample_rate_freq=100.0, verbose=False),
]
```

```python
from argos.actuators.RCS import RCSThruster

thruster_X_pos = RCSThruster(
    nominal_thrust=0.01,
    direction= np.array([1, 0, 0]),
    override_torque_value = 300,
    modulation_window= 0.1,
    minimum_on_time= 0.01,
    activation_threshold= 0.0
)

thruster_X_neg = RCSThruster(
    nominal_thrust=0.01,
    direction= np.array([-1, 0, 0]),
    override_torque_value = 300,
    modulation_window= 0.1,
    minimum_on_time= 0.01,
    activation_threshold= 0.0
    
)

thruster_Y_pos = RCSThruster(
    nominal_thrust=0.01,
    direction= np.array([0, 1, 0]),
    override_torque_value = 300,
    modulation_window= 0.1,
    minimum_on_time= 0.01,
    activation_threshold= 0.0
)

thruster_Y_neg = RCSThruster(
    nominal_thrust=0.01,
    direction= np.array([0, -1, 0]),
    override_torque_value = 300,
    modulation_window= 0.1,
    minimum_on_time= 0.01,
    activation_threshold= 0.0
)

thruster_Z_pos = RCSThruster(
    nominal_thrust=0.01,
    direction= np.array([0, 0, 1]),
    override_torque_value = 300,
    modulation_window= 0.1,
    minimum_on_time= 0.01,
    activation_threshold= 0.0   
)

thruster_Z_neg = RCSThruster(
    nominal_thrust=0.01,
    direction= np.array([0, 0, -1]),
    override_torque_value = 300,
    modulation_window= 0.1,
    minimum_on_time= 0.01,
    activation_threshold= 0.0
)

thrusters = [thruster_X_pos, thruster_X_neg, thruster_Y_pos, thruster_Y_neg, thruster_Z_pos, thruster_Z_neg]
```

We will now begin to model the first phase of the mission, which will be similar to the one in Example 2.

```python
from argos.navigation.basic_laws import IdealNavigation

nav_law = IdealNavigation()

from argos.propagators.native_propagator import NativeTranslationalPropagator
translational_propagator = NativeTranslationalPropagator(orbital_model="REL2BP", integration_method="CPP_RK45")

from argos.general.dataclasses import MissionPhase

initial_phase = MissionPhase(
    name="Initial Phase",
    navigation=nav_law,
    dt_nav=dt_phase_1,
    dt_propagation=dt_phase_1,
    translational_model=translational_propagator
)
```

Now we will model the second phase, which will combine both translational and rotational movement, with an attitude controller.

As mentioned previously, note that we have two absolute sensors. As we want to use the second absolute sensor in this phase, we can pass that to the ideal navigation law.

```python
translational_propagator_phase_2 = NativeTranslationalPropagator(orbital_model="REL2BP", integration_method="CPP_RK45")

from argos.propagators.native_propagator import NativeRotationalPropagator
rotational_propagator_phase_2 = NativeRotationalPropagator(integration_method="CPP_RK45")


nav_law_phase_2 = IdealNavigation(sensor_to_be_use=2)  # Use the second AbsoluteSensor for phase 2

from argos.guidance.basic_laws import ConstantReferenceGuidance
from argos.math import quaternion_from_euler
objective_orientation = [0, 0, 0]  # Desired orientation in Euler angles (degrees)
guidance_law = ConstantReferenceGuidance(
    desired_quaternion = quaternion_from_euler(np.deg2rad(objective_orientation[0]), np.deg2rad(objective_orientation[1]), np.deg2rad(objective_orientation[2]))
)

from argos.controllers.classic_controllers import PDAttitudeController

control_law = PDAttitudeController(
    Kp= 1000,    
    Kd= 20000,
    maximum_torque= 1000,
    minimum_torque= -1000
)

from argos.controllers.basic_laws import BasicRCSAllocator
allocator_law = BasicRCSAllocator()


second_phase = MissionPhase(
    name="Second Phase",

    guidance= guidance_law,
    navigation=nav_law_phase_2,
    controller= control_law,

    allocator = allocator_law,


    dt_nav=0.1, # Navigation update every 0.1 seconds
    dt_guid=1, # Guidance update every 1 second
    dt_control=0.1, # Control update every 0.1 seconds
    
    translational_model=translational_propagator_phase_2,
    rotational_model=rotational_propagator_phase_2,

    dt_propagation= 0.01
)
```

### Mission Manager and Transitions

We can now begin to model the mission manager and its transitions, so we begin by setting which is the initial phase and then adding the second phase.

```python
from argos.core.mission_manager import MissionManager

mission_manager = MissionManager(
    initial_phase=initial_phase
)

mission_manager.add_phases(second_phase)
```

For the transition, we can have multiple transitions between the same two phases, triggered by different conditions (time, relative distance, relative velocity, or custom logic).

ARGOS provides built-in C++ transition primitives in `argos.core.transitions` (such as `TimeTransition`), which evaluate with zero Python overhead per tick. You can also pass any Python callable `Callable[[SimulationData], bool]` if you need custom logic.

```python
from argos.core.transitions import TimeTransition

transition_condition = TimeTransition(
    time_threshold=sim_max_time - 300.0,
    comparison=">=",
)
```

Then we can add the transition to the `MissionManager`.

```python
mission_manager.add_transition(
    from_phase=initial_phase,
    target_phase=second_phase,
    condition=transition_condition,
    transition_name="Coast to Attitude Control",
)
```

### Creation

We can now create the spacecraft.

```python
initial_position = np.array([7000e3, 0, 3500e3])  # Initial position in meters
initial_velocity = np.array([0, 7.5e3, 0])
initial_orientation = [45, -30, -10]  # Initial orientation in Euler angles (degrees)
initial_orientation_quat = quaternion_from_euler(np.deg2rad(initial_orientation[0]), np.deg2rad(initial_orientation[1]), np.deg2rad(initial_orientation[2]))
initial_angular_velocity = np.array([-0.08, 0.05, 0.1])  # Initial angular velocity in rad/s

from argos.general.general_data import Ix_total, Iy_total, Iz_total

inertia_tensor = np.diag([Ix_total, Iy_total, Iz_total])  # Inertia tensor in kg*m^2

sim.add_spacecraft(
    name="SC1",
    initial_position=initial_position,
    initial_velocity=initial_velocity,
    initial_attitude=initial_orientation_quat,
    initial_angular_velocity=initial_angular_velocity,
    inertia_tensor=inertia_tensor,
    sensors=sensors,
    mission_manager=mission_manager,
    actuators=thrusters,
)
```

## Simulation execution and results

We can now simulate and use some built-in functions to graph the results.

```python
# We can now simulate
metadata = sim.simulate()
```

```python
from argos.visualization.state_variables import plot_attitude_quaternions, plot_position

plot_attitude_quaternions(["SC1"], metadata, show=True)
plot_position(["SC1"], metadata, show=True)


from argos.visualization.gnc import plot_control_result
plot_control_result("SC1", metadata)

from argos.visualization.trajectories import (
    plot_trajectory,
    plot_trajectory_3d,
    plot_trajectory_xy,
    plot_trajectory_xz,
    plot_trajectory_yz,
)

plot_trajectory_xy(["SC1"], metadata, show=True, body="Earth")
plot_trajectory_xz(["SC1"], metadata, show=True, body="Earth")
plot_trajectory_yz(["SC1"], metadata, show=True, body="Earth")
plot_trajectory_3d(["SC1"], metadata, show=True, body="Earth")
plot_trajectory(["SC1"], metadata, show=True, body="Earth")
```

---

## Sample Output

![Attitude quaternion evolution across mission phase transitions in Example 4](../assets/examples/example_4_attitude_quaternions.png)

![3D orbital trajectory during multi-phase mission in Example 4](../assets/examples/example_4_trajectory_3d.png)
