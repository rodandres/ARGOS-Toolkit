<span class="argos-kicker">EXAMPLE 05 <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">FAULTS &amp; IMPULSIVE BURNS</span></span>

# Example 5: Fault Injection and Impulsive Maneuvers

This example demonstrates two operational mission features in ARGOS:

1. **Scheduled `ImpulsiveManeuver`**: applying an instantaneous translational $\Delta \mathbf{v}$ burn in orbit.
2. **Dynamic Fault Injection (`FaultManager`, `FaultEvent`, `FaultMode`)**: injecting a temporary 50% thrust degradation (`RCSThrusterPartialLoss`) on an RCS thruster during an attitude control maneuver, then recovering it automatically.

!!! info "Run This Example Locally"
    Download or open the source files directly: [Python script (`example_5_faults_and_maneuvers.py`)](https://github.com/rodandres/ARGOS-GNC-Toolkit/blob/main/examples/py/example_5_faults_and_maneuvers.py) · [Jupyter notebook (`example_5_faults_and_maneuvers.ipynb`)](https://github.com/rodandres/ARGOS-GNC-Toolkit/blob/main/examples/ipynb/example_5_faults_and_maneuvers.ipynb).

## Notes and Setup

Initial imports used by the example. All simulation quantities follow strict SI units (`m`, `s`, `kg`, `rad`, `N`, `N·m`).

```python
import numpy as np

from argos.actuators.RCS import RCSThruster
from argos.controllers.basic_laws import BasicRCSAllocator
from argos.controllers.classic_controllers import PDAttitudeController
from argos.core.mission_manager import MissionManager
from argos.core.simulation import Simulation
from argos.environments.environments import ClassicalEnvironment
from argos.faults.actuator_faults.rcs_faults import RCSThrusterPartialLoss
from argos.faults.fault_base import FaultEvent
from argos.frames.frames import ENU_inertial_frame
from argos.general.dataclasses import MissionPhase
from argos.general.general_data import Ix_total, Iy_total, Iz_total
from argos.guidance.basic_laws import ConstantReferenceGuidance
from argos.maneuvers.impulsive_maneuver import ImpulsiveManeuver
from argos.math import quaternion_from_euler
from argos.navigation.basic_laws import IdealNavigation
from argos.propagators.native_propagator import (
    NativeRotationalPropagator,
    NativeTranslationalPropagator,
)
from argos.sensors.generic_sensor import AbsoluteSensor
```

## General Simulation Setup

We configure a 6-minute LEO scenario with coupled translational (`REL2BP`) and rotational dynamics using the C++17 `CPP_RK45` integrator.

```python
env = ClassicalEnvironment()

sim = Simulation(
    max_sim_time=6 * 60.0,  # 6 minutes
    environment=env,
    verbose=True,
)
```

## Spacecraft Hardware: Named RCS Thrusters & Sensor

Because `FaultEvent` targets a component by its `name`, we give each RCS thruster an explicit identifier (e.g., `"RCS_X_pos"`).

```python
thruster_specs = [
    ("RCS_X_pos", np.array([1.0, 0.0, 0.0])),
    ("RCS_X_neg", np.array([-1.0, 0.0, 0.0])),
    ("RCS_Y_pos", np.array([0.0, 1.0, 0.0])),
    ("RCS_Y_neg", np.array([0.0, -1.0, 0.0])),
    ("RCS_Z_pos", np.array([0.0, 0.0, 1.0])),
    ("RCS_Z_neg", np.array([0.0, 0.0, -1.0])),
]

thrusters = [
    RCSThruster(
        name=name,
        nominal_thrust=0.0,
        direction=direction,
        override_torque_value=300.0,
        modulation_window=0.1,
        minimum_on_time=0.01,
        activation_threshold=0.0,
    )
    for name, direction in thruster_specs
]

sensors = [AbsoluteSensor(sample_rate_freq=100.0, name="AbsSensor_1", verbose=False)]
```

## Mission Phase, GNC Laws & Impulsive Maneuver

We assemble a single active phase with attitude control and schedule a $+50\;\text{m/s}$ prograde impulsive burn at $t = 180\;\text{s}$ via `MissionManager.add_impulsive_maneuver()`.

```python
trans_prop = NativeTranslationalPropagator(
    orbital_model="REL2BP",
    integration_method="CPP_RK45",
)
rot_prop = NativeRotationalPropagator(
    integration_method="CPP_RK45",
    propagation_frame=ENU_inertial_frame,
)

guidance_law = ConstantReferenceGuidance(
    desired_quaternion=quaternion_from_euler(0.0, 0.0, 0.0)
)
navigation_law = IdealNavigation()
control_law = PDAttitudeController(
    Kp=1000.0,
    Kd=20000.0,
    maximum_torque=1000.0,
    minimum_torque=-1000.0,
)
allocator_law = BasicRCSAllocator()

nominal_phase = MissionPhase(
    name="Attitude Control & Orbit",
    navigation=navigation_law,
    guidance=guidance_law,
    controller=control_law,
    allocator=allocator_law,
    translational_model=trans_prop,
    rotational_model=rot_prop,
    dt_nav=0.1,
    dt_guid=1.0,
    dt_control=0.1,
    dt_propagation=0.01,
)

mission_manager = MissionManager(initial_phase=nominal_phase)

# Schedule an instantaneous prograde delta-v burn at t = 180 s
orbit_raise_burn = ImpulsiveManeuver(
    name="Prograde Raise Burn",
    time=180.0,
    delta_v=np.array([0.0, 50.0, 0.0]),  # m/s
)
mission_manager.add_impulsive_maneuver(orbit_raise_burn)
```

## Spacecraft Registration & Fault Injection

After adding the spacecraft to the simulation, we register a `FaultEvent` on its `FaultManager` that degrades `"RCS_X_pos"` and `"RCS_X_neg"` by 50% between $t = 30\;\text{s}$ and $t = 150\;\text{s}$.

```python
initial_position = np.array([7000e3, 0.0, 0.0])
initial_velocity = np.array([0.0, 7.5e3, 0.0])
initial_attitude = quaternion_from_euler(
    np.deg2rad(40.0), np.deg2rad(-25.0), np.deg2rad(15.0)
)
initial_omega = np.array([-0.06, 0.04, 0.08])

sim.add_spacecraft(
    name="FaultDemoSC",
    initial_position=initial_position,
    initial_velocity=initial_velocity,
    initial_attitude=initial_attitude,
    initial_angular_velocity=initial_omega,
    inertia_tensor=np.diag([Ix_total, Iy_total, Iz_total]),
    actuators=thrusters,
    sensors=sensors,
    mission_manager=mission_manager,
    verbose=True,
)

sc = sim.simulation_data.spacecrafts[-1]

fault_events = [
    FaultEvent(
        event_name="RCS_X_pos 50% Partial Loss",
        component_name="RCS_X_pos",
        fault_mode=RCSThrusterPartialLoss(loss_factor=0.5),
        activation_condition=lambda sim_data: sim_data.t >= 30.0,
        deactivation_condition=lambda sim_data: sim_data.t >= 150.0,
    ),
    FaultEvent(
        event_name="RCS_X_neg 50% Partial Loss",
        component_name="RCS_X_neg",
        fault_mode=RCSThrusterPartialLoss(loss_factor=0.5),
        activation_condition=lambda sim_data: sim_data.t >= 30.0,
        deactivation_condition=lambda sim_data: sim_data.t >= 150.0,
    ),
]
sc.fault_manager.add_fault_events(fault_events)
```

## Simulation Execution & Visualization

Run the simulation and inspect attitude convergence (showing the degraded control authority window) and velocity (showing the $50\;\text{m/s}$ step at $t = 180\;\text{s}$).

```python
metadata = sim.simulate()
print(f"Impulsive maneuver executed: {orbit_raise_burn.executed}")
```

```python
from argos.visualization.gnc import plot_control_result
from argos.visualization.state_variables import (
    plot_angular_velocity,
    plot_attitude_quaternions,
    plot_velocity,
)

plot_attitude_quaternions("FaultDemoSC", metadata, show=True)
plot_angular_velocity("FaultDemoSC", metadata, show=True)
plot_velocity("FaultDemoSC", metadata, show=True)
plot_control_result("FaultDemoSC", metadata, show=True)
```

---

## Sample Output

![Attitude quaternion convergence under thruster fault injection in Example 5](../assets/examples/example_5_attitude_quaternions.png)

![Spacecraft velocity step response from scheduled impulsive maneuver in Example 5](../assets/examples/example_5_velocity_maneuver.png)
