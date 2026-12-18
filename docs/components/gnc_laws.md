<span class="argos-kicker">BUILT-IN COMPONENTS <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">NAVIGATION, GUIDANCE &amp; CONTROL</span></span>

# Navigation, Guidance, Control & Allocation

ARGOS separates the GNC loop into four interchangeable stages. Every built-in stage runs in compiled C++17 by default (`backend="cpp"`) and also offers a pure-Python mode (`backend="python"`) for debugging or parity checks.

---

## Navigation

| Class | Module | What It Does |
|---|---|---|
| `IdealNavigation` | `argos.navigation.basic_laws` | Reads an `AbsoluteSensor` and forwards the true spacecraft (and target) state directly to Guidance and Control. Use `sensor_to_be_use=k` (1-indexed) when a spacecraft has multiple `AbsoluteSensor`s. |
| `CustomNavigation` | `argos.navigation.basic_laws` | Wraps any Python function `estimate(sensors) -> NavigationOutput`. |
| `NavigationPlaceholder` | `argos.navigation.basic_laws` | No-op placeholder for open-loop or coasting phases. |

```python
from argos.navigation.basic_laws import IdealNavigation

nav = IdealNavigation()                   # Uses the 1st AbsoluteSensor
nav_phase_2 = IdealNavigation(sensor_to_be_use=2)  # Uses the 2nd AbsoluteSensor
```

---

## Guidance

| Class | Module | What It Does |
|---|---|---|
| `ConstantReferenceGuidance` | `argos.guidance.basic_laws` | Holds a fixed target position, velocity, quaternion attitude, and/or angular velocity throughout the phase. |
| `CustomGuidanceLaw` | `argos.guidance.basic_laws` | Wraps any Python function `compute_reference(nav_data, sim_data) -> GuidanceOutput`. |
| `GuidancePlaceholder` | `argos.guidance.basic_laws` | No-op placeholder when no active guidance is needed. |

```python
import numpy as np
from argos.guidance.basic_laws import ConstantReferenceGuidance
from argos.math import quaternion_from_euler

guidance = ConstantReferenceGuidance(
    desired_quaternion=quaternion_from_euler(0.0, 0.0, 0.0),
)
```

---

## Controllers

| Class | Module | What It Does |
|---|---|---|
| `PDAttitudeController` | `argos.controllers.classic_controllers` | 3-axis quaternion PD attitude controller with configurable torque saturation (`Kp`, `Kd`, `maximum_torque`, `minimum_torque`). |
| `PDController` | `argos.controllers.classic_controllers` | Full 6-DOF PD controller generating both translational force and rotational torque (`Kp_rotational`, `Kd_rotational`, `Kp_translational`, `Kd_translational`). |
| `CustomController` | `argos.controllers.basic_laws` | Wraps any Python function `compute_control(nav_data, guid_data) -> ControlOutput`. |
| `ControllerPlaceholder` | `argos.controllers.basic_laws` | No-op placeholder returning zero force and torque. |

```python
from argos.controllers.classic_controllers import PDAttitudeController, PDController

# Attitude-only PD controller
att_ctrl = PDAttitudeController(
    Kp=1000.0,
    Kd=20000.0,
    maximum_torque=1000.0,
    minimum_torque=-1000.0,
)

# Full 6-DOF PD controller (translation + attitude)
ctrl_6dof = PDController(
    Kp_rotational=1000.0,
    Kd_rotational=20000.0,
    Kp_translational=10.0,
    Kd_translational=740.0,
)
```

---

## Control Allocators

| Class | Module | What It Does |
|---|---|---|
| `BasicRCSAllocator` | `argos.controllers.basic_laws` | Allocates commanded torque across a standard 6-thruster orthogonal RCS set (`±X`, `±Y`, `±Z`). |
| `MultiRCSAllocator` | `argos.controllers.basic_laws` | Allocates coupled 6-DOF force and torque commands across arbitrary multi-thruster RCS layouts. |
| `CustomControlAllocator` | `argos.controllers.basic_laws` | Wraps any Python function `allocate(control_output, actuators)`. |
| `ControlAllocatorPlaceholder` | `argos.controllers.basic_laws` | No-op placeholder that sends zero commands. |

```python
from argos.controllers.basic_laws import BasicRCSAllocator, MultiRCSAllocator

alloc_attitude = BasicRCSAllocator()   # For 6-thruster attitude control
alloc_6dof = MultiRCSAllocator()       # For full 6-DOF force + torque control
```
