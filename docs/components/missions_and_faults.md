<span class="argos-kicker">BUILT-IN COMPONENTS <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">TRANSITIONS, MANEUVERS &amp; FAULTS</span></span>

# Transitions, Maneuvers & Fault Modes

ARGOS includes ready-to-use building blocks for multi-phase mission logic, impulsive orbital maneuvers, and off-nominal failure scenarios.

---

## Phase Transition Conditions (`argos.core.transitions`)

All built-in transitions run natively in C++17 by default (`backend="cpp"`) so they add virtually zero overhead per simulation tick:

| Class | Triggers When | Key Parameters |
|---|---|---|
| `TimeTransition` | Simulation time `t` satisfies threshold | `time_threshold`, `comparison=">="` |
| `PhaseDurationTransition` | Time spent in the current phase satisfies duration | `duration`, `comparison=">="` |
| `RelativeDistanceTransition` | Distance $\|\mathbf{r}_{\text{self}} - \mathbf{r}_{\text{ref}}\|$ crosses threshold [m] | `threshold`, `comparison="<="`, `target_name=None`, `reference_point=None`, `use_navigation=False` |
| `RelativeVelocityTransition` | Relative speed $\|\mathbf{v}_{\text{self}} - \mathbf{v}_{\text{ref}}\|$ crosses threshold [m/s] | `threshold`, `comparison="<="`, `target_name=None`, `reference_velocity=None`, `use_navigation=False` |
| `AllOfTransition` | **All** child conditions are true (logical AND) | `conditions=[...]` |
| `AnyOfTransition` | **Any** child condition is true (logical OR) | `conditions=[...]` |

```python
from argos.core.transitions import AllOfTransition, RelativeDistanceTransition, TimeTransition

cond = AllOfTransition([
    TimeTransition(600.0, ">="),
    RelativeDistanceTransition(250.0, "<="),
])
```

---

## Impulsive Maneuvers (`argos.maneuvers`)

### `ImpulsiveManeuver`

Applies an instantaneous velocity increment $\Delta \mathbf{v}$ (in `m/s`, in the current propagation frame) at a scheduled simulation time `time` [s]:

```python
import numpy as np
from argos.maneuvers.impulsive_maneuver import ImpulsiveManeuver

burn = ImpulsiveManeuver(
    name="Orbit Insertion",
    time=180.0,
    delta_v=np.array([0.0, 50.0, 0.0]),
)
mission_manager.add_impulsive_maneuver(burn)
```

---

## Fault Modes (`argos.faults`)

Attach any fault mode to a named sensor or actuator using `FaultEvent` and `sc.fault_manager.add_fault_events(...)`.

### RCS Actuator Fault Modes (`argos.faults.actuator_faults.rcs_faults`)

| Class | Failure Behavior | Key Parameters |
|---|---|---|
| `RCSThrusterCompleteLoss` | Thruster output drops to zero (failed off) | None |
| `RCSThrusterPartialLoss` | Output scales by `(1 - loss_factor)` | `loss_factor` (e.g., `0.5` = 50% loss) |
| `RCSThrusterStuck` | Thruster freezes at a stuck output level | `stuck_value` / stuck behavior |

### Sensor Fault Modes (`argos.faults.sensor_faults`)

| Class | Module | Failure Behavior |
|---|---|---|
| `SensorStuck` | `sensors_fault_modes` | Freezes generic sensor output at its last value |
| `AbsoluteSensorCompleteLoss` | `absolute_sensor_fault_mode` | Zeroes / drops absolute sensor readings |
| `AbsoluteSensorIncreasedNoise` | `absolute_sensor_fault_mode` | Injects elevated measurement noise |
| `AbsoluteSensorDelayedMeasurement` | `absolute_sensor_fault_mode` | Delays sensor measurements in time |
| `AbsoluteSensorStuckMeasurement` | `absolute_sensor_fault_mode` | Freezes absolute sensor readings |
| `AbsoluteSensorIntermittentLoss` | `absolute_sensor_fault_mode` | Randomly drops measurements intermittently |

```python
from argos.faults.actuator_faults.rcs_faults import RCSThrusterPartialLoss
from argos.faults.fault_base import FaultEvent

event = FaultEvent(
    event_name="RCS_X_pos 50% Loss",
    component_name="RCS_X_pos",
    fault_mode=RCSThrusterPartialLoss(loss_factor=0.5),
    activation_condition=lambda sim_data: sim_data.t >= 30.0,
    deactivation_condition=lambda sim_data: sim_data.t >= 150.0,
)
sc.fault_manager.add_fault_events(event)
```
