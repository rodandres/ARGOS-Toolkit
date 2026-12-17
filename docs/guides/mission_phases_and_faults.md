<span class="argos-kicker">04 // USER GUIDE <span class="argos-kicker-sep">//</span> <span class="argos-kicker-sub">MISSIONS, MANEUVERS &amp; FAULTS</span></span>

# Mission Phases, Impulsive Maneuvers & Faults

Real spacecraft missions change dynamics models, GNC algorithms, sampling rates, and operational health over time. ARGOS models this natively through `MissionManager`, `ImpulsiveManeuver`, and `FaultManager`.

---

## 1. Multi-Phase Mission Management

A `MissionPhase` groups the active propagators, GNC components, and execution periods (`dt_propagation`, `dt_nav`, `dt_guid`, `dt_control`). A `MissionManager` connects phases with ordered transition conditions:

```mermaid
stateDiagram-v2
    [*] --> Coast
    Coast --> Approach: TimeTransition / RelativeDistanceTransition
    Approach --> Hold: RelativeDistanceTransition <= 20 m
    Approach --> SafeMode: FDIR Fault Transition
    Hold --> [*]
```

### Built-in C++ Transitions vs. Python Callables

Prefer built-in C++ transition primitives from `argos.core.transitions` whenever possible, they evaluate with zero Python/GIL overhead per tick:

- `TimeTransition(time_threshold, comparison=">=")`
- `PhaseDurationTransition(duration, comparison=">=")`
- `RelativeDistanceTransition(threshold, comparison="<=", target_name=..., use_navigation=False)`
- `RelativeVelocityTransition(threshold, comparison="<=", target_name=..., use_navigation=False)`
- `AllOfTransition([...])` / `AnyOfTransition([...])`

```python
from argos.core.mission_manager import MissionManager
from argos.core.transitions import AllOfTransition, RelativeDistanceTransition, TimeTransition

mm = MissionManager(initial_phase=coast_phase, verbose=True)
mm.add_phases([approach_phase, hold_phase])

mm.add_transition(
    from_phase=coast_phase,
    target_phase=approach_phase,
    condition=AllOfTransition([
        TimeTransition(600.0, ">="),
        RelativeDistanceTransition(500.0, "<="),
    ]),
    transition_name="Coast to Approach",
)
```

For custom Python logic, pass any `Callable[[SimulationData], bool]` as `condition`. For one-shot Python reconfiguration that should only run **when** a transition fires (not on every tick), pass `on_transition=callback`.

---

## 2. Scheduled Impulsive Maneuvers

Use `ImpulsiveManeuver` to apply an instantaneous translational velocity increment $\Delta \mathbf{v}$ (in `m/s`, expressed in the current propagation frame) at a scheduled simulation time:

```python
import numpy as np
from argos.maneuvers.impulsive_maneuver import ImpulsiveManeuver

burn = ImpulsiveManeuver(
    name="Insertion Burn",
    time=300.0,
    delta_v=np.array([0.0, 25.0, 0.0]),  # m/s in current propagation frame
)

mission_manager.add_impulsive_maneuver(burn)
```

During the simulation loop, due maneuvers execute immediately after `FaultManager.update()` and before the GNC chain, updating `true_state.velocity += delta_v` and marking `burn.executed = True`.

---

## 3. Fault Injection (`FaultManager`, `FaultEvent`, `FaultMode`)

Every `Spacecraft` owns a `FaultManager` (`sc.fault_manager`) and every sensor/actuator carries a `FaultInjector`. Faults are activated and optionally deactivated dynamically via `FaultEvent` objects:

| Target | Built-in `FaultMode` Classes | Module |
|---|---|---|
| **RCS Actuators** | `RCSThrusterCompleteLoss`, `RCSThrusterPartialLoss`, `RCSThrusterStuck` | `argos.faults.actuator_faults.rcs_faults` |
| **Absolute Sensors** | `AbsoluteSensorCompleteLoss`, `AbsoluteSensorIncreasedNoise`, `AbsoluteSensorDelayedMeasurement`, `AbsoluteSensorStuckMeasurement`, `AbsoluteSensorIntermittentLoss` | `argos.faults.sensor_faults.absolute_sensor_fault_mode` |
| **Generic Sensors** | `SensorStuck` | `argos.faults.sensor_faults.sensors_fault_modes` |

```python
from argos.faults.actuator_faults.rcs_faults import RCSThrusterPartialLoss
from argos.faults.fault_base import FaultEvent

fault_event = FaultEvent(
    event_name="Thruster X+ 50% Degradation",
    component_name="RCS_X_pos",
    fault_mode=RCSThrusterPartialLoss(loss_factor=0.5),
    activation_condition=lambda sim_data: sim_data.t >= 120.0,
    deactivation_condition=lambda sim_data: sim_data.t >= 240.0,
)

sc.fault_manager.add_fault_events(fault_event)
```

!!! warning "Component Names Must Match"
    `FaultEvent.component_name` must match the exact `name` attribute of a sensor or actuator attached to that spacecraft, otherwise `add_fault_events()` raises a `ValueError` during lookup.

See [Example 5, Faults & Impulsive Maneuvers](../examples/example_5.md) for a complete runnable demonstration.
