<span class="argos-kicker">03 // USER GUIDE <span class="argos-kicker-sep">//</span> <span class="argos-kicker-sub">PYTHON &amp; C++</span></span>

# Using Python & C++ in ARGOS

ARGOS gives you the comfort of **Python** for setting up missions and prototyping algorithms, combined with the speed of **C++17** for heavy numerical loops. You decide how much Python and how much C++ you want in any scenario, and you can mix both in the same spacecraft.

---

## Choosing the Right Approach

| What You Want to Do | Recommended Approach |
|---|---|
| Run standard orbits, attitude control, or multi-phase missions | **Use the built-in classes**: they already run in C++17 automatically |
| Prototype a new guidance, navigation, or control idea quickly | **Write a Python function** (`CustomGuidanceLaw`, `CustomController`, etc.) or subclass a `*Base` class |
| Step through a built-in algorithm in a Python debugger | Pass `backend="python"` (or `integration_method="NATIVE_RK45"`) |
| Speed up your own custom algorithm for long runs or Monte Carlo sweeps | **Write a standalone `.cpp` file** and load it with `argos.cpp.load_*` |

---

## 1. Built-in C++ Acceleration (Automatic)

Out of the box, ARGOS runs its built-in propagators, GNC laws, RCS thruster banks, and mission transitions in compiled C++17:

- **Propagators**: `integration_method="CPP_RK45"` (default)
- **GNC Laws**: `IdealNavigation`, `ConstantReferenceGuidance`, `PDController`, `PDAttitudeController`, `BasicRCSAllocator`, `MultiRCSAllocator` (`backend="cpp"` by default)
- **Mission Manager & Transitions**: `MissionManager`, `TimeTransition`, `PhaseDurationTransition`, `RelativeDistanceTransition`, `RelativeVelocityTransition`, `AllOfTransition`, `AnyOfTransition` (`backend="cpp"` by default)

You can switch any built-in component back to pure Python at any time, for instance, to inspect intermediate values or verify numerical agreement:

```python
from argos.controllers.classic_controllers import PDAttitudeController
from argos.propagators.native_propagator import NativeRotationalPropagator

# Fast C++17 (default: no extra argument needed)
ctrl_fast = PDAttitudeController(Kp=1000.0, Kd=20000.0)
prop_fast = NativeRotationalPropagator(integration_method="CPP_RK45")

# Pure Python (handy for debugging or A/B verification)
ctrl_py = PDAttitudeController(Kp=1000.0, Kd=20000.0, backend="python")
prop_py = NativeRotationalPropagator(integration_method="NATIVE_RK45")
```

---

## 2. Writing Custom Algorithms in Python

Whenever you want to test your own algorithm, start in Python, there is no build step and you have full access to NumPy and SciPy.

### Quick Functions (`Custom*` Wrappers)

For stateless laws, wrap a regular Python function:

```python
from argos.general.dataclasses import GuidanceOutput, StateVariables
from argos.guidance.basic_laws import CustomGuidanceLaw
from argos.math import quaternion_from_euler

def point_to_zero(nav_data, sim_data):
    return GuidanceOutput(
        state=StateVariables(attitude=quaternion_from_euler(0.0, 0.0, 0.0))
    )

guidance = CustomGuidanceLaw(custom_reference_function=point_to_zero)
```

### Stateful Classes (`*Base` Subclasses)

For algorithms that keep internal state (like Kalman filters, integral controllers, or custom sensors), subclass the corresponding base class (`NavigationBase`, `GuidanceBase`, `ControllerBase`, `ControlAllocatorBase`, `SensorBase`, `ActuatorBase`):

```python
import numpy as np
from argos.controllers.controller_base import ControllerBase
from argos.frames.frames import BODY_frame
from argos.general.dataclasses import ControlOutput, GuidanceOutput, NavigationOutput

class SimplePositionController(ControllerBase):
    def __init__(self, kp: float):
        super().__init__()
        self.kp = kp

    def compute_control(
        self,
        navigation_data: NavigationOutput,
        guidance_data: GuidanceOutput,
    ) -> ControlOutput:
        pos_err = guidance_data.state.position - navigation_data.spacecraft_state.position
        return ControlOutput(
            force=self.kp * pos_err,
            torque=np.zeros(3),
            frame=BODY_frame,
        )
```

---

## 3. Writing Custom Algorithms in C++17

If a custom Python stage becomes your bottleneck, you can port **just that one stage** to C++17 and keep the rest of your simulation in Python. You don't need `pybind11` or a build script, just pass your `.cpp` file to `argos.cpp.load_*`, and ARGOS compiles and caches it automatically:

```python
from argos.cpp import load_controller, load_transition

my_ctrl = load_controller("my_controller.cpp", kp=2.5, kd=0.8)
my_cond = load_transition("my_transition.cpp", omega_tol=0.01)
```

When consecutive stages are in C++, ARGOS automatically chains them together in a single C++ pass per tick so there is no Python overhead between stages.

To learn how to write your own C++17 plugins, see:

- **[C++ GNC & Custom Algorithms](cpp_gnc.md)**
- **[C++ MissionManager & Custom Transitions](cpp_mission_manager.md)**
- **[Example 6: C++ GNC & Custom Transitions](../examples/example_6.md)**

---

## 4. Measuring Simulation Speed (`profile=True`)

Not sure which part of your simulation is taking the most time? Pass `profile=True` to `sim.simulate()` to print a per-stage timing breakdown at the end of the run:

```python
metadata = sim.simulate(profile=True)
```
