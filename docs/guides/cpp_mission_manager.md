<span class="argos-kicker">C++17 SDK <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">MISSION FSM &amp; TRANSITIONS</span></span>

# C++ MissionManager & Custom C++ Transitions

`MissionManager` runs on a native C++17 finite-state-machine backend (`backend="cpp"`, default) with built-in C++ transition primitives, C++ impulsive maneuver scheduling, and a public C++17 plugin SDK so you can write your own high-performance transition monitors (such as FDIR detectors, rendezvous range gates, or attitude-lock checks) in C++ and mix them freely with Python transitions.

!!! tip "Related Guides"
    See [Mission Phases, Maneuvers & Faults](mission_phases_and_faults.md) for general mission setup, and [Example 6, C++ GNC & Custom Transitions](../examples/example_6.md) for a runnable custom C++ transition demo.

---

## 1. Built-in C++ Transition Conditions

All built-in transition conditions live in `argos.core.transitions` (also re-exported from `argos.core.mission_manager`) and default to `backend="cpp"` (with `backend="python"` available for reference/debugging):

| Class | Description | Key Parameters |
|---|---|---|
| `TimeTransition` | Compare simulation/spacecraft time `t` [s] | `time_threshold`, `comparison=">="` |
| `PhaseDurationTransition` | Compare elapsed time in current phase `t - phase_entry_time` [s] | `duration`, `comparison=">="` |
| `RelativeDistanceTransition` | Compare Euclidean distance `||r_self - r_ref||` [m] | `threshold`, `comparison="<="`, `target_name=None`, `reference_point=None`, `use_navigation=False` |
| `RelativeVelocityTransition` | Compare relative speed `||v_self - v_ref||` [m/s] | `threshold`, `comparison="<="`, `target_name=None`, `reference_velocity=None`, `use_navigation=False` |
| `AllOfTransition` | Logical AND combinator (short-circuit) | `conditions` |
| `AnyOfTransition` | Logical OR combinator (short-circuit) | `conditions` |

```python
from argos.core.mission_manager import MissionManager
from argos.core.transitions import (
    AllOfTransition,
    PhaseDurationTransition,
    RelativeDistanceTransition,
    TimeTransition,
)

mm = MissionManager(coasting_phase, verbose=True)
mm.add_phases([approach_phase, docking_phase, hold_phase])

# Pure C++ fast-path transition (zero Python overhead per tick):
mm.add_transition(
    from_phase=coasting_phase,
    target_phase=approach_phase,
    condition=AllOfTransition([
        TimeTransition(12600.0, ">="),
        RelativeDistanceTransition(220.0, "<="),
    ]),
    transition_name="Coast to Approach",
)
```

### One-Shot `on_transition` Callbacks

When a transition needs to perform Python-side reconfiguration (such as updating sensor sample rates, thruster modulation windows, or logging) **only when the transition fires**, pass `on_transition`:

```python
def reconfigure_for_docking(simulation_data):
    # Runs once when the transition triggers, not on every tick
    ...

mm.add_transition(
    from_phase=approach_phase,
    target_phase=docking_phase,
    condition=RelativeDistanceTransition(20.0, "<="),
    transition_name="Approach to Docking",
    on_transition=reconfigure_for_docking,
)
```

---

## 2. Writing Custom C++ Transition Plugins

Include `<argos/plugin.hpp>`, subclass `argos::mission::TransitionConditionBase`, and export it with `ARGOS_REGISTER_TRANSITION(ClassName)`.

### Available Lifecycle Hooks

- `void configure(const argos::gnc::Params& params)`, configure from Python keyword arguments
- `void reset()`, reset internal state (counters, windows, filters)
- `void on_phase_enter(const argos::mission::TransitionContext& ctx)`, automatically invoked when entering a phase that has this transition as an outgoing edge
- `std::unique_ptr<TransitionConditionBase> clone() const`, deep copy for `copy()`
- `bool evaluate(const argos::mission::TransitionContext& ctx)`, per-tick predicate

### `TransitionContext` Fields

`ctx` is a pure-C++ snapshot with zero Python/GIL callbacks:

- Timing & phase: `ctx.t`, `ctx.dt_master`, `ctx.tick`, `ctx.max_sim_time`, `ctx.current_phase_name`, `ctx.phase_entry_time`, `ctx.time_in_phase`
- Owning spacecraft telemetry (`ctx.self`):
  - `ctx.self.snapshot` (`name`, `mass`, `inertia_tensor`, `inertia_tensor_inv`, `true_state`, `target_name`)
  - `ctx.self.navigation_data`, `ctx.self.guidance_data`, `ctx.self.control_data`
  - `ctx.self.exerted_force`, `ctx.self.exerted_torque`
- All spacecraft snapshots: `ctx.spacecrafts`

### Example: Stateful C++ FDIR Force-Residual Transition (`fdir_transition.cpp`)

```cpp
#include <argos/math.hpp>
#include <argos/plugin.hpp>

class ForceResidualTransition final : public argos::mission::TransitionConditionBase {
public:
    void configure(const argos::gnc::Params& params) override {
        residual_threshold_ = params.require_double("residual_threshold");
        required_consecutive_ = static_cast<int>(params.get_int("required_consecutive", 5));
    }

    void reset() override {
        consecutive_ = 0;
    }

    void on_phase_enter(const argos::mission::TransitionContext& /*ctx*/) override {
        consecutive_ = 0;
    }

    std::unique_ptr<argos::mission::TransitionConditionBase> clone() const override {
        return std::make_unique<ForceResidualTransition>(*this);
    }

    bool evaluate(const argos::mission::TransitionContext& ctx) override {
        const auto diff = argos::gnc::math::sub(
            ctx.self.control_data.force,
            ctx.self.exerted_force
        );
        if (argos::gnc::math::norm(diff) > residual_threshold_) {
            ++consecutive_;
        } else {
            consecutive_ = 0;
        }
        return consecutive_ >= required_consecutive_;
    }

private:
    double residual_threshold_ = 1.0;
    int required_consecutive_ = 5;
    int consecutive_ = 0;
};

ARGOS_REGISTER_TRANSITION(ForceResidualTransition)
```

---

## 3. Loading Custom C++ Transitions from Python

Use `argos.cpp.load_transition` (JIT-compiled and content-hash cached automatically, or loads a pre-built `.so` / `.dylib` / `.dll` built with `find_package(argos)`):

```python
from argos.cpp import load_transition

fdir_cond = load_transition(
    "fdir_transition.cpp",
    residual_threshold=5.0,
    required_consecutive=5,
)

mm.add_transition(
    from_phase=high_bandwidth_phase,
    target_phase=relative_hold_phase,
    condition=fdir_cond,
    transition_name="FDIR Fault Detected",
)
```

You can freely mix C++ transitions (`TimeTransition`, `RelativeDistanceTransition`, `CppTransitionCondition`, etc.) and Python callable transitions (`Callable[[SimulationData], bool]`) in the same `MissionManager`; transitions are always evaluated in exact registration order.
