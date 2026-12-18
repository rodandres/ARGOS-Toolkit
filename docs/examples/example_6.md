<span class="argos-kicker">EXAMPLE 06 <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">C++17 BACKENDS &amp; PLUGINS</span></span>

# Example 6: C++17 GNC Backends, Custom C++ Controller & Custom C++ Transition

This example demonstrates how to use ARGOS's C++17 acceleration layer and public plugin SDK:

1. **Built-in Backend Switching**: comparing `backend="python"` vs. `backend="cpp"` on the same attitude-control scenario.
2. **Custom C++17 Controller Plugin**: writing a zero-dependency C++17 PD attitude controller using `<argos/math.hpp>` and `<argos/plugin.hpp>`, JIT-compiled and cached automatically via `argos.cpp.load_controller()`.
3. **Custom C++17 Transition Plugin**: writing a stateful C++17 attitude-settling monitor (`ARGOS_REGISTER_TRANSITION`) loaded via `argos.cpp.load_transition()` to switch from slew mode to fine-hold mode.

!!! info "Run This Example Locally"
    Download or open the source files directly: [Python script (`example_6_cpp_gnc_and_transitions.py`)](https://github.com/rodandres/ARGOS-GNC-Toolkit/blob/main/examples/py/example_6_cpp_gnc_and_transitions.py) · [Jupyter notebook (`example_6_cpp_gnc_and_transitions.ipynb`)](https://github.com/rodandres/ARGOS-GNC-Toolkit/blob/main/examples/ipynb/example_6_cpp_gnc_and_transitions.ipynb).

## Imports & Setup

```python
from pathlib import Path
import tempfile
import time

import numpy as np

from argos.actuators.RCS import RCSThruster
from argos.controllers.basic_laws import BasicRCSAllocator
from argos.controllers.classic_controllers import PDAttitudeController
from argos.core.mission_manager import MissionManager
from argos.core.simulation import Simulation
from argos.cpp import load_controller, load_transition
from argos.environments.environments import ClassicalEnvironment
from argos.frames.frames import ENU_inertial_frame
from argos.general.dataclasses import MissionPhase
from argos.general.general_data import Ix_total, Iy_total, Iz_total
from argos.guidance.basic_laws import ConstantReferenceGuidance
from argos.math import quaternion_from_euler
from argos.navigation.basic_laws import IdealNavigation
from argos.propagators.native_propagator import NativeRotationalPropagator
from argos.sensors.generic_sensor import AbsoluteSensor
```

## Part 1: Built-in Python vs. C++ Backend Benchmark

Built-in GNC classes (`IdealNavigation`, `ConstantReferenceGuidance`, `PDAttitudeController`, `BasicRCSAllocator`) and `MissionManager` all accept `backend="cpp"` (default) or `backend="python"`.

Let's build a helper that runs the exact same 60-second attitude slew under both backends and compares wall-clock runtime and final attitude.

```python
def make_thrusters():
    dirs = [
        [1, 0, 0], [-1, 0, 0],
        [0, 1, 0], [0, -1, 0],
        [0, 0, 1], [0, 0, -1],
    ]
    return [
        RCSThruster(
            nominal_thrust=0.0,
            direction=np.array(d, dtype=float),
            override_torque_value=300.0,
            modulation_window=0.1,
            minimum_on_time=0.01,
            activation_threshold=0.0,
        )
        for d in dirs
    ]


def run_builtin_benchmark(backend: str):
    env = ClassicalEnvironment()
    sim = Simulation(max_sim_time=60.0, environment=env, verbose=False)

    integration_method = "CPP_RK45" if backend == "cpp" else "NATIVE_RK45"
    rot_prop = NativeRotationalPropagator(
        integration_method=integration_method,
        propagation_frame=ENU_inertial_frame,
    )

    phase = MissionPhase(
        name="Slew",
        navigation=IdealNavigation(backend=backend),
        guidance=ConstantReferenceGuidance(
            desired_quaternion=quaternion_from_euler(0.0, 0.0, 0.0),
            backend=backend,
        ),
        controller=PDAttitudeController(
            Kp=1000.0,
            Kd=20000.0,
            maximum_torque=1000.0,
            minimum_torque=-1000.0,
            backend=backend,
        ),
        allocator=BasicRCSAllocator(backend=backend),
        rotational_model=rot_prop,
        dt_nav=0.1,
        dt_guid=1.0,
        dt_control=0.1,
        dt_propagation=0.01,
    )

    mm = MissionManager(initial_phase=phase, backend=backend)

    sim.add_spacecraft(
        name=f"SC_{backend}",
        initial_attitude=quaternion_from_euler(
            np.deg2rad(35.0), np.deg2rad(-20.0), np.deg2rad(10.0)
        ),
        initial_angular_velocity=np.array([-0.05, 0.04, 0.06]),
        inertia_tensor=np.diag([Ix_total, Iy_total, Iz_total]),
        actuators=make_thrusters(),
        sensors=[AbsoluteSensor(100.0, verbose=False)],
        mission_manager=mm,
        verbose=False,
    )

    t0 = time.perf_counter()
    sim.simulate()
    elapsed = time.perf_counter() - t0
    final_q = sim.simulation_data.spacecrafts[0].spacecraft_data.true_state.attitude.copy()
    return elapsed, final_q


t_py, q_py = run_builtin_benchmark("python")
t_cpp, q_cpp = run_builtin_benchmark("cpp")

print(f"Python backend : {t_py:.3f} s | final quat = {np.round(q_py, 5)}")
print(f"C++17 backend  : {t_cpp:.3f} s | final quat = {np.round(q_cpp, 5)}")
print(f"Speedup        : {t_py / max(t_cpp, 1e-9):.1f}x")
```

## Part 2: Writing & JIT-Loading a Custom C++17 Controller & Transition

You do **not** need `pybind11` or external libraries to write custom C++17 GNC algorithms or mission transitions. ARGOS ships a self-contained header SDK (`<argos/math.hpp>`, `<argos/plugin.hpp>`).

Below we write a single `.cpp` file that registers **both**:
- `CustomPDAttitudeController` (`ARGOS_REGISTER_CONTROLLER`)
- `OmegaSettledTransition` (`ARGOS_REGISTER_TRANSITION`): fires once $\|\boldsymbol{\omega}\| \le \omega_{\text{tol}}$ for `required_ticks` consecutive ticks.

```python
CPP_PLUGIN_SOURCE = r"""
#include <algorithm>
#include <argos/math.hpp>
#include <argos/plugin.hpp>

class CustomPDAttitudeController final : public argos::gnc::ControllerBase {
public:
    void configure(const argos::gnc::Params& params) override {
        kp_ = params.require_double("kp");
        kd_ = params.require_double("kd");
        max_torque_ = params.get_double("max_torque", 1000.0);
    }

    std::unique_ptr<argos::gnc::ControllerBase> clone() const override {
        return std::make_unique<CustomPDAttitudeController>(*this);
    }

    argos::gnc::ControlOutput compute_control(
        const argos::gnc::NavigationOutput& nav,
        const argos::gnc::GuidanceOutput& guid
    ) override {
        using namespace argos::gnc;

        const Quat q_err = math::quat_error(
            nav.spacecraft_state.attitude,
            guid.state.attitude
        );
        const Vec3 omega_err = math::sub(
            guid.state.angular_velocity,
            nav.spacecraft_state.angular_velocity
        );

        ControlOutput out{};
        out.force = zero_vec3();
        for (int i = 0; i < 3; ++i) {
            const double raw = kp_ * q_err[i] + kd_ * omega_err[i];
            out.torque[i] = std::clamp(raw, -max_torque_, max_torque_);
        }
        out.frame = "BODY";
        return out;
    }

private:
    double kp_ = 1000.0;
    double kd_ = 20000.0;
    double max_torque_ = 1000.0;
};

class OmegaSettledTransition final : public argos::mission::TransitionConditionBase {
public:
    void configure(const argos::gnc::Params& params) override {
        omega_tol_ = params.require_double("omega_tol");
        required_ticks_ = static_cast<int>(params.get_int("required_ticks", 50));
    }

    void reset() override { settled_ticks_ = 0; }

    void on_phase_enter(const argos::mission::TransitionContext& /*ctx*/) override {
        settled_ticks_ = 0;
    }

    std::unique_ptr<argos::mission::TransitionConditionBase> clone() const override {
        return std::make_unique<OmegaSettledTransition>(*this);
    }

    bool evaluate(const argos::mission::TransitionContext& ctx) override {
        const double omega_norm = argos::gnc::math::norm(
            ctx.self.snapshot.true_state.angular_velocity
        );
        if (omega_norm <= omega_tol_) {
            ++settled_ticks_;
        } else {
            settled_ticks_ = 0;
        }
        return settled_ticks_ >= required_ticks_;
    }

private:
    double omega_tol_ = 0.01;
    int required_ticks_ = 50;
    int settled_ticks_ = 0;
};

ARGOS_REGISTER_CONTROLLER(CustomPDAttitudeController)
ARGOS_REGISTER_TRANSITION(OmegaSettledTransition)
"""

plugin_dir = Path(tempfile.mkdtemp(prefix="argos_example6_"))
plugin_cpp = plugin_dir / "custom_slew_plugin.cpp"
plugin_cpp.write_text(CPP_PLUGIN_SOURCE, encoding="utf-8")
```

## Part 3: Run a Two-Phase Fused C++ Simulation with Profiling

`load_controller()` and `load_transition()` automatically compile the C++17 source with `-O3` and cache the shared library by SHA-256 content hash. Subsequent runs reuse the cached binary instantly.

```python
slew_controller = load_controller(
    plugin_cpp,
    kp=1200.0,
    kd=22000.0,
    max_torque=1000.0,
)
hold_controller = load_controller(
    plugin_cpp,
    kp=600.0,
    kd=15000.0,
    max_torque=300.0,
)
settled_transition = load_transition(
    plugin_cpp,
    omega_tol=0.015,
    required_ticks=50,
)

env = ClassicalEnvironment()
sim = Simulation(max_sim_time=180.0, environment=env, verbose=True)

rot_prop = NativeRotationalPropagator(
    integration_method="CPP_RK45",
    propagation_frame=ENU_inertial_frame,
)

slew_phase = MissionPhase(
    name="High-Authority Slew",
    navigation=IdealNavigation(),
    guidance=ConstantReferenceGuidance(
        desired_quaternion=quaternion_from_euler(0.0, 0.0, 0.0)
    ),
    controller=slew_controller,
    allocator=BasicRCSAllocator(),
    rotational_model=rot_prop,
    dt_nav=0.1,
    dt_guid=1.0,
    dt_control=0.1,
    dt_propagation=0.01,
)

hold_phase = MissionPhase(
    name="Fine Attitude Hold",
    navigation=IdealNavigation(),
    guidance=ConstantReferenceGuidance(
        desired_quaternion=quaternion_from_euler(0.0, 0.0, 0.0)
    ),
    controller=hold_controller,
    allocator=BasicRCSAllocator(),
    rotational_model=NativeRotationalPropagator(
        integration_method="CPP_RK45",
        propagation_frame=ENU_inertial_frame,
    ),
    dt_nav=0.1,
    dt_guid=1.0,
    dt_control=0.1,
    dt_propagation=0.01,
)

mm = MissionManager(initial_phase=slew_phase, verbose=True)
mm.add_phases([hold_phase])
mm.add_transition(
    from_phase=slew_phase,
    target_phase=hold_phase,
    condition=settled_transition,
    transition_name="Slew Settled -> Fine Hold",
)

sim.add_spacecraft(
    name="CppPluginSC",
    initial_attitude=quaternion_from_euler(
        np.deg2rad(45.0), np.deg2rad(-30.0), np.deg2rad(-10.0)
    ),
    initial_angular_velocity=np.array([-0.08, 0.05, 0.1]),
    inertia_tensor=np.diag([Ix_total, Iy_total, Iz_total]),
    actuators=make_thrusters(),
    sensors=[AbsoluteSensor(100.0, verbose=False)],
    mission_manager=mm,
    verbose=True,
)

# Pass profile=True to inspect per-stage timings
metadata = sim.simulate(profile=True)
```

```python
from argos.visualization.state_variables import (
    plot_angular_velocity,
    plot_attitude_quaternions,
)

plot_attitude_quaternions("CppPluginSC", metadata, show=True)
plot_angular_velocity("CppPluginSC", metadata, show=True)
```

---

## Sample Output

![Attitude quaternion tracking with compiled C++17 GNC pipeline in Example 6](../assets/examples/example_6_attitude_quaternions.png)

![Angular velocity damping across C++17 mission phase transitions in Example 6](../assets/examples/example_6_angular_velocity.png)
