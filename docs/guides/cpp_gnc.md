<span class="argos-kicker">C++17 SDK <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">GNC PLUGINS &amp; PIPELINE</span></span>

# C++ GNC Acceleration & Custom C++ Algorithms

ARGOS provides native C++17 implementations for built-in **Navigation**, **Guidance**, **Controller**, and **Control Allocator** classes, as well as a public C++17 SDK so you can write your own high-performance GNC algorithms in C++ and run them directly inside the simulation loop, seamlessly mixed with Python components.

!!! tip "New to Python vs. C++ in ARGOS?"
    Read [Using Python & C++](python_and_cpp.md) for a high-level decision guide, or jump straight to [Example 6, C++ GNC & Custom Transitions](../examples/example_6.md) for a runnable end-to-end script.

---

## 1. Built-in C++ GNC Backends

The following built-in GNC classes run in C++ **by default** (`backend="cpp"`), while keeping their pure-Python reference implementation available via `backend="python"`:

| Module | Class | Default Backend |
|---|---|---|
| `argos.navigation.basic_laws` | `IdealNavigation` | `"cpp"` |
| `argos.guidance.basic_laws` | `ConstantReferenceGuidance` | `"cpp"` |
| `argos.controllers.classic_controllers` | `PDController`, `PDAttitudeController` | `"cpp"` |
| `argos.controllers.basic_laws` | `BasicRCSAllocator`, `MultiRCSAllocator` | `"cpp"` |

```python
from argos.controllers.classic_controllers import PDController
from argos.controllers.basic_laws import MultiRCSAllocator

# Uses C++ by default (zero code changes required):
ctrl = PDController(
    Kp_rotational=1.0,
    Kd_rotational=0.4,
    Kp_translational=2.0,
    Kd_translational=0.8,
)
alloc = MultiRCSAllocator()

# Opt into pure Python explicitly (e.g. for debugging or parity checks):
ctrl_py = PDController(1.0, 0.4, 2.0, 0.8, backend="python")
```

### Fused C++ GNC Pipeline

When consecutive GNC stages on a `Spacecraft` are C++-backed (either built-ins or custom C++ plugins), ARGOS chains them inside a C++ `GncPipeline` without marshaling Python/NumPy dataclasses between stages:

- **All-C++ GNC (`Nav -> Guid -> Ctrl -> Alloc -> RCSThrusterBank`)**: executes in a single C++ pipeline step per tick, writing thruster commands directly into `RCSThrusterBank` and reporting per-stage timings when `Simulation.simulate(profile=True)`.
- **Mixed Python + C++ GNC** (for example, Python `CustomNavigation` + Python `CustomGuidanceLaw` + C++ `PDController` + C++ `MultiRCSAllocator` + C++ `RCSThrusterBank`): converts only at the Python↔C++ boundary while fusing Controller → Allocator → `RCSThrusterBank` directly in C++.

---

## 2. Writing Custom C++ GNC Algorithms

You do **not** need `pybind11` or any third-party library to write custom C++ GNC algorithms. ARGOS installs a self-contained, zero-dependency C++17 header SDK:

- `<argos/types.hpp>`, `Vec3`, `Quat` (scalar-last `[qx, qy, qz, qw]`), `Mat3`, `StateVariables`, `NavigationOutput`, `GuidanceOutput`, `ControlOutput`, `SensorReading`, `SimulationContext`, `SpacecraftSnapshot`, `ActuatorInfo`
- `<argos/math.hpp>`, vector/matrix ops, quaternion multiply/conjugate/normalize/error, DCM & Euler conversions
- `<argos/params.hpp>`, typed key-value `Params` container passed from Python
- `<argos/plugin.hpp>`, cross-platform export & registration macros (`ARGOS_REGISTER_NAVIGATION`, `ARGOS_REGISTER_GUIDANCE`, `ARGOS_REGISTER_CONTROLLER`, `ARGOS_REGISTER_ALLOCATOR`)
- `<argos/gnc/navigation_base.hpp>`, `argos::gnc::NavigationBase`
- `<argos/gnc/guidance_base.hpp>`, `argos::gnc::GuidanceBase`
- `<argos/gnc/controller_base.hpp>`, `argos::gnc::ControllerBase`
- `<argos/gnc/allocator_base.hpp>`, `argos::gnc::ControlAllocatorBase`

All four base classes support the same lifecycle hooks:

- `void configure(const argos::gnc::Params& params)`, called once on instantiation with keyword arguments passed from Python
- `void reset()`, reset internal state (e.g. filter covariance, integral terms)
- `std::unique_ptr<Base> clone() const`, deep copy for `copy()`, mission phase cloning, and Monte Carlo runs

> **Units & Conventions:** All simulation quantities use strict SI units (`m`, `s`, `kg`, `rad`, `N`, `N·m`) and scalar-last quaternions `[qx, qy, qz, qw]`.

### Example: Custom C++ Controller (`my_controller.cpp`)

```cpp
#include <argos/math.hpp>
#include <argos/plugin.hpp>

class MyPIController final : public argos::gnc::ControllerBase {
public:
    void configure(const argos::gnc::Params& params) override {
        kp_ = params.require_double("kp");
        ki_ = params.get_double("ki", 0.0);
        kd_ = params.get_double("kd", 0.0);
    }

    void reset() override {
        integral_ = argos::gnc::zero_vec3();
    }

    std::unique_ptr<argos::gnc::ControllerBase> clone() const override {
        return std::make_unique<MyPIController>(*this);
    }

    argos::gnc::ControlOutput compute_control(
        const argos::gnc::NavigationOutput& nav,
        const argos::gnc::GuidanceOutput& guid
    ) override {
        using namespace argos::gnc;

        const Vec3 pos_err = math::sub(guid.state.position, nav.spacecraft_state.position);
        const Vec3 vel_err = math::sub(guid.state.velocity, nav.spacecraft_state.velocity);

        for (int i = 0; i < 3; ++i) {
            integral_[i] += pos_err[i];
        }

        ControlOutput out{};
        for (int i = 0; i < 3; ++i) {
            out.force[i] = kp_ * pos_err[i] + ki_ * integral_[i] + kd_ * vel_err[i];
        }
        out.torque = zero_vec3();
        out.frame = "BODY";
        return out;
    }

private:
    double kp_ = 1.0;
    double ki_ = 0.0;
    double kd_ = 0.0;
    argos::gnc::Vec3 integral_ = argos::gnc::zero_vec3();
};

ARGOS_REGISTER_CONTROLLER(MyPIController)
```

### Example: Custom C++ Navigation, Guidance, and Allocator

- **Navigation** (`ARGOS_REGISTER_NAVIGATION(MyNav)`): implement `NavigationOutput estimate(const std::vector<SensorReading>& sensors)`. Each `SensorReading` provides `name`, `type`, `timestamp`, `sample_rate_sec`, `position`, `rotation_quat`, numeric `measurement` vector, and (`is_absolute_state == true`) full `spacecraft_state` / `target_state`.
- **Guidance** (`ARGOS_REGISTER_GUIDANCE(MyGuid)`): implement `GuidanceOutput compute_reference(const NavigationOutput& nav, const SimulationContext& ctx)`. `SimulationContext` provides `t`, `dt`, `dt_master`, `tick`, `max_sim_time`, `self` (`mass`, `inertia_tensor`, `true_state`, `target_name`), and `spacecrafts`.
- **Control Allocator** (`ARGOS_REGISTER_ALLOCATOR(MyAlloc)`): optionally override `set_actuators(const std::vector<ActuatorInfo>&)` to pre-index thrusters, and implement `void allocate(const ControlOutput& ctrl, std::vector<double>& commands_out)`.

> You may register more than one GNC type (e.g., both `ARGOS_REGISTER_CONTROLLER` and `ARGOS_REGISTER_ALLOCATOR`) inside the same `.cpp` file, each macro exports distinct C symbols.

---

## 3. Loading Custom C++ Plugins from Python

### Option A: Automatic JIT Compilation & Caching (Recommended)

Pass your `.cpp` file (or a list of `.cpp` files) directly to `argos.cpp.load_*`. ARGOS compiles it with C++17 optimization (`-O3` / `/O2`), caches the resulting shared library by SHA-256 content hash (in `~/.cache/argos/cpp_plugins` or `$ARGOS_CPP_CACHE_DIR`), and returns a standard `NavigationBase` / `GuidanceBase` / `ControllerBase` / `ControlAllocatorBase` instance:

```python
from argos.cpp import (
    load_navigation,
    load_guidance,
    load_controller,
    load_allocator,
)
from argos.general.dataclasses import MissionPhase

ctrl = load_controller(
    "my_controller.cpp",
    kp=2.5,
    ki=0.1,
    kd=0.8,
)

# Plugs straight into MissionPhase like any Python controller:
phase = MissionPhase(
    name="approach",
    controller=ctrl,
    # ...
)
```

If your C++ file uses an external header-only library such as Eigen, pass `include_dirs` (and optionally `library_dirs`, `libraries`, `extra_compile_args`, `build_type="Debug"`):

```python
ctrl = load_controller(
    "my_lqr_controller.cpp",
    include_dirs=["/usr/include/eigen3"],
    kp=1.0,
)
```

### Option B: External CMake Project (`find_package(argos)`)

For larger multi-file C++ projects, ARGOS installs a CMake package configuration. Query its location from Python:

```bash
python -c "import argos.cpp; print(argos.cpp.get_cmake_dir())"
```

Then in your `CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.18)
project(my_gnc_plugins LANGUAGES CXX)

find_package(argos REQUIRED)

add_library(my_controller SHARED my_controller.cpp)
target_link_libraries(my_controller PRIVATE argos::gnc_sdk)
```

Configure and build with `-Dargos_DIR=$(python -c "import argos.cpp; print(argos.cpp.get_cmake_dir())")`, then load the resulting `.so` / `.dylib` / `.dll` directly without invoking the JIT compiler:

```python
from argos.cpp import load_controller

ctrl = load_controller("build/libmy_controller.so", kp=2.5, kd=0.8)
```

---

## 4. Supported `Params` Types

Any keyword argument (or entry in `params={...}`) passed to `load_*` / `from_source` / `from_library` is converted into `argos::gnc::Params`:

| Python Type | C++ `Params` Getter |
|---|---|
| `float` (or `int`) | `get_double` / `require_double` |
| `int` | `get_int` / `require_int` |
| `bool` | `get_bool` / `require_bool` |
| `str` | `get_string` / `require_string` |
| 1D array of length 3 (or scalar) | `get_vec3` / `require_vec3` |
| 1D array of length 4 | `get_quat` / `require_quat` |
| 2D array of shape `(3, 3)` | `get_mat3` / `require_mat3` |
| 1D array of arbitrary length | `get_vector` / `require_vector` |
