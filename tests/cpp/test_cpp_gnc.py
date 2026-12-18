"""Unit, parity, and end-to-end tests for C++ GNC built-ins and custom C++ plugins."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from argos.actuators.RCS import RCSThruster
from argos.controllers.basic_laws import BasicRCSAllocator, MultiRCSAllocator
from argos.controllers.classic_controllers import PDAttitudeController, PDController
from argos.controllers.controller_base import ControlAllocatorBase, ControllerBase
from argos.core.mission_manager import MissionManager
from argos.core.simulation import Simulation
from argos.cpp import (
    CppControlAllocator,
    CppController,
    CppGuidance,
    CppNavigation,
    compile_plugin,
    get_cmake_dir,
    get_include_dir,
    load_allocator,
    load_controller,
    load_guidance,
    load_navigation,
)
from argos.environments.environments import ClassicalEnvironment
from argos.frames.frames import ECI_frame
from argos.general.dataclasses import (
    ControlOutput,
    GuidanceOutput,
    MissionPhase,
    NavigationOutput,
    SimulationData,
    StateVariables,
)
from argos.guidance.basic_laws import ConstantReferenceGuidance
from argos.guidance.guidance_base import GuidanceBase
from argos.navigation.basic_laws import IdealNavigation
from argos.navigation.navigation_base import NavigationBase
from argos.propagators.native_propagator import (
    NativeRotationalPropagator,
    NativeTranslationalPropagator,
)
from argos.sensors.generic_sensor import AbsoluteSensor

# ============================================================================
# SDK path discovery
# ============================================================================


def test_sdk_paths_exist():
    inc = get_include_dir()
    assert (inc / "argos" / "types.hpp").is_file()
    assert (inc / "argos" / "math.hpp").is_file()
    assert (inc / "argos" / "params.hpp").is_file()
    assert (inc / "argos" / "plugin.hpp").is_file()
    assert (inc / "argos" / "gnc" / "navigation_base.hpp").is_file()
    assert (inc / "argos" / "gnc" / "guidance_base.hpp").is_file()
    assert (inc / "argos" / "gnc" / "controller_base.hpp").is_file()
    assert (inc / "argos" / "gnc" / "allocator_base.hpp").is_file()

    cmake_dir = get_cmake_dir()
    assert (cmake_dir / "argosConfig.cmake").is_file()


# ============================================================================
# Built-in Python <-> C++ parity tests
# ============================================================================


def test_pd_controller_cpp_python_parity():
    rng = np.random.default_rng(42)

    ctrl_py = PDController(
        Kp_rotational=np.array([1.2, 0.8, 1.5]),
        Kd_rotational=np.array([0.4, 0.5, 0.3]),
        Kp_translational=np.array([2.0, 2.5, 1.0]),
        Kd_translational=np.array([0.7, 0.9, 0.6]),
        minimum_torque=-0.5,
        maximum_torque=0.5,
        backend="python",
    )
    ctrl_cpp = PDController(
        Kp_rotational=np.array([1.2, 0.8, 1.5]),
        Kd_rotational=np.array([0.4, 0.5, 0.3]),
        Kp_translational=np.array([2.0, 2.5, 1.0]),
        Kd_translational=np.array([0.7, 0.9, 0.6]),
        minimum_torque=-0.5,
        maximum_torque=0.5,
        backend="cpp",
    )

    for _ in range(25):
        q_act = rng.normal(size=4)
        q_act /= np.linalg.norm(q_act)
        q_des = rng.normal(size=4)
        q_des /= np.linalg.norm(q_des)

        nav = NavigationOutput(
            spacecraft_state=StateVariables(
                position=rng.normal(scale=10.0, size=3),
                velocity=rng.normal(scale=1.0, size=3),
                attitude=q_act,
                angular_velocity=rng.normal(scale=0.5, size=3),
            )
        )
        guid = GuidanceOutput(
            state=StateVariables(
                position=rng.normal(scale=10.0, size=3),
                velocity=rng.normal(scale=1.0, size=3),
                attitude=q_des,
            )
        )

        out_py = ctrl_py.compute_control(nav, guid)
        out_cpp = ctrl_cpp.compute_control(nav, guid)

        np.testing.assert_allclose(out_cpp.force, out_py.force, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(out_cpp.torque, out_py.torque, atol=1e-14, rtol=1e-14)

    # copy() should produce a working independent controller
    cloned = ctrl_cpp.copy()
    assert isinstance(cloned, PDController)
    assert cloned.backend == "cpp"


def test_pd_attitude_controller_cpp_python_parity():
    rng = np.random.default_rng(7)
    ctrl_py = PDAttitudeController(
        Kp=2.0, Kd=0.5, minimum_torque=-1.0, maximum_torque=1.0, backend="python"
    )
    ctrl_cpp = PDAttitudeController(
        Kp=2.0, Kd=0.5, minimum_torque=-1.0, maximum_torque=1.0, backend="cpp"
    )

    for _ in range(15):
        q_act = rng.normal(size=4)
        q_des = rng.normal(size=4)
        nav = NavigationOutput(
            spacecraft_state=StateVariables(
                attitude=q_act,
                angular_velocity=rng.normal(size=3),
            )
        )
        guid = GuidanceOutput(state=StateVariables(attitude=q_des))

        out_py = ctrl_py.compute_control(nav, guid)
        out_cpp = ctrl_cpp.compute_control(nav, guid)

        np.testing.assert_allclose(out_cpp.force, out_py.force, atol=1e-15)
        np.testing.assert_allclose(out_cpp.torque, out_py.torque, atol=1e-14, rtol=1e-14)


def test_constant_reference_guidance_cpp_python_parity():
    g_py = ConstantReferenceGuidance(
        desired_position=np.array([1.0, 2.0, 3.0]),
        desired_velocity=np.array([0.1, 0.2, 0.3]),
        desired_quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
        backend="python",
    )
    g_cpp = ConstantReferenceGuidance(
        desired_position=np.array([1.0, 2.0, 3.0]),
        desired_velocity=np.array([0.1, 0.2, 0.3]),
        desired_quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
        backend="cpp",
    )

    nav = NavigationOutput()
    sim = SimulationData(max_sim_time=10.0, spacecrafts=[])
    out_py = g_py.compute_reference(nav, sim)
    out_cpp = g_cpp.compute_reference(nav, sim)

    np.testing.assert_allclose(out_cpp.state.position, out_py.state.position)
    np.testing.assert_allclose(out_cpp.state.velocity, out_py.state.velocity)
    np.testing.assert_allclose(out_cpp.state.attitude, out_py.state.attitude)


def test_multi_and_basic_rcs_allocators_cpp_python_parity():
    def make_thrusters():
        return [
            RCSThruster(
                nominal_thrust=1.0,
                direction=np.array([1.0, 0.0, 0.0]),
                name="translational_thruster_xp_small",
            ),
            RCSThruster(
                nominal_thrust=10.0,
                direction=np.array([1.0, 0.0, 0.0]),
                name="translational_thruster_xp_large",
            ),
            RCSThruster(
                nominal_thrust=5.0,
                direction=np.array([-1.0, 0.0, 0.0]),
                name="translational_thruster_xm",
            ),
            RCSThruster(
                nominal_thrust=0.0,
                override_torque_value=2.0,
                direction=np.array([0.0, 0.0, 1.0]),
                name="rotational_thruster_zp",
            ),
            RCSThruster(
                nominal_thrust=0.0,
                override_torque_value=2.0,
                direction=np.array([0.0, 0.0, -1.0]),
                name="rotational_thruster_zm",
            ),
        ]

    t_py = make_thrusters()
    t_cpp = make_thrusters()
    a_py = MultiRCSAllocator(backend="python")
    a_cpp = MultiRCSAllocator(backend="cpp")
    a_py.set_actuators(t_py)
    a_cpp.set_actuators(t_cpp)

    cmd = ControlOutput(force=np.array([3.5, 0.0, 0.0]), torque=np.array([0.0, 0.0, -1.2]))
    a_py.allocate(cmd)
    a_cpp.allocate(cmd)

    for ap, ac in zip(t_py, t_cpp):
        assert ac.command_active == ap.command_active
        assert ac.on_time == pytest.approx(ap.on_time, abs=1e-15)

    # BasicRCSAllocator parity
    b_py = BasicRCSAllocator(backend="python")
    b_cpp = BasicRCSAllocator(backend="cpp")
    bt_py = make_thrusters()
    bt_cpp = make_thrusters()
    b_py.set_actuators(bt_py)
    b_cpp.set_actuators(bt_cpp)
    b_py.allocate(ControlOutput(force=np.zeros(3), torque=np.array([0.5, 0.0, 0.8])))
    b_cpp.allocate(ControlOutput(force=np.zeros(3), torque=np.array([0.5, 0.0, 0.8])))
    for ap, ac in zip(bt_py, bt_cpp):
        assert ac.command_active == ap.command_active
        assert ac.on_time == pytest.approx(ap.on_time, abs=1e-15)


def test_invalid_backend_raises():
    with pytest.raises(ValueError):
        IdealNavigation(backend="invalid")
    with pytest.raises(ValueError):
        ConstantReferenceGuidance(desired_position=np.zeros(3), backend="invalid")
    with pytest.raises(ValueError):
        PDController(1.0, 1.0, 1.0, 1.0, backend="invalid")
    with pytest.raises(ValueError):
        PDAttitudeController(1.0, 1.0, backend="invalid")
    with pytest.raises(ValueError):
        BasicRCSAllocator(backend="invalid")
    with pytest.raises(ValueError):
        MultiRCSAllocator(backend="invalid")


# ============================================================================
# Custom user C++ plugins (JIT compilation, caching, lifecycle, multi-export)
# ============================================================================


_CUSTOM_NAV_CPP = r"""
#include <argos/plugin.hpp>

class ScaledOffsetNavigation final : public argos::gnc::NavigationBase {
public:
    void configure(const argos::gnc::Params& params) override {
        offset_ = params.get_vec3("position_offset", {0.0, 0.0, 0.0});
    }

    void reset() override {
        calls_ = 0;
    }

    std::unique_ptr<argos::gnc::NavigationBase> clone() const override {
        return std::make_unique<ScaledOffsetNavigation>(*this);
    }

    argos::gnc::NavigationOutput estimate(
        const std::vector<argos::gnc::SensorReading>& sensors
    ) override {
        ++calls_;
        argos::gnc::NavigationOutput out{};
        for (const auto& s : sensors) {
            if (s.type == "AbsoluteSensor") {
                out.spacecraft_state = s.spacecraft_state;
                for (int i = 0; i < 3; ++i) {
                    out.spacecraft_state.position[i] += offset_[i] * static_cast<double>(calls_);
                }
                out.target_state = s.target_state;
                return out;
            }
        }
        return out;
    }

private:
    argos::gnc::Vec3 offset_{0.0, 0.0, 0.0};
    int calls_ = 0;
};

ARGOS_REGISTER_NAVIGATION(ScaledOffsetNavigation)
"""

_CUSTOM_GUID_CPP = r"""
#include <argos/plugin.hpp>

class RampGuidance final : public argos::gnc::GuidanceBase {
public:
    void configure(const argos::gnc::Params& params) override {
        velocity_ = params.get_vec3("ramp_velocity", {1.0, 0.0, 0.0});
    }

    std::unique_ptr<argos::gnc::GuidanceBase> clone() const override {
        return std::make_unique<RampGuidance>(*this);
    }

    argos::gnc::GuidanceOutput compute_reference(
        const argos::gnc::NavigationOutput& /*nav*/,
        const argos::gnc::SimulationContext& ctx
    ) override {
        argos::gnc::GuidanceOutput out{};
        for (int i = 0; i < 3; ++i) {
            out.state.position[i] = velocity_[i] * ctx.t;
            out.state.velocity[i] = velocity_[i];
        }
        out.state.attitude = {0.0, 0.0, 0.0, 1.0};
        return out;
    }

private:
    argos::gnc::Vec3 velocity_{1.0, 0.0, 0.0};
};

ARGOS_REGISTER_GUIDANCE(RampGuidance)
"""

_CUSTOM_CTRL_AND_ALLOC_CPP = r"""
#include <argos/math.hpp>
#include <argos/plugin.hpp>

class CustomPIController final : public argos::gnc::ControllerBase {
public:
    void configure(const argos::gnc::Params& params) override {
        kp_ = params.require_double("kp");
        ki_ = params.get_double("ki", 0.0);
    }

    void reset() override {
        integral_ = {0.0, 0.0, 0.0};
    }

    std::unique_ptr<argos::gnc::ControllerBase> clone() const override {
        return std::make_unique<CustomPIController>(*this);
    }

    argos::gnc::ControlOutput compute_control(
        const argos::gnc::NavigationOutput& nav,
        const argos::gnc::GuidanceOutput& guid
    ) override {
        const auto err = argos::gnc::math::sub(
            guid.state.position,
            nav.spacecraft_state.position
        );
        for (int i = 0; i < 3; ++i) {
            integral_[i] += err[i];
        }
        argos::gnc::ControlOutput out{};
        for (int i = 0; i < 3; ++i) {
            out.force[i] = kp_ * err[i] + ki_ * integral_[i];
        }
        out.torque = {0.0, 0.0, 0.0};
        return out;
    }

private:
    double kp_ = 1.0;
    double ki_ = 0.0;
    argos::gnc::Vec3 integral_{0.0, 0.0, 0.0};
};

class PositiveAxisAllocator final : public argos::gnc::ControlAllocatorBase {
public:
    std::unique_ptr<argos::gnc::ControlAllocatorBase> clone() const override {
        return std::make_unique<PositiveAxisAllocator>(*this);
    }

    void allocate(
        const argos::gnc::ControlOutput& control_output,
        std::vector<double>& commands_out
    ) override {
        commands_out.assign(actuators_.size(), 0.0);
        for (std::size_t i = 0; i < actuators_.size(); ++i) {
            const double proj = argos::gnc::math::dot(
                actuators_[i].direction,
                control_output.force
            );
            commands_out[i] = proj > 0.0 ? proj : 0.0;
        }
    }
};

ARGOS_REGISTER_CONTROLLER(CustomPIController)
ARGOS_REGISTER_ALLOCATOR(PositiveAxisAllocator)
"""


def test_custom_cpp_plugins_jit_cache_and_lifecycle(tmp_path: Path):
    cache_dir = tmp_path / "cache"
    nav_src = tmp_path / "custom_nav.cpp"
    guid_src = tmp_path / "custom_guid.cpp"
    ctrl_alloc_src = tmp_path / "custom_ctrl_alloc.cpp"

    nav_src.write_text(_CUSTOM_NAV_CPP, encoding="utf-8")
    guid_src.write_text(_CUSTOM_GUID_CPP, encoding="utf-8")
    ctrl_alloc_src.write_text(_CUSTOM_CTRL_AND_ALLOC_CPP, encoding="utf-8")

    # 1. Compilation caching
    lib1 = compile_plugin(ctrl_alloc_src, output_dir=cache_dir)
    mtime1 = lib1.stat().st_mtime_ns
    lib2 = compile_plugin(ctrl_alloc_src, output_dir=cache_dir)
    assert lib1 == lib2
    assert lib2.stat().st_mtime_ns == mtime1

    # 2. Load all four plugin types (including two from the same shared library)
    nav = load_navigation(nav_src, output_dir=cache_dir, position_offset=np.array([1.0, 0.0, 0.0]))
    guid = load_guidance(guid_src, output_dir=cache_dir, ramp_velocity=np.array([2.0, -1.0, 0.0]))
    ctrl = load_controller(lib1, kp=2.0, ki=0.5)
    alloc = load_allocator(lib1)

    assert isinstance(nav, NavigationBase) and isinstance(nav, CppNavigation)
    assert isinstance(guid, GuidanceBase) and isinstance(guid, CppGuidance)
    assert isinstance(ctrl, ControllerBase) and isinstance(ctrl, CppController)
    assert isinstance(alloc, ControlAllocatorBase) and isinstance(alloc, CppControlAllocator)

    # 3. Stateful controller + reset() + copy()
    nav_out = NavigationOutput(spacecraft_state=StateVariables(position=np.array([0.0, 0.0, 0.0])))
    guid_out = GuidanceOutput(state=StateVariables(position=np.array([1.0, 0.0, 0.0])))

    c1 = ctrl.compute_control(nav_out, guid_out)
    np.testing.assert_allclose(c1.force, [2.5, 0.0, 0.0])  # kp*1 + ki*1

    c2 = ctrl.compute_control(nav_out, guid_out)
    np.testing.assert_allclose(c2.force, [3.0, 0.0, 0.0])  # kp*1 + ki*2

    cloned_ctrl = ctrl.copy()
    c3_clone = cloned_ctrl.compute_control(nav_out, guid_out)
    np.testing.assert_allclose(
        c3_clone.force, [3.5, 0.0, 0.0]
    )  # independent clone started at integral=2

    ctrl.reset()
    c_reset = ctrl.compute_control(nav_out, guid_out)
    np.testing.assert_allclose(c_reset.force, [2.5, 0.0, 0.0])

    # 4. Guidance using SimulationContext.t
    sim_data = SimulationData(max_sim_time=10.0, spacecrafts=[], t=3.0)
    g_out = guid.compute_reference(nav_out, sim_data)
    np.testing.assert_allclose(g_out.state.position, [6.0, -3.0, 0.0])
    np.testing.assert_allclose(g_out.state.velocity, [2.0, -1.0, 0.0])

    # 5. Missing required parameter raises RuntimeError
    with pytest.raises(RuntimeError, match="kp"):
        load_controller(lib1)


def test_compile_plugin_syntax_error_raises(tmp_path: Path):
    bad_src = tmp_path / "broken.cpp"
    bad_src.write_text("this is not valid c++;\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Failed to compile C\\+\\+ GNC plugin"):
        compile_plugin(bad_src, output_dir=tmp_path / "cache")


# ============================================================================
# End-to-end closed-loop simulation: all-C++ vs all-Python & custom C++ GNC
# ============================================================================


def _run_closed_loop_sim(tmp_path: Path, backend: str) -> tuple[np.ndarray, np.ndarray]:
    thrusters = [
        RCSThruster(
            nominal_thrust=5.0,
            direction=np.array([1.0, 0.0, 0.0]),
            name="translational_thruster_xp",
        ),
        RCSThruster(
            nominal_thrust=5.0,
            direction=np.array([-1.0, 0.0, 0.0]),
            name="translational_thruster_xm",
        ),
        RCSThruster(
            nominal_thrust=5.0,
            direction=np.array([0.0, 1.0, 0.0]),
            name="translational_thruster_yp",
        ),
        RCSThruster(
            nominal_thrust=5.0,
            direction=np.array([0.0, -1.0, 0.0]),
            name="translational_thruster_ym",
        ),
        RCSThruster(
            nominal_thrust=5.0,
            direction=np.array([0.0, 0.0, 1.0]),
            name="translational_thruster_zp",
        ),
        RCSThruster(
            nominal_thrust=5.0,
            direction=np.array([0.0, 0.0, -1.0]),
            name="translational_thruster_zm",
        ),
        RCSThruster(
            nominal_thrust=0.0,
            override_torque_value=1.0,
            direction=np.array([1.0, 0.0, 0.0]),
            name="rotational_thruster_xp",
        ),
        RCSThruster(
            nominal_thrust=0.0,
            override_torque_value=1.0,
            direction=np.array([-1.0, 0.0, 0.0]),
            name="rotational_thruster_xm",
        ),
        RCSThruster(
            nominal_thrust=0.0,
            override_torque_value=1.0,
            direction=np.array([0.0, 1.0, 0.0]),
            name="rotational_thruster_yp",
        ),
        RCSThruster(
            nominal_thrust=0.0,
            override_torque_value=1.0,
            direction=np.array([0.0, -1.0, 0.0]),
            name="rotational_thruster_ym",
        ),
        RCSThruster(
            nominal_thrust=0.0,
            override_torque_value=1.0,
            direction=np.array([0.0, 0.0, 1.0]),
            name="rotational_thruster_zp",
        ),
        RCSThruster(
            nominal_thrust=0.0,
            override_torque_value=1.0,
            direction=np.array([0.0, 0.0, -1.0]),
            name="rotational_thruster_zm",
        ),
    ]

    phase = MissionPhase(
        name="hold",
        translational_model=NativeTranslationalPropagator(
            orbital_model="REL2BP",
            integration_method="CPP_RK45",
            propagation_frame=ECI_frame,
        ),
        rotational_model=NativeRotationalPropagator(
            integration_method="CPP_RK45",
            propagation_frame=ECI_frame,
        ),
        navigation=IdealNavigation(backend=backend),
        guidance=ConstantReferenceGuidance(
            desired_position=np.array([7000e3 + 2.0, -1.0, 0.5]),
            desired_velocity=np.array([0.0, 7500.0, 0.0]),
            desired_quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
            backend=backend,
        ),
        controller=PDController(
            Kp_rotational=0.5,
            Kd_rotational=0.2,
            Kp_translational=1.0,
            Kd_translational=0.5,
            minimum_torque=-0.8,
            maximum_torque=0.8,
            backend=backend,
        ),
        allocator=MultiRCSAllocator(backend=backend),
        dt_nav=0.1,
        dt_guid=0.1,
        dt_control=0.1,
        dt_propagation=0.1,
    )

    sim = Simulation(
        max_sim_time=2.0,
        environment=ClassicalEnvironment(),
        history_data_file_path=str(tmp_path / f"tmp_{backend}"),
        auto_save_csv=False,
        verbose=False,
    )
    sim.add_spacecraft(
        name="SC",
        mass=100.0,
        initial_position=np.array([7000e3, 0.0, 0.0]),
        initial_velocity=np.array([0.0, 7500.0, 0.0]),
        initial_attitude=np.array([0.0, 0.0, 0.1, np.sqrt(1.0 - 0.01)]),
        initial_angular_velocity=np.array([0.01, -0.02, 0.03]),
        inertia_tensor=np.diag([10.0, 12.0, 8.0]),
        actuators=thrusters,
        sensors=[AbsoluteSensor(sample_rate_freq=10.0, name="abs")],
        mission_manager=MissionManager(phase),
    )
    sim.simulate(profile=True)
    sc = sim.simulation_data.spacecrafts[0]
    return (
        sc.spacecraft_data.true_state.position.copy(),
        sc.spacecraft_data.true_state.attitude.copy(),
    )


def test_closed_loop_all_cpp_matches_all_python(tmp_path: Path):
    pos_py, att_py = _run_closed_loop_sim(tmp_path, "python")
    pos_cpp, att_cpp = _run_closed_loop_sim(tmp_path, "cpp")

    np.testing.assert_allclose(pos_cpp, pos_py, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(att_cpp, att_py, atol=1e-12, rtol=1e-12)


def test_closed_loop_with_custom_cpp_gnc_plugins(tmp_path: Path):
    cache_dir = tmp_path / "cache"
    nav_src = tmp_path / "nav.cpp"
    guid_src = tmp_path / "guid.cpp"
    ctrl_alloc_src = tmp_path / "ctrl_alloc.cpp"

    nav_src.write_text(_CUSTOM_NAV_CPP, encoding="utf-8")
    guid_src.write_text(_CUSTOM_GUID_CPP, encoding="utf-8")
    ctrl_alloc_src.write_text(_CUSTOM_CTRL_AND_ALLOC_CPP, encoding="utf-8")

    thrusters = [
        RCSThruster(nominal_thrust=10.0, direction=np.array([1.0, 0.0, 0.0]), name="xp"),
        RCSThruster(nominal_thrust=10.0, direction=np.array([-1.0, 0.0, 0.0]), name="xm"),
    ]

    phase = MissionPhase(
        name="custom_cpp",
        translational_model=NativeTranslationalPropagator(
            orbital_model="REL2BP",
            integration_method="CPP_RK45",
            propagation_frame=ECI_frame,
        ),
        navigation=load_navigation(nav_src, output_dir=cache_dir, position_offset=np.zeros(3)),
        guidance=load_guidance(
            guid_src, output_dir=cache_dir, ramp_velocity=np.array([1.0, 0.0, 0.0])
        ),
        controller=load_controller(ctrl_alloc_src, output_dir=cache_dir, kp=5.0, ki=0.0),
        allocator=load_allocator(ctrl_alloc_src, output_dir=cache_dir),
        dt_nav=0.1,
        dt_guid=0.1,
        dt_control=0.1,
        dt_propagation=0.1,
    )

    sim = Simulation(
        max_sim_time=1.0,
        environment=ClassicalEnvironment(),
        history_data_file_path=str(tmp_path / "tmp_custom"),
        auto_save_csv=False,
        verbose=False,
    )
    sim.add_spacecraft(
        name="SC",
        mass=50.0,
        initial_position=np.array([7000e3, 0.0, 0.0]),
        initial_velocity=np.array([0.0, 7500.0, 0.0]),
        actuators=thrusters,
        sensors=[AbsoluteSensor(sample_rate_freq=10.0, name="abs")],
        mission_manager=MissionManager(phase),
    )
    sim.simulate(profile=True)

    sc = sim.simulation_data.spacecrafts[0]
    assert sc.can_use_fused_cpp_gnc()
    assert np.all(np.isfinite(sc.spacecraft_data.true_state.position))
    assert np.linalg.norm(sc.spacecraft_data.control_data.force) > 0.0
