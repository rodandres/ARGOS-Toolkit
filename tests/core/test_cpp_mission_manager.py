"""Unit, parity, and end-to-end tests for C++ MissionManager and custom C++ transitions."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from argos.actuators.RCS import RCSThruster
from argos.controllers.basic_laws import MultiRCSAllocator
from argos.controllers.classic_controllers import PDController
from argos.core.mission_manager import MissionManager
from argos.core.simulation import Simulation
from argos.core.transitions import (
    AllOfTransition,
    AnyOfTransition,
    CppTransitionCondition,
    PhaseDurationTransition,
    RelativeDistanceTransition,
    RelativeVelocityTransition,
    TimeTransition,
    TransitionConditionBase,
)
from argos.cpp import compile_plugin, load_controller, load_transition
from argos.environments.environments import ClassicalEnvironment
from argos.frames.frames import ECI_frame
from argos.general.dataclasses import (
    ControlOutput,
    ExertedData,
    GuidanceOutput,
    MissionPhase,
    NavigationOutput,
    SimulationData,
    SpacecraftData,
    StateVariables,
)
from argos.guidance.basic_laws import ConstantReferenceGuidance
from argos.maneuvers.impulsive_maneuver import ImpulsiveManeuver
from argos.navigation.basic_laws import IdealNavigation
from argos.propagators.native_propagator import (
    NativeTranslationalPropagator,
)
from argos.sensors.generic_sensor import AbsoluteSensor


def _make_mock_sc(
    name: str,
    t: float,
    pos: list[float],
    vel: list[float],
    target_name: str | None = None,
    nav_pos: list[float] | None = None,
    nav_target_pos: list[float] | None = None,
    ctrl_force: list[float] | None = None,
    exerted_force: list[float] | None = None,
    mass: float = 100.0,
):
    sd = SpacecraftData(
        t=t,
        true_state=StateVariables(
            position=np.array(pos, dtype=float),
            velocity=np.array(vel, dtype=float),
        ),
        navigation_data=NavigationOutput(
            spacecraft_state=StateVariables(
                position=np.array(nav_pos if nav_pos is not None else pos, dtype=float),
                velocity=np.array(vel, dtype=float),
            ),
            target_state=StateVariables(
                position=np.array(
                    nav_target_pos if nav_target_pos is not None else [0.0, 0.0, 0.0], dtype=float
                ),
                velocity=np.zeros(3, dtype=float),
            ),
        ),
        guidance_data=GuidanceOutput(),
        control_data=ControlOutput(
            force=np.array(ctrl_force if ctrl_force is not None else [0.0, 0.0, 0.0], dtype=float),
            torque=np.zeros(3, dtype=float),
        ),
        exerted_data=ExertedData(
            force=np.array(
                exerted_force if exerted_force is not None else [0.0, 0.0, 0.0], dtype=float
            ),
            torque=np.zeros(3, dtype=float),
        ),
        target_name=target_name,
    )
    return SimpleNamespace(
        name=name,
        mass=mass,
        inertia_tensor=np.eye(3, dtype=float),
        inertia_tensor_inv=np.eye(3, dtype=float),
        spacecraft_data=sd,
    )


def _make_phase(name: str) -> MissionPhase:
    return MissionPhase(
        name=name,
        translational_model=NativeTranslationalPropagator(
            orbital_model="REL2BP",
            integration_method="CPP_RK45",
            propagation_frame=ECI_frame,
        ),
        dt_propagation=0.1,
    )


# ============================================================================
# Built-in C++ <-> Python Transition Parity
# ============================================================================


@pytest.mark.parametrize("comparison", ["<", "<=", ">", ">="])
def test_time_and_phase_duration_parity(comparison: str):
    t_py = TimeTransition(10.0, comparison=comparison, backend="python")
    t_cpp = TimeTransition(10.0, comparison=comparison, backend="cpp")
    d_py = PhaseDurationTransition(5.0, comparison=comparison, backend="python")
    d_cpp = PhaseDurationTransition(5.0, comparison=comparison, backend="cpp")

    for t in (9.0, 10.0, 11.0, 15.0, 16.0):
        sc = _make_mock_sc("SC", t=t, pos=[0, 0, 0], vel=[0, 0, 0])
        sim = SimulationData(max_sim_time=100.0, spacecrafts=[sc], t=t)
        assert t_cpp(sim, spacecraft=sc) == t_py(sim, spacecraft=sc)
        assert d_cpp(sim, spacecraft=sc, phase_entry_time=10.0) == d_py(
            sim, spacecraft=sc, phase_entry_time=10.0
        )


def test_relative_distance_and_velocity_parity():
    target = _make_mock_sc("Target", t=5.0, pos=[100.0, 0.0, 0.0], vel=[1.0, 0.0, 0.0])
    chaser = _make_mock_sc(
        "Chaser",
        t=5.0,
        pos=[115.0, 0.0, 0.0],
        vel=[1.2, 0.0, 0.0],
        target_name="Target",
        nav_pos=[105.0, 0.0, 0.0],
        nav_target_pos=[100.0, 0.0, 0.0],
    )
    sim = SimulationData(max_sim_time=100.0, spacecrafts=[target, chaser], t=5.0)

    for use_nav in (False, True):
        for ref_pt in (None, [110.0, 0.0, 0.0]):
            for thresh in (4.0, 5.0, 15.0, 20.0):
                c_py = RelativeDistanceTransition(
                    thresh,
                    comparison="<=",
                    reference_point=ref_pt,
                    use_navigation=use_nav,
                    backend="python",
                )
                c_cpp = RelativeDistanceTransition(
                    thresh,
                    comparison="<=",
                    reference_point=ref_pt,
                    use_navigation=use_nav,
                    backend="cpp",
                )
                assert c_cpp(sim, spacecraft=chaser) == c_py(sim, spacecraft=chaser)

    for thresh in (0.1, 0.2, 0.5):
        v_py = RelativeVelocityTransition(thresh, comparison="<=", backend="python")
        v_cpp = RelativeVelocityTransition(thresh, comparison="<=", backend="cpp")
        assert v_cpp(sim, spacecraft=chaser) == v_py(sim, spacecraft=chaser)


def test_combinators_all_of_and_any_of_parity():
    sc = _make_mock_sc("SC", t=12.0, pos=[3.0, 4.0, 0.0], vel=[0.0, 0.0, 0.0])
    sim = SimulationData(max_sim_time=100.0, spacecrafts=[sc], t=12.0)

    all_py = AllOfTransition(
        [
            TimeTransition(10.0, ">=", backend="python"),
            RelativeDistanceTransition(
                6.0, "<=", reference_point=[0.0, 0.0, 0.0], backend="python"
            ),
        ],
        backend="python",
    )
    all_cpp = AllOfTransition(
        [
            TimeTransition(10.0, ">=", backend="cpp"),
            RelativeDistanceTransition(6.0, "<=", reference_point=[0.0, 0.0, 0.0], backend="cpp"),
        ],
        backend="cpp",
    )
    assert all_cpp(sim, spacecraft=sc) is True
    assert all_cpp(sim, spacecraft=sc) == all_py(sim, spacecraft=sc)

    any_py = AnyOfTransition(
        [
            TimeTransition(50.0, ">=", backend="python"),
            RelativeDistanceTransition(
                5.0, "<=", reference_point=[0.0, 0.0, 0.0], backend="python"
            ),
        ],
        backend="python",
    )
    any_cpp = AnyOfTransition(
        [
            TimeTransition(50.0, ">=", backend="cpp"),
            RelativeDistanceTransition(5.0, "<=", reference_point=[0.0, 0.0, 0.0], backend="cpp"),
        ],
        backend="cpp",
    )
    assert any_cpp(sim, spacecraft=sc) is True
    assert any_cpp(sim, spacecraft=sc) == any_py(sim, spacecraft=sc)


def test_mission_manager_impulsive_maneuver_cpp_python_parity():
    p0 = _make_phase("p0")
    mm_py = MissionManager(p0, backend="python")
    mm_cpp = MissionManager(p0, backend="cpp")

    m1_py = ImpulsiveManeuver(name="B1", delta_v=np.array([1.0, 0.0, 0.0]), time=10.0)
    m2_py = ImpulsiveManeuver(name="B2", delta_v=np.array([0.0, 1.0, 0.0]), time=20.0)
    m1_cpp = ImpulsiveManeuver(name="B1", delta_v=np.array([1.0, 0.0, 0.0]), time=10.0)
    m2_cpp = ImpulsiveManeuver(name="B2", delta_v=np.array([0.0, 1.0, 0.0]), time=20.0)

    for m in (m1_py, m2_py):
        mm_py.add_impulsive_maneuver(m)
    for m in (m1_cpp, m2_cpp):
        mm_cpp.add_impulsive_maneuver(m)

    assert mm_cpp.get_due_impulsive_maneuvers(5.0) == []
    assert [m.name for m in mm_cpp.get_due_impulsive_maneuvers(10.0)] == ["B1"]
    assert [m.name for m in mm_py.get_due_impulsive_maneuvers(10.0)] == ["B1"]

    m1_py.executed = True
    m1_cpp.executed = True
    assert mm_cpp.get_due_impulsive_maneuvers(15.0) == []

    with pytest.raises(RuntimeError, match="was missed"):
        mm_cpp.get_due_impulsive_maneuvers(25.0)
    with pytest.raises(RuntimeError, match="was missed"):
        mm_py.get_due_impulsive_maneuvers(25.0)


# ============================================================================
# Custom C++ Transition Plugin (JIT, Stateful on_phase_enter, on_transition)
# ============================================================================


_CUSTOM_FDIR_TRANSITION_CPP = r"""
#include <argos/math.hpp>
#include <argos/plugin.hpp>
#include <cmath>

class ForceResidualTransition final : public argos::mission::TransitionConditionBase {
public:
    void configure(const argos::gnc::Params& params) override {
        residual_threshold_ = params.require_double("residual_threshold");
        required_consecutive_ = static_cast<int>(params.get_int("required_consecutive", 3));
    }

    void reset() override {
        consecutive_ = 0;
        enter_count_ = 0;
    }

    void on_phase_enter(const argos::mission::TransitionContext& /*ctx*/) override {
        consecutive_ = 0;
        ++enter_count_;
    }

    std::unique_ptr<argos::mission::TransitionConditionBase> clone() const override {
        return std::make_unique<ForceResidualTransition>(*this);
    }

    bool evaluate(const argos::mission::TransitionContext& ctx) override {
        const auto diff = argos::gnc::math::sub(
            ctx.self.control_data.force,
            ctx.self.exerted_force
        );
        const double residual = argos::gnc::math::norm(diff);
        if (residual > residual_threshold_) {
            ++consecutive_;
        } else {
            consecutive_ = 0;
        }
        return consecutive_ >= required_consecutive_;
    }

private:
    double residual_threshold_ = 1.0;
    int required_consecutive_ = 3;
    int consecutive_ = 0;
    int enter_count_ = 0;
};

class DummyController final : public argos::gnc::ControllerBase {
public:
    std::unique_ptr<argos::gnc::ControllerBase> clone() const override {
        return std::make_unique<DummyController>(*this);
    }
    argos::gnc::ControlOutput compute_control(
        const argos::gnc::NavigationOutput&,
        const argos::gnc::GuidanceOutput&
    ) override {
        return argos::gnc::ControlOutput{{1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, "BODY"};
    }
};

ARGOS_REGISTER_TRANSITION(ForceResidualTransition)
ARGOS_REGISTER_CONTROLLER(DummyController)
"""


def test_custom_cpp_transition_plugin_and_on_transition_callback(tmp_path: Path):
    cache_dir = tmp_path / "cache"
    src = tmp_path / "fdir_transition.cpp"
    src.write_text(_CUSTOM_FDIR_TRANSITION_CPP, encoding="utf-8")

    # Verify same .cpp can export both a Transition and a Controller with zero symbol collision
    lib_path = compile_plugin(src, output_dir=cache_dir)
    tr_cond = load_transition(lib_path, residual_threshold=5.0, required_consecutive=3)
    ctrl = load_controller(lib_path)

    assert isinstance(tr_cond, TransitionConditionBase)
    assert isinstance(tr_cond, CppTransitionCondition)
    assert ctrl is not None

    p_nom = _make_phase("Nominal")
    p_safe = _make_phase("SafeHold")

    fired_log: list[float] = []
    mm = MissionManager(p_nom, backend="cpp")
    mm.add_phases([p_safe])
    mm.add_transition(
        from_phase=p_nom,
        target_phase=p_safe,
        condition=tr_cond,
        transition_name="FDIR_Trigger",
        on_transition=lambda sim_data: fired_log.append(sim_data.spacecrafts[0].spacecraft_data.t),
    )

    # Tick 1 & 2: residual = 10 N > 5 N, consecutive = 1, 2 -> not triggered yet
    for t in (1.0, 2.0):
        sc = _make_mock_sc(
            "Chaser",
            t=t,
            pos=[0, 0, 0],
            vel=[0, 0, 0],
            ctrl_force=[10, 0, 0],
            exerted_force=[0, 0, 0],
        )
        sim = SimulationData(max_sim_time=10.0, spacecrafts=[sc], t=t)
        changed, info = mm.update(sim, spacecraft=sc)
        assert not changed and info is None

    # Tick 3: consecutive = 3 -> triggers!
    sc = _make_mock_sc(
        "Chaser",
        t=3.0,
        pos=[0, 0, 0],
        vel=[0, 0, 0],
        ctrl_force=[10, 0, 0],
        exerted_force=[0, 0, 0],
    )
    sim = SimulationData(max_sim_time=10.0, spacecrafts=[sc], t=3.0)
    changed, info = mm.update(sim, spacecraft=sc)
    assert changed is True
    assert info == {"from_phase": "Nominal", "to_phase": "SafeHold", "via": "FDIR_Trigger"}
    assert mm.current_phase.name == "SafeHold"
    assert mm.phase_entry_time == pytest.approx(3.0)
    assert fired_log == [3.0]

    # Verify clone() / copy() & reset() work independently
    cloned = tr_cond.copy()
    cloned.reset()
    assert cloned(sim, spacecraft=sc) is False  # count == 1 < 3


def test_mixed_cpp_and_python_transitions_preserve_registration_order():
    p0 = _make_phase("P0")
    p_py = _make_phase("P_PY")
    p_cpp = _make_phase("P_CPP")

    mm = MissionManager(p0, backend="cpp")
    mm.add_phases([p_py, p_cpp])

    # Register Python transition FIRST, C++ transition SECOND
    mm.add_transition(p0, p_py, lambda sim: sim.spacecrafts[0].spacecraft_data.t >= 5.0, "py_first")
    mm.add_transition(p0, p_cpp, TimeTransition(5.0, ">=", backend="cpp"), "cpp_second")

    sc = _make_mock_sc("SC", t=5.0, pos=[0, 0, 0], vel=[0, 0, 0])
    sim = SimulationData(max_sim_time=10.0, spacecrafts=[sc], t=5.0)
    changed, info = mm.update(sim, spacecraft=sc)

    assert changed is True
    assert info["to_phase"] == "P_PY"
    assert info["via"] == "py_first"


# ============================================================================
# End-to-End Closed-Loop Simulation: C++ MissionManager vs Python MissionManager
# ============================================================================


def _run_two_phase_sim(tmp_path: Path, backend: str) -> tuple[np.ndarray, str]:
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
    ]

    p1 = MissionPhase(
        name="Phase1",
        translational_model=NativeTranslationalPropagator(
            orbital_model="REL2BP",
            integration_method="CPP_RK45",
            propagation_frame=ECI_frame,
        ),
        navigation=IdealNavigation(backend=backend),
        guidance=ConstantReferenceGuidance(
            desired_position=np.array([7000e3 + 2.0, 0.0, 0.0]),
            desired_velocity=np.array([0.0, 7500.0, 0.0]),
            backend=backend,
        ),
        controller=PDController(0.0, 0.0, 1.0, 0.5, backend=backend),
        allocator=MultiRCSAllocator(backend=backend),
        dt_nav=0.1,
        dt_guid=0.1,
        dt_control=0.1,
        dt_propagation=0.1,
    )
    p2 = MissionPhase(
        name="Phase2",
        translational_model=NativeTranslationalPropagator(
            orbital_model="REL2BP",
            integration_method="CPP_RK45",
            propagation_frame=ECI_frame,
        ),
        navigation=IdealNavigation(backend=backend),
        guidance=ConstantReferenceGuidance(
            desired_position=np.array([7000e3 - 2.0, 0.0, 0.0]),
            desired_velocity=np.array([0.0, 7500.0, 0.0]),
            backend=backend,
        ),
        controller=PDController(0.0, 0.0, 2.0, 0.5, backend=backend),
        allocator=MultiRCSAllocator(backend=backend),
        dt_nav=0.1,
        dt_guid=0.1,
        dt_control=0.1,
        dt_propagation=0.1,
    )

    mm = MissionManager(p1, backend=backend)
    mm.add_phases([p2])
    mm.add_transition(
        p1,
        p2,
        PhaseDurationTransition(1.0, ">=", backend=backend),
        "P1_to_P2",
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
        actuators=thrusters,
        sensors=[AbsoluteSensor(sample_rate_freq=10.0, name="abs")],
        mission_manager=mm,
    )
    sim.simulate(profile=True)
    sc = sim.simulation_data.spacecrafts[0]
    return sc.spacecraft_data.true_state.position.copy(), sc.current_phase.name


def test_closed_loop_two_phase_sim_cpp_matches_python(tmp_path: Path):
    pos_py, phase_py = _run_two_phase_sim(tmp_path, "python")
    pos_cpp, phase_cpp = _run_two_phase_sim(tmp_path, "cpp")

    assert phase_py == "Phase2"
    assert phase_cpp == "Phase2"
    np.testing.assert_allclose(pos_cpp, pos_py, atol=1e-12, rtol=1e-12)
