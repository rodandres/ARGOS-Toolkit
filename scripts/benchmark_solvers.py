"""Benchmark SciPy RK45, Native Python RK45, and C++17 RK45 across ARGOS scenarios.

Runs identical simulations with ``integration_method`` set to:
- ``"SCIPY_RK45"`` (``scipy.integrate.solve_ivp``)
- ``"NATIVE_RK45"`` (built-in pure-Python Dormand-Prince RK45)
- ``"CPP_RK45"`` (built-in compiled C++17 RK45)

All runs execute in an isolated temporary directory with ``verbose=False`` and
``auto_save_csv=False`` so wall-clock times reflect simulation + propagation
work cleanly without CSV export or console I/O noise.
"""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass

import numpy as np

from argos.actuators.RCS import RCSThruster
from argos.controllers.basic_laws import BasicRCSAllocator
from argos.controllers.classic_controllers import PDAttitudeController
from argos.core.mission_manager import MissionManager
from argos.core.simulation import Simulation
from argos.core.transitions import TimeTransition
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

SOLVERS = ("SCIPY_RK45", "NATIVE_RK45", "CPP_RK45")


@dataclass
class ScenarioResult:
    name: str
    sim_time_s: float
    total_ticks: int
    times_s: dict[str, float]


def _make_rcs_thrusters(nominal_thrust: float = 0.0, named: bool = False) -> list[RCSThruster]:
    specs = [
        ("RCS_X_pos", [1.0, 0.0, 0.0]),
        ("RCS_X_neg", [-1.0, 0.0, 0.0]),
        ("RCS_Y_pos", [0.0, 1.0, 0.0]),
        ("RCS_Y_neg", [0.0, -1.0, 0.0]),
        ("RCS_Z_pos", [0.0, 0.0, 1.0]),
        ("RCS_Z_neg", [0.0, 0.0, -1.0]),
    ]
    thrusters = []
    for name, direction in specs:
        kwargs = dict(
            nominal_thrust=nominal_thrust,
            direction=np.array(direction, dtype=float),
            override_torque_value=300.0,
            modulation_window=0.1,
            minimum_on_time=0.01,
            activation_threshold=0.0,
        )
        if named:
            kwargs["name"] = name
        thrusters.append(RCSThruster(**kwargs))
    return thrusters


def build_example_1(solver: str) -> Simulation:
    """Example 1: Attitude Control (300 s, dt=0.01 s)."""
    env = ClassicalEnvironment()
    sim = Simulation(max_sim_time=300.0, environment=env, verbose=False, auto_save_csv=False)
    rot_prop = NativeRotationalPropagator(integration_method=solver, propagation_frame=ENU_inertial_frame)
    phase = MissionPhase(
        name="SinglePhase",
        guidance=ConstantReferenceGuidance(desired_quaternion=quaternion_from_euler(0.0, 0.0, 0.0)),
        navigation=IdealNavigation(),
        controller=PDAttitudeController(Kp=1000.0, Kd=20000.0, maximum_torque=1000.0, minimum_torque=-1000.0),
        allocator=BasicRCSAllocator(),
        dt_nav=0.1,
        dt_guid=1.0,
        dt_control=0.1,
        rotational_model=rot_prop,
        dt_propagation=0.01,
    )
    sim.add_spacecraft(
        initial_attitude=quaternion_from_euler(np.deg2rad(45), np.deg2rad(-30), np.deg2rad(-10)),
        initial_angular_velocity=np.array([-0.08, 0.05, 0.1]),
        inertia_tensor=np.diag([Ix_total, Iy_total, Iz_total]),
        actuators=_make_rcs_thrusters(),
        sensors=[AbsoluteSensor(100.0, verbose=False)],
        mission_manager=MissionManager(initial_phase=phase),
        verbose=False,
    )
    return sim


def build_example_2(solver: str) -> Simulation:
    """Example 2: Multi-Spacecraft 2-Body Translational (10,800 s, dt=5 s & 10 s)."""
    env = ClassicalEnvironment()
    sim = Simulation(max_sim_time=3 * 3600.0, environment=env, verbose=False, auto_save_csv=False)

    dt_sc2 = 5.0
    p2 = MissionPhase(
        name="Phase 1 - SC2",
        navigation=IdealNavigation(),
        dt_nav=dt_sc2,
        dt_propagation=dt_sc2,
        translational_model=NativeTranslationalPropagator(orbital_model="REL2BP", integration_method=solver),
    )
    sim.add_spacecraft(
        name="SC2",
        initial_position=np.array([0.0, 7000e3, 0.0]),
        initial_velocity=np.array([7.5e3, 0.0, 0.0]),
        sensors=[AbsoluteSensor(1.0 / dt_sc2, verbose=False)],
        mission_manager=MissionManager(initial_phase=p2),
        verbose=False,
    )

    dt_sc1 = 10.0
    p1 = MissionPhase(
        name="Phase 1 - SC1",
        navigation=IdealNavigation(),
        dt_nav=dt_sc1,
        dt_propagation=dt_sc1,
        translational_model=NativeTranslationalPropagator(orbital_model="REL2BP", integration_method=solver),
    )
    sim.add_spacecraft(
        name="SC1",
        initial_position=np.array([7000e3, 0.0, 3500e3]),
        initial_velocity=np.array([0.0, 7.5e3, 0.0]),
        sensors=[AbsoluteSensor(1.0 / dt_sc1, verbose=False)],
        mission_manager=MissionManager(initial_phase=p1),
        target_name="SC2",
        verbose=False,
    )
    return sim


def build_example_3(solver: str) -> Simulation:
    """Example 3: CR3BP NRHO Propagation (10 revolutions)."""
    time_factor = 27.321661 / (2.0 * np.pi) * 24.0 * 3600.0
    length_factor = 384400.0e3
    dt = 5e-4 * time_factor
    max_t = 0.75952417 * 2.0 * time_factor * 10.0

    env = ClassicalEnvironment()
    sim = Simulation(max_sim_time=max_t, environment=env, verbose=False, auto_save_csv=False)
    phase = MissionPhase(
        name="Phase 1",
        navigation=IdealNavigation(),
        dt_nav=dt,
        dt_propagation=dt,
        translational_model=NativeTranslationalPropagator(orbital_model="CR3BP", integration_method=solver),
    )
    sim.add_spacecraft(
        name="SC",
        initial_position=np.array([1.02262383, 0.0, -0.18250869]) * length_factor,
        initial_velocity=np.array([0.0, -0.10456466, 0.0]) * length_factor / time_factor,
        sensors=[AbsoluteSensor(1.0 / dt, verbose=False)],
        mission_manager=MissionManager(initial_phase=phase),
        verbose=False,
    )
    return sim


def build_example_4(solver: str) -> Simulation:
    """Example 4: Multi-Phase Mission Transition & Coupled 6-DOF Control (900 s)."""
    sim_max_time = 900.0
    env = ClassicalEnvironment()
    sim = Simulation(max_sim_time=sim_max_time, environment=env, verbose=False, auto_save_csv=False)

    dt_p1 = 20.0
    p1 = MissionPhase(
        name="Initial Phase",
        navigation=IdealNavigation(),
        dt_nav=dt_p1,
        dt_propagation=dt_p1,
        translational_model=NativeTranslationalPropagator(orbital_model="REL2BP", integration_method=solver),
    )
    p2 = MissionPhase(
        name="Second Phase",
        guidance=ConstantReferenceGuidance(desired_quaternion=quaternion_from_euler(0.0, 0.0, 0.0)),
        navigation=IdealNavigation(sensor_to_be_use=2),
        controller=PDAttitudeController(Kp=1000.0, Kd=20000.0, maximum_torque=1000.0, minimum_torque=-1000.0),
        allocator=BasicRCSAllocator(),
        dt_nav=0.1,
        dt_guid=1.0,
        dt_control=0.1,
        translational_model=NativeTranslationalPropagator(orbital_model="REL2BP", integration_method=solver),
        rotational_model=NativeRotationalPropagator(integration_method=solver),
        dt_propagation=0.01,
    )
    mm = MissionManager(initial_phase=p1)
    mm.add_phases(p2)
    mm.add_transition(
        from_phase=p1,
        target_phase=p2,
        condition=TimeTransition(time_threshold=sim_max_time - 300.0, comparison=">="),
        transition_name="Coast to Attitude Control",
    )
    sim.add_spacecraft(
        name="SC1",
        initial_position=np.array([7000e3, 0.0, 3500e3]),
        initial_velocity=np.array([0.0, 7.5e3, 0.0]),
        initial_attitude=quaternion_from_euler(np.deg2rad(45), np.deg2rad(-30), np.deg2rad(-10)),
        initial_angular_velocity=np.array([-0.08, 0.05, 0.1]),
        inertia_tensor=np.diag([Ix_total, Iy_total, Iz_total]),
        sensors=[AbsoluteSensor(1.0 / dt_p1, verbose=False), AbsoluteSensor(100.0, verbose=False)],
        mission_manager=mm,
        actuators=_make_rcs_thrusters(nominal_thrust=0.01),
        verbose=False,
    )
    return sim


def build_example_5(solver: str) -> Simulation:
    """Example 5: Coupled 6-DOF with Fault Injection & Impulsive Burn (360 s)."""
    env = ClassicalEnvironment()
    sim = Simulation(max_sim_time=360.0, environment=env, verbose=False, auto_save_csv=False)
    phase = MissionPhase(
        name="Attitude Control & Orbit",
        navigation=IdealNavigation(),
        guidance=ConstantReferenceGuidance(desired_quaternion=quaternion_from_euler(0.0, 0.0, 0.0)),
        controller=PDAttitudeController(Kp=1000.0, Kd=20000.0, maximum_torque=1000.0, minimum_torque=-1000.0),
        allocator=BasicRCSAllocator(),
        translational_model=NativeTranslationalPropagator(orbital_model="REL2BP", integration_method=solver),
        rotational_model=NativeRotationalPropagator(integration_method=solver, propagation_frame=ENU_inertial_frame),
        dt_nav=0.1,
        dt_guid=1.0,
        dt_control=0.1,
        dt_propagation=0.01,
    )
    mm = MissionManager(initial_phase=phase)
    mm.add_impulsive_maneuver(ImpulsiveManeuver("Prograde Raise Burn", 180.0, np.array([0.0, 50.0, 0.0])))

    sim.add_spacecraft(
        name="FaultDemoSC",
        initial_position=np.array([7000e3, 0.0, 0.0]),
        initial_velocity=np.array([0.0, 7.5e3, 0.0]),
        initial_attitude=quaternion_from_euler(np.deg2rad(40), np.deg2rad(-25), np.deg2rad(15)),
        initial_angular_velocity=np.array([-0.06, 0.04, 0.08]),
        inertia_tensor=np.diag([Ix_total, Iy_total, Iz_total]),
        actuators=_make_rcs_thrusters(named=True),
        sensors=[AbsoluteSensor(100.0, name="AbsSensor_1", verbose=False)],
        mission_manager=mm,
        verbose=False,
    )
    sc = sim.simulation_data.spacecrafts[-1]
    sc.fault_manager.add_fault_events([
        FaultEvent(
            event_name="RCS_X_pos 50% Partial Loss",
            component_name="RCS_X_pos",
            fault_mode=RCSThrusterPartialLoss(loss_factor=0.5),
            activation_condition=lambda sd: sd.t >= 30.0,
            deactivation_condition=lambda sd: sd.t >= 150.0,
        ),
        FaultEvent(
            event_name="RCS_X_neg 50% Partial Loss",
            component_name="RCS_X_neg",
            fault_mode=RCSThrusterPartialLoss(loss_factor=0.5),
            activation_condition=lambda sd: sd.t >= 30.0,
            deactivation_condition=lambda sd: sd.t >= 150.0,
        ),
    ])
    return sim


SCENARIOS = [
    ("Example 1 (Attitude GNC)", build_example_1),
    ("Example 2 (Multi-SC 2-Body)", build_example_2),
    ("Example 3 (CR3BP NRHO)", build_example_3),
    ("Example 4 (Mission Phases)", build_example_4),
    ("Example 5 (6-DOF Faults & Burn)", build_example_5),
]


def run_benchmarks() -> list[ScenarioResult]:
    results: list[ScenarioResult] = []
    orig_cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="argos_bench_") as tmpdir:
        os.chdir(tmpdir)
        try:
            for label, builder in SCENARIOS:
                times_s: dict[str, float] = {}
                sim_time = 0.0
                ticks = 0
                for solver in SOLVERS:
                    sim = builder(solver)
                    sim_time = sim.simulation_data.max_sim_time
                    t0 = time.perf_counter()
                    sim.simulate()
                    elapsed = time.perf_counter() - t0
                    times_s[solver] = elapsed
                    ticks = sum(sc.spacecraft_data.tick for sc in sim.simulation_data.spacecrafts)
                    print(f"  {label:32s} | {solver:11s} | {elapsed:7.3f} s | ticks={ticks:,}", flush=True)
                results.append(ScenarioResult(label, sim_time, ticks, times_s))
        finally:
            os.chdir(orig_cwd)
    return results


def main() -> None:
    print("Running ARGOS 3-way RK45 solver benchmark (SCIPY_RK45 vs NATIVE_RK45 vs CPP_RK45)...\n")
    results = run_benchmarks()
    print("\nMarkdown Table:\n")
    print("| Scenario | Simulated Time | Total Ticks | SciPy RK45 [s] | Native Py RK45 [s] | C++17 RK45 [s] | C++ vs SciPy | C++ vs Native Py |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in results:
        t_sci = r.times_s["SCIPY_RK45"]
        t_nat = r.times_s["NATIVE_RK45"]
        t_cpp = r.times_s["CPP_RK45"]
        sp_sci = t_sci / max(t_cpp, 1e-9)
        sp_nat = t_nat / max(t_cpp, 1e-9)
        print(
            f"| **{r.name}** | {r.sim_time_s:,.0f} s | {r.total_ticks:,} | "
            f"{t_sci:.2f} s | {t_nat:.2f} s | **{t_cpp:.2f} s** | **{sp_sci:.1f}×** | **{sp_nat:.1f}×** |"
        )


if __name__ == "__main__":
    main()
