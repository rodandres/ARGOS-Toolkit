import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from argos import _cpp
from argos.actuators.RCS import RCSThruster
from argos.controllers.basic_laws import CustomControlAllocator, CustomController
from argos.core.mission_manager import MissionManager, MissionPhase
from argos.core.simulation import Simulation
from argos.environments.environment_base import EnvironmentBase
from argos.frames.frames import BODY_frame, CR3BP_ROTATING_frame
from argos.frames.frames_base import Frame
from argos.frames.transform_manager import TransformsManager
from argos.general.dataclasses import ControlOutput, GuidanceOutput, StateVariables
from argos.guidance.basic_laws import CustomGuidanceLaw
from argos.maneuvers.impulsive_maneuver import ImpulsiveManeuver
from argos.math import quaternion_to_DCM
from argos.navigation.basic_laws import IdealNavigation
from argos.propagators.native_propagator import (
    NativeRotationalPropagator,
    NativeTranslationalPropagator,
)
from argos.sensors.generic_sensor import AbsoluteSensor
from argos.solvers.solvers_base import (
    get_cpp_rk45_statistics,
    reset_solver_statistics,
    solve,
)


class _ConstantTorqueEnv(EnvironmentBase):
    def __init__(self, torque):
        self._torque = np.asarray(torque, dtype=np.float64)

    def get_perturbation_torque(self):
        return self._torque


# ============================================================================
# quaternion_to_DCM parity with SciPy
# ============================================================================


def test_quaternion_to_dcm_matches_scipy_random_and_unnormalized():
    rng = np.random.default_rng(42)
    for _ in range(50):
        q = rng.normal(size=4)
        expected = Rotation.from_quat(q).as_matrix()
        actual = quaternion_to_DCM(q)
        assert actual.shape == (3, 3)
        assert actual.dtype == np.float64
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)


def test_quaternion_to_dcm_raises_on_zero_quaternion():
    with pytest.raises(ValueError):
        quaternion_to_DCM(np.zeros(4))


# ============================================================================
# TransformsManager fast paths & validation flag
# ============================================================================


def test_transforms_manager_identity_and_multihop_cache():
    f_a = Frame("A", inertial=False, origin="test")
    f_b = Frame("B", inertial=False, origin="test")
    f_c = Frame("C", inertial=False, origin="test")

    tm = TransformsManager()

    # Identity transform returns an independent copy
    v = np.array([1.0, 2.0, 3.0])
    out_id = tm.transform_vector(v, f_a, f_a)
    np.testing.assert_allclose(out_id, v)
    out_id[0] = 99.0
    assert v[0] == 1.0

    r_ab = Rotation.from_euler("z", 0.4).as_matrix()
    r_bc = Rotation.from_euler("x", -0.7).as_matrix()

    tm.register_static(f_a, f_b, r_ab, translation=np.array([1.0, 0.0, 0.0]))
    tm.register_dynamic(f_b, f_c, provider=lambda: r_bc, validate=False)

    expected_ac = r_bc @ r_ab
    np.testing.assert_allclose(tm.get_rotation_matrix(f_a, f_c), expected_ac, atol=1e-14)
    np.testing.assert_allclose(tm.transform_vector(v, f_a, f_c), expected_ac @ v, atol=1e-14)
    np.testing.assert_allclose(tm.transform_vector(v, f_c, f_a), expected_ac.T @ v, atol=1e-14)

    # Dynamic invalidation picks up updated rotation
    angle = [0.2]
    tm.register_dynamic(
        f_b,
        f_c,
        provider=lambda: Rotation.from_euler("y", angle[0]).as_matrix(),
        validate=False,
    )
    r1 = tm.get_rotation_matrix(f_b, f_c)
    angle[0] = 1.1
    # Still cached until invalidated
    np.testing.assert_allclose(tm.get_rotation_matrix(f_b, f_c), r1, atol=1e-15)
    tm.invalidate_dynamic()
    r2 = tm.get_rotation_matrix(f_b, f_c)
    np.testing.assert_allclose(
        r2,
        Rotation.from_euler("y", 1.1).as_matrix(),
        atol=1e-14,
    )


def test_transforms_manager_validate_default_rejects_non_orthogonal():
    f_a = Frame("A", inertial=False, origin="test")
    f_b = Frame("B", inertial=False, origin="test")
    tm = TransformsManager()
    tm.register_dynamic(f_a, f_b, provider=lambda: 2.0 * np.eye(3))
    with pytest.raises(ValueError, match="orthogonal"):
        tm.transform_vector(np.array([1.0, 0.0, 0.0]), f_a, f_b)


# ============================================================================
# C++ fast stepper parity with Python NATIVE_RK45 & CPP_RK45
# ============================================================================


@pytest.mark.parametrize("orbital_model", ["NEWTON", "REL2BP", "CR3BP"])
def test_step_translational_into_matches_native_and_cpp_rk45(orbital_model):
    py_prop = NativeTranslationalPropagator(
        orbital_model=orbital_model,
        integration_method="NATIVE_RK45",
    )
    cpp_prop = NativeTranslationalPropagator(
        orbital_model=orbital_model,
        integration_method="CPP_RK45",
    )

    if orbital_model == "CR3BP":
        pos0 = np.array([0.8 * 384400.0e3, 0.05 * 384400.0e3, 0.01 * 384400.0e3])
        vel0 = np.array([10.0, 250.0, -15.0])
    else:
        pos0 = np.array([7_000_000.0, 100_000.0, -50_000.0])
        vel0 = np.array([-100.0, 7_500.0, 50.0])

    mass = 500.0
    force = np.array([5.0, -3.0, 2.0])
    dist = np.zeros(3)
    dt = 0.25

    sol_py = solve(
        py_prop.dynamic_model,
        [0.0, dt],
        np.concatenate((pos0, vel0)),
        "NATIVE_RK45",
        args=(mass, force, dist, py_prop.orbital_model, py_prop.orbital_model_arguments),
        h0=dt,
        h_adaptative=True,
    )
    end_py = sol_py.y[:, -1]
    acc_py = py_prop.evaluate_dynamics(dt, end_py, mass, force, dist)[3:6]

    pos_cpp = pos0.copy()
    vel_cpp = vel0.copy()
    acc_cpp = np.zeros(3)

    _cpp.step_translational_into(
        pos_cpp,
        vel_cpp,
        acc_cpp,
        0.0,
        dt,
        mass,
        force,
        dist,
        cpp_prop._cpp_orbital_model_code,
        cpp_prop._cpp_mu,
        cpp_prop._cpp_length_factor,
        cpp_prop._cpp_time_factor,
        dt,
        1e-6,
        dt,
        1e-6,
        1e-9,
        True,
        100000,
    )

    np.testing.assert_allclose(pos_cpp, end_py[0:3], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vel_cpp, end_py[3:6], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(acc_cpp, acc_py, rtol=1e-12, atol=1e-12)


def test_step_rotational_into_matches_native_rk45():
    py_prop = NativeRotationalPropagator(
        integration_method="NATIVE_RK45",
        propagation_frame=BODY_frame,
    )

    I = np.array([[100.0, 2.0, -1.0], [2.0, 120.0, 3.0], [-1.0, 3.0, 150.0]])
    I_inv = np.linalg.inv(I)
    q0 = Rotation.from_euler("xyz", [0.3, -0.2, 0.5]).as_quat()
    omega0 = np.array([0.05, -0.08, 0.03])
    applied_torque = np.array([0.4, -0.2, 0.15])
    disturbance_torque = np.array([0.01, 0.02, -0.03])
    dt = 0.1

    sol_py = solve(
        py_prop.dynamic_model,
        [0.0, dt],
        np.concatenate((q0, omega0)),
        "NATIVE_RK45",
        args=(I, I_inv, applied_torque, disturbance_torque),
        h0=dt,
        h_adaptative=False,
    )
    end_py = sol_py.y[:, -1]
    q_py = end_py[0:4] / np.linalg.norm(end_py[0:4])
    alpha_py = py_prop.evaluate_dynamics(dt, end_py, I, I_inv, applied_torque, disturbance_torque)[
        4:7
    ]

    q_cpp = q0.copy()
    omega_cpp = omega0.copy()
    alpha_cpp = np.zeros(3)

    _cpp.step_rotational_into(
        q_cpp,
        omega_cpp,
        alpha_cpp,
        0.0,
        dt,
        I,
        I_inv,
        applied_torque,
        disturbance_torque,
        dt,
        1e-6,
        dt,
        1e-6,
        1e-9,
        False,
        100000,
    )

    np.testing.assert_allclose(q_cpp, q_py, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(omega_cpp, end_py[4:7], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(alpha_cpp, alpha_py, rtol=1e-13, atol=1e-13)


# ============================================================================
# End-to-end Simulation parity + disturbance torque + profiling/stats gating
# ============================================================================


def test_simulation_cpp_vs_python_parity_and_disturbance_torque(tmp_path):
    torque = np.array([0.05, -0.03, 0.02])

    def run_sim(method, profile):
        env = _ConstantTorqueEnv(torque)
        sim = Simulation(
            max_sim_time=2.0,
            environment=env,
            auto_save_csv=False,
            history_data_file_path=str(tmp_path / f"run_{method}_{profile}"),
        )
        t_prop = NativeTranslationalPropagator(orbital_model="REL2BP", integration_method=method)
        r_prop = NativeRotationalPropagator(integration_method=method, propagation_frame=BODY_frame)
        phase = MissionPhase(
            name="coast",
            translational_model=t_prop,
            rotational_model=r_prop,
            dt_propagation=0.05,
        )
        sim.add_spacecraft(
            mass=500.0,
            initial_position=np.array([7_000_000.0, 0.0, 0.0]),
            initial_velocity=np.array([0.0, 7_500.0, 0.0]),
            initial_attitude=np.array([0.0, 0.0, 0.0, 1.0]),
            initial_angular_velocity=np.array([0.01, -0.02, 0.005]),
            inertia_tensor=np.diag([100.0, 120.0, 150.0]),
            mission_manager=MissionManager(initial_phase=phase),
        )
        sim.simulate(profile=profile)
        return sim.simulation_data.spacecrafts[0], t_prop, r_prop

    reset_solver_statistics()
    sc_cpp, t_cpp, r_cpp = run_sim("CPP_RK45", profile=False)
    stats_after_fast = get_cpp_rk45_statistics()

    # Fast stepper does not append to global CPP_RK45_STATS unless opted in
    assert len(stats_after_fast["nfev"]) == 0
    # Profiling was disabled when profile=False
    assert t_cpp.profile["calls"] == 0
    assert r_cpp.profile["calls"] == 0

    sc_py, _, _ = run_sim("NATIVE_RK45", profile=True)

    # Disturbance torque actually integrated into angular velocity
    assert not np.allclose(
        sc_cpp.spacecraft_data.true_state.angular_velocity, np.array([0.01, -0.02, 0.005])
    )

    # Exact parity between CPP_RK45 fast stepper and Python NATIVE_RK45
    np.testing.assert_allclose(
        sc_cpp.spacecraft_data.true_state.position,
        sc_py.spacecraft_data.true_state.position,
        rtol=1e-11,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        sc_cpp.spacecraft_data.true_state.velocity,
        sc_py.spacecraft_data.true_state.velocity,
        rtol=1e-11,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        sc_cpp.spacecraft_data.true_state.acceleration,
        sc_py.spacecraft_data.true_state.acceleration,
        rtol=1e-11,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        sc_cpp.spacecraft_data.true_state.attitude,
        sc_py.spacecraft_data.true_state.attitude,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        sc_cpp.spacecraft_data.true_state.angular_velocity,
        sc_py.spacecraft_data.true_state.angular_velocity,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        sc_cpp.spacecraft_data.true_state.angular_acceleration,
        sc_py.spacecraft_data.true_state.angular_acceleration,
        rtol=1e-12,
        atol=1e-12,
    )


# ============================================================================
# State-aliasing regression tests (AbsoluteSensor + CPP_RK45 + RCS actuation)
# ============================================================================


def test_cpp_stepper_and_actuation_do_not_mutate_held_references(tmp_path):
    """Verify held true_state, sensor, navigation, and exerted_data arrays are never aliased."""
    env = _ConstantTorqueEnv(np.array([0.04, -0.02, 0.01]))
    sim = Simulation(
        max_sim_time=1.0,
        environment=env,
        auto_save_csv=False,
        history_data_file_path=str(tmp_path / "alias_check"),
    )

    sensor = AbsoluteSensor(sample_rate_freq=2.0, name="abs_sensor")  # 0.5 s period
    thrusters = [
        RCSThruster(
            nominal_thrust=20.0,
            position=np.array([0.0, 0.0, 0.0]),
            direction=np.array([1.0, 0.0, 0.0]),
            command_mode="bangbang",
            activation_threshold=0.1,
            name="thr_px",
        ),
        RCSThruster(
            nominal_thrust=20.0,
            position=np.array([0.0, 0.0, 0.0]),
            direction=np.array([0.0, 1.0, 0.0]),
            command_mode="bangbang",
            activation_threshold=0.1,
            name="thr_py",
        ),
    ]
    phase = MissionPhase(
        name="track",
        translational_model=NativeTranslationalPropagator(
            orbital_model="CR3BP",
            integration_method="CPP_RK45",
        ),
        rotational_model=NativeRotationalPropagator(
            integration_method="CPP_RK45",
            propagation_frame=CR3BP_ROTATING_frame,
        ),
        navigation=IdealNavigation(),
        dt_nav=0.5,
        dt_propagation=0.05,
    )

    initial_pos = np.array([0.8 * 384400.0e3, 0.05 * 384400.0e3, 0.01 * 384400.0e3])
    initial_vel = np.array([10.0, -110.0, -15.0])
    initial_att = Rotation.from_euler("xyz", [0.1, -0.2, 0.3]).as_quat()
    initial_omega = np.array([0.02, -0.03, 0.01])

    sim.add_spacecraft(
        name="Chaser",
        mass=500.0,
        initial_position=initial_pos,
        initial_velocity=initial_vel,
        initial_attitude=initial_att,
        initial_angular_velocity=initial_omega,
        inertia_tensor=np.diag([100.0, 120.0, 150.0]),
        sensors=[sensor],
        actuators=thrusters,
        mission_manager=MissionManager(initial_phase=phase),
    )

    sim._init_simulation()
    sc = sim.simulation_data.spacecrafts[0]
    true_state = sc.spacecraft_data.true_state

    # Initial sampling at t = 0.0 s (no faults on sensor)
    assert not sensor.fault_injector.faults
    sensor.update()
    sc.update_navigation(sim.simulation_data)

    # Capture live references to sensor, navigation, true_state, and exerted_data arrays
    meas_sc = sensor.measurement[0]
    old_meas_sc = sensor.old_measurement[0]
    nav_sc = sc.spacecraft_data.navigation_data.spacecraft_state

    held_true_refs = (
        true_state.position,
        true_state.velocity,
        true_state.acceleration,
        true_state.attitude,
        true_state.angular_velocity,
        true_state.angular_acceleration,
    )
    expected_t0 = tuple(arr.copy() for arr in held_true_refs)

    for meas_arr, true_arr in zip(meas_sc, held_true_refs):
        assert not np.shares_memory(meas_arr, true_arr)

    thrusters[0].set_command(20.0)
    sc.compute_actuation(sim.simulation_data)
    held_force_t0 = sc.spacecraft_data.exerted_data.force
    held_torque_t0 = sc.spacecraft_data.exerted_data.torque
    expected_force_t0 = held_force_t0.copy()
    expected_torque_t0 = held_torque_t0.copy()
    np.testing.assert_allclose(expected_force_t0, np.array([20.0, 0.0, 0.0]))

    # Advance 5 propagation substeps (dt = 0.05 s < sample_rate_sec = 0.5 s)
    # including an impulsive maneuver and a change in thruster firing
    maneuver = ImpulsiveManeuver(
        name="dv_test",
        time=0.05,
        delta_v=np.array([0.0, 5.0, 0.0]),
    )
    for step in range(5):
        if step == 1:
            sc.apply_impulsive_maneuver(maneuver)
            thrusters[0].set_command(0.0)
            thrusters[1].set_command(20.0)
            sc.compute_actuation(sim.simulation_data)

        sc.translational_model.propagate(sc, sim.simulation_data, env)
        sc.rotational_model.propagate(sc, sim.simulation_data, env)
        sc.transforms_manager.invalidate_dynamic()
        sc.spacecraft_data.t += 0.05
        sc.spacecraft_data.tick += 1

        # Non-sampling sensor update must retain the exact t = 0.0 s sample
        sensor.update()

    # True state and exerted force actually moved/changed
    assert np.linalg.norm(true_state.position - expected_t0[0]) > 1.0
    assert np.linalg.norm(true_state.velocity - expected_t0[1]) > 1.0
    assert not np.allclose(true_state.attitude, expected_t0[3], rtol=0.0, atol=1e-6)
    assert not np.allclose(true_state.angular_velocity, expected_t0[4], rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(sc.spacecraft_data.exerted_data.force, np.array([0.0, 20.0, 0.0]))

    # Every previously held reference must be bit-for-bit untouched
    for actual, expected in zip(held_true_refs, expected_t0):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(meas_sc, expected_t0):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(old_meas_sc, expected_t0):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(sensor.measurement[0], expected_t0):
        np.testing.assert_array_equal(actual, expected)

    nav_arrays = (
        nav_sc.position,
        nav_sc.velocity,
        nav_sc.acceleration,
        nav_sc.attitude,
        nav_sc.angular_velocity,
        nav_sc.angular_acceleration,
    )
    for actual, expected in zip(nav_arrays, expected_t0):
        np.testing.assert_array_equal(actual, expected)

    np.testing.assert_array_equal(held_force_t0, expected_force_t0)
    np.testing.assert_array_equal(held_torque_t0, expected_torque_t0)


def test_closed_loop_absolute_sensor_cpp_vs_native_rk45_parity(tmp_path):
    """Closed-loop CR3BP rendezvous with AbsoluteSensor (no faults) + RCS matches NATIVE_RK45."""
    target_pos0 = np.array([0.8 * 384400.0e3, 0.05 * 384400.0e3, 0.01 * 384400.0e3])
    target_vel0 = np.array([10.0, -106.9, -15.0])
    chaser_pos0 = target_pos0 + np.array([5.0, -20.0, 2.0])
    chaser_vel0 = target_vel0 + np.array([-0.1, 0.5, -0.05])

    def guidance_fn(nav_data, sim_data):
        return GuidanceOutput(
            state=StateVariables(
                position=nav_data.target_state.position.copy(),
                velocity=nav_data.target_state.velocity.copy(),
            ),
            frame=CR3BP_ROTATING_frame,
        )

    def control_fn(nav_data, guid_data):
        err_p = guid_data.state.position - nav_data.spacecraft_state.position
        err_v = guid_data.state.velocity - nav_data.spacecraft_state.velocity
        force = 2.0 * err_p + 10.0 * err_v
        return ControlOutput(force=force, torque=np.zeros(3), frame=BODY_frame)

    def allocate_fn(ctrl_out, actuators):
        f = ctrl_out.force
        actuators[0].set_command(max(0.0, float(f[0])))
        actuators[1].set_command(max(0.0, float(-f[0])))
        actuators[2].set_command(max(0.0, float(f[1])))
        actuators[3].set_command(max(0.0, float(-f[1])))
        actuators[4].set_command(max(0.0, float(f[2])))
        actuators[5].set_command(max(0.0, float(-f[2])))

    def make_rcs():
        axes = [
            ("px", [1.0, 0.0, 0.0]),
            ("nx", [-1.0, 0.0, 0.0]),
            ("py", [0.0, 1.0, 0.0]),
            ("ny", [0.0, -1.0, 0.0]),
            ("pz", [0.0, 0.0, 1.0]),
            ("nz", [0.0, 0.0, -1.0]),
        ]
        return [
            RCSThruster(
                nominal_thrust=50.0,
                position=np.zeros(3),
                direction=np.array(d),
                command_mode="PWM",
                modulation_window=0.1,
                minimum_on_time=0.01,
                name=f"rcs_{name}",
            )
            for name, d in axes
        ]

    def run_sim(method):
        env = _ConstantTorqueEnv(np.zeros(3))
        sim = Simulation(
            max_sim_time=2.0,
            environment=env,
            auto_save_csv=False,
            history_data_file_path=str(tmp_path / f"closed_loop_{method}"),
        )

        target_phase = MissionPhase(
            name="orbit",
            translational_model=NativeTranslationalPropagator(
                orbital_model="CR3BP",
                integration_method=method,
            ),
            rotational_model=NativeRotationalPropagator(
                integration_method=method,
                propagation_frame=CR3BP_ROTATING_frame,
            ),
            dt_propagation=0.05,
        )
        sim.add_spacecraft(
            name="Target",
            mass=1000.0,
            initial_position=target_pos0,
            initial_velocity=target_vel0,
            initial_attitude=np.array([0.0, 0.0, 0.0, 1.0]),
            initial_angular_velocity=np.zeros(3),
            inertia_tensor=np.diag([200.0, 200.0, 200.0]),
            mission_manager=MissionManager(initial_phase=target_phase),
        )

        # Sensor samples at 2 Hz (0.5 s), while nav/guidance/control run at 10 Hz (0.1 s)
        # and propagation runs at 20 Hz (0.05 s) -> exercises non-sampling control ticks.
        chaser_sensor = AbsoluteSensor(sample_rate_freq=2.0, name="chaser_abs")
        chaser_phase = MissionPhase(
            name="rendezvous",
            translational_model=NativeTranslationalPropagator(
                orbital_model="CR3BP",
                integration_method=method,
            ),
            rotational_model=NativeRotationalPropagator(
                integration_method=method,
                propagation_frame=CR3BP_ROTATING_frame,
            ),
            navigation=IdealNavigation(),
            guidance=CustomGuidanceLaw(guidance_fn),
            controller=CustomController(control_fn),
            allocator=CustomControlAllocator(allocate_fn),
            dt_nav=0.1,
            dt_guid=0.1,
            dt_control=0.1,
            dt_propagation=0.05,
        )
        sim.add_spacecraft(
            name="Chaser",
            mass=500.0,
            initial_position=chaser_pos0,
            initial_velocity=chaser_vel0,
            initial_attitude=np.array([0.0, 0.0, 0.0, 1.0]),
            initial_angular_velocity=np.zeros(3),
            inertia_tensor=np.diag([100.0, 120.0, 150.0]),
            sensors=[chaser_sensor],
            actuators=make_rcs(),
            mission_manager=MissionManager(initial_phase=chaser_phase),
            target_name="Target",
        )
        metadata = sim.simulate(profile=False)

        chunk = np.load(f"{metadata.data_file_path}/Chaser_history_chunk_0.npz")
        return sim.simulation_data.spacecrafts[1], dict(chunk)

    sc_cpp, hist_cpp = run_sim("CPP_RK45")
    sc_py, hist_py = run_sim("NATIVE_RK45")

    # Between sensor samples (ticks 0..9, t = 0.00..0.45 s), estimated_sc_position must stay held
    # at the t = 0.0 s sample rather than tracking live true_position.
    for k in range(1, 10):
        np.testing.assert_array_equal(
            hist_cpp["estimated_sc_position"][k],
            hist_cpp["estimated_sc_position"][0],
        )
        assert (
            np.linalg.norm(hist_cpp["true_position"][k] - hist_cpp["estimated_sc_position"][k])
            > 1.0
        )

    # Full trajectory parity between CPP_RK45 and NATIVE_RK45 across all closed-loop channels
    np.testing.assert_allclose(
        hist_cpp["true_position"], hist_py["true_position"], rtol=1e-11, atol=1e-9
    )
    np.testing.assert_allclose(
        hist_cpp["true_velocity"], hist_py["true_velocity"], rtol=1e-11, atol=1e-9
    )
    np.testing.assert_allclose(
        hist_cpp["estimated_sc_position"],
        hist_py["estimated_sc_position"],
        rtol=1e-11,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        hist_cpp["estimated_target_position"],
        hist_py["estimated_target_position"],
        rtol=1e-11,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        hist_cpp["control_force"], hist_py["control_force"], rtol=1e-9, atol=1e-9
    )
    np.testing.assert_allclose(
        hist_cpp["current_force_exerted"],
        hist_py["current_force_exerted"],
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        sc_cpp.spacecraft_data.true_state.position,
        sc_py.spacecraft_data.true_state.position,
        rtol=1e-11,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        sc_cpp.spacecraft_data.true_state.velocity,
        sc_py.spacecraft_data.true_state.velocity,
        rtol=1e-11,
        atol=1e-9,
    )
