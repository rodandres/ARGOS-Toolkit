import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from argos import _cpp
from argos.core.mission_manager import MissionManager, MissionPhase
from argos.core.simulation import Simulation
from argos.enviroments.environment_base import EnvironmentBase
from argos.frames.frames import BODY_frame, CR3BP_ROTATING_frame, ECI_frame
from argos.frames.frames_base import Frame
from argos.frames.transform_manager import TransformsManager
from argos.math import quaternion_to_DCM
from argos.propagators.native_propagator import (
    NativeRotationalPropagator,
    NativeTranslationalPropagator,
)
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
    alpha_py = py_prop.evaluate_dynamics(dt, end_py, I, I_inv, applied_torque, disturbance_torque)[4:7]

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
    assert not np.allclose(sc_cpp.spacecraft_data.true_state.angular_velocity, np.array([0.01, -0.02, 0.005]))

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
