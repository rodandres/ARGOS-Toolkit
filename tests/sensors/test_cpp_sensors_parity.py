import numpy as np

from argos.core.mission_manager import MissionManager
from argos.core.simulation import Simulation
from argos.environments.environments import ClassicalEnvironment
from argos.faults.fault_base import FaultEvent
from argos.faults.sensor_faults.absolute_sensor_fault_mode import AbsoluteSensorCompleteLoss
from argos.general.dataclasses import (
    AbsoluteSensorErrorModelConfig,
    MissionPhase,
    SensorErrorModelConfig,
)
from argos.propagators.native_propagator import NativeTranslationalPropagator
from argos.sensors.generic_sensor import AbsoluteSensor


def _deterministic_error_config() -> AbsoluteSensorErrorModelConfig:
    """Error model config with bias, saturation, and quantization (no stochastic noise)."""
    return AbsoluteSensorErrorModelConfig(
        sc_position_error_model_config=SensorErrorModelConfig(
            bias=np.array([0.5, -0.25, 1.0]),
            saturation_limit=100.0,
            quantization_bits=12,
        ),
        sc_velocity_error_model_config=SensorErrorModelConfig(
            bias=0.1,
            saturation_limit=5.0,
        ),
        sc_attitude_error_model_config=SensorErrorModelConfig(
            bias=np.array([0.01, -0.01, 0.02, 0.0]),
            saturation_limit=1.0,
            quantization_bits=16,
        ),
        target_position_error_model_config=SensorErrorModelConfig(
            bias=np.array([-0.5, 0.5, -1.0]),
            saturation_limit=np.inf,
            quantization_bits=12,  # inf limit disables quantization (matches Python)
        ),
        target_velocity_error_model_config=SensorErrorModelConfig(
            bias=-0.2,
            saturation_limit=10.0,
            quantization_bits=10,
        ),
    )


def _run_two_sc_sim(
    tmp_path,
    *,
    use_cpp: bool,
    target_dt: float = 0.125,
    chaser_dt: float = 0.125,
    inject_fault: bool = False,
):
    sim = Simulation(
        max_sim_time=0.5,
        environment=ClassicalEnvironment(),
        history_chunk_size=128,
        history_data_file_path=str(tmp_path),
        auto_save_csv=False,
        verbose=False,
    )

    tgt_phase = MissionPhase(
        name="TargetPhase",
        translational_model=NativeTranslationalPropagator(
            orbital_model="NEWTON", integration_method="CPP_RK45"
        ),
        dt_propagation=target_dt,
    )
    sim.add_spacecraft(
        name="Target",
        mass=1000.0,
        initial_position=np.array([50.0, -20.0, 10.0]),
        initial_velocity=np.array([1.0, -0.5, 0.25]),
        mission_manager=MissionManager(tgt_phase, verbose=False),
    )

    sensor_a = AbsoluteSensor(
        sample_rate_freq=1.0 / chaser_dt,
        error_model_configuration=_deterministic_error_config(),
        name="AbsA",
        use_cpp=use_cpp,
        random_seed=123,
    )
    sensor_a.sample_rate_sec = chaser_dt
    sensor_a.last_measurement_time = -chaser_dt

    sensor_b = AbsoluteSensor(
        sample_rate_freq=1.0 / (2.0 * chaser_dt),
        error_model_configuration=_deterministic_error_config(),
        name="AbsB",
        use_cpp=use_cpp,
        random_seed=123,
    )
    sensor_b.sample_rate_sec = 2.0 * chaser_dt
    sensor_b.last_measurement_time = -2.0 * chaser_dt

    chaser_phase = MissionPhase(
        name="ChaserPhase",
        translational_model=NativeTranslationalPropagator(
            orbital_model="NEWTON", integration_method="CPP_RK45"
        ),
        dt_propagation=chaser_dt,
    )
    sim.add_spacecraft(
        name="Chaser",
        mass=500.0,
        initial_position=np.array([10.0, 20.0, 150.0]),  # 150 triggers saturation at 100
        initial_velocity=np.array([0.5, 6.0, -1.0]),  # 6.0 triggers saturation at 5.0
        actuators=[],
        sensors=[sensor_a, sensor_b],
        mission_manager=MissionManager(chaser_phase, verbose=False),
        target_name="Target",
    )

    if inject_fault:
        fault_event = FaultEvent(
            event_name="abs_a_loss",
            component_name="AbsA",
            fault_mode=AbsoluteSensorCompleteLoss(),
            activation_condition=lambda sim_data: (
                sim_data.spacecrafts[1].spacecraft_data.t >= 0.25 - 1e-9
            ),
        )
        sim.add_faults("Chaser", fault_event)

    sim.simulate(profile=False)
    return sensor_a.measurement, sensor_b.measurement


def test_cpp_absolute_sensor_exact_parity_synchronized_target(tmp_path):
    py_a, py_b = _run_two_sc_sim(tmp_path / "py", use_cpp=False, target_dt=0.125, chaser_dt=0.125)
    cpp_a, cpp_b = _run_two_sc_sim(tmp_path / "cpp", use_cpp=True, target_dt=0.125, chaser_dt=0.125)

    for grp in range(2):
        for comp in range(6):
            np.testing.assert_allclose(cpp_a[grp][comp], py_a[grp][comp], rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(cpp_b[grp][comp], py_b[grp][comp], rtol=0.0, atol=1e-12)


def test_cpp_absolute_sensor_exact_parity_unsynchronized_target(tmp_path):
    # Target steps at 0.0625 s (finer than Chaser's 0.125 s) -> exercises history fallback
    py_a, py_b = _run_two_sc_sim(tmp_path / "py", use_cpp=False, target_dt=0.0625, chaser_dt=0.125)
    cpp_a, cpp_b = _run_two_sc_sim(
        tmp_path / "cpp", use_cpp=True, target_dt=0.0625, chaser_dt=0.125
    )

    for grp in range(2):
        for comp in range(6):
            np.testing.assert_allclose(cpp_a[grp][comp], py_a[grp][comp], rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(cpp_b[grp][comp], py_b[grp][comp], rtol=0.0, atol=1e-12)


def test_cpp_absolute_sensor_fault_injection_parity(tmp_path):
    py_a, py_b = _run_two_sc_sim(tmp_path / "py", use_cpp=False, inject_fault=True)
    cpp_a, cpp_b = _run_two_sc_sim(tmp_path / "cpp", use_cpp=True, inject_fault=True)

    for grp in range(2):
        for comp in range(6):
            np.testing.assert_array_equal(cpp_a[grp][comp], np.zeros_like(py_a[grp][comp]))
            np.testing.assert_allclose(cpp_a[grp][comp], py_a[grp][comp], rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(cpp_b[grp][comp], py_b[grp][comp], rtol=0.0, atol=1e-12)


def test_cpp_absolute_sensor_white_noise_and_random_walk_statistics():
    from argos import _cpp
    from argos.general.dataclasses import StateVariables

    cfg = AbsoluteSensorErrorModelConfig(
        sc_position_error_model_config=SensorErrorModelConfig(
            bias=np.array([1.0, -2.0, 3.0]),
            noise_std=np.array([0.5, 1.0, 2.0]),
        ),
        sc_velocity_error_model_config=SensorErrorModelConfig(
            random_walk_std=np.array([0.1, 0.1, 0.1]),
        ),
    )
    sensor = AbsoluteSensor(sample_rate_freq=10.0, error_model_configuration=cfg, name="StatSensor")
    bank = _cpp.AbsoluteSensorBank(12345)
    idx = bank.add_sensor(0.1, -0.1, sensor._component_error_configs())

    state = StateVariables(
        position=np.zeros(3),
        velocity=np.zeros(3),
        acceleration=np.zeros(3),
        attitude=np.array([0.0, 0.0, 0.0, 1.0]),
        angular_velocity=np.zeros(3),
        angular_acceleration=np.zeros(3),
    )

    n = 4000
    pos_samples = np.empty((n, 3))
    vel_samples = np.empty((n, 3))
    for i in range(n):
        meas = bank.sample_single(idx, i * 0.1, 0.1, state, None)
        pos_samples[i] = meas[0][0]
        vel_samples[i] = meas[0][1]

    # Mean close to bias [1, -2, 3] and std close to [0.5, 1.0, 2.0]
    np.testing.assert_allclose(pos_samples.mean(axis=0), [1.0, -2.0, 3.0], atol=0.1)
    np.testing.assert_allclose(pos_samples.std(axis=0), [0.5, 1.0, 2.0], rtol=0.08)

    # Random walk increments should have std ~ 0.1 * sqrt(0.1)
    vel_diffs = np.diff(vel_samples, axis=0)
    expected_step_std = 0.1 * np.sqrt(0.1)
    np.testing.assert_allclose(vel_diffs.std(axis=0), [expected_step_std] * 3, rtol=0.08)

    # Determinism check: reseeding produces identical first sample
    bank.set_seed(12345)
    m1 = bank.sample_single(idx, 0.0, 0.1, state, None)
    bank.set_seed(12345)
    m2 = bank.sample_single(idx, 0.0, 0.1, state, None)
    np.testing.assert_array_equal(m1[0][0], m2[0][0])
