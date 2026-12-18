from types import SimpleNamespace

import numpy as np

from argos.frames.frames import BODY_frame, ECI_frame, NONE_frame
from argos.frames.frames_base import Frame
from argos.frames.transform_manager import TransformsManager
from argos.general.dataclasses import SpacecraftData
from argos.math import quaternion_to_DCM
from argos.sensors.inertial_sensors import Accelerometer, Gyroscope

# ============================================================================
# Helpers
# ============================================================================


def attach_sensor(
    sensor,
    *,
    mass=1.0,
    exerted_force=(0.0, 0.0, 0.0),
    exerted_frame=BODY_frame,
    perturbation_force=(0.0, 0.0, 0.0),
    perturbation_frame=ECI_frame,
    angular_velocity=(0.0, 0.0, 0.0),
    angular_acceleration=(0.0, 0.0, 0.0),
    rotational_frame=ECI_frame,
    dcm_eci_to_body=None,
):
    """Wire a sensor with SpacecraftData, TransformsManager, and parent spacecraft."""
    if dcm_eci_to_body is None:
        dcm_eci_to_body = np.eye(3)
    dcm_eci_to_body = np.asarray(dcm_eci_to_body, dtype=float)

    sc_data = SpacecraftData()
    sc_data.exerted_data.force = np.asarray(exerted_force, dtype=float)
    sc_data.exerted_data.frame = exerted_frame
    sc_data.perturbation_data.force = np.asarray(perturbation_force, dtype=float)
    sc_data.perturbation_data.frame = perturbation_frame
    sc_data.true_state.angular_velocity = np.asarray(angular_velocity, dtype=float)
    sc_data.true_state.angular_acceleration = np.asarray(angular_acceleration, dtype=float)
    sc_data.true_state.rotational_frame = rotational_frame

    tm = TransformsManager()
    tm.register_static(
        source_frame=ECI_frame,
        target_frame=BODY_frame,
        matrix=dcm_eci_to_body,
    )

    sensor.frame = Frame(
        name=(sensor.name or sensor.type) + "_frame",
        inertial=False,
        origin="Sensor position in body frame",
    )
    tm.register_static(
        source_frame=sensor.frame,
        target_frame=BODY_frame,
        matrix=quaternion_to_DCM(sensor.rotation_quat),
        translation=sensor.position,
    )

    sensor.spacecraft_data = sc_data
    sensor.spacecraft_transform_manager = tm
    sensor.parent_spacecraft = SimpleNamespace(mass=mass)
    sensor.simulation_data = SimpleNamespace(simulation_history=None)
    return sensor


# ============================================================================
# Accelerometer
# ============================================================================


def test_accelerometer_specific_acceleration():
    """Specific acceleration in BODY frame is (exerted + perturbation) / mass."""
    sensor = Accelerometer(
        noise_std=0.0,
        bias=0.0,
        random_walk_std=0.0,
        saturation_limit=np.inf,
        quantization_bits=None,
    )
    attach_sensor(
        sensor,
        mass=2.0,
        exerted_force=[10.0, 4.0, -2.0],
        exerted_frame=BODY_frame,
        perturbation_force=[-2.0, -1.0, 1.0],
        perturbation_frame=ECI_frame,
    )

    result = sensor.compute_specific_accel()
    assert np.allclose(result, [4.0, 1.5, -0.5])


def test_accelerometer_perturbation_and_spacecraft_rotation():
    """Perturbation forces in ECI are rotated into BODY before summing with actuator forces."""
    sensor = Accelerometer(
        position=np.zeros(3),
        rotation=np.zeros(3),
        noise_std=0.0,
        bias=0.0,
        random_walk_std=0.0,
        saturation_limit=np.inf,
        quantization_bits=None,
    )

    # ECI -> BODY rotation of -90 deg about z: [1, 0, 0]_ECI -> [0, -1, 0]_BODY
    dcm = np.array(
        [
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    attach_sensor(
        sensor,
        mass=1.0,
        exerted_force=[0.0, 0.0, 0.0],
        exerted_frame=BODY_frame,
        perturbation_force=[1.0, 0.0, 0.0],
        perturbation_frame=ECI_frame,
        dcm_eci_to_body=dcm,
    )

    result = sensor.get_ideal_measurement()
    assert np.allclose(result, [0.0, -1.0, 0.0])


def test_accelerometer_identity_transform():
    """With identity attitude and identity sensor orientation, body force passes unchanged."""
    sensor = Accelerometer(position=np.zeros(3), rotation=np.zeros(3))
    attach_sensor(sensor, mass=1.0, exerted_force=[1.0, 2.0, 3.0], exerted_frame=BODY_frame)

    result = sensor.get_ideal_measurement()
    assert np.allclose(result, [1.0, 2.0, 3.0])


def test_accelerometer_spacecraft_rotation():
    """ECI force is transformed into BODY/sensor frame according to spacecraft attitude."""
    sensor = Accelerometer(position=np.zeros(3), rotation=np.zeros(3))
    dcm = np.array(
        [
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    attach_sensor(
        sensor,
        mass=1.0,
        exerted_force=[1.0, 0.0, 0.0],
        exerted_frame=ECI_frame,
        dcm_eci_to_body=dcm,
    )

    result = sensor.get_ideal_measurement()
    assert np.allclose(result, [0.0, -1.0, 0.0])


def test_accelerometer_sensor_rotation():
    """Accelerometer accounts for its own mounting rotation relative to BODY."""
    sensor = Accelerometer(position=np.zeros(3), rotation=[0.0, 0.0, 90.0])
    attach_sensor(sensor, mass=1.0, exerted_force=[1.0, 0.0, 0.0], exerted_frame=BODY_frame)

    # Sensor frame rotated +90 deg about z relative to BODY -> R_sensor_to_body has R^T = R_body_to_sensor
    R_body_to_sensor = quaternion_to_DCM(sensor.rotation_quat).T
    expected = R_body_to_sensor @ np.array([1.0, 0.0, 0.0])

    result = sensor.get_ideal_measurement()
    assert np.allclose(result, expected)


def test_accelerometer_zero_rotation_has_no_lever_arm_effect():
    """With zero omega and alpha, sensor offset position produces no extra acceleration."""
    sensor = Accelerometer(position=[1.0, 2.0, 3.0], rotation=np.zeros(3))
    attach_sensor(
        sensor,
        mass=1.0,
        exerted_force=[1.0, 2.0, 3.0],
        angular_velocity=[0.0, 0.0, 0.0],
        angular_acceleration=[0.0, 0.0, 0.0],
    )

    result = sensor.get_ideal_measurement()
    assert np.allclose(result, [1.0, 2.0, 3.0])


def test_accelerometer_tangential_lever_arm_acceleration():
    """Tangential lever-arm term: alpha x r."""
    sensor = Accelerometer(position=[1.0, 0.0, 0.0], rotation=np.zeros(3))
    attach_sensor(
        sensor,
        mass=1.0,
        angular_acceleration=[0.0, 0.0, 2.0],
    )

    # [0, 0, 2] x [1, 0, 0] = [0, 2, 0]
    result = sensor.get_ideal_measurement()
    assert np.allclose(result, [0.0, 2.0, 0.0])


def test_accelerometer_centripetal_lever_arm_acceleration():
    """Centripetal lever-arm term: omega x (omega x r)."""
    sensor = Accelerometer(position=[1.0, 0.0, 0.0], rotation=np.zeros(3))
    attach_sensor(
        sensor,
        mass=1.0,
        angular_velocity=[0.0, 0.0, 2.0],
    )

    # [0,0,2] x ([0,0,2] x [1,0,0]) = [-4, 0, 0]
    result = sensor.get_ideal_measurement()
    assert np.allclose(result, [-4.0, 0.0, 0.0])


def test_accelerometer_combined_rotational_acceleration():
    """Combined tangential + centripetal lever-arm acceleration."""
    sensor = Accelerometer(position=[1.0, 0.0, 0.0], rotation=np.zeros(3))
    attach_sensor(
        sensor,
        mass=1.0,
        angular_velocity=[0.0, 0.0, 2.0],
        angular_acceleration=[0.0, 0.0, 3.0],
    )

    result = sensor.get_ideal_measurement()
    assert np.allclose(result, [-4.0, 3.0, 0.0])


def test_accelerometer_complete_physical_case():
    """Combined specific force, spacecraft attitude, lever-arm kinematics, and sensor rotation."""
    sensor = Accelerometer(
        position=[1.0, 0.0, 0.0],
        rotation=[0.0, 0.0, 90.0],
    )
    dcm = np.array(
        [
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    attach_sensor(
        sensor,
        mass=1.0,
        exerted_force=[1.0, 0.0, 0.0],
        exerted_frame=ECI_frame,
        angular_velocity=[0.0, 0.0, 2.0],
        angular_acceleration=[0.0, 0.0, 3.0],
        dcm_eci_to_body=dcm,
    )

    # Specific accel in BODY: dcm @ [1, 0, 0] = [0, -1, 0]
    # omega_body = [0, 0, 2], alpha_body = [0, 0, 3], r = [1, 0, 0]
    # tangential = [0, 3, 0], centripetal = [-4, 0, 0]
    # total in BODY = [-4, 2, 0]
    expected_body = np.array([-4.0, 2.0, 0.0])
    R_body_to_sensor = quaternion_to_DCM(sensor.rotation_quat).T
    expected_sensor = R_body_to_sensor @ expected_body

    result = sensor.get_ideal_measurement()
    assert np.allclose(result, expected_sensor)


# ============================================================================
# Gyroscope
# ============================================================================


def test_gyroscope_identity_transform():
    """With identity attitude and sensor orientation, angular velocity passes unchanged."""
    gyro = Gyroscope(position=np.zeros(3), rotation=np.zeros(3))
    attach_sensor(gyro, angular_velocity=[0.1, -0.2, 0.3])

    result = gyro.get_ideal_measurement()
    assert np.allclose(result, [0.1, -0.2, 0.3])


def test_gyroscope_transforms_inertial_to_body():
    """Gyroscope rotates inertial angular velocity into BODY frame."""
    gyro = Gyroscope(position=np.zeros(3), rotation=np.zeros(3))
    dcm = np.array(
        [
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    attach_sensor(gyro, angular_velocity=[1.0, 0.0, 0.0], dcm_eci_to_body=dcm)

    result = gyro.get_ideal_measurement()
    assert np.allclose(result, [0.0, -1.0, 0.0])


def test_gyroscope_sensor_rotation():
    """Gyroscope transforms angular velocity into its own rotated sensor frame."""
    gyro = Gyroscope(position=np.zeros(3), rotation=[0.0, 0.0, 90.0])
    attach_sensor(gyro, angular_velocity=[1.0, 0.0, 0.0])

    R_body_to_sensor = quaternion_to_DCM(gyro.rotation_quat).T
    expected = R_body_to_sensor @ np.array([1.0, 0.0, 0.0])

    result = gyro.get_ideal_measurement()
    assert np.allclose(result, expected)


def test_gyroscope_spacecraft_and_sensor_rotation():
    """Gyroscope applies both spacecraft attitude and sensor mounting rotation."""
    gyro = Gyroscope(position=np.zeros(3), rotation=[0.0, 0.0, 90.0])
    dcm = np.array(
        [
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    attach_sensor(gyro, angular_velocity=[1.0, 0.0, 0.0], dcm_eci_to_body=dcm)

    omega_body = dcm @ np.array([1.0, 0.0, 0.0])
    R_body_to_sensor = quaternion_to_DCM(gyro.rotation_quat).T
    expected = R_body_to_sensor @ omega_body

    result = gyro.get_ideal_measurement()
    assert np.allclose(result, expected)


def test_gyroscope_returns_zero_when_rotational_frame_is_none():
    """When no rotational frame is active, gyroscope returns zero vector."""
    gyro = Gyroscope(position=np.zeros(3), rotation=np.zeros(3))
    attach_sensor(gyro, angular_velocity=[1.0, 2.0, 3.0], rotational_frame=NONE_frame)

    result = gyro.get_ideal_measurement()
    assert np.allclose(result, [0.0, 0.0, 0.0])


def test_gyroscope_sensor_measurement_is_independent_of_sensor_position():
    """Rigid-body angular velocity is identical regardless of gyroscope mounting position."""
    gyro_origin = Gyroscope(position=[0.0, 0.0, 0.0], rotation=[0.0, 0.0, 0.0])
    gyro_offset = Gyroscope(position=[2.0, -3.0, 4.0], rotation=[0.0, 0.0, 0.0])

    attach_sensor(gyro_origin, angular_velocity=[0.5, -0.4, 0.3])
    attach_sensor(gyro_offset, angular_velocity=[0.5, -0.4, 0.3])

    assert np.allclose(
        gyro_origin.get_ideal_measurement(),
        gyro_offset.get_ideal_measurement(),
    )
