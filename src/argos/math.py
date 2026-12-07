import math

import numpy as np

from scipy.spatial.transform import Rotation


def quaternion_multiply(
    quaternion_1: np.ndarray,
    quaternion_2: np.ndarray,
) -> np.ndarray:
    """
    Compute the multiplication of two quaternions.

    Parameters
    ----------
    quaternion_1 : np.ndarray
        First quaternion in (x, y, z, w) convention.

    quaternion_2 : np.ndarray
        Second quaternion in (x, y, z, w) convention.

    Returns
    -------
    np.ndarray
        Resulting quaternion in (x, y, z, w) convention.
    """

    rotation_1 = Rotation.from_quat(quaternion_1)
    rotation_2 = Rotation.from_quat(quaternion_2)

    result_rotation = rotation_1 * rotation_2

    return result_rotation.as_quat()


def quaternion_from_euler(
    roll: float,
    pitch: float,
    yaw: float,
) -> np.ndarray:
    """
    Convert Euler angles into quaternion representation.

    Parameters
    ----------
    roll : float
        Rotation angle about the X axis [rad].

    pitch : float
        Rotation angle about the Y axis [rad].

    yaw : float
        Rotation angle about the Z axis [rad].

    Returns
    -------
    np.ndarray
        Quaternion in (x, y, z, w) convention.
    """

    return Rotation.from_euler(
        "xyz",
        [roll, pitch, yaw],
    ).as_quat()


def euler_from_quaternion(
    quaternion: np.ndarray,
) -> np.ndarray:
    """
    Convert quaternion into Euler angles.

    Parameters
    ----------
    quaternion : np.ndarray
        Quaternion in (x, y, z, w) convention.

    Returns
    -------
    np.ndarray
        Euler angles [roll, pitch, yaw] in radians.
    """

    return Rotation.from_quat(
        quaternion,
    ).as_euler("xyz")


def quaternion_to_DCM(
    quaternion: np.ndarray,
) -> np.ndarray:
    """
    Convert a quaternion into its associated Direction Cosine Matrix (DCM).

    The rotation convention follows the quaternion convention used by
    ``scipy.spatial.transform.Rotation``.

    Parameters
    ----------
    quaternion : np.ndarray
        Quaternion in ``(x, y, z, w)`` convention.

    Returns
    -------
    np.ndarray, shape (3, 3)
        Direction Cosine Matrix associated with the quaternion.
    """

    x = float(quaternion[0])
    y = float(quaternion[1])
    z = float(quaternion[2])
    w = float(quaternion[3])

    norm_sq = x * x + y * y + z * z + w * w
    if norm_sq == 0.0:
        raise ValueError("Found zero norm quaternions in `quat`.")

    if abs(norm_sq - 1.0) > 1e-12:
        inv_norm = 1.0 / math.sqrt(norm_sq)
        x *= inv_norm
        y *= inv_norm
        z *= inv_norm
        w *= inv_norm

    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z

    return np.array(
        (
            (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)),
            (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)),
            (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)),
        ),
        dtype=np.float64,
    )


def quaternion_error(
    target_quaternion: np.ndarray,
    actual_quaternion: np.ndarray,
) -> np.ndarray:
    """
    Compute the relative rotation between target and actual attitudes.

    The relative rotation is computed as the inverse of the target rotation
    multiplied by the actual rotation.

    Parameters
    ----------
    target_quaternion : np.ndarray
        Target attitude quaternion in ``(x, y, z, w)`` convention.

    actual_quaternion : np.ndarray
        Actual attitude quaternion in ``(x, y, z, w)`` convention.

    Returns
    -------
    np.ndarray
        Relative rotation quaternion in ``(x, y, z, w)`` convention.
    """

    target_rotation = Rotation.from_quat(target_quaternion)
    actual_rotation = Rotation.from_quat(actual_quaternion)

    error_rotation = (
        target_rotation.inv()
        * actual_rotation
    )

    return error_rotation.as_quat()


def DCM_to_quaternion(
    DCM: np.ndarray,
) -> np.ndarray:
    """
    Convert a Direction Cosine Matrix into quaternion representation.

    Parameters
    ----------
    DCM : np.ndarray
        Direction Cosine Matrix.

    Returns
    -------
    np.ndarray
        Quaternion in (x, y, z, w) convention.
    """

    return Rotation.from_matrix(DCM).as_quat()