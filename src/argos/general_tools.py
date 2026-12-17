import os

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from argos.general.dataclasses import StateVariables

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from argos.general.data_save import SimulationHistory
    from argos.frames.frames_base import Frame

def _as_3d_array(value: float | np.ndarray, name: str) -> np.ndarray:
    """
    Convert a scalar or 3D vector to a NumPy array of shape ``(3,)``.

    Parameters
    ----------
    value : float or np.ndarray
        Scalar value or 3D vector to convert.
    name : str
        Name of the value, used in the error message if its shape is invalid.

    Returns
    -------
    np.ndarray, shape (3,)
        Three-dimensional floating-point array. A scalar is broadcast to all
        three components.

    Raises
    ------
    ValueError
        If ``value`` is neither a scalar nor an array with shape ``(3,)``.
    """
    arr = np.asarray(value, dtype=float)

    if arr.ndim == 0:
        return np.full(3, arr)

    if arr.shape == (3,):
        return arr.copy()

    raise ValueError(
        f"{name} Shall be a scalar or a 3D numpy vector, "
        f"but received {arr.shape}"
    )

import copy
import numpy as np

# NOTE: The quaternion interpolation shall be change to linear interpolation (LERP) for simplicity.

# def get_state_at(history: SimulationHistory, spacecraft_name: str, t: float):
#     """
#     Retrieve the true spacecraft state at a requested simulation time.

#     If the requested time matches a recorded sample, the corresponding state
#     is returned directly. Otherwise, the state is obtained by linear
#     interpolation between the two neighboring samples. If the requested time
#     lies outside the recorded history range, linear extrapolation based on
#     the nearest two samples is performed.

#     Parameters
#     ----------
#     history : SimulationHistory
#         Simulation history containing the spacecraft data and stored history
#         chunks.
#     spacecraft_name : str
#         Name of the spacecraft whose state is requested.
#     t : float
#         Requested simulation time [s].

#     Returns
#     -------
#     StateVariables
#         Deep copy of the true spacecraft state at the requested time.

#     Raises
#     ------
#     ValueError
#         If the spacecraft is not present in the history.
#     ValueError
#         If no event is available at or before the requested time.
#     ValueError
#         If no history samples are available for the spacecraft.
#     ValueError
#         If fewer than two history samples are available for interpolation
#         or extrapolation.
#     """

#     # Get spacecraft history
#     if spacecraft_name not in history.spacecraft_names:
#         raise ValueError(
#             f"Spacecraft '{spacecraft_name}' not found in history."
#         )

#     spacecraft_history = history.spacecrafts_history[spacecraft_name]

#     # Get current events from the spacecraft history
#     current_events = spacecraft_history.events
#     event_at_time_t = None

#     for event in current_events:
#         if event.time <= t:
#             event_at_time_t = event
#         else:
#             break

#     if event_at_time_t is None:
#         raise ValueError(
#             f"No events found in history for spacecraft "
#             f"'{spacecraft_name}' at or before time {t}."
#         )

#     # Analyze tick from that phase time to actual t
#     time_since_event = t - event_at_time_t.time
#     dt_master = event_at_time_t.dt_master

#     ticks_since_event = time_since_event / dt_master

#     tick_base = event_at_time_t.tick
#     tick_at_t = tick_base + round(ticks_since_event)

#     # Find tick in chunk
#     current_chunk_index = spacecraft_history.chunk_index
#     current_index = spacecraft_history.index
#     chunk_size = spacecraft_history.chunk_size

#     total_samples = (
#         current_chunk_index * chunk_size
#         + current_index
#     )

#     if total_samples == 0:
#         raise ValueError(
#             f"No history available for spacecraft '{spacecraft_name}'."
#         )

#     if total_samples < 2:
#         raise ValueError(
#             f"At least two states are required to interpolate or "
#             f"extrapolate spacecraft '{spacecraft_name}'."
#         )

#     # ---------------------------------------------------------
#     # Determine the two ticks needed
#     # ---------------------------------------------------------

#     if tick_at_t <= 0:

#         # Extrapolation before first sample
#         tick_need_0 = 0
#         tick_need_1 = 1

#     elif tick_at_t >= total_samples - 1:

#         # Extrapolation after last sample
#         tick_need_0 = total_samples - 2
#         tick_need_1 = total_samples - 1

#     else:

#         # Interpolation between neighboring samples
#         tick_need_0 = tick_at_t - 1
#         tick_need_1 = tick_at_t

#     # ---------------------------------------------------------
#     # Find chunk and index for tick 0
#     # ---------------------------------------------------------

#     chunk_index_0 = tick_need_0 // chunk_size
#     index_0 = tick_need_0 % chunk_size

#     # ---------------------------------------------------------
#     # Find chunk and index for tick 1
#     # ---------------------------------------------------------

#     chunk_index_1 = tick_need_1 // chunk_size
#     index_1 = tick_need_1 % chunk_size

#     # ---------------------------------------------------------
#     # Load state 0
#     # ---------------------------------------------------------

#     if chunk_index_0 == current_chunk_index:

#         # State is in current chunk
#         t0 = spacecraft_history.t[index_0]

#         state0 = StateVariables(
#             position=spacecraft_history.true_position[index_0],
#             velocity=spacecraft_history.true_velocity[index_0],
#             acceleration=spacecraft_history.true_acceleration[index_0],
#             attitude=spacecraft_history.true_attitude[index_0],
#             angular_velocity=spacecraft_history.true_angular_velocity[
#                 index_0
#             ],
#             angular_acceleration=(
#                 spacecraft_history.true_angular_acceleration[index_0]
#             ),
#         )

#     else:

#         # State is in a previous chunk
#         chunk_file_0 = os.path.join(
#             history.data_file_path,
#             f"{spacecraft_name}_history_chunk_{chunk_index_0}.npz"
#         )

#         with np.load(chunk_file_0) as chunk_data_0:

#             t0 = chunk_data_0["t"][index_0]

#             state0 = StateVariables(
#                 position=chunk_data_0["true_position"][index_0],
#                 velocity=chunk_data_0["true_velocity"][index_0],
#                 acceleration=chunk_data_0["true_acceleration"][index_0],
#                 attitude=chunk_data_0["true_attitude"][index_0],
#                 angular_velocity=chunk_data_0[
#                     "true_angular_velocity"
#                 ][index_0],
#                 angular_acceleration=chunk_data_0[
#                     "true_angular_acceleration"
#                 ][index_0],
#             )

#     # ---------------------------------------------------------
#     # Load state 1
#     # ---------------------------------------------------------

#     if chunk_index_1 == current_chunk_index:

#         # State is in current chunk
#         t1 = spacecraft_history.t[index_1]

#         state1 = StateVariables(
#             position=spacecraft_history.true_position[index_1],
#             velocity=spacecraft_history.true_velocity[index_1],
#             acceleration=spacecraft_history.true_acceleration[index_1],
#             attitude=spacecraft_history.true_attitude[index_1],
#             angular_velocity=spacecraft_history.true_angular_velocity[
#                 index_1
#             ],
#             angular_acceleration=(
#                 spacecraft_history.true_angular_acceleration[index_1]
#             ),
#         )

#     else:

#         # State is in a previous chunk
#         chunk_file_1 = os.path.join(
#             history.data_file_path,
#             f"{spacecraft_name}_history_chunk_{chunk_index_1}.npz"
#         )

#         with np.load(chunk_file_1) as chunk_data_1:

#             t1 = chunk_data_1["t"][index_1]

#             state1 = StateVariables(
#                 position=chunk_data_1["true_position"][index_1],
#                 velocity=chunk_data_1["true_velocity"][index_1],
#                 acceleration=chunk_data_1["true_acceleration"][index_1],
#                 attitude=chunk_data_1["true_attitude"][index_1],
#                 angular_velocity=chunk_data_1[
#                     "true_angular_velocity"
#                 ][index_1],
#                 angular_acceleration=chunk_data_1[
#                     "true_angular_acceleration"
#                 ][index_1],
#             )

#     # ---------------------------------------------------------
#     # Exact match
#     # ---------------------------------------------------------

#     if np.isclose(t0, t):
#         return copy.deepcopy(state0)

#     if np.isclose(t1, t):
#         return copy.deepcopy(state1)

#     # ---------------------------------------------------------
#     # Interpolation / extrapolation coefficient
#     # ---------------------------------------------------------

#     alpha = (t - t0) / (t1 - t0)

#     # ---------------------------------------------------------
#     # Interpolate StateVariables
#     # ---------------------------------------------------------

#     result = copy.deepcopy(state0)

#     for field_name in state0.__dataclass_fields__:

#         value0 = getattr(state0, field_name)
#         value1 = getattr(state1, field_name)

#         if value0 is None or value1 is None:
#             setattr(result, field_name, None)
#             continue

#         value = value0 + alpha * (
#             value1 - value0
#         )

#         setattr(
#             result,
#             field_name,
#             value
#         )

#     return result

def interpolate_attitude(attitude_0, attitude_1, alpha):
        """
        Interpolate attitude between two quaternions using SLERP.

        Parameters
        ----------
        attitude_0 : array-like
            Initial quaternion.
        attitude_1 : array-like
            Final quaternion.
        alpha : float
            Interpolation parameter in [0, 1].

        Returns
        -------
        np.ndarray
            Interpolated quaternion.
        """

        q0 = np.asarray(attitude_0)
        q1 = np.asarray(attitude_1)

        rotations = Rotation.from_quat([q0, q1])

        slerp = Slerp(
            times=[0.0, 1.0],
            rotations=rotations
        )

        interpolated_rotation = slerp([alpha])

        return interpolated_rotation.as_quat()[0]

def interpolate_state(state_0, state_1, alpha):
    return StateVariables(
        position=(1 - alpha) * state_0.position + alpha * state_1.position,
        velocity=(1 - alpha) * state_0.velocity + alpha * state_1.velocity,
        acceleration=(1 - alpha) * state_0.acceleration + alpha * state_1.acceleration,
        attitude=interpolate_attitude(
            state_0.attitude,
            state_1.attitude,
            alpha
        ),
        angular_velocity=(1 - alpha) * state_0.angular_velocity + alpha * state_1.angular_velocity,
        angular_acceleration=(1 - alpha) * state_0.angular_acceleration + alpha * state_1.angular_acceleration,
        translational_frame=state_0.translational_frame,
        rotational_frame=state_0.rotational_frame,
    )

def _normalize_frame_value(frame_value):
    """Normalize a serialized frame value from memory or NPZ to a consistent type."""
    if isinstance(frame_value, np.str_):
        return str(frame_value)
    if isinstance(frame_value, bytes):
        return frame_value.decode("utf-8")
    return frame_value


def _extract_state_from_npz(chunk_data, data_index: int) -> StateVariables:
    """Extract a ``StateVariables`` record from an open NPZ archive."""
    if "true_translational_frame" in chunk_data:
        t_frame = _normalize_frame_value(chunk_data["true_translational_frame"][data_index])
    elif "true_state_translational_frame" in chunk_data:
        t_frame = _normalize_frame_value(chunk_data["true_state_translational_frame"][data_index])
    else:
        t_frame = None

    if "true_rotational_frame" in chunk_data:
        r_frame = _normalize_frame_value(chunk_data["true_rotational_frame"][data_index])
    elif "true_state_rotational_frame" in chunk_data:
        r_frame = _normalize_frame_value(chunk_data["true_state_rotational_frame"][data_index])
    else:
        r_frame = None

    return StateVariables(
        position=chunk_data["true_position"][data_index].copy(),
        velocity=chunk_data["true_velocity"][data_index].copy(),
        acceleration=chunk_data["true_acceleration"][data_index].copy(),
        attitude=chunk_data["true_attitude"][data_index].copy(),
        angular_velocity=chunk_data["true_angular_velocity"][data_index].copy(),
        angular_acceleration=chunk_data["true_angular_acceleration"][data_index].copy(),
        translational_frame=t_frame,
        rotational_frame=r_frame,
    )


def _extract_state_from_memory(spacecraft_history, idx: int) -> StateVariables:
    """Extract a ``StateVariables`` record from the in-memory chunk buffer."""
    return StateVariables(
        position=spacecraft_history.true_position[idx].copy(),
        velocity=spacecraft_history.true_velocity[idx].copy(),
        acceleration=spacecraft_history.true_acceleration[idx].copy(),
        attitude=spacecraft_history.true_attitude[idx].copy(),
        angular_velocity=spacecraft_history.true_angular_velocity[idx].copy(),
        angular_acceleration=spacecraft_history.true_angular_acceleration[idx].copy(),
        translational_frame=_normalize_frame_value(
            spacecraft_history.true_state_translational_frame[idx]
        ),
        rotational_frame=_normalize_frame_value(
            spacecraft_history.true_state_rotational_frame[idx]
        ),
    )


def load_data_from_chunk(file_path, data_index):
    """Load a single ``(t, StateVariables)`` sample from a flushed NPZ chunk."""
    with np.load(file_path) as chunk_data:
        t = float(chunk_data["t"][data_index])
        state = _extract_state_from_npz(chunk_data, data_index)
        return t, state


def get_state_at(history: SimulationHistory, spacecraft_name: str, t: float, optional=None):
    """
    Retrieve the true spacecraft state at a requested simulation time.

    Searches both the in-memory history buffer and previously flushed NPZ
    chunks. Exact matches (within ``1e-9`` s) are returned directly;
    otherwise linear interpolation (with quaternion SLERP for attitude) is
    performed within a chunk or across adjacent chunk boundaries.

    Parameters
    ----------
    history : SimulationHistory
        Simulation history containing the spacecraft's recorded samples.
    spacecraft_name : str
        Name of the spacecraft to query.
    t : float
        Requested simulation time [s].
    optional : Any, optional
        Unused legacy parameter retained for backwards compatibility.

    Returns
    -------
    StateVariables
        Exact or interpolated spacecraft true state at time ``t``.

    Raises
    ------
    ValueError
        If the spacecraft is not found, has no recorded samples, or ``t``
        lies outside the recorded time range.
    """
    TIME_TOL = 1e-9  # absolute tolerance [s]; rtol deliberately 0

    if spacecraft_name not in history.spacecraft_names:
        raise ValueError(
            f"Spacecraft '{spacecraft_name}' not found in history."
        )

    spacecraft_history = history.spacecrafts_history[spacecraft_name]
    current_chunk_index = spacecraft_history.chunk_index
    current_index = spacecraft_history.index
    has_pending = getattr(spacecraft_history, "_has_pending_true_state", False)
    n_current = current_index + (1 if has_pending else 0)

    if current_chunk_index == 0 and n_current == 0:
        raise ValueError(
            f"No history available for spacecraft '{spacecraft_name}'."
        )

    def _chunk_path(chunk_idx: int) -> str:
        return os.path.join(
            history.data_file_path,
            f"{spacecraft_name}_history_chunk_{chunk_idx}.npz",
        )

    def _lookup_in_sorted_times(times, extract_fn):
        """Return exact match or intra-chunk interpolated state for ``t`` in ``times``."""
        idx = int(np.searchsorted(times, t, side="left"))
        if idx < len(times) and abs(float(times[idx]) - t) <= TIME_TOL:
            return extract_fn(idx)
        if idx > 0 and abs(float(times[idx - 1]) - t) <= TIME_TOL:
            return extract_fn(idx - 1)

        t0 = float(times[idx - 1])
        t1 = float(times[idx])
        state_0 = extract_fn(idx - 1)
        state_1 = extract_fn(idx)
        alpha = (t - t0) / (t1 - t0)
        return interpolate_state(state_0, state_1, alpha)

    # Track the earliest sample of the next (later) chunk for boundary interpolation
    next_t0 = None
    next_state_loader = None

    # 1. Check in-memory chunk first (most common case during active simulation)
    if n_current > 0:
        times_cur = spacecraft_history.t[:n_current]
        t_min_cur = float(times_cur[0])
        t_max_cur = float(times_cur[-1])

        if t > t_max_cur + TIME_TOL:
            raise ValueError(
                f"Cannot interpolate spacecraft '{spacecraft_name}' at t={t}: "
                f"requested time exceeds latest recorded sample (t_max={t_max_cur})."
            )

        if t >= t_min_cur - TIME_TOL:
            return _lookup_in_sorted_times(
                times_cur,
                lambda i: _extract_state_from_memory(spacecraft_history, i),
            )

        # t < t_min_cur - TIME_TOL: prepare boundary against previous chunk
        if current_chunk_index == 0:
            raise ValueError(
                f"Cannot interpolate spacecraft '{spacecraft_name}' at t={t}: "
                f"no earlier samples available (t_min={t_min_cur})."
            )

        next_t0 = t_min_cur
        next_state_loader = lambda: _extract_state_from_memory(spacecraft_history, 0)

    # 2. Walk backward across flushed NPZ chunks 0 .. current_chunk_index - 1
    for search_chunk_index in range(current_chunk_index - 1, -1, -1):
        chunk_file = _chunk_path(search_chunk_index)
        with np.load(chunk_file) as chunk_data:
            times = chunk_data["t"]
            if len(times) == 0:
                continue

            t_min_k = float(times[0])
            t_max_k = float(times[-1])

            if t > t_max_k + TIME_TOL:
                if next_t0 is None or next_state_loader is None:
                    raise ValueError(
                        f"Cannot interpolate spacecraft '{spacecraft_name}' at t={t}: "
                        f"requested time exceeds latest recorded sample (t_max={t_max_k})."
                    )
                # Cross-chunk boundary interpolation: last sample of chunk k -> first sample of next chunk
                state_0 = _extract_state_from_npz(chunk_data, -1)
                state_1 = next_state_loader()
                alpha = (t - t_max_k) / (next_t0 - t_max_k)
                return interpolate_state(state_0, state_1, alpha)

            if t >= t_min_k - TIME_TOL:
                return _lookup_in_sorted_times(
                    times,
                    lambda i, cd=chunk_data: _extract_state_from_npz(cd, i),
                )

            # t < t_min_k - TIME_TOL: remember chunk k's first sample and keep walking backward
            next_t0 = t_min_k
            next_state_loader = lambda cf=chunk_file: load_data_from_chunk(cf, 0)[1]

    raise ValueError(
        f"Cannot interpolate spacecraft '{spacecraft_name}' at t={t}: "
        f"no earlier samples available."
    )

def compare_frames(frame1: Frame, frame2: Frame) -> bool:
    """
    Compare two frames for equality.

    Parameters
    ----------
    frame1 : Frame
        First frame to compare.
    frame2 : Frame
        Second frame to compare.

    Returns
    -------
    bool
        True if the frames are equal, False otherwise.
    """
    if frame1== frame2:
        return True
    else:
        raise ValueError(
            f"Frames are not equal: {frame1.name} != {frame2.name}"
        )
        