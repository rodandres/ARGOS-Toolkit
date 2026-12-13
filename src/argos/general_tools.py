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

def load_data_from_chunk(file_path, data_index):    
    with np.load(file_path) as chunk_data:
        t = chunk_data["t"][data_index]
        state = StateVariables(
            position=chunk_data["true_position"][data_index],
            velocity=chunk_data["true_velocity"][data_index],
            acceleration=chunk_data["true_acceleration"][data_index],
            attitude=chunk_data["true_attitude"][data_index],
            angular_velocity=chunk_data[
                "true_angular_velocity"
            ][data_index],
            angular_acceleration=chunk_data[
                "true_angular_acceleration"
            ][data_index],
        )

        return t, state


def get_state_at(history: SimulationHistory, spacecraft_name: str, t: float, optional=None):
    """
    Retrieve the true spacecraft state at a requested simulation time.

    The recorded samples are searched by time (binary search), so no
    assumption is made about the sampling period or about the master dt.
    Exact matches are returned directly; otherwise linear interpolation
    (or extrapolation outside the recorded range) is used.
    Reference frames are taken from the first state used.
    """
   
    if optional == True:
        print("== Entered To Get State At ==")
        print(f"Searching for sc: {spacecraft_name}, at t = {t}")


    TIME_TOL = 1e-9  # absolute tolerance [s]; rtol deliberately 0

    if spacecraft_name not in history.spacecraft_names:
        raise ValueError(
            f"Spacecraft '{spacecraft_name}' not found in history."
        )

    spacecraft_history = history.spacecrafts_history[spacecraft_name]

    current_chunk_index = spacecraft_history.chunk_index
    current_index = spacecraft_history.index
    chunk_size = spacecraft_history.chunk_size

    total_samples_available = current_chunk_index * chunk_size + current_index + 1

    # NOTE print("== Entered To Get State At ==")
    # NOTE print(f"For sc: {spacecraft_name}, current_chunk_index = {current_chunk_index}, current_index = {current_index}, chunk_size = {chunk_size}")
    # NOTE print(f"wanted at t = {t}")
    # NOTE print(f"Max time from available: {max(spacecraft_history.t)}")

    # 1. find t in history
    # 2. if exact match, return state
    # 3. if not, find two samples with distinct times and interpolate/extrapolate


    # Look t_min and t_max in current loaded data
    t_min_current = spacecraft_history.t[0]
    t_max_current = spacecraft_history.t[current_index]

    # NOTE print(f"Min time current {t_min_current}, Max time current: {t_max_current}")

    if t > (t_min_current-TIME_TOL) and t < (t_max_current+TIME_TOL):

        times = spacecraft_history.t[:current_index + 1]    
        idx = np.searchsorted(times, t, side="left")
        # Check exact match at idx
        if idx < len(times) and np.isclose(
            times[idx], t, atol=TIME_TOL, rtol=0
        ):
            if optional == True:
                print(f"Exact match found at index {idx} for time {t}")
                print("On same Chunk")
            return StateVariables(
                position=spacecraft_history.true_position[idx].copy(),
                velocity=spacecraft_history.true_velocity[idx].copy(),
                acceleration=spacecraft_history.true_acceleration[idx].copy(),
                attitude=spacecraft_history.true_attitude[idx].copy(),
                angular_velocity=spacecraft_history.true_angular_velocity[idx].copy(),
                angular_acceleration=spacecraft_history.true_angular_acceleration[idx].copy(),
                translational_frame=spacecraft_history.true_state_translational_frame[idx],
                rotational_frame=spacecraft_history.true_state_rotational_frame[idx],
            )            

        # If no exact match, find two consecutive states for interpolation/extrapolation

        i1 = idx
        t1 = times[i1]
        state_1 = StateVariables(
                    position=spacecraft_history.true_position[i1],
                    velocity=spacecraft_history.true_velocity[i1],
                    acceleration=spacecraft_history.true_acceleration[i1],
                    attitude=spacecraft_history.true_attitude[i1],
                    angular_velocity=spacecraft_history.true_angular_velocity[i1],
                    angular_acceleration=spacecraft_history.true_angular_acceleration[i1],
                    translational_frame=spacecraft_history.true_state_translational_frame[i1],
                    rotational_frame=spacecraft_history.true_state_rotational_frame[i1],
                )
        

        i0 = idx - 1
        state_0 = None
        t0 = None
        if i0 < 0:
            if current_chunk_index == 0:
                raise ValueError(
                    f"Cannot interpolate spacecraft '{spacecraft_name}' at t={t}: "
                    f"no earlier samples available."
                )

            chunk_file = os.path.join(
                    history.data_file_path,
                    f"{spacecraft_name}_history_chunk_{current_chunk_index - 1}.npz"
                )

            t0, state_0 = load_data_from_chunk(chunk_file, -1)
        else:
            t0 = times[i0]
            state_0 = StateVariables(
                position=spacecraft_history.true_position[i0],
                velocity=spacecraft_history.true_velocity[i0],
                acceleration=spacecraft_history.true_acceleration[i0],
                attitude=spacecraft_history.true_attitude[i0],
                angular_velocity=spacecraft_history.true_angular_velocity[i0],
                angular_acceleration=spacecraft_history.true_angular_acceleration[i0],
                translational_frame=spacecraft_history.true_state_translational_frame[i0],
                rotational_frame=spacecraft_history.true_state_rotational_frame[i0],
            )            

        alpha = (t - t0) / (t1 - t0)            

        # Interpolate state
        if optional == True:
            print(f"Interpolating between t0 = {t0} and t1 = {t1} for requested t = {t}")
            print(f"alpha = {alpha}")
        state_at_t = interpolate_state(state_0, state_1, alpha)

        # NOTE print(f"Returning INterpolated States for time {t}, with ts {t0}, {t1}")
        return state_at_t    

    # Caso 1, t < t_min_current, abrir otro chunk, y repetir
    if t < (t_min_current-TIME_TOL):
        if current_chunk_index == 0:
            raise ValueError(
                f"Cannot interpolate spacecraft '{spacecraft_name}' at t={t}: "
                f"no earlier samples available."
            )

        # Start searching from the previous chunk
        search_chunk_index = current_chunk_index - 1
        while search_chunk_index >= 0:
            if optional == True:
                print(f"Searching in previous chunk {search_chunk_index} for time {t}")
            chunk_file = os.path.join(
                history.data_file_path,
                f"{spacecraft_name}_history_chunk_{search_chunk_index}.npz"
            )
            with np.load(chunk_file) as chunk_data:
                times = chunk_data["t"]
                t_min_prev = times[0]
                t_max_prev = times[-1]

                if t < (t_min_prev-TIME_TOL):
                    # Move to the previous chunk
                    search_chunk_index -= 1
                    continue
            
                
                # Found the chunk containing the requested time
                idx = np.searchsorted(times, t, side="left")
                if idx < len(times) and np.isclose(
                    times[idx], t, atol=TIME_TOL, rtol=0
                ):
                    # Exact match found in previous chunk
                    return StateVariables(
                        position=chunk_data["true_position"][idx].copy(),
                        velocity=chunk_data["true_velocity"][idx].copy(),
                        acceleration=chunk_data["true_acceleration"][idx].copy(),
                        attitude=chunk_data["true_attitude"][idx].copy(),
                        angular_velocity=chunk_data["true_angular_velocity"][idx].copy(),
                        angular_acceleration=chunk_data["true_angular_acceleration"][idx].copy(),
                        translational_frame=chunk_data["true_state_translational_frame"][idx],
                        rotational_frame=chunk_data["true_state_rotational_frame"][idx],
                    )

                i1 = idx
                t1 = times[i1]
                state_1 = StateVariables(
                    position=chunk_data["true_position"][i1],
                    velocity=chunk_data["true_velocity"][i1],
                    acceleration=chunk_data["true_acceleration"][i1],
                    attitude=chunk_data["true_attitude"][i1],
                    angular_velocity=chunk_data["true_angular_velocity"][i1],
                    angular_acceleration=chunk_data["true_angular_acceleration"][i1],
                    translational_frame=chunk_data["true_state_translational_frame"][i1],
                    rotational_frame=chunk_data["true_state_rotational_frame"][i1],
                )
                i0 = None
                t0 = None
                state_0 = None

                if idx> 0:
                    # Interpolation needed within this chunk
                    i0 = idx - 1
                    t0 = times[i0]
                    state_0 = StateVariables(
                        position=chunk_data["true_position"][i0],
                        velocity=chunk_data["true_velocity"][i0],
                        acceleration=chunk_data["true_acceleration"][i0],
                        attitude=chunk_data["true_attitude"][i0],
                        angular_velocity=chunk_data["true_angular_velocity"][i0],
                        angular_acceleration=chunk_data["true_angular_acceleration"][i0],
                        translational_frame=chunk_data["true_state_translational_frame"][i0],
                        rotational_frame=chunk_data["true_state_rotational_frame"][i0],
                    ) 
                else:                                                      
                    if search_chunk_index == 0:
                        raise ValueError(
                            f"Cannot interpolate spacecraft '{spacecraft_name}' at t={t}: "
                            f"no earlier samples available."
                        )
                    
                    chunk_file = os.path.join(
                            history.data_file_path,
                            f"{spacecraft_name}_history_chunk_{current_chunk_index - 1}.npz"
                        )
        
                    t0, state_0 = load_data_from_chunk(chunk_file, -1)
                                   
            
                alpha = (t - t0) / (t1 - t0)            
        
                # Interpolate state
                state_at_t = interpolate_state(state_0, state_1, alpha)
        
                # NOTE print(f"Returning INterpolated States for time {t}, with ts {t0}, {t1}")
                return state_at_t   

        
        

        chunk_file = os.path.join(
                history.data_file_path,
                f"{spacecraft_name}_history_chunk_{current_chunk_index - 1}.npz"
            )

        with np.load(chunk_file) as chunk_data:
            t_min_prev = chunk_data["t"][0]
            t_max_prev = chunk_data["t"][-1]

        if t < (t_min_prev-TIME_TOL):
            raise ValueError(
                f"Cannot interpolate spacecraft '{spacecraft_name}' at t={t}: "
                f"no earlier samples available in previous chunk."
            )

        # Load previous chunk and repeat the process
        with np.load(chunk_file) as chunk_data:
            times = chunk_data["t"]
            idx = np.searchsorted(times, t, side="left")
            if idx < len(times) and np.isclose(
                times[idx], t, atol=TIME_TOL, rtol=0
            ):
                # Exact match found in previous chunk
                return StateVariables(
                    position=chunk_data["true_position"][idx].copy(),
                    velocity=chunk_data["true_velocity"][idx].copy(),
                    acceleration=chunk_data["true_acceleration"][idx].copy(),
                    attitude=chunk_data["true_attitude"][idx].copy(),
                    angular_velocity=chunk_data["true_angular_velocity"][idx].copy(),
                    angular_acceleration=chunk_data["true_angular_acceleration"][idx].copy(),
                    translational_frame=chunk_data["true_state_translational_frame"][idx],
                    rotational_frame=chunk_data["true_state_rotational_frame"][idx],
                )


    raise ValueError("IMPLEMENTED UNTIL HERE")




    if total_samples_available == 0:
        raise ValueError(
            f"No history available for spacecraft '{spacecraft_name}'."
        )

    def chunk_path(chunk_index):
        return os.path.join(
            history.data_file_path,
            f"{spacecraft_name}_history_chunk_{chunk_index}.npz",
        )











    # --------------------------------------------------------------------------
    # Lightweight time lookup (reads only "t")
    # --------------------------------------------------------------------------

    def get_time(k):
        chunk_index, index = divmod(k, chunk_size)

        if chunk_index == current_chunk_index:
            return float(spacecraft_history.t[index])

        with np.load(chunk_path(chunk_index), allow_pickle=False) as data:
            return float(data["t"][index])

    # --------------------------------------------------------------------------
    # Full state lookup
    # --------------------------------------------------------------------------

    def get_state(k):
        chunk_index, index = divmod(k, chunk_size)

        if chunk_index == current_chunk_index:
            h = spacecraft_history
            return StateVariables(
                position=h.true_position[index],
                velocity=h.true_velocity[index],
                acceleration=h.true_acceleration[index],
                attitude=h.true_attitude[index],
                angular_velocity=h.true_angular_velocity[index],
                angular_acceleration=h.true_angular_acceleration[index],
                translational_frame=h.true_state_translational_frame[index],
                rotational_frame=h.true_state_rotational_frame[index],
            )

        with np.load(chunk_path(chunk_index), allow_pickle=False) as d:
            return StateVariables(
                position=d["true_position"][index],
                velocity=d["true_velocity"][index],
                acceleration=d["true_acceleration"][index],
                attitude=d["true_attitude"][index],
                angular_velocity=d["true_angular_velocity"][index],
                angular_acceleration=d["true_angular_acceleration"][index],
                translational_frame=d["true_translational_frame"][index],
                rotational_frame=d["true_rotational_frame"][index],
            )

    # --------------------------------------------------------------------------
    # Binary search: last sample i with t_i <= t (within tolerance)
    # --------------------------------------------------------------------------

    if get_time(0) > t + TIME_TOL:
        i = -1  # requested time is before the first sample
    else:
        lo, hi = 0, total_samples - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if get_time(mid) <= t + TIME_TOL:
                lo = mid
            else:
                hi = mid - 1
        i = lo

    # --------------------------------------------------------------------------
    # Exact match
    # --------------------------------------------------------------------------

    if i >= 0 and abs(get_time(i) - t) <= TIME_TOL:
        return copy.deepcopy(get_state(i))

    # --------------------------------------------------------------------------
    # Choose the two samples (always with distinct times)
    # --------------------------------------------------------------------------

    if i == -1:
        # Extrapolation before the first sample
        idx0 = 0
        t0 = get_time(0)
        idx1 = None
        for k in range(1, total_samples):
            if get_time(k) > t0 + TIME_TOL:
                idx1 = k
                break

    elif i < total_samples - 1:
        # Interpolation: t_i < t < t_{i+1}
        idx0, idx1 = i, i + 1

    else:
        # Extrapolation after the last sample
        idx1 = i
        t1_last = get_time(i)
        idx0 = None
        for k in range(i - 1, -1, -1):
            if get_time(k) < t1_last - TIME_TOL:
                idx0 = k
                break

    if idx0 is None or idx1 is None:
        raise ValueError(
            f"Cannot interpolate or extrapolate spacecraft "
            f"'{spacecraft_name}' at t={t}: fewer than two samples with "
            f"distinct times are available."
        )

    t0, state0 = get_time(idx0), get_state(idx0)
    t1, state1 = get_time(idx1), get_state(idx1)

    alpha = (t - t0) / (t1 - t0)

    # --------------------------------------------------------------------------
    # Interpolate StateVariables
    # --------------------------------------------------------------------------

    result = copy.deepcopy(state0)
    frame_fields = {"translational_frame", "rotational_frame"}

    for field_name in state0.__dataclass_fields__:

        value0 = getattr(state0, field_name)
        value1 = getattr(state1, field_name)

        if field_name in frame_fields:
            setattr(result, field_name, copy.deepcopy(value0))
        elif value0 is None or value1 is None:
            setattr(result, field_name, None)
        else:
            setattr(result, field_name, value0 + alpha * (value1 - value0))

    return result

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
        