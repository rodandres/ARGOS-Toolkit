import numpy as np

import csv
import json
import os
import shutil
import time

from dataclasses import dataclass

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from argos.general.dataclasses import SpacecraftData

from argos import _cpp

FRAME_NAME_DTYPE = "<U128"


class _FrameColumnView:
    """Lazy view over an integer-encoded frame column in ``HistoryChunkBuffer``."""

    __slots__ = ("_buf", "_col", "_ids")

    def __init__(self, buf: "_cpp.HistoryChunkBuffer", col: int, ids: np.ndarray):
        self._buf = buf
        self._col = col
        self._ids = ids

    def __len__(self) -> int:
        return int(self._ids.shape[0])

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)):
            idx = int(key)
            if idx < 0:
                idx += int(self._ids.shape[0])
            return self._buf.get_frame_name(self._col, idx)
        ids_slice = self._ids[key]
        return self._decode_ids(ids_slice)

    def _decode_ids(self, ids_slice: np.ndarray) -> np.ndarray:
        count = int(ids_slice.shape[0])
        if count == 0:
            return np.empty(0, dtype="<U1")
        names = self._buf.frame_names()
        first_id = int(ids_slice[0])
        if bool(np.all(ids_slice == first_id)):
            name = names[first_id]
            return np.full(count, name, dtype=f"<U{max(1, len(name))}")
        used_ids = np.unique(ids_slice)
        max_len = 1
        for uid in used_ids:
            length = len(names[int(uid)])
            if length > max_len:
                max_len = length
        lut = np.array(names, dtype=f"<U{max_len}")
        return lut[ids_slice]

    def to_shrunk_array(self, count: int) -> np.ndarray:
        return self._decode_ids(self._ids[:count])


def _shrink_string_array(arr: np.ndarray) -> np.ndarray:
    """
    Shrink a Unicode string array to the minimum width needed for its contents.

    Parameters
    ----------
    arr : np.ndarray
        NumPy array of Unicode strings.

    Returns
    -------
    np.ndarray
        Array cast to ``<U<max_len>`` (at least ``<U1``).
    """
    if arr.size == 0:
        return arr.astype("<U1")
    max_len = int(np.strings.str_len(arr).max())
    return arr.astype(f"<U{max(1, max_len)}")

@dataclass
class SimulationHistoryMetadata:
    """
    Store metadata describing a completed simulation history.

    Attributes
    ----------
    data_file_path : str
        Directory containing the simulation history data.
    unique_id : int
        Unique identifier assigned to the simulation history.
    spacecraft_names : list of str
        Names of the spacecraft recorded in the simulation history.
    chunk_size : dict
        History chunk size associated with each spacecraft.
    chunk_count : dict
        Number of history chunks generated for each spacecraft.
    csv_folder_path : str, optional
        Directory containing the CSV representation of the simulation
        history, if CSV conversion was enabled.
    targets_info : dict, optional
        Mapping between spacecraft names and their assigned target
        spacecraft names.
    """
    data_file_path: str    
    unique_id: int
    spacecraft_names: list[str]
    chunk_size: dict
    chunk_count: dict
    csv_folder_path: str = ""
    targets_info: dict = None

@dataclass
class TransitionEventInfo:
    """
    Store information about a spacecraft mission phase transition.

    Attributes
    ----------
    time : float
        Simulation time at which the transition occurred [s].
    tick : int
        Simulation tick at which the transition occurred.
    from_phase : str
        Mission phase active before the transition.
    to_phase : str
        Mission phase active after the transition.
    transition_name : str
        Name of the transition that triggered the phase change.
    dt_guidance : float
        Guidance update period active at the transition [s].
    dt_navigation : float
        Navigation update period active at the transition [s].
    dt_control : float
        Control update period active at the transition [s].
    dt_propagation : float
        Propagation time step active at the transition [s].
    dt_master : float
        Master simulation time step active at the transition [s].
    """
    time: float
    tick: int
    from_phase: str
    to_phase: str
    transition_name: str

    dt_guidance: float
    dt_navigation: float
    dt_control: float
    dt_propagation: float
    dt_master: float

class SimulationHistory:
    """
    Manage persistent simulation history data for multiple spacecraft.

    Simulation history is stored in memory using fixed-size chunks and
    periodically written to NPZ files. The history can optionally be
    converted to CSV files when the simulation is finalized.

    Parameters
    ----------
    chunk_size : int
        Number of simulation records stored in each history chunk.
    data_file_path : str
        Directory where the simulation history data will be stored.
    auto_convert_to_csv : bool
        If True, convert the recorded history to CSV files when finalized.
    csv_folder_path : str, optional
        Directory where CSV simulation data will be stored.
    cleanup_tmp : bool, optional
        If True and ``auto_convert_to_csv`` is True, delete the temporary
        chunk directory (``data_file_path``) after CSV export succeeds.
        Defaults to False.
    """
    def __init__(self,
                 chunk_size: int,
                 data_file_path: str,
                 auto_convert_to_csv:bool,
                 csv_folder_path: str = "sim_data",
                 cleanup_tmp: bool = False,
                 verbose: bool = False):        
        
        self.chunk_size = chunk_size                
        self.auto_convert_to_csv = auto_convert_to_csv
        self.csv_folder_path = csv_folder_path
        self.cleanup_tmp = cleanup_tmp
        self.verbose = verbose
        self.spacecraft_names = []  # List to hold the names of spacecrafts in the simulation
        
        self.unique_id = int(time.time() * 1000)  # Unique ID based on current time in milliseconds

        # Create Main directory
        main_path = os.path.join(data_file_path, f"simulation_{self.unique_id}")
        if not os.path.exists(main_path):
            os.makedirs(main_path)

        self.data_file_path = main_path

        # Create a dictionary to hold the history for each spacecraft
        spacecraft_histories = {}        

        self.spacecrafts_history = spacecraft_histories

    def add_spacecraft_history(self, spacecraft_name: str):
        """
        Initialize history storage for a spacecraft.

        Parameters
        ----------
        spacecraft_name : str
            Name of the spacecraft whose history will be recorded.

        Raises
        ------
        ValueError
            If history for the spacecraft already exists.
        """
        if spacecraft_name in self.spacecrafts_history:
            raise ValueError(f"Spacecraft '{spacecraft_name}' already exists in simulation history.")

        spacecraft_history = SpacecraftHistory(
            spacecraft_name=spacecraft_name,
            chunk_size=self.chunk_size,
            data_file_path=self.data_file_path
        )

        self.spacecrafts_history[spacecraft_name] = spacecraft_history
        self.spacecraft_names.append(spacecraft_name)

        if self.verbose:
            print(f"[INFO] Spacecraft '{spacecraft_name}' history initialized. Data will be saved in '{self.data_file_path}'.")
        
    def record_spacecraft(self, spacecraft_name: str, data: "SpacecraftData"):
        """
        Record the current spacecraft data in its simulation history.

        Parameters
        ----------
        spacecraft_name : str
            Name of the spacecraft whose data is being recorded.
        data : SpacecraftData
            Current spacecraft simulation data.

        Raises
        ------
        ValueError
            If the spacecraft does not have an initialized history.
        """
        if spacecraft_name in self.spacecrafts_history:
            self.spacecrafts_history[spacecraft_name].record(data)
        else:
            raise ValueError(f"Spacecraft '{spacecraft_name}' not found in simulation history.")

    def record_spacecraft_true_state(self, spacecraft_name: str, data: "SpacecraftData"):
        """
        Record only the true state of a spacecraft in its simulation history.

        Parameters
        ----------
        spacecraft_name : str
            Name of the spacecraft whose true state is being recorded.
        data : SpacecraftData
            Current spacecraft simulation data.

        Raises
        ------
        ValueError
            If the spacecraft does not have an initialized history.
        """
        if spacecraft_name in self.spacecrafts_history:
            self.spacecrafts_history[spacecraft_name].record_true_state(data)
        else:
            raise ValueError(f"Spacecraft '{spacecraft_name}' not found in simulation history.")

    def record_spacecraft_rest_of_data(self, spacecraft_name: str, data: "SpacecraftData"):
        """
        Record all data except the true state of a spacecraft in its simulation history.

        Parameters
        ----------
        spacecraft_name : str
            Name of the spacecraft whose data is being recorded.
        data : SpacecraftData
            Current spacecraft simulation data.

        Raises
        ------
        ValueError
            If the spacecraft does not have an initialized history.
        """
        if spacecraft_name in self.spacecrafts_history:
            self.spacecrafts_history[spacecraft_name].record_rest_of_data(data)
        else:
            raise ValueError(f"Spacecraft '{spacecraft_name}' not found in simulation history.")

    def record_event(self, spacecraft_name: str, event: TransitionEventInfo):
        """
        Record a mission phase transition event for a spacecraft.

        Parameters
        ----------
        spacecraft_name : str
            Name of the spacecraft associated with the event.
        event : TransitionEventInfo
            Mission phase transition information.

        Raises
        ------
        ValueError
            If the spacecraft does not have an initialized history.
        """
        if spacecraft_name in self.spacecrafts_history:
            self.spacecrafts_history[spacecraft_name].record_event(event)
        else:
            raise ValueError(f"Spacecraft '{spacecraft_name}' not found in simulation history.")

    def record_target(self, spacecraft_name: str, target_name: str):
        """
        Record a target spacecraft associated with a spacecraft history.

        Parameters
        ----------
        spacecraft_name : str
            Name of the spacecraft to which the target is assigned.
        target_name : str
            Name of the target spacecraft.

        Raises
        ------
        ValueError
            If the spacecraft does not have an initialized history.
        """
        if spacecraft_name in self.spacecrafts_history:
            self.spacecrafts_history[spacecraft_name].record_target(target_name)
        else:
            raise ValueError(f"Spacecraft '{spacecraft_name}' not found in simulation history.")

    def finalize(self):
        """
        Finalize and persist the simulation history.

        Remaining in-memory history chunks are written to disk, simulation
        metadata and mission transition events are saved as JSON files, and
        the history is optionally converted to CSV.

        Returns
        -------
        SimulationHistoryMetadata
            Metadata describing the finalized simulation history.
        """
        for spacecraft_history in self.spacecrafts_history.values():
            spacecraft_history.flush()
                                
        targets_dict = {}

        for spacecraft_name, spacecraft_history in self.spacecrafts_history.items():
            targets_dict[spacecraft_name] = spacecraft_history.targets

        metadata = SimulationHistoryMetadata(
            data_file_path=self.data_file_path,
            unique_id=self.unique_id,
            spacecraft_names=self.spacecraft_names,
            chunk_size= {name: history.chunk_size for name, history in self.spacecrafts_history.items()},
            chunk_count={name: history.chunk_index for name, history in self.spacecrafts_history.items()},
            targets_info=targets_dict
        )

        metadata_file_path = os.path.join(self.data_file_path, "simulation_history_metadata.json")
        with open(metadata_file_path, 'w') as f:
            json.dump(metadata.__dict__, f, indent=4)

        # Create transition events file
        for spacecraft_name, spacecraft_history in self.spacecrafts_history.items():
            events_file_path = os.path.join(self.data_file_path, f"{spacecraft_name}_transition_events.json")
            events_data = [event.__dict__ for event in spacecraft_history.events]
            with open(events_file_path, 'w') as f:
                json.dump(events_data, f, indent=4)

        if self.auto_convert_to_csv :
            metadata.csv_folder_path = self.csv_folder_path

            save_simulation_history_csv(metadata_file_path, self.csv_folder_path)

            # Save the metadata file in the CSV folder as well
            csv_metadata_file_path = os.path.join(self.csv_folder_path, f"simulation_{self.unique_id}", "simulation_history_metadata.json")
            os.makedirs(os.path.dirname(csv_metadata_file_path), exist_ok=True)
            with open(csv_metadata_file_path, 'w') as f:
                json.dump(metadata.__dict__, f, indent=4)

            # Save transition events files in the CSV folder as well
            for spacecraft_name, spacecraft_history in self.spacecrafts_history.items():

                events_file_path = os.path.join(
                    self.csv_folder_path,
                    f"simulation_{self.unique_id}",
                    f"{spacecraft_name}_transition_events.json"
                )

                os.makedirs(os.path.dirname(events_file_path), exist_ok=True)

                events_data = [event.__dict__ for event in spacecraft_history.events]

                with open(events_file_path, 'w') as f:
                    json.dump(events_data, f, indent=4)

            if self.cleanup_tmp and os.path.exists(self.data_file_path):
                shutil.rmtree(self.data_file_path)

        return metadata


class SpacecraftHistory:
    """
    Store time-history data for a single spacecraft.

    The history contains true, estimated, guidance, control, and exerted
    force and torque data. Records are accumulated in fixed-size chunks and
    written to NPZ files when a chunk is full.

    Parameters
    ----------
    spacecraft_name : str
        Name of the spacecraft.
    chunk_size : int
        Number of records stored in each history chunk.
    data_file_path : str
        Directory where history chunk files are stored.
    """
    def __init__(
        self,
        spacecraft_name: str,
        chunk_size: int,
        data_file_path: str,
    ):
        """
        Initialize the history storage for a spacecraft.

        Parameters
        ----------
        spacecraft_name : str
            Name of the spacecraft.
        chunk_size : int
            Number of records stored in each history chunk.
        data_file_path : str
            Directory where history chunk files are stored.
        """
        self.spacecraft_name = spacecraft_name
        self.targets = []  # List to hold the names of targets for this spacecraft

        self.chunk_size = chunk_size
        self.data_file_path = data_file_path

        self.chunk_index = 0
        self.index = 0
        self.static_rest = False
        self._static_rest_captured = False
        self._has_pending_true_state = False

        self._buf = _cpp.HistoryChunkBuffer(self.chunk_size)
        self._bind_buffer_views()

        # Events
        self.events = []  # List of TransitionEventInfo objects

    def set_static_rest(self, enabled: bool):
        """Enable or disable static rest-of-data recording for passive spacecraft."""
        enabled = bool(enabled)
        if self.static_rest and not enabled:
            if self._static_rest_captured and self.index > 1:
                self._buf.replicate_rest_from_row0(self.index)
            self._static_rest_captured = False
        self.static_rest = enabled

    def _bind_buffer_views(self):
        views = self._buf.views()
        self.t = views["t"]
        self.tick = views["tick"]

        # True state
        self.true_position = views["true_position"]
        self.true_velocity = views["true_velocity"]
        self.true_acceleration = views["true_acceleration"]
        self.true_attitude = views["true_attitude"]
        self.true_angular_velocity = views["true_angular_velocity"]
        self.true_angular_acceleration = views["true_angular_acceleration"]

        # Estimated data
        self.estimated_sc_position = views["estimated_sc_position"]
        self.estimated_sc_velocity = views["estimated_sc_velocity"]
        self.estimated_sc_acceleration = views["estimated_sc_acceleration"]
        self.estimated_sc_attitude = views["estimated_sc_attitude"]
        self.estimated_sc_angular_velocity = views["estimated_sc_angular_velocity"]
        self.estimated_sc_angular_acceleration = views["estimated_sc_angular_acceleration"]

        self.estimated_target_position = views["estimated_target_position"]
        self.estimated_target_velocity = views["estimated_target_velocity"]
        self.estimated_target_acceleration = views["estimated_target_acceleration"]
        self.estimated_target_attitude = views["estimated_target_attitude"]
        self.estimated_target_angular_velocity = views["estimated_target_angular_velocity"]
        self.estimated_target_angular_acceleration = views["estimated_target_angular_acceleration"]

        # Guidance data
        self.guidance_position = views["guidance_position"]
        self.guidance_velocity = views["guidance_velocity"]
        self.guidance_acceleration = views["guidance_acceleration"]
        self.guidance_attitude = views["guidance_attitude"]
        self.guidance_angular_velocity = views["guidance_angular_velocity"]
        self.guidance_angular_acceleration = views["guidance_angular_acceleration"]

        # Control output data
        self.control_force = views["control_force"]
        self.control_torque = views["control_torque"]

        # Exerted forces and torques
        self.current_force_exerted = views["current_force_exerted"]
        self.current_torque_exerted = views["current_torque_exerted"]

        # Frame column views (integer-encoded in C++ buffer)
        frame_ids = views["frame_ids"]
        self.true_state_translational_frame = _FrameColumnView(self._buf, 0, frame_ids[0])
        self.true_state_rotational_frame = _FrameColumnView(self._buf, 1, frame_ids[1])
        self.estimated_sc_translational_frame = _FrameColumnView(self._buf, 2, frame_ids[2])
        self.estimated_sc_rotational_frame = _FrameColumnView(self._buf, 3, frame_ids[3])
        self.estimated_target_translational_frame = _FrameColumnView(self._buf, 4, frame_ids[4])
        self.estimated_target_rotational_frame = _FrameColumnView(self._buf, 5, frame_ids[5])
        self.guidance_translational_frame = _FrameColumnView(self._buf, 6, frame_ids[6])
        self.guidance_rotational_frame = _FrameColumnView(self._buf, 7, frame_ids[7])
        self.control_frame = _FrameColumnView(self._buf, 8, frame_ids[8])
        self.exerted_data_frame = _FrameColumnView(self._buf, 9, frame_ids[9])

    def set_to_zero_all_arrays(self):
        self._buf.reset()
        self._static_rest_captured = False
        self._has_pending_true_state = False

    def record(self, data: SpacecraftData):
        """
        Record one spacecraft simulation state.

        The current true state, navigation estimates, guidance state, control
        output, exerted force and torque, simulation time, and simulation tick
        are stored in the current history chunk.

        Parameters
        ----------
        data : SpacecraftData
            Spacecraft simulation data to record.
        """
        idx = self.index
        self._buf.record_all(idx, data)
        self._has_pending_true_state = False
        idx += 1
        self.index = idx

        if idx >= self.chunk_size:
            self.flush()

    def record_true_state(self, data: SpacecraftData):
        self._buf.record_true_state(self.index, data)
        self._has_pending_true_state = True

    def record_rest_of_data(self, data: SpacecraftData):
        idx = self.index
        if self.static_rest:
            if not self._static_rest_captured:
                self._buf.record_rest_of_data(0, data)
                self._static_rest_captured = True
        else:
            self._buf.record_rest_of_data(idx, data)

        self._has_pending_true_state = False
        idx += 1
        self.index = idx

        if idx >= self.chunk_size:
            self.flush()

    def record_event(self, event: TransitionEventInfo):
        """
        Record a mission phase transition event.

        Parameters
        ----------
        event : TransitionEventInfo
            Transition event information to store.
        """
        self.events.append(event)

    def record_target(self, target_name: str):
        """
        Register a target spacecraft for this spacecraft history.

        Duplicate target names are ignored.

        Parameters
        ----------
        target_name : str
            Name of the target spacecraft.
        """
        if target_name not in self.targets:
            self.targets.append(target_name)

    def flush(self):
        """
        Write the current history chunk to an NPZ file.

        If the current chunk contains no records, no file is created.
        After a successful flush, the chunk index is incremented and the
        in-memory record index is reset.
        """
        #print(f"[DEBUG] Flushing history for spacecraft '{self.spacecraft_name}' to disk. Chunk index: {self.chunk_index}")

        if self.index == 0:
            return  # Nothing to flush

        if self.static_rest and self._static_rest_captured and self.index > 1:
            self._buf.replicate_rest_from_row0(self.index)

        filename = os.path.join(
           self.data_file_path,
             f"{self.spacecraft_name}_history_chunk_{self.chunk_index}.npz"
        )

        n = self.index
        np.savez(
            filename,

            # Time
            t=self.t[:n],
            tick=self.tick[:n],

            # True state
            true_position=self.true_position[:n],
            true_velocity=self.true_velocity[:n],
            true_acceleration=self.true_acceleration[:n],
            true_attitude=self.true_attitude[:n],
            true_angular_velocity=self.true_angular_velocity[:n],
            true_angular_acceleration=self.true_angular_acceleration[:n],
            true_translational_frame=self.true_state_translational_frame.to_shrunk_array(n),
            true_rotational_frame=self.true_state_rotational_frame.to_shrunk_array(n),

            # Estimated spacecraft state
            estimated_sc_position=self.estimated_sc_position[:n],
            estimated_sc_velocity=self.estimated_sc_velocity[:n],
            estimated_sc_acceleration=self.estimated_sc_acceleration[:n],
            estimated_sc_attitude=self.estimated_sc_attitude[:n],
            estimated_sc_angular_velocity=self.estimated_sc_angular_velocity[:n],
            estimated_sc_angular_acceleration=self.estimated_sc_angular_acceleration[:n],
            estimated_sc_translational_frame=self.estimated_sc_translational_frame.to_shrunk_array(n),
            estimated_sc_rotational_frame=self.estimated_sc_rotational_frame.to_shrunk_array(n),

            # Estimated target state
            estimated_target_position=self.estimated_target_position[:n],
            estimated_target_velocity=self.estimated_target_velocity[:n],
            estimated_target_acceleration=self.estimated_target_acceleration[:n],
            estimated_target_attitude=self.estimated_target_attitude[:n],
            estimated_target_angular_velocity=self.estimated_target_angular_velocity[:n],
            estimated_target_angular_acceleration=self.estimated_target_angular_acceleration[:n],
            estimated_target_translational_frame=self.estimated_target_translational_frame.to_shrunk_array(n),
            estimated_target_rotational_frame=self.estimated_target_rotational_frame.to_shrunk_array(n),

            # Guidance
            guidance_position=self.guidance_position[:n],
            guidance_velocity=self.guidance_velocity[:n],
            guidance_acceleration=self.guidance_acceleration[:n],
            guidance_attitude=self.guidance_attitude[:n],
            guidance_angular_velocity=self.guidance_angular_velocity[:n],
            guidance_angular_acceleration=self.guidance_angular_acceleration[:n],
            guidance_translational_frame=self.guidance_translational_frame.to_shrunk_array(n),
            guidance_rotational_frame=self.guidance_rotational_frame.to_shrunk_array(n),

            # Control
            control_force=self.control_force[:n],
            control_torque=self.control_torque[:n],
            control_frame=self.control_frame.to_shrunk_array(n),

            # Exerted
            current_force_exerted=self.current_force_exerted[:n],
            current_torque_exerted=self.current_torque_exerted[:n],
            exerted_data_frame=self.exerted_data_frame.to_shrunk_array(n)
        )

        self.chunk_index += 1
        self.index = 0
        self.set_to_zero_all_arrays()

        #print(f"[DEBUG] History for spacecraft '{self.spacecraft_name}' flushed to '{filename}'.")

def save_simulation_history_csv(
    metadata_file: str,
    main_directory: str = "sim_data",
):
    """
    Convert simulation history NPZ chunks into one CSV file per spacecraft.

    Each spacecraft's history chunks are processed sequentially, avoiding
    the need to load the complete simulation history into memory.

    Both numerical data and string data, such as reference frame names,
    are supported.

    Parameters
    ----------
    metadata_file : str
        Path to the simulation history metadata JSON file.
    main_directory : str, optional
        Directory where the CSV simulation directory will be created.
        Defaults to "sim_data".

    Returns
    -------
    str
        Path to the directory containing the generated CSV files.

    Raises
    ------
    FileNotFoundError
        If a history chunk referenced by the metadata file does not exist.
    """

    # ==========================================================================
    # Load metadata
    # ==========================================================================

    with open(
        metadata_file,
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    data_file_path = metadata["data_file_path"]
    unique_id = metadata["unique_id"]
    spacecraft_names = metadata["spacecraft_names"]
    chunk_count = metadata["chunk_count"]

    # ==========================================================================
    # Create output directory
    # ==========================================================================

    output_directory = os.path.join(
        main_directory,
        f"simulation_{unique_id}",
    )

    os.makedirs(
        output_directory,
        exist_ok=True,
    )

    # ==========================================================================
    # Variables to export
    # ==========================================================================

    variables = [
        "t",
        "tick",

        # True state
        "true_position",
        "true_velocity",
        "true_acceleration",
        "true_attitude",
        "true_angular_velocity",
        "true_angular_acceleration",
        "true_translational_frame",
        "true_rotational_frame",

        # Estimated spacecraft state
        "estimated_sc_position",
        "estimated_sc_velocity",
        "estimated_sc_acceleration",
        "estimated_sc_attitude",
        "estimated_sc_angular_velocity",
        "estimated_sc_angular_acceleration",
        "estimated_sc_translational_frame",
        "estimated_sc_rotational_frame",

        # Estimated target state
        "estimated_target_position",
        "estimated_target_velocity",
        "estimated_target_acceleration",
        "estimated_target_attitude",
        "estimated_target_angular_velocity",
        "estimated_target_angular_acceleration",
        "estimated_target_translational_frame",
        "estimated_target_rotational_frame",

        # Guidance
        "guidance_position",
        "guidance_velocity",
        "guidance_acceleration",
        "guidance_attitude",
        "guidance_angular_velocity",
        "guidance_angular_acceleration",
        "guidance_translational_frame",
        "guidance_rotational_frame",

        # Control
        "control_force",
        "control_torque",
        "control_frame",

        # Exerted forces and torques
        "current_force_exerted",
        "current_torque_exerted",
        "exerted_data_frame",
    ]

    # ==========================================================================
    # Process each spacecraft
    # ==========================================================================

    for spacecraft_name in spacecraft_names:

        output_file = os.path.join(
            output_directory,
            f"{spacecraft_name}.csv",
        )

        number_of_chunks = chunk_count[spacecraft_name]

        first_chunk = True

        # ======================================================================
        # Process history chunks
        # ======================================================================

        for chunk_index in range(number_of_chunks):

            chunk_file = os.path.join(
                data_file_path,
                f"{spacecraft_name}_history_chunk_{chunk_index}.npz",
            )

            if not os.path.exists(chunk_file):
                raise FileNotFoundError(
                    f"History chunk not found: '{chunk_file}'"
                )

            # ==================================================================
            # Load current chunk
            # ==================================================================

            with np.load(chunk_file) as chunk:

                arrays = []
                columns = []

                # ==============================================================
                # Extract variables and generate column names
                # ==============================================================

                for variable in variables:

                    if variable not in chunk:
                        continue

                    data = chunk[variable]

                    # ----------------------------------------------------------
                    # One-dimensional data
                    # ----------------------------------------------------------

                    if data.ndim == 1:

                        variable_columns = [variable]

                    # ----------------------------------------------------------
                    # Multidimensional data
                    # ----------------------------------------------------------

                    else:

                        data = data.reshape(
                            data.shape[0],
                            -1,
                        )

                        variable_columns = [
                            f"{variable}_{i}"
                            for i in range(data.shape[1])
                        ]

                    arrays.append(data)
                    columns.extend(variable_columns)

                # ==============================================================
                # Check that data exists
                # ==============================================================

                if not arrays:
                    continue

                # ==============================================================
                # Validate row counts
                # ==============================================================

                number_of_records = len(arrays[0])

                if any(len(array) != number_of_records for array in arrays):
                    raise ValueError(
                        f"Inconsistent record counts in chunk "
                        f"'{chunk_file}'."
                    )

                # ==============================================================
                # Write CSV (vectorized via pandas when available, csv fallback)
                # ==============================================================

                try:
                    import pandas as _pd
                except ImportError:
                    _pd = None

                if _pd is not None:
                    col_data = {}
                    col_idx = 0
                    for array in arrays:
                        if array.ndim == 1:
                            col_data[columns[col_idx]] = array
                            col_idx += 1
                        else:
                            for j in range(array.shape[1]):
                                col_data[columns[col_idx]] = array[:, j]
                                col_idx += 1
                    df = _pd.DataFrame(col_data, copy=False)
                    df.to_csv(
                        output_file,
                        mode="w" if first_chunk else "a",
                        header=first_chunk,
                        index=False,
                    )
                else:
                    with open(
                        output_file,
                        "a" if not first_chunk else "w",
                        newline="",
                        encoding="utf-8",
                    ) as file:

                        writer = csv.writer(file)

                        if first_chunk:
                            writer.writerow(columns)

                        for row_index in range(number_of_records):

                            row = []

                            for array in arrays:

                                values = array[row_index]

                                if np.ndim(values) == 0:
                                    row.append(values.item())
                                else:
                                    row.extend(values.tolist())

                            writer.writerow(row)

            first_chunk = False

    return output_directory