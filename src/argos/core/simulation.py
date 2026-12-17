# NOTAS DE IMPLEMENTACION:
# Se debe añadir una verificacion antes de correr la sim garantizando que se tengan spacecrafts
# Se debe añadir una verificacion o manejo de los propagadores en caso de ser None

import time
from collections import defaultdict

import numpy as np

from argos.core.spacecraft import Spacecraft
from argos.general.dataclasses import SimulationData
from argos.general.data_save import SimulationHistory

from typing import TYPE_CHECKING

from argos.sensors.sensor_base import SensorBase

if TYPE_CHECKING:
    from argos.environments.environment_base import EnvironmentBase
    from argos.actuators.actuators_base import ActuatorBase 
    from argos.core.mission_manager import MissionManager
    from argos.general.data_save import TransitionEventInfo
    from argos.faults.fault_base import FaultEvent

class Simulation:
    """
    Manage and execute a spacecraft simulation.

    Parameters
    ----------
    max_sim_time : float
        Maximum simulation time [s].
    environment : EnvironmentBase
        Environment model used during the simulation.
    history_chunk_size : int, optional
        Number of simulation history records stored in each chunk before
        being written to disk.
    history_data_file_path : str, optional
        Path used for temporary simulation history data.
    auto_save_csv : bool, optional
        If True, automatically convert simulation history data to CSV.
    csv_folder_path : str, optional
        Directory where CSV simulation data is stored. Defaults to
        ``"sim_data"``.
    cleanup_tmp : bool, optional
        If True and ``auto_save_csv`` is True, delete the temporary history
        chunk directory after CSV export completes. Defaults to False.
    verbose : bool, optional
        If True, print simulation status and spacecraft information.
    """

    def __init__(
        self,
        max_sim_time: float,
        environment: EnvironmentBase,
        history_chunk_size: int = 4096,
        history_data_file_path: str = "tmp",
        auto_save_csv: bool = True,
        csv_folder_path: str = None,
        cleanup_tmp: bool = False,
        verbose: bool = False,
    ):   

        simulation_data = SimulationData(
            max_sim_time=max_sim_time,
            spacecrafts=[],            
            )        

        self.simulation_data = simulation_data

        self.environment = environment
        self.history_chunk_size = history_chunk_size
        self.history_data_file_path = history_data_file_path
        self.auto_save_csv = auto_save_csv
        self.csv_folder_path = csv_folder_path
        self.cleanup_tmp = cleanup_tmp

        if self.csv_folder_path is None:
            self.csv_folder_path = "sim_data"

        self.verbose = verbose

        self.simulation_data.simulation_history = SimulationHistory(
                                                    chunk_size=self.history_chunk_size,
                                                    data_file_path=self.history_data_file_path,
                                                    auto_convert_to_csv=self.auto_save_csv,
                                                    csv_folder_path=self.csv_folder_path,
                                                    cleanup_tmp=self.cleanup_tmp,
                                                    verbose=self.verbose,
                                                )

    def show_info(self, detailed: bool = False):
        """
        Print a formatted summary of the simulation configuration and spacecraft.

        Parameters
        ----------
        detailed : bool, optional
            If True, also invoke ``show_spacecraft_all_info()`` for every
            registered spacecraft. Defaults to False.
        """
        print("=" * 70)
        print("SIMULATION INFORMATION")
        print("=" * 70)
        print(f"Duration (max_sim_time): {self.simulation_data.max_sim_time} s")
        print(f"Environment:             {type(self.environment).__name__}")
        print(f"History Directory:       {self.simulation_data.simulation_history.data_file_path}")
        print(f"History Chunk Size:      {self.history_chunk_size}")
        print(f"Auto Save CSV:           {self.auto_save_csv} (folder: {self.csv_folder_path})")
        print(f"Cleanup Tmp Chunks:      {self.cleanup_tmp}")
        print(f"Verbose:                 {self.verbose}")

        spacecrafts = self.simulation_data.spacecrafts
        print(f"\nRegistered Spacecraft ({len(spacecrafts)}):")
        if not spacecrafts:
            print("  (none)")
        else:
            for sc in spacecrafts:
                phase_name = (
                    sc.current_phase.name
                    if getattr(sc, "current_phase", None) is not None
                    else "None"
                )
                target = getattr(sc.spacecraft_data, "target_name", None) or "None"
                dt_master = getattr(sc.spacecraft_data, "current_master_dt", np.nan)
                dt_str = (
                    "N/A"
                    if dt_master is None or (isinstance(dt_master, (float, np.floating)) and np.isnan(dt_master))
                    else f"{float(dt_master):.6g} s"
                )
                backend = (
                    "C++ fused"
                    if hasattr(sc, "can_use_fused_cpp_gnc") and sc.can_use_fused_cpp_gnc()
                    else "Python / hybrid"
                )
                print(
                    f"  - {sc.name} | phase={phase_name} | target={target} "
                    f"| dt_master={dt_str} | backend={backend}"
                )

        print("=" * 70)

        if detailed:
            for sc in spacecrafts:
                sc.show_spacecraft_all_info()

    def add_spacecraft(self,
                       mass: float | None=None, # NOTE: Add the type of the mass               
                       initial_position: np.ndarray | None=None, # NOTE: Add the type of the initial position
                       initial_velocity: np.ndarray | None=None, # NOTE: Add the type of the initial
                       initial_attitude: np.ndarray | None=None, # NOTE: Add the type of the initial attitude
                       initial_angular_velocity: np.ndarray | None=None, # NOTE: Add the type of
                       inertia_tensor: np.ndarray | None=None,
                       actuators: list[ActuatorBase] | None=None, # NOTE: Add the type of the list
                       sensors: list[SensorBase] | None=None, # NOTE: Add the type of the list
                       mission_manager: MissionManager | None=None, # NOTE: Add the type of the mission manager
                       target_name: str | None=None, # NOTE: Add the type of the target name
                       name: str |None=None,
                       verbose=False):
        """
        Add a spacecraft to the simulation.

        Parameters
        ----------
        mass : float, optional
            Spacecraft mass [kg]. Defaults to 0.0.
        initial_position : ndarray, shape (3,), optional
            Initial spacecraft position [m]. Defaults to a zero vector.
        initial_velocity : ndarray, shape (3,), optional
            Initial spacecraft velocity [m/s]. Defaults to a zero vector.
        initial_attitude : ndarray, shape (4,), optional
            Initial spacecraft attitude represented as a quaternion.
            Defaults to [0, 0, 0, 1].
        initial_angular_velocity : ndarray, shape (3,), optional
            Initial spacecraft angular velocity [rad/s]. Defaults to a zero
            vector.
        inertia_tensor : ndarray, shape (3, 3), optional
            Spacecraft inertia tensor [kg·m²]. Defaults to the identity matrix.
        actuators : list of ActuatorBase, optional
            Actuators attached to the spacecraft.
        sensors : list of SensorBase, optional
            Sensors attached to the spacecraft.
        mission_manager : MissionManager, optional
            Mission manager associated with the spacecraft.
        target_name : str, optional
            Name of the spacecraft target, if applicable.
        name : str, optional
            Spacecraft identifier. If not provided, a name is generated
            automatically.
        verbose : bool, optional
            If True, print information about the spacecraft during creation.

        Returns
        -------
        None
            The spacecraft is added directly to the simulation.
        """
        

        if mass is None:
            if verbose: print("Mass not provided. Using default mass of 0 kg.")
            mass = 0.0  # Default mass

        if initial_position is None:
            if verbose: print("Initial position not provided. Using default position of [0, 0, 0].")
            initial_position = np.zeros(3)  # Default position

        if initial_velocity is None:
            if verbose: print("Initial velocity not provided. Using default velocity of [0, 0, 0].")
            initial_velocity = np.zeros(3)  # Default velocity

        if initial_attitude is None:
            if verbose: print("Initial attitude not provided. Using default quaternion of [0, 0, 0, 1].")
            initial_attitude = np.array([0, 0, 0, 1])  # Default quaternion

        if initial_angular_velocity is None:
            if verbose: print("Initial angular velocity not provided. Using default angular velocity of [0, 0, 0].")
            initial_angular_velocity = np.zeros(3)  # Default angular velocity

        if inertia_tensor is None:
            if verbose: print("Inertia tensor not provided. Using default inertia tensor of identity matrix.")
            inertia_tensor = np.eye(3)  # Default inertia tensor

        if mission_manager is None:
            if verbose: print("Mission manager not provided. Using default mission manager of None.")
            mission_manager = None  # Default mission manager

        if name is None:
            name = f"Spacecraft_{len(self.simulation_data.spacecrafts)+1}"        
        
        self.simulation_data.simulation_history.add_spacecraft_history(name)

        initial_state = np.concatenate((initial_position, initial_velocity, initial_attitude, initial_angular_velocity))

        spacecraft = Spacecraft(
            name=name,
            mass=mass,
            initial_state=initial_state,
            inertia_tensor=inertia_tensor,
            actuators=actuators,
            sensors=sensors,            
            mission_manager=mission_manager, 
            parent=self,
            verbose=verbose
        )

        self.simulation_data.spacecrafts.append(spacecraft)


        if target_name is not None:
            self.add_spacecraft_target(spacecraft_name=name, target_name=target_name)
            self.simulation_data.simulation_history.record_target(spacecraft_name=name, target_name=target_name)

        if self.verbose:
            print(f"Spacecraft '{name}' added to the simulation.")

    def add_spacecraft_target(self, spacecraft_name: str, target_name: str):
        """
        Assign a target spacecraft to a spacecraft in the simulation.

        Parameters
        ----------
        spacecraft_name : str
            Name of the spacecraft to which the target is assigned.
        target_name : str
            Name of the target spacecraft.
        """
        for spacecraft in self.simulation_data.spacecrafts:
            if spacecraft.name == spacecraft_name:
                spacecraft.change_target(target_name)
                self.simulation_data.simulation_history.record_target(spacecraft_name=spacecraft_name, target_name=target_name)
                if self.verbose:
                    print(f"Target '{target_name}' assigned to spacecraft '{spacecraft_name}'.")
                return

    def add_faults(self, spacecraft_name: str, fault_event: FaultEvent | list[FaultEvent]):
        """
        Add one or more fault events to a spacecraft's fault manager.

        Parameters
        ----------
        spacecraft_name : str
            Name of the spacecraft to which the fault events are added.
        fault_event : FaultEvent or list of FaultEvent
            Fault event or events to add.
        """
        for spacecraft in self.simulation_data.spacecrafts:
            if spacecraft.name == spacecraft_name:
                spacecraft.add_faults(fault_event)
                if self.verbose:
                    print(f"Fault event(s) added to spacecraft '{spacecraft_name}'.")
                return

        raise ValueError(f"Spacecraft '{spacecraft_name}' not found.")

    def _set_dt_master(self): # POSSIBLE BUG: dts must be with a minimum common multiple
        dts = []
        for spacecraft in self.simulation_data.spacecrafts:
            dt_nav, dt_guid, dt_control, dt_propagation = spacecraft.get_dts()
            if self.verbose:
                print(f"Spacecraft '{spacecraft.name}' dt_nav: {dt_nav}, dt_guid: {dt_guid}, dt_control: {dt_control}")
            if not np.isnan(dt_nav):
                dts.append(dt_nav)
            if not np.isnan(dt_guid):
                dts.append(dt_guid)
            if not np.isnan(dt_control):
                dts.append(dt_control)

            dts.append(dt_propagation)  # Add the spacecraft's propagation time step

        self.simulation_data.dt_master = min(dts)

    def record_transition(self, spacecraft_name: str, event_info: TransitionEventInfo):
        """
        Record a spacecraft mission transition in the simulation history.

        Parameters
        ----------
        spacecraft_name : str
            Name of the spacecraft associated with the transition.
        event_info : TransitionEventInfo
            Information describing the mission phase transition.
        """
        self.simulation_data.simulation_history.record_event(spacecraft_name, event_info)

    def _init_simulation(self):
        if self.verbose:
            print("Initializing simulation...")
        
        self._set_dt_master()        

        for spacecraft in self.simulation_data.spacecrafts:        
            # Record initial states of all spacecrafts in the simulation history
            spacecraft.init_sensors_parameters(self.simulation_data)

            # Register faults in injectors
            spacecraft.fault_manager.set_faults()

            sc_hist = self.simulation_data.simulation_history.spacecrafts_history.get(spacecraft.name)
            if sc_hist is not None and hasattr(sc_hist, "set_static_rest"):
                is_passive = not (
                    spacecraft.has_sensors
                    or spacecraft.has_actuators
                    or spacecraft.has_navigation_law
                    or spacecraft.has_guidance_law
                    or spacecraft.has_control_law
                )
                sc_hist.set_static_rest(is_passive)

        if self.verbose:
            print("Simulation initialized.")

    def simulate(self, profile: bool = True):
        """
        Execute the spacecraft simulation.

        Parameters
        ----------
        profile : bool, optional
            If True, measure execution time for each simulation module.

        Returns
        -------
        dict
            Metadata generated when the simulation history is finalized.
        """

        if not self.simulation_data.spacecrafts:
            raise ValueError(
                "No spacecrafts have been added to the simulation. "
                "Please add at least one spacecraft before running the simulation."
            )

        self._init_simulation()

        if self.verbose:
            print("Starting simulation...")

        # ---------------------------------------------------------
        # Profiling setup
        # ---------------------------------------------------------

        perf_counter = time.perf_counter
        total_start = perf_counter()

        # ---------------------------------------------------------
        # Simulation setup
        # ---------------------------------------------------------

        sim_data = self.simulation_data
        sim_history = sim_data.simulation_history
        env = self.environment
        sc_list = sim_data.spacecrafts

        for sc in sc_list:
            mm = getattr(sc, "mission_manager", None)
            phases = getattr(mm, "phases", None)
            if isinstance(phases, dict):
                phase_iter = phases.values()
            elif phases:
                phase_iter = phases
            else:
                phase_iter = ()
            for phase in phase_iter:
                t_model = getattr(phase, "translational_model", None)
                if t_model is not None and hasattr(t_model, "enable_profiling"):
                    t_model.enable_profiling = profile
                r_model = getattr(phase, "rotational_model", None)
                if r_model is not None and hasattr(r_model, "enable_profiling"):
                    r_model.enable_profiling = profile
            t_model = getattr(sc, "translational_model", None)
            if t_model is not None and hasattr(t_model, "enable_profiling"):
                t_model.enable_profiling = profile
            r_model = getattr(sc, "rotational_model", None)
            if r_model is not None and hasattr(r_model, "enable_profiling"):
                r_model.enable_profiling = profile

        sc_histories_map = getattr(sim_history, "spacecrafts_history", None)
        if not isinstance(sc_histories_map, dict):
            sc_histories_map = {}

        # Pre-bind per-spacecraft tuples: (idx, sc, name, sc_data, sc_hist)
        sc_entries = [
            (i, sc, sc.name, sc.spacecraft_data, sc_histories_map.get(sc.name))
            for i, sc in enumerate(sc_list)
        ]
        propagated = [True] * len(sc_entries)
        stepping = []
        EPS = 1e-9
        max_t = sim_data.max_sim_time

        if not profile:
            # -----------------------------------------------------
            # Fast unprofiled loop (zero timing/closure overhead)
            # -----------------------------------------------------
            while True:
                t_now = None
                for entry in sc_entries:
                    t_sc = entry[3].t
                    if t_sc < max_t:
                        if t_now is None or t_sc < t_now:
                            t_now = t_sc
                if t_now is None:
                    break

                t_lim = t_now + EPS
                stepping.clear()
                for entry in sc_entries:
                    if entry[3].t <= t_lim:
                        stepping.append(entry)

                # 1. Record true state snapshot before propagation
                for idx, sc, name, sc_data, sc_hist in stepping:
                    if propagated[idx]:
                        if sc_hist is not None:
                            sc_hist.record_true_state(sc_data)
                        else:
                            sim_history.record_spacecraft_true_state(name, sc_data)

                # 2. Mission manager
                for _, sc, _, _, _ in stepping:
                    mm = sc.mission_manager
                    if mm is not None and mm.transitions:
                        sc.update_mission_manager(sim_data)

                # 3. Fault manager
                for _, sc, _, _, _ in stepping:
                    fm = sc.fault_manager
                    if fm.fault_events:
                        fm.update(sim_data)

                # 4. Impulsive maneuvers
                for _, sc, _, sc_data, _ in stepping:
                    mm = sc.mission_manager
                    if mm is not None and mm.impulsive_maneuvers:
                        for m in mm.get_due_impulsive_maneuvers(sc_data.t):
                            sc.apply_impulsive_maneuver(m)

                # 5. Sensors -> navigation -> guidance -> control -> actuation
                gnc_sc = None
                gnc_count = 0
                for _, sc, _, _, _ in stepping:
                    if sc.has_sensors:
                        sc.update_sensors(sim_data)
                    if sc.has_navigation_law or sc.has_guidance_law or sc.has_control_law:
                        gnc_sc = sc
                        gnc_count += 1

                if gnc_count == 1 and gnc_sc.can_use_fused_cpp_gnc():
                    gnc_sc.step_gnc_cpp(sim_data, profile=False)
                elif gnc_count > 0:
                    for _, sc, _, _, _ in stepping:
                        if sc.has_navigation_law:
                            sc.update_navigation(sim_data)
                    for _, sc, _, _, _ in stepping:
                        if sc.has_guidance_law:
                            sc.update_guidance(sim_data)
                    for _, sc, _, _, _ in stepping:
                        if sc.has_control_law:
                            sc.update_control(sim_data)

                for _, sc, _, _, _ in stepping:
                    if sc.has_actuators:
                        sc.compute_actuation(sim_data)

                # 6. Record rest of data
                for idx, sc, name, sc_data, sc_hist in stepping:
                    if propagated[idx]:
                        if sc_hist is not None:
                            sc_hist.record_rest_of_data(sc_data)
                        else:
                            sim_history.record_spacecraft_rest_of_data(name, sc_data)

                # 7. Propagation
                for idx, sc, _, _, _ in stepping:
                    tr = sc.propagate_translational(sim_data, env) if sc.has_translational_model else False
                    ro = sc.propagate_rotational(sim_data, env) if sc.has_rotational_model else False
                    propagated[idx] = bool(tr or ro)

                # 8. Advance clocks
                for _, _, _, sc_data, _ in stepping:
                    sc_data.t += sc_data.current_master_dt
                    sc_data.tick += 1
        else:
            # -----------------------------------------------------
            # Profiled loop (direct per-module timing, no closures)
            # -----------------------------------------------------
            profile_data = defaultdict(lambda: {
                "total_time": 0.0,
                "calls": 0,
            })

            p_hist_true = profile_data["history_recording_true_state"]
            p_mm = profile_data["mission_manager"]
            p_fm = profile_data["fault_manager"]
            p_imp = profile_data["impulsive_maneuver"]
            p_sens = profile_data["sensors"]
            p_nav = profile_data["navigation"]
            p_guid = profile_data["guidance"]
            p_ctrl = profile_data["control"]
            p_act = profile_data["actuation"]
            p_hist_rest = profile_data["history_recording_rest_of_data"]
            p_trans = profile_data["translation_propagation"]
            p_rot = profile_data["rotation_propagation"]
            p_iter = profile_data["simulation_iteration"]

            while True:
                iteration_start = perf_counter()
                t_now = None
                for entry in sc_entries:
                    t_sc = entry[3].t
                    if t_sc < max_t:
                        if t_now is None or t_sc < t_now:
                            t_now = t_sc
                if t_now is None:
                    break

                t_lim = t_now + EPS
                stepping.clear()
                for entry in sc_entries:
                    if entry[3].t <= t_lim:
                        stepping.append(entry)

                # 1. Record true state
                for idx, sc, name, sc_data, sc_hist in stepping:
                    if propagated[idx]:
                        t0 = perf_counter()
                        if sc_hist is not None:
                            sc_hist.record_true_state(sc_data)
                        else:
                            sim_history.record_spacecraft_true_state(name, sc_data)
                        p_hist_true["total_time"] += perf_counter() - t0
                        p_hist_true["calls"] += 1

                # 2. Mission manager
                for _, sc, _, _, _ in stepping:
                    mm = sc.mission_manager
                    if mm is not None and mm.transitions:
                        t0 = perf_counter()
                        sc.update_mission_manager(sim_data)
                        p_mm["total_time"] += perf_counter() - t0
                        p_mm["calls"] += 1

                # 3. Fault manager
                for _, sc, _, _, _ in stepping:
                    fm = sc.fault_manager
                    if fm.fault_events:
                        t0 = perf_counter()
                        fm.update(sim_data)
                        p_fm["total_time"] += perf_counter() - t0
                        p_fm["calls"] += 1

                # 4. Impulsive maneuvers
                for _, sc, _, sc_data, _ in stepping:
                    mm = sc.mission_manager
                    if mm is not None and mm.impulsive_maneuvers:
                        for m in mm.get_due_impulsive_maneuvers(sc_data.t):
                            t0 = perf_counter()
                            sc.apply_impulsive_maneuver(m)
                            p_imp["total_time"] += perf_counter() - t0
                            p_imp["calls"] += 1

                # 5. Sensors -> navigation -> guidance -> control -> actuation
                gnc_sc = None
                gnc_count = 0
                for _, sc, _, _, _ in stepping:
                    if sc.has_sensors:
                        t0 = perf_counter()
                        sc.update_sensors(sim_data)
                        p_sens["total_time"] += perf_counter() - t0
                        p_sens["calls"] += 1
                    if sc.has_navigation_law or sc.has_guidance_law or sc.has_control_law:
                        gnc_sc = sc
                        gnc_count += 1

                if gnc_count == 1 and gnc_sc.can_use_fused_cpp_gnc():
                    timing = gnc_sc.step_gnc_cpp(sim_data, profile=True)
                    if timing is not None:
                        if timing.ran_nav:
                            p_nav["total_time"] += timing.nav_seconds
                            p_nav["calls"] += 1
                        if timing.ran_guid:
                            p_guid["total_time"] += timing.guid_seconds
                            p_guid["calls"] += 1
                        if timing.ran_ctrl:
                            p_ctrl["total_time"] += timing.ctrl_seconds
                            p_ctrl["calls"] += 1
                elif gnc_count > 0:
                    for _, sc, _, _, _ in stepping:
                        if sc.has_navigation_law:
                            t0 = perf_counter()
                            sc.update_navigation(sim_data)
                            p_nav["total_time"] += perf_counter() - t0
                            p_nav["calls"] += 1
                    for _, sc, _, _, _ in stepping:
                        if sc.has_guidance_law:
                            t0 = perf_counter()
                            sc.update_guidance(sim_data)
                            p_guid["total_time"] += perf_counter() - t0
                            p_guid["calls"] += 1
                    for _, sc, _, _, _ in stepping:
                        if sc.has_control_law:
                            t0 = perf_counter()
                            sc.update_control(sim_data)
                            p_ctrl["total_time"] += perf_counter() - t0
                            p_ctrl["calls"] += 1

                for _, sc, _, _, _ in stepping:
                    if sc.has_actuators:
                        t0 = perf_counter()
                        sc.compute_actuation(sim_data)
                        p_act["total_time"] += perf_counter() - t0
                        p_act["calls"] += 1

                # 6. Record rest of data
                for idx, sc, name, sc_data, sc_hist in stepping:
                    if propagated[idx]:
                        t0 = perf_counter()
                        if sc_hist is not None:
                            sc_hist.record_rest_of_data(sc_data)
                        else:
                            sim_history.record_spacecraft_rest_of_data(name, sc_data)
                        p_hist_rest["total_time"] += perf_counter() - t0
                        p_hist_rest["calls"] += 1

                # 7. Propagation
                for idx, sc, _, _, _ in stepping:
                    if sc.has_translational_model:
                        t0 = perf_counter()
                        tr = sc.propagate_translational(sim_data, env)
                        p_trans["total_time"] += perf_counter() - t0
                        p_trans["calls"] += 1
                    else:
                        tr = False
                    if sc.has_rotational_model:
                        t0 = perf_counter()
                        ro = sc.propagate_rotational(sim_data, env)
                        p_rot["total_time"] += perf_counter() - t0
                        p_rot["calls"] += 1
                    else:
                        ro = False
                    propagated[idx] = bool(tr or ro)

                # 8. Advance clocks
                for _, _, _, sc_data, _ in stepping:
                    sc_data.t += sc_data.current_master_dt
                    sc_data.tick += 1

                p_iter["total_time"] += perf_counter() - iteration_start
                p_iter["calls"] += 1

        # ---------------------------------------------------------
        # Finalization
        # ---------------------------------------------------------

        simulation_time = perf_counter() - total_start
        self.last_simulation_time = simulation_time

        if self.verbose:
            print("Simulation completed.")

        metadata = self.simulation_data.simulation_history.finalize()

        # ---------------------------------------------------------
        # Profiling report
        # ---------------------------------------------------------

        if profile:
            print("\n" + "=" * 70)
            print("SIMULATION PERFORMANCE PROFILE")
            print("=" * 70)

            print(f"\nWall-clock simulation time: {simulation_time:.6f} s")
            print(
                f"Simulated time: "
                f"{self.simulation_data.max_sim_time:.6f} s"
            )

            speed_ratio = (
                self.simulation_data.max_sim_time /
                simulation_time
            )

            print(
                f"Simulation speed: "
                f"{speed_ratio:.3f}x real-time"
            )

            print("\nModule timing:")
            print("-" * 70)

            print(
                f"{'Module':<30}"
                f"{'Calls':>12}"
                f"{'Total [s]':>15}"
                f"{'Avg [ms]':>15}"
                f"{'% total':>12}"
            )

            print("-" * 70)

            # Do not use simulation_iteration for the module table
            module_items = [
                (name, data)
                for name, data in profile_data.items()
                if name != "simulation_iteration"
            ]

            # Sort by total execution time
            module_items.sort(
                key=lambda item: item[1]["total_time"],
                reverse=True
            )

            for name, data in module_items:

                total_time = data["total_time"]
                calls = data["calls"]

                avg_time = (
                    total_time / calls
                    if calls > 0
                    else 0.0
                )

                percentage = (
                    100.0 * total_time / simulation_time
                    if simulation_time > 0
                    else 0.0
                )

                print(
                    f"{name:<30}"
                    f"{calls:>12,}"
                    f"{total_time:>15.6f}"
                    f"{avg_time * 1000:>15.6f}"
                    f"{percentage:>11.2f}%"
                )

            print("-" * 70)

            # -----------------------------------------------------
            # Profiling consistency check
            # -----------------------------------------------------

            measured_module_time = sum(
                data["total_time"]
                for name, data in module_items
            )

            print(
                f"\nMeasured module time: "
                f"{measured_module_time:.6f} s"
            )

            print(
                f"Unaccounted time: "
                f"{simulation_time - measured_module_time:.6f} s"
            )

            print("=" * 70)


            for sc in self.simulation_data.spacecrafts:
                if sc.mission_manager.current_phase.translational_model is not None:
                    sc.mission_manager.current_phase.translational_model.print_profile()
                if sc.mission_manager.current_phase.rotational_model is not None:
                    sc.mission_manager.current_phase.rotational_model.print_profile()

        return metadata
    