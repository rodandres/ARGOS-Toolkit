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
    from argos.enviroments.environment_base import EnvironmentBase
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

        self.simulation_data.simulation_history = SimulationHistory(
                                                    chunk_size=self.history_chunk_size,
                                                    data_file_path=self.history_data_file_path,
                                                    auto_convert_to_csv=self.auto_save_csv,
                                                    csv_folder_path=self.csv_folder_path,
                                                    cleanup_tmp=self.cleanup_tmp,
                                                )        

        self.verbose = verbose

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

        profile_data = defaultdict(lambda: {
            "total_time": 0.0,
            "calls": 0,
        })

        total_start = time.perf_counter()

        # ---------------------------------------------------------
        # Helper for timing individual modules
        # ---------------------------------------------------------

        def timed_call(name, function, *args):
            """
            Execute a function and record its execution time.
            """

            if profile:
                start = time.perf_counter()

                result = function(*args)

                elapsed = time.perf_counter() - start

                profile_data[name]["total_time"] += elapsed
                profile_data[name]["calls"] += 1

                return result

            return function(*args)

        # ---------------------------------------------------------
        # Simulation
        # ---------------------------------------------------------

        sc_list = self.simulation_data.spacecrafts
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

        propagated = {sc.name: True for sc in sc_list}
        EPS = 1e-9
        max_t = self.simulation_data.max_sim_time

        while True:
            if profile:
                iteration_start = time.perf_counter()
            active = [sc for sc in sc_list if sc.spacecraft_data.t < max_t]
            if not active:
                break

            t_now = min(sc.spacecraft_data.t for sc in active)
            # solo avanzan las naves que están en el instante global
            stepping = [sc for sc in active if sc.spacecraft_data.t <= t_now + EPS]

            # 3. Historial Only True State: snapshot coherente ANTES de propagar            
            for sc in stepping:
                if propagated[sc.name]:
                    # NOTE print("--- ENTERED TO STEP 3: RECORDING TRUE STATE ---")
                    # NOTE print(f"From sim file, before recording true state for sc {sc.name} t is: {sc.spacecraft_data.t}")
                    timed_call("history_recording_true_state",
                            self.simulation_data.simulation_history.record_spacecraft_true_state,
                            sc.name, sc.spacecraft_data)
                    
            # 1. Mission manager (puede modificar dts de otras naves)
            for sc in stepping:         
                # NOTE print(f"Entered to mission manager update for sc: {sc.name}")       
                timed_call("mission_manager", sc.update_mission_manager, self.simulation_data)

            for sc in stepping:
                # Update Fault Manager for each spacecraft
                # NOTE print(f"Entered to fault manager update for sc: {sc.name}")
                timed_call("fault_manager", sc.fault_manager.update, self.simulation_data)

            # 2. Maniobras impulsivas
            for sc in stepping:
                # NOTE print(f"Entered to impulsivas update for sc: {sc.name}")       
                for m in sc.mission_manager.get_due_impulsive_maneuvers(sc.spacecraft_data.t):
                    timed_call("impulsive_maneuver", sc.apply_impulsive_maneuver, m)


            # 4. Sensores -> navegación -> guidance -> control -> actuación
            for sc in stepping:
                # NOTE print(f"Entered to sensors update for sc: {sc.name}")       
                timed_call("sensors", sc.update_sensors, self.simulation_data)

            if len(stepping) == 1 and stepping[0].can_use_fused_cpp_gnc():
                sc = stepping[0]
                timing = sc.step_gnc_cpp(self.simulation_data, profile=profile)
                if profile and timing is not None:
                    if timing.ran_nav:
                        profile_data["navigation"]["total_time"] += timing.nav_seconds
                        profile_data["navigation"]["calls"] += 1
                    if timing.ran_guid:
                        profile_data["guidance"]["total_time"] += timing.guid_seconds
                        profile_data["guidance"]["calls"] += 1
                    if timing.ran_ctrl:
                        profile_data["control"]["total_time"] += timing.ctrl_seconds
                        profile_data["control"]["calls"] += 1
            else:
                for sc in stepping:
                    # NOTE print(f"Entered to navigation update for sc: {sc.name}")       
                    timed_call("navigation", sc.update_navigation, self.simulation_data)
                for sc in stepping:
                    # NOTE print(f"Entered to guidance update for sc: {sc.name}")       
                    timed_call("guidance", sc.update_guidance, self.simulation_data)
                for sc in stepping:
                    # NOTE print(f"Entered to control update for sc: {sc.name}")       
                    timed_call("control", sc.update_control, self.simulation_data)

            for sc in stepping:
                # NOTE print(f"Entered to actuation update for sc: {sc.name}")       
                timed_call("actuation", sc.compute_actuation, self.simulation_data)

            # 5. Historial Only True State: snapshot coherente ANTES de propagar
            for sc in stepping:
                if propagated[sc.name]:
                    # NOTE print("?? Entered to Step 5 - REcord rest data ??")
                    timed_call("history_recording_rest_of_data",
                            self.simulation_data.simulation_history.record_spacecraft_rest_of_data,
                            sc.name, sc.spacecraft_data)                

            # 6. Propagación
            for sc in stepping:
                tr = timed_call("translation_propagation", sc.propagate_translational,
                                self.simulation_data, self.environment)
                ro = timed_call("rotation_propagation", sc.propagate_rotational,
                                self.simulation_data, self.environment)
                propagated[sc.name] = bool(tr or ro)

            # 7. Avance de reloj (al final, para todas)
            for sc in stepping:
                sc.spacecraft_data.t += sc.spacecraft_data.current_master_dt
                # NOTE print("&& Entered To Step 7. adding dt and end of iteration &&")
                # NOTE print(f"From sim file, t for sc {sc.name} is t={sc.spacecraft_data.t}")
                sc.spacecraft_data.tick += 1        

            # -----------------------------------------------------
            # Loop overhead
            # -----------------------------------------------------

            if profile:
                iteration_elapsed = time.perf_counter() - iteration_start

                profile_data["simulation_iteration"]["total_time"] += (
                    iteration_elapsed
                )

                profile_data["simulation_iteration"]["calls"] += 1

        # ---------------------------------------------------------
        # Finalization
        # ---------------------------------------------------------

        simulation_time = time.perf_counter() - total_start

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
    