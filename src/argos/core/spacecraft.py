from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np

from argos import _cpp
from argos.actuators.actuators_base import ActuatorBase
from argos.actuators.RCS import RCSThruster
from argos.core.mission_manager import MissionManager
from argos.cpp.wrappers import cpp_guid_to_python, cpp_nav_to_python
from argos.faults.actuator_faults.rcs_faults import (
    RCSThrusterCompleteLoss,
    RCSThrusterPartialLoss,
    RCSThrusterStuck,
)
from argos.faults.fault_manager import FaultManager
from argos.frames.frames import BODY_frame, NONE_frame
from argos.frames.frames_base import Frame
from argos.frames.transform_manager import TransformsManager
from argos.general.data_save import TransitionEventInfo
from argos.general.dataclasses import ActuatorOutput, ControlOutput, SpacecraftData
from argos.general_tools import get_state_at
from argos.math import euler_from_quaternion, quaternion_to_DCM
from argos.sensors.generic_sensor import AbsoluteSensor
from argos.sensors.sensor_base import SensorBase

if TYPE_CHECKING:
    from argos.core.simulation import Simulation
    from argos.faults.fault_base import FaultEvent
    from argos.general.dataclasses import MissionPhase
    from argos.maneuvers.impulsive_maneuver import ImpulsiveManeuver


class Spacecraft:
    """
    Represent a spacecraft within an ARGOS simulation.

    Parameters
    ----------
    name : str
        Spacecraft identifier.
    mass : float
        Spacecraft mass [kg].
    initial_state : ndarray, shape (13,)
        Initial spacecraft state vector. The state is ordered as
        position [m], velocity [m/s], attitude quaternion, and angular
        velocity [rad/s].
    inertia_tensor : ndarray, shape (3, 3)
        Spacecraft inertia tensor [kg·m²].
    actuators : list of ActuatorBase, optional
        Actuators attached to the spacecraft.
    sensors : list of SensorBase, optional
        Sensors attached to the spacecraft.
    mission_manager : MissionManager, optional
        Mission manager defining the spacecraft mission phases and
        transitions.
    parent : Simulation, optional
        Simulation instance containing the spacecraft.
    verbose : bool, optional
        If True, print spacecraft information during initialization.
    """

    def __init__(
        self,
        name: str,
        mass: float,
        initial_state: np.ndarray,
        inertia_tensor: np.ndarray,
        actuators: list[ActuatorBase] | None = None,
        sensors: list[SensorBase] | None = None,
        mission_manager: MissionManager | None = None,
        parent: Simulation | None = None,
        verbose: bool = False,
    ):

        # --- ATRIBUTES DECLARATION ---
        self.name = name
        self.mass = mass
        self.inertia_tensor = inertia_tensor
        self.inertia_tensor_inv = np.linalg.inv(inertia_tensor)

        self.spacecraft_data = SpacecraftData()

        self.sensors = sensors
        self.actuators = actuators

        self.mission_manager = mission_manager
        self.parent = parent

        self.spacecraft_data.target_name = None  # Name of the target spacecraft, if any

        self.rotational_model = None
        self.translational_model = None

        self.current_phase = None
        self.current_guidance_law = None
        self.current_navigation_law = None
        self.current_control_law = None
        self.current_allocator = None

        self.current_navigation_dt = np.nan
        self.current_guidance_dt = np.nan
        self.current_control_dt = np.nan

        self.has_sensors = False
        self.has_actuators = False
        self.has_mission_manager = False
        self.has_navigation_law = False
        self.has_guidance_law = False
        self.has_control_law = False
        self.has_translational_model = False
        self.has_rotational_model = False

        self.transforms_manager = TransformsManager()

        self._gnc_pipeline = _cpp.GncPipeline()
        self._cpp_nav = None
        self._cpp_guid = None
        self._cpp_ctrl = None
        self._cpp_alloc = None
        self._cpp_nav_synced = False
        self._cpp_guid_synced = False
        self._non_rcs_actuator_indices = []
        self._rcs_bank = None
        self._abs_sensor_bank = None
        self._abs_sensor_entries = []
        self._python_sensors = []
        self._sensors_ref = None
        self._sensors_len = -1
        self._cached_target_name = None
        self._cached_target_sc = None

        self._check_initialization()
        self._build_actuation_backend()
        self._build_sensor_backend()
        self._init_state_variables(initial_state)
        self._set_sensors_names()
        self._set_actuators_names()
        self._sync_gnc_pipeline_actuators()
        self._set_sensors_frames()
        self._update_propagator_transforms()

        self.fault_manager = FaultManager(self)

        self.verbose = verbose

        if self.verbose:
            print("=" * 10 + " Spacecraft created successfully. " + "=" * 10)
            self.show_spacecraft_basic_info()
            self.show_spacecraft_gnc_info()
            self.show_spacecraft_state_info()
            print("=" * 10 + " End of spacecraft information. " + "=" * 10)

    def _check_initialization(self):

        if (
            isinstance(self.sensors, list)
            and len(self.sensors) > 0
            and all(isinstance(sensor, SensorBase) for sensor in self.sensors)
        ):
            self.has_sensors = True

        if (
            isinstance(self.actuators, list)
            and len(self.actuators) > 0
            and all(isinstance(actuator, ActuatorBase) for actuator in self.actuators)
        ):
            self.has_actuators = True

        if isinstance(self.mission_manager, MissionManager):
            self.has_mission_manager = True

        if self.has_mission_manager:
            self._check_and_update_phase_info(self.mission_manager.current_phase)

    def _check_and_update_phase_info(self, phase: MissionPhase, update_info: dict | None = None):
        self.current_phase = phase

        if phase.guidance is None:
            self.has_guidance_law = False
            self.current_guidance_law = None
            self.current_guidance_dt = np.nan
        else:
            self.has_guidance_law = True
            self.current_guidance_law = phase.guidance
            self.current_guidance_dt = phase.dt_guid

        if phase.navigation is None:
            self.has_navigation_law = False
            self.current_navigation_law = None
            self.current_navigation_dt = np.nan
        else:
            self.has_navigation_law = True
            self.current_navigation_law = phase.navigation
            self.current_navigation_dt = phase.dt_nav

        if phase.controller is None:
            self.has_control_law = False
            self.current_control_law = None
            self.current_allocator = None
            self.current_control_dt = np.nan
        else:
            self.has_control_law = True
            self.current_control_law = phase.controller
            self.current_allocator = phase.allocator
            self.current_control_dt = phase.dt_control

            self.current_allocator.set_actuators(self.actuators)

        if phase.translational_model is None:
            self.has_translational_model = False
            self.translational_model = None
        else:
            self.has_translational_model = True
            self.translational_model = phase.translational_model

        if phase.rotational_model is None:
            self.has_rotational_model = False
            self.rotational_model = None
        else:
            self.has_rotational_model = True
            self.rotational_model = phase.rotational_model

        self._update_true_state_frames()
        self._update_propagator_transforms()
        self._sync_gnc_pipeline()

        if self.parent is not None:
            sim_hist = getattr(
                getattr(self.parent, "simulation_data", None), "simulation_history", None
            )
            if sim_hist is not None:
                sc_hist = getattr(sim_hist, "spacecrafts_history", {}).get(self.name)
                if sc_hist is not None and hasattr(sc_hist, "set_static_rest"):
                    is_passive = not (
                        self.has_sensors
                        or self.has_actuators
                        or self.has_navigation_law
                        or self.has_guidance_law
                        or self.has_control_law
                    )
                    sc_hist.set_static_rest(is_passive)

        self.spacecraft_data.current_propagation_dt = phase.dt_propagation

        self.spacecraft_data.current_master_dt = self.get_min_dt()

        if update_info is None:
            update_info = {}
            update_info["from_phase"] = "Initial State"
            update_info["to_phase"] = self.current_phase.name
            update_info["via"] = "Initial Setup"

        event_info = TransitionEventInfo(
            time=self.spacecraft_data.t,
            tick=self.spacecraft_data.tick,
            from_phase=update_info["from_phase"],
            to_phase=update_info["to_phase"],
            transition_name=update_info["via"],
            dt_navigation=self.current_navigation_dt,
            dt_guidance=self.current_guidance_dt,
            dt_control=self.current_control_dt,
            dt_propagation=self.spacecraft_data.current_propagation_dt,
            dt_master=self.spacecraft_data.current_master_dt,
        )

        self.parent.record_transition(self.name, event_info)

    def _update_true_state_frames(self):
        """
        Update the reference frames associated with the true spacecraft state.

        The translational frame is obtained from the active translational
        propagator.

        If both translational and rotational propagation are active, both
        states use the same reference frame.

        If only rotational propagation is active, its frame is obtained
        from the rotational propagator.

        If neither propagator is active, both frames are set to None and
        a warning is issued.
        """

        state = self.spacecraft_data.true_state

        # ================================================================
        # Neither propagator is active
        # ================================================================
        if not self.has_translational_model and not self.has_rotational_model:
            state.translational_frame = None
            state.rotational_frame = None

            warnings.warn(
                "Neither translational nor rotational propagation is active. "
                "The reference frames of the true state cannot be determined.",
                UserWarning,
                stacklevel=2,
            )

            return

        # Translational frame
        if self.has_translational_model:
            frame = self.translational_model.propagation_frame

            if frame is None:
                raise ValueError(
                    "The active translational propagator does not define its propagation frame."
                )

            state.translational_frame = frame

        else:
            state.translational_frame = NONE_frame

        # Rotational frame
        if not self.has_rotational_model:
            state.rotational_frame = NONE_frame

        elif self.has_translational_model:
            # Both propagators must use the same reference frame.
            state.rotational_frame = state.translational_frame
            self.rotational_model.propagation_frame = state.translational_frame

        else:
            # Rotational propagation without translational propagation.
            frame = self.rotational_model.propagation_frame

            if frame is None or frame is NONE_frame:
                raise ValueError(
                    "The active rotational propagator does not define its propagation frame."
                )

            state.rotational_frame = frame

        # TO BE DELETED LATER:
        self.spacecraft_data.perturbation_data.frame = state.rotational_frame

    def _init_state_variables(self, initial_state: np.ndarray):
        self.spacecraft_data.true_state.position = np.array(
            initial_state[0:3], dtype=np.float64, copy=True
        )
        self.spacecraft_data.true_state.velocity = np.array(
            initial_state[3:6], dtype=np.float64, copy=True
        )
        self.spacecraft_data.true_state.attitude = np.array(
            initial_state[6:10], dtype=np.float64, copy=True
        )
        self.spacecraft_data.true_state.angular_velocity = np.array(
            initial_state[10:], dtype=np.float64, copy=True
        )

    def _set_sensors_names(self):
        if not self.has_sensors:
            return

        sensors_count = 0

        for sensor in self.sensors:
            if sensor.name is None:
                sensor.name = f"Sensor_{sensors_count}"
                sensors_count += 1

    def _set_actuators_names(self):
        if not self.has_actuators:
            return

        actuators_count = 0
        for actuator in self.actuators:
            if actuator.name is None:
                actuator.name = f"Actuator_{actuators_count}"
                actuators_count += 1

    def _set_sensors_frames(self):
        if not self.has_sensors:
            return

        for sensor in self.sensors:
            if sensor.frame is None:
                sensor.frame = Frame(
                    name=sensor.name + "_frame",
                    inertial=False,
                    origin="Sensor position in body frame",
                )
                rotation_matrix = quaternion_to_DCM(sensor.rotation_quat)

                self.transforms_manager.register_static(
                    source_frame=sensor.frame,
                    target_frame=BODY_frame,
                    matrix=rotation_matrix,
                    translation=sensor.position,
                )

    def _update_propagator_transforms(self):
        def get_quaternion_propagator_from_body():
            return quaternion_to_DCM(self.spacecraft_data.true_state.attitude)

        # Register current propagator to body - translational
        translation_frame = None
        if (
            self.has_translational_model
            and self.current_phase.translational_model.propagation_frame is not NONE_frame
        ):
            translation_frame = self.spacecraft_data.true_state.translational_frame
            self.transforms_manager.register_dynamic(
                source_frame=translation_frame,
                target_frame=BODY_frame,
                provider=get_quaternion_propagator_from_body,
                validate=False,
            )

        # Register current propagator to body - rotational
        if (
            self.has_rotational_model
            and self.current_phase.rotational_model.propagation_frame is not NONE_frame
        ):
            rotational_frame = self.spacecraft_data.true_state.rotational_frame

            if translation_frame != rotational_frame:
                self.transforms_manager.register_dynamic(
                    source_frame=rotational_frame,
                    target_frame=BODY_frame,
                    provider=get_quaternion_propagator_from_body,
                    validate=False,
                )

    def update_sensor_name(self, current_name: str, new_name: str):
        """
        Update the name of a sensor in the spacecraft's sensor list.

        Parameters:
        actual_name (str): The current name of the sensor to be updated.
        new_name (str): The new name to assign to the sensor.
        """
        name_changed = False
        for sensor in self.sensors:
            if sensor.name == current_name:
                sensor.name = new_name
                name_changed = True
                print(f"Sensor name changed from '{current_name}' to '{new_name}'.")
                break

        if not name_changed:
            print(f"No sensor found with the name '{current_name}'. Name change not applied.")

    def update_actuator_name(self, current_name: str, new_name: str):
        name_changed = False
        for actuator in self.actuators:
            if actuator.name == current_name:
                actuator.name = new_name
                name_changed = True
                print(f"Actuator name changed from '{current_name}' to '{new_name}'.")
                break

        if not name_changed:
            print(f"No actuator found with the name '{current_name}'. Name change not applied.")
        else:
            self._sync_gnc_pipeline_actuators()

    def add_faults(self, fault_event: FaultEvent | list[FaultEvent]):
        """
        Add one or more fault events to the spacecraft's fault manager.

        Parameters
        ----------
        fault_event : FaultEvent or list of FaultEvent
            Fault event or events to add.
        """
        self.fault_manager.add_fault_events(fault_event)

    def get_dts(self):
        return (
            self.current_navigation_dt,
            self.current_guidance_dt,
            self.current_control_dt,
            self.spacecraft_data.current_propagation_dt,
        )

    def get_min_dt(self):

        dts = [
            dt
            for dt in [
                self.current_navigation_dt,
                self.current_guidance_dt,
                self.current_control_dt,
                self.spacecraft_data.current_propagation_dt,
            ]
            if dt is not None and not np.isnan(dt)
        ]

        if self.has_sensors:
            for sensor in self.sensors:
                if sensor.sample_rate_sec is not None:
                    dts.append(sensor.sample_rate_sec)

        return min(dts) if dts else None

    def apply_impulsive_maneuver(self, maneuver: ImpulsiveManeuver) -> None:
        """Apply an impulsive velocity change to the spacecraft."""

        if maneuver.executed:
            raise ValueError("This maneuver has already been executed.")

        true_state = self.spacecraft_data.true_state

        if self.verbose:
            print(
                f"Impulsive maneuver '{maneuver.name}' applied at time {self.spacecraft_data.t:.2f}s."
            )
            print(f"Delta-v: {maneuver.delta_v}")
            print(f"Previous velocity: {true_state.velocity}")
        true_state.velocity = true_state.velocity + maneuver.delta_v
        if self.verbose:
            print(f"New velocity: {true_state.velocity}")

        maneuver.executed = True

    def _should_compute(self, simulation_data, dt_component):
        tick = self.spacecraft_data.tick
        dt_master = self.spacecraft_data.current_master_dt

        return tick % int(dt_component / dt_master) == 0

    def init_sensors_parameters(self, simulation_data):
        if self.has_sensors is False:
            return

        for sensor in self.sensors:
            sensor.spacecraft_transform_manager = self.transforms_manager
            sensor.parent_spacecraft = self
            sensor.spacecraft_data = self.spacecraft_data
            sensor.simulation_data = simulation_data

    def update_mission_manager(self, simulation_data):
        if self.has_mission_manager is False:
            return

        phase_changed, update_info = self.mission_manager.update(
            simulation_data,
            spacecraft=self,
        )

        if phase_changed:
            self._check_and_update_phase_info(self.mission_manager.current_phase, update_info)

        return

    def _build_sensor_backend(self):
        """Partition spacecraft sensors and attach built-in AbsoluteSensors to C++ bank."""
        for s in getattr(self, "_abs_sensor_entries", ()):
            s._detach_cpp_bank()

        self._sensors_ref = self.sensors
        self._sensors_len = len(self.sensors) if self.sensors else 0
        self._abs_sensor_bank = None
        self._abs_sensor_entries = []
        self._python_sensors = []

        if not getattr(self, "has_sensors", False) or not self.sensors:
            return

        bank = None
        for sensor in self.sensors:
            if (
                type(sensor) is AbsoluteSensor
                and getattr(sensor, "use_cpp", True)
                and not sensor.verbose
                and len(self._abs_sensor_entries) < 64
            ):
                if bank is None:
                    seed = sensor.random_seed
                    if seed is None:
                        seed = int(np.random.randint(0, 2**31 - 1))
                    bank = _cpp.AbsoluteSensorBank(int(seed))
                idx = bank.add_sensor(
                    float(sensor.sample_rate_sec),
                    float(sensor.last_measurement_time),
                    sensor._component_error_configs(),
                )
                sensor._attach_cpp_bank(bank, idx)
                self._abs_sensor_entries.append(sensor)
            else:
                self._python_sensors.append(sensor)

        self._abs_sensor_bank = bank

    def update_sensors(self, simulation_data):
        if self.has_sensors is False:
            return

        sensors_len = len(self.sensors) if self.sensors else 0
        if self._sensors_ref is not self.sensors or self._sensors_len != sensors_len:
            self._build_sensor_backend()

        bank = self._abs_sensor_bank
        if bank is not None:
            sc_data = self.spacecraft_data
            t_now = float(sc_data.t)
            due_mask = bank.get_due_mask(
                sc_data.tick,
                float(sc_data.current_master_dt),
                t_now,
            )
            if due_mask:
                target_name = sc_data.target_name
                if target_name is not None:
                    if self._cached_target_name != target_name:
                        self._cached_target_name = target_name
                        self._cached_target_sc = None
                        for candidate in simulation_data.spacecrafts:
                            if candidate.name == target_name:
                                self._cached_target_sc = candidate
                                break
                    target_sc = self._cached_target_sc
                    if (
                        target_sc is not None
                        and abs(float(target_sc.spacecraft_data.t) - t_now) <= 1e-9
                    ):
                        target_true_state = target_sc.spacecraft_data.true_state
                    else:
                        target_true_state = get_state_at(
                            history=simulation_data.simulation_history,
                            spacecraft_name=target_name,
                            t=t_now,
                        )
                else:
                    target_true_state = None

                sampled = bank.sample_due(
                    due_mask,
                    t_now,
                    float(sc_data.current_propagation_dt),
                    sc_data.true_state,
                    target_true_state,
                )
                entries = self._abs_sensor_entries
                for idx, measurement in sampled:
                    sensor = entries[idx]
                    sensor.reference_spacecraft_name = target_name
                    faults = sensor.fault_injector.faults
                    if faults and any(f.active for f in faults):
                        context = {
                            "history": simulation_data.simulation_history,
                            "parent_spacecraft": self,
                            "spacecraft_data": sc_data,
                            "simulation_data": simulation_data,
                            "type": sensor.type,
                        }
                        measurement = sensor.fault_injector.apply(
                            measurement,
                            context=context,
                        )
                    sensor.old_measurement = measurement
                    sensor.measurement = measurement
                    sensor._last_measurement_time = t_now

        if self._python_sensors:
            for sensor in self._python_sensors:
                if self._should_compute(simulation_data, sensor.sample_rate_sec):
                    sensor.update()

    def _sync_gnc_pipeline(self):
        """Attach active C++ GNC component handles to the spacecraft's GncPipeline."""
        self._cpp_nav = getattr(self.current_navigation_law, "_cpp_impl", None)
        self._cpp_guid = getattr(self.current_guidance_law, "_cpp_impl", None)
        self._cpp_ctrl = getattr(self.current_control_law, "_cpp_impl", None)
        self._cpp_alloc = getattr(self.current_allocator, "_cpp_impl", None)

        self._gnc_pipeline.set_navigation(self._cpp_nav)
        self._gnc_pipeline.set_guidance(self._cpp_guid)
        self._gnc_pipeline.set_controller(self._cpp_ctrl)
        self._gnc_pipeline.set_allocator(self._cpp_alloc)

        self._cpp_nav_synced = False
        self._cpp_guid_synced = False
        self._sync_gnc_pipeline_actuators()

    def _sync_gnc_pipeline_actuators(self):
        """Synchronize actuator metadata and RCSThrusterBank indices into GncPipeline."""
        if getattr(self, "has_actuators", False) and self.actuators:
            self._gnc_pipeline.set_actuators_from_python(self.actuators)
            self._non_rcs_actuator_indices = [
                i for i, act in enumerate(self.actuators) if getattr(act, "_cpp_index", -1) < 0
            ]
        else:
            self._gnc_pipeline.set_actuators_from_python([])
            self._non_rcs_actuator_indices = []

    def can_use_fused_cpp_gnc(self) -> bool:
        """Return True when all active GNC stages on this spacecraft are C++-backed."""
        active_stages = 0
        if self.has_navigation_law:
            if self._cpp_nav is None:
                return False
            active_stages += 1
        if self.has_guidance_law:
            if self._cpp_guid is None:
                return False
            active_stages += 1
        if self.has_control_law:
            if self._cpp_ctrl is None or self._cpp_alloc is None:
                return False
            active_stages += 1
        return active_stages >= 2

    def step_gnc_cpp(self, simulation_data, profile: bool = False):
        """Execute all due C++ GNC stages in a single fused C++ pipeline call."""
        actuators_len = len(self.actuators) if self.actuators else 0
        if self.has_actuators and (
            getattr(self, "_actuators_ref", None) is not self.actuators
            or getattr(self, "_actuators_len", -1) != actuators_len
        ):
            self._build_actuation_backend()

        run_nav = self.has_navigation_law and self._should_compute(
            simulation_data, self.current_navigation_dt
        )
        run_guid = self.has_guidance_law and self._should_compute(
            simulation_data, self.current_guidance_dt
        )
        run_ctrl = self.has_control_law and self._should_compute(
            simulation_data, self.current_control_dt
        )

        if not (run_nav or run_guid or run_ctrl):
            return None

        dt_guid = 0.0 if np.isnan(self.current_guidance_dt) else float(self.current_guidance_dt)
        timing = self._gnc_pipeline.step_from_python(
            run_nav,
            self.sensors if run_nav else None,
            run_guid,
            simulation_data if run_guid else None,
            self if run_guid else None,
            dt_guid,
            run_ctrl,
            self._rcs_bank if run_ctrl else None,
            profile,
        )

        if timing.ran_nav:
            self.spacecraft_data.navigation_data = cpp_nav_to_python(
                self._gnc_pipeline.get_navigation_output()
            )
            self._cpp_nav_synced = True
        if timing.ran_guid:
            self.spacecraft_data.guidance_data = cpp_guid_to_python(
                self._gnc_pipeline.get_guidance_output()
            )
            self._cpp_guid_synced = True
        if timing.ran_ctrl:
            ctrl_cpp = self._gnc_pipeline.get_control_output()
            self.spacecraft_data.control_data = ControlOutput(
                force=np.asarray(ctrl_cpp.force, dtype=np.float64),
                torque=np.asarray(ctrl_cpp.torque, dtype=np.float64),
            )
            if self._non_rcs_actuator_indices:
                commands = self._gnc_pipeline.get_actuator_commands()
                for idx in self._non_rcs_actuator_indices:
                    self.actuators[idx].set_command(float(commands[idx]))

        return timing

    def update_navigation(self, simulation_data):
        if self.has_navigation_law is False:
            return

        if self._should_compute(simulation_data, self.current_navigation_dt):
            if self._cpp_nav is not None:
                self._gnc_pipeline.run_navigation_from_python(self.sensors, False)
                self.spacecraft_data.navigation_data = cpp_nav_to_python(
                    self._gnc_pipeline.get_navigation_output()
                )
                self._cpp_nav_synced = True
            else:
                estimation = self.current_navigation_law.estimate(self.sensors)
                self.spacecraft_data.navigation_data = estimation
                self._cpp_nav_synced = False

    def update_guidance(self, simulation_data):
        if self.has_guidance_law is False:
            return

        if self._should_compute(simulation_data, self.current_guidance_dt):
            if self._cpp_guid is not None:
                if not self._cpp_nav_synced:
                    self._gnc_pipeline.set_navigation_output_from_python(
                        self.spacecraft_data.navigation_data
                    )
                self._gnc_pipeline.run_guidance_from_python(
                    simulation_data,
                    self,
                    float(self.current_guidance_dt),
                    False,
                )
                self.spacecraft_data.guidance_data = cpp_guid_to_python(
                    self._gnc_pipeline.get_guidance_output()
                )
                self._cpp_guid_synced = True
            else:
                self.spacecraft_data.guidance_data = self.current_guidance_law.compute_reference(
                    self.spacecraft_data.navigation_data, simulation_data
                )
                self._cpp_guid_synced = False

    def update_control(self, simulation_data):
        if self.has_control_law is False:
            return

        if self._should_compute(simulation_data, self.current_control_dt):
            actuators_len = len(self.actuators) if self.actuators else 0
            if self.has_actuators and (
                getattr(self, "_actuators_ref", None) is not self.actuators
                or getattr(self, "_actuators_len", -1) != actuators_len
            ):
                self._build_actuation_backend()

            if self._cpp_ctrl is not None and self._cpp_alloc is not None:
                if self._cpp_nav_synced and self._cpp_guid_synced:
                    force, torque, _ = self._gnc_pipeline.run_control_and_allocate(
                        self._rcs_bank,
                        False,
                    )
                else:
                    force, torque, _ = self._gnc_pipeline.run_control_and_allocate_from_python(
                        self.spacecraft_data.navigation_data,
                        self.spacecraft_data.guidance_data,
                        self._rcs_bank,
                        False,
                    )
                self.spacecraft_data.control_data = ControlOutput(
                    force=force,
                    torque=torque,
                )
                if self._non_rcs_actuator_indices:
                    commands = self._gnc_pipeline.get_actuator_commands()
                    for idx in self._non_rcs_actuator_indices:
                        self.actuators[idx].set_command(float(commands[idx]))
            elif self._cpp_alloc is not None:
                self.spacecraft_data.control_data = self.current_control_law.compute_control(
                    self.spacecraft_data.navigation_data,
                    self.spacecraft_data.guidance_data,
                )
                self._gnc_pipeline.run_allocate_only_from_python(
                    self.spacecraft_data.control_data,
                    self._rcs_bank,
                )
                if self._non_rcs_actuator_indices:
                    commands = self._gnc_pipeline.get_actuator_commands()
                    for idx in self._non_rcs_actuator_indices:
                        self.actuators[idx].set_command(float(commands[idx]))
            else:
                self.spacecraft_data.control_data = self.current_control_law.compute_control(
                    self.spacecraft_data.navigation_data, self.spacecraft_data.guidance_data
                )

                self.current_allocator.allocate(self.spacecraft_data.control_data)

    def _build_actuation_backend(self):
        """Partition spacecraft actuators and attach built-in RCS thrusters to C++ bank."""
        for _, act in getattr(self, "_rcs_entries", ()):
            act.fault_injector.unregister_on_change(self._on_rcs_fault_change)
            act._detach_cpp_bank()

        self._actuators_ref = self.actuators
        self._actuators_len = len(self.actuators) if self.actuators else 0

        self._rcs_bank = None
        self._rcs_entries = []
        self._non_rcs_actuators = []
        self._rcs_faults_dirty = True
        self._rcs_thrusters_with_faults = []
        self._rcs_fault_active_cache = {}
        self._python_fault_rcs_entries = []

        if not getattr(self, "has_actuators", False) or not self.actuators:
            self._rcs_faults_dirty = False
            return

        bank = None
        for act in self.actuators:
            if type(act) is RCSThruster:
                if bank is None:
                    bank = _cpp.RCSThrusterBank()
                mode_int = 0 if act.command_mode == "PWM" else 1
                idx = bank.add_thruster(
                    act._nominal_force_vec,
                    act._nominal_torque_vec,
                    mode_int,
                )
                act._attach_cpp_bank(bank, idx, self._sync_rcs_faults)
                act.fault_injector.register_on_change(self._on_rcs_fault_change)
                self._rcs_entries.append((idx, act))
            else:
                self._non_rcs_actuators.append(act)

        self._rcs_bank = bank
        self._sync_rcs_faults()
        self._sync_gnc_pipeline_actuators()

    def _on_rcs_fault_change(self):
        self._rcs_faults_dirty = True

    def _sync_rcs_faults(self):
        """Synchronize RCS thruster faults from Python FaultInjectors into the C++ bank."""
        if self._rcs_bank is None:
            self._rcs_faults_dirty = False
            return

        if not self._rcs_faults_dirty and not self._rcs_thrusters_with_faults:
            return

        if not self._rcs_faults_dirty:
            active_changed = False
            for idx, act in self._rcs_thrusters_with_faults:
                cached = self._rcs_fault_active_cache.get(idx)
                faults = act.fault_injector.faults
                if cached is None or len(cached) != len(faults):
                    active_changed = True
                    break
                for (cached_f, cached_active), f in zip(cached, faults):
                    if cached_f is not f or cached_active != bool(f.active):
                        active_changed = True
                        break
                if active_changed:
                    break
            if not active_changed:
                return

        self._python_fault_rcs_entries = []
        self._rcs_thrusters_with_faults = []

        builtin_types = (
            RCSThrusterCompleteLoss,
            RCSThrusterPartialLoss,
            RCSThrusterStuck,
        )

        for idx, act in self._rcs_entries:
            faults = act.fault_injector.faults
            if faults:
                self._rcs_thrusters_with_faults.append((idx, act))

            all_builtin = all(type(f) in builtin_types for f in faults)
            if all_builtin:
                prev_cached = self._rcs_fault_active_cache.get(idx)
                if (
                    prev_cached is not None
                    and len(prev_cached) == len(faults)
                    and all(cf is f for (cf, _), f in zip(prev_cached, faults))
                    and not act._cpp_use_python_faults
                ):
                    for f_i, ((_, prev_active), f) in enumerate(zip(prev_cached, faults)):
                        cur_active = bool(f.active)
                        if cur_active != prev_active:
                            self._rcs_bank.set_fault_active(idx, f_i, cur_active)
                            if type(f) is RCSThrusterStuck:
                                f.last_valid_force = None
                                f.last_valid_torque = None
                else:
                    self._rcs_bank.clear_faults(idx)
                    for f in faults:
                        ft = type(f)
                        active = bool(f.active)
                        if ft is RCSThrusterCompleteLoss:
                            self._rcs_bank.add_complete_loss_fault(idx, active)
                        elif ft is RCSThrusterPartialLoss:
                            self._rcs_bank.add_partial_loss_fault(idx, float(f.loss_factor), active)
                        elif ft is RCSThrusterStuck:
                            self._rcs_bank.add_stuck_fault(
                                idx,
                                bool(f.stuck_on),
                                bool(f.force_stuck),
                                bool(f.torque_stuck),
                                active,
                                f.last_valid_force,
                                f.last_valid_torque,
                            )
                    self._rcs_bank.set_use_python_faults(idx, False)
                    act._cpp_use_python_faults = False
            else:
                self._rcs_bank.clear_faults(idx)
                self._rcs_bank.set_use_python_faults(idx, True)
                act._cpp_use_python_faults = True
                self._python_fault_rcs_entries.append((idx, act))

            self._rcs_fault_active_cache[idx] = [(f, bool(f.active)) for f in faults]

        self._rcs_faults_dirty = False

    def compute_actuation(self, simulation_data):
        """Compute the total force and torque exerted by the spacecraft actuators in the BODY frame."""
        if self.has_actuators is False:
            return

        actuators_len = len(self.actuators) if self.actuators else 0
        if (
            getattr(self, "_actuators_ref", None) is not self.actuators
            or getattr(self, "_actuators_len", -1) != actuators_len
        ):
            self._build_actuation_backend()

        exerted = self.spacecraft_data.exerted_data
        t = float(self.spacecraft_data.t)

        if self._rcs_bank is not None:
            if self._rcs_faults_dirty or self._rcs_thrusters_with_faults:
                self._sync_rcs_faults()
            force, torque = self._rcs_bank.update_and_sum(t)
            if self._python_fault_rcs_entries:
                for idx, act in self._python_fault_rcs_entries:
                    raw_f, raw_tau = self._rcs_bank.get_raw_output(idx)
                    out = act.fault_injector.apply(
                        ActuatorOutput(force=raw_f, torque=raw_tau),
                        context=None,
                    )
                    force += out.force
                    torque += out.torque
        else:
            force = np.zeros(3, dtype=np.float64)
            torque = np.zeros(3, dtype=np.float64)

        if self._non_rcs_actuators:
            for actuator in self._non_rcs_actuators:
                actuator.update(t)
                out = actuator.get_output()
                force += out.force
                torque += out.torque

        exerted.force = force
        exerted.torque = torque

    def propagate_translational(self, simulation_data, environment):
        # NOTE print(f"From SC: {self.name}, entered to propagate translational")
        has_propagated = False
        if self.has_translational_model is False:
            return has_propagated

        if self._should_compute(simulation_data, self.spacecraft_data.current_propagation_dt):
            self.translational_model.propagate(self, simulation_data, environment)
            has_propagated = True

        return has_propagated

    def propagate_rotational(self, simulation_data, environment):
        has_propagated = False
        if self.has_rotational_model is False:
            return has_propagated

        if self._should_compute(simulation_data, self.spacecraft_data.current_propagation_dt):
            self.rotational_model.propagate(self, simulation_data, environment)
            self.transforms_manager.invalidate_dynamic()
            has_propagated = True
            return has_propagated

    def change_target(self, new_target_name: str):
        self.spacecraft_data.target_name = new_target_name

        if self.verbose:
            print(f"Spacecraft '{self.name}' target changed to '{new_target_name}'.")

    @staticmethod
    def _format_frame_name(frame) -> str:
        if frame is None:
            return "None"
        return getattr(frame, "name", str(frame))

    @staticmethod
    def _format_dt(dt) -> str:
        if dt is None or (isinstance(dt, (float, np.floating)) and np.isnan(dt)):
            return "N/A"
        return f"{float(dt):.6g} s"

    def show_spacecraft_basic_info(self):
        """Print basic spacecraft physical parameters and timing summary."""
        print("=" * 60)
        print(f"SPACECRAFT BASIC INFO — {self.name}")
        print("=" * 60)
        print(f"Spacecraft Name: {self.name}")
        print(f"Mass: {self.mass} kg")
        print(f"Target Spacecraft: {self.spacecraft_data.target_name or 'None'}")
        print(f"Master dt: {self._format_dt(self.spacecraft_data.current_master_dt)}")
        print(f"Propagation dt: {self._format_dt(self.spacecraft_data.current_propagation_dt)}")
        print(f"Inertia Tensor [kg·m²]:\n{self.inertia_tensor}")

    def show_spacecraft_gnc_info(self):
        """Print active GNC components, update periods, and execution backend."""
        print("=" * 60)
        print(f"SPACECRAFT GNC INFO — {self.name}")
        print("=" * 60)

        def _component_label(active: bool, obj, cpp_impl) -> str:
            if not active or obj is None:
                return "None"
            backend = "C++" if cpp_impl is not None else "Python"
            return f"{type(obj).__name__} ({backend})"

        nav_str = _component_label(
            self.has_navigation_law, self.current_navigation_law, self._cpp_nav
        )
        guid_str = _component_label(
            self.has_guidance_law, self.current_guidance_law, self._cpp_guid
        )
        ctrl_str = _component_label(self.has_control_law, self.current_control_law, self._cpp_ctrl)
        alloc_str = _component_label(
            self.current_allocator is not None,
            self.current_allocator,
            self._cpp_alloc,
        )
        fused = "C++ fused" if self.can_use_fused_cpp_gnc() else "Python / hybrid"

        print(f"Execution Mode:   {fused}")
        print(f"Navigation:       {nav_str} | dt = {self._format_dt(self.current_navigation_dt)}")
        print(f"Guidance:         {guid_str} | dt = {self._format_dt(self.current_guidance_dt)}")
        print(f"Controller:       {ctrl_str} | dt = {self._format_dt(self.current_control_dt)}")
        print(f"Control Allocator:{' '}{alloc_str}")

        trans_str = (
            f"{type(self.translational_model).__name__} "
            f"(frame={self._format_frame_name(getattr(self.translational_model, 'propagation_frame', None))})"
            if self.has_translational_model and self.translational_model is not None
            else "None"
        )
        rot_str = (
            f"{type(self.rotational_model).__name__} "
            f"(frame={self._format_frame_name(getattr(self.rotational_model, 'propagation_frame', None))})"
            if self.has_rotational_model and self.rotational_model is not None
            else "None"
        )
        print(f"Translational Model: {trans_str}")
        print(f"Rotational Model:    {rot_str}")

    def show_spacecraft_state_info(self):
        """Print current simulation time, tick, and true spacecraft state."""
        state = self.spacecraft_data.true_state
        print("=" * 60)
        print(f"SPACECRAFT STATE INFO — {self.name}")
        print("=" * 60)
        print(
            f"Time:               {self.spacecraft_data.t:.6f} s (tick {self.spacecraft_data.tick})"
        )
        print(f"Translational Frame:{' '}{self._format_frame_name(state.translational_frame)}")
        print(f"Rotational Frame:   {self._format_frame_name(state.rotational_frame)}")
        print(f"Position [m]:       {state.position}")
        print(f"Velocity [m/s]:     {state.velocity}")
        print(f"Attitude [qxyzw]:   {state.attitude}")
        try:
            euler_deg = np.degrees(euler_from_quaternion(state.attitude))
            print(f"Euler XYZ [deg]:    {euler_deg}")
        except Exception:
            print("Euler XYZ [deg]:    N/A")
        print(f"Angular Vel [rad/s]:{state.angular_velocity}")

    def show_spacecraft_reference_info(self):
        """Print current guidance reference state and active mission phase."""
        guid = self.spacecraft_data.guidance_data
        ref = guid.state
        phase_name = self.current_phase.name if self.current_phase is not None else "None"
        print("=" * 60)
        print(f"SPACECRAFT REFERENCE INFO — {self.name}")
        print("=" * 60)
        print(f"Active Phase:       {phase_name}")
        print(f"Guidance Frame:     {self._format_frame_name(guid.frame)}")
        print(f"Ref Transl. Frame:  {self._format_frame_name(ref.translational_frame)}")
        print(f"Ref Rot. Frame:     {self._format_frame_name(ref.rotational_frame)}")
        print(f"Ref Position [m]:   {ref.position}")
        print(f"Ref Velocity [m/s]: {ref.velocity}")
        print(f"Ref Attitude [q]:   {ref.attitude}")
        print(f"Ref Omega [rad/s]:  {ref.angular_velocity}")

    def show_sensors_info(self):
        """Print configuration details for all attached sensors."""
        print("=" * 60)
        print(f"SPACECRAFT SENSORS INFO — {self.name}")
        print("=" * 60)
        if not self.has_sensors or not self.sensors:
            print("No sensors available for this spacecraft.")
            return

        for sensor in self.sensors:
            sensor.print_info()

    def show_actuators_info(self):
        """Print configuration details for all attached actuators."""
        print("=" * 60)
        print(f"SPACECRAFT ACTUATORS INFO — {self.name}")
        print("=" * 60)
        if not self.has_actuators or not self.actuators:
            print("No actuators available for this spacecraft.")
            return

        for actuator in self.actuators:
            if hasattr(actuator, "print_info"):
                actuator.print_info()
            elif hasattr(actuator, "print_information"):
                print("-" * 40)
                print(f"Actuator Name: {getattr(actuator, 'name', 'Unnamed')}")
                actuator.print_information()
            else:
                print(
                    f"Actuator: {getattr(actuator, 'name', 'Unnamed')} ({type(actuator).__name__})"
                )

    def show_mission_info(self):
        """Print a summary of the spacecraft's mission phases and transitions."""
        print("=" * 60)
        print(f"SPACECRAFT MISSION INFO — {self.name}")
        print("=" * 60)
        if not self.has_mission_manager or self.mission_manager is None:
            print("No mission manager assigned to this spacecraft.")
            return

        mm = self.mission_manager
        active_name = (
            mm.current_phase.name if getattr(mm, "current_phase", None) is not None else "None"
        )
        phases = getattr(mm, "phases", {}) or {}
        transitions = getattr(mm, "transitions", {}) or {}

        print(f"Active Phase: {active_name}")
        print(
            f"Phases ({len(phases)}): {', '.join(phases.keys()) if isinstance(phases, dict) else len(phases)}"
        )
        if not transitions:
            print("Transitions: None")
        elif isinstance(transitions, dict):
            total_tr = sum(len(v) for v in transitions.values() if isinstance(v, dict))
            print(f"Transitions ({total_tr}):")
            for src_phase, phase_trs in transitions.items():
                if isinstance(phase_trs, dict):
                    for tr_name, tr_cfg in phase_trs.items():
                        dst_obj = tr_cfg.get("target_phase") if isinstance(tr_cfg, dict) else None
                        dst_name = (
                            getattr(dst_obj, "name", str(dst_obj)) if dst_obj is not None else "?"
                        )
                        print(f"  - {tr_name}: {src_phase} -> {dst_name}")
        else:
            print(f"Transitions ({len(transitions)}):")
            for tr in transitions:
                tr_name = getattr(tr, "name", None) or getattr(tr, "transition_name", "unnamed")
                src = getattr(tr, "from_phase", "?")
                dst = getattr(tr, "to_phase", "?")
                print(f"  - {tr_name}: {src} -> {dst}")

    def show_faults_info(self):
        """Print registered fault events via the spacecraft's FaultManager."""
        print("=" * 60)
        print(f"SPACECRAFT FAULTS INFO — {self.name}")
        print("=" * 60)
        self.fault_manager.show_faults_info()

    def show_spacecraft_all_info(self):
        """Print all spacecraft information sections in logical order."""
        self.show_spacecraft_basic_info()
        self.show_spacecraft_gnc_info()
        self.show_spacecraft_state_info()
        self.show_spacecraft_reference_info()
        self.show_sensors_info()
        self.show_actuators_info()
        self.show_mission_info()
        self.show_faults_info()
