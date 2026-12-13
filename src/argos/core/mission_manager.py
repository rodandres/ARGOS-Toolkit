import numpy as np
from collections.abc import Callable
from dataclasses import dataclass

from typing import TYPE_CHECKING
from argos import _cpp
from argos.core.transitions import (
    AllOfTransition,
    AnyOfTransition,
    CppTransitionCondition,
    PhaseDurationTransition,
    RelativeDistanceTransition,
    RelativeVelocityTransition,
    TimeTransition,
    TransitionConditionBase,
)
from argos.general.dataclasses import MissionPhase
from argos.maneuvers.impulsive_maneuver import ImpulsiveManeuver

if TYPE_CHECKING:
    from argos.core.simulation import SimulationData


class MissionManager:
    """
    Manage mission phases and transitions for a spacecraft.

    Parameters
    ----------
    initial_phase : MissionPhase
        Initial mission phase.
    verbose : bool, optional
        If True, print information when mission phase transitions occur.
    backend : {"cpp", "python"}, optional
        Execution backend for FSM evaluation and maneuver scheduling.
        Defaults to ``"cpp"``.
    """
    def __init__(
        self,
        initial_phase: MissionPhase,
        verbose: bool = False,
        backend: str = "cpp",
    ):
        if backend not in ("cpp", "python"):
            raise ValueError(f"backend must be 'cpp' or 'python', got '{backend}'.")

        self.phases = {initial_phase.name: initial_phase}
        self.current_phase = initial_phase
        self.verbose = verbose
        self.backend = backend
        self.phase_entry_time = 0.0

        self.transitions = {}  # Dictionary to hold transitions between phases

        self.impulsive_maneuvers = []  # List of ImpulsiveManeuver instances
        self._cpp_mm = (
            _cpp.CppMissionManager(initial_phase.name) if self.backend == "cpp" else None
        )
        self._maneuver_executed_cache: list[bool] = []

    def _check_phase(self, phase: MissionPhase):
        if not isinstance(phase, MissionPhase):
            raise TypeError("phase must be an instance of MissionPhase.")

        if phase.name in self.phases:
            raise ValueError(f"Phase '{phase.name}' already exists.")

        guidance_law = phase.guidance
        navigation_law = phase.navigation
        control_law = phase.controller

        dt_nav = phase.dt_nav
        dt_guid = phase.dt_guid
        dt_control = phase.dt_control

        translational_model = phase.translational_model
        rotational_model = phase.rotational_model

        if guidance_law is not None and dt_guid is None:
            raise ValueError("dt_guid must be provided if guidance law is specified.")

        if navigation_law is not None and dt_nav is None:
            raise ValueError("dt_nav must be provided if navigation law is specified.")

        if control_law is not None and dt_control is None:
            raise ValueError("dt_control must be provided if control law is specified.")

        if dt_nav is not None and navigation_law is None:
            raise ValueError("Navigation law must be specified if dt_nav is provided.")

        if dt_guid is not None and guidance_law is None:
            raise ValueError("Guidance law must be specified if dt_guid is provided.")

        if dt_control is not None and control_law is None:
            raise ValueError("Control law must be specified if dt_control is provided.")

        if translational_model is None and rotational_model is None:
            raise ValueError("At least one of translational_model or rotational_model must be specified for the phase.")

        if (
            (translational_model is not None or rotational_model is not None)
            and phase.dt_propagation is None
        ):
            raise ValueError(
                "dt_propagation must be provided if either translational_model "
                "or rotational_model is specified."
            )
        
    def add_phases(self, phase: MissionPhase | list[MissionPhase]):
        """
        Add one or more mission phases to the mission manager.

        Parameters
        ----------
        phase : MissionPhase or list of MissionPhase
            Mission phase or list of mission phases to add.
        """

        if isinstance(phase, list):
            for p in phase:                
                self.__add_phase(p)
        else:            
            self.__add_phase(phase)

    def __add_phase(self, phase: MissionPhase):
        self._check_phase(phase)
        if phase.name in self.phases:
            raise ValueError(f"Phase '{phase.name}' already exists.")
        self.phases[phase.name] = phase
        if self._cpp_mm is not None:
            self._cpp_mm.add_phase(phase.name)

    def add_transition(
        self,
        from_phase: MissionPhase,
        target_phase: MissionPhase,
        condition: Callable[[SimulationData], bool],
        transition_name: str | None = None,
        on_transition: Callable[[SimulationData], None] | None = None,
    ):
        """
        Add a transition between two mission phases.

        Parameters
        ----------
        from_phase : MissionPhase
            Mission phase from which the transition originates.
        target_phase : MissionPhase
            Mission phase activated when the transition condition is satisfied.
        condition : Callable[[SimulationData], bool] or TransitionConditionBase
            Condition evaluated during the simulation to determine whether the
            transition should occur. May be a Python callable, a built-in C++
            transition condition, or a custom C++ plugin loaded via
            ``argos.cpp.load_transition``.
        transition_name : str, optional
            Name assigned to the transition. If not provided, a name is
            generated from the source and target phase names.
        on_transition : Callable[[SimulationData], None], optional
            Optional one-shot Python callback invoked only when this transition
            fires. Useful for side effects (such as updating sensor/thruster
            rates) while keeping per-tick evaluation in C++.

        Raises
        ------
        ValueError
            If the source or target phase has not been registered, or if a
            transition with the same name already exists for the source phase.
        TypeError
            If `condition` (or `on_transition`, when provided) is not callable.
        """
        if from_phase.name not in self.phases:
            raise ValueError(f"Initial phase '{from_phase.name}' does not exist.")

        if target_phase.name not in self.phases:
            raise ValueError(f"Target phase '{target_phase.name}' does not exist.")
        
        if transition_name is None:
            transition_name = f"{from_phase.name}_to_{target_phase.name}"

        phase_transitions = self.transitions.setdefault(from_phase.name, {})

        if transition_name in phase_transitions:
            raise ValueError(
                f"Transition '{transition_name}' already exists for phase '{from_phase.name}'."
            )

        if not callable(condition):
            raise TypeError(
                "condition must be callable."
            )

        if on_transition is not None and not callable(on_transition):
            raise TypeError(
                "on_transition must be callable or None."
            )

        phase_transitions[transition_name] = {
            "target_phase": target_phase,
            "condition": condition,
            "on_transition": on_transition,
        }

        if self._cpp_mm is not None:
            cpp_cond = getattr(condition, "_cpp_impl", None)
            if cpp_cond is not None:
                self._cpp_mm.add_cpp_transition(
                    from_phase.name,
                    target_phase.name,
                    transition_name,
                    cpp_cond,
                )
            else:
                self._cpp_mm.add_python_transition(
                    from_phase.name,
                    target_phase.name,
                    transition_name,
                )

    def add_impulsive_maneuver(self, maneuver):
        """
        Add an impulsive maneuver to the mission manager.

        Parameters
        ----------
        maneuver : ImpulsiveManeuver
            Impulsive maneuver to be added.

        Raises
        ------
        TypeError
            If `maneuver` is not an instance of ImpulsiveManeuver.
        """        

        if not isinstance(maneuver, ImpulsiveManeuver):
            raise TypeError("maneuver must be an instance of ImpulsiveManeuver.")

        self.impulsive_maneuvers.append(maneuver)
        if self._cpp_mm is not None:
            idx = self._cpp_mm.add_impulsive_maneuver(float(maneuver.time))
            executed = bool(maneuver.executed)
            if executed:
                self._cpp_mm.mark_maneuver_executed(idx, True)
            self._maneuver_executed_cache.append(executed)

    def get_due_impulsive_maneuvers(
        self,
        current_time: float,
        atol: float = 1e-3,
    ) -> list[ImpulsiveManeuver]:
        """Return maneuvers scheduled for the current simulation time."""
        if not self.impulsive_maneuvers:
            return []

        if self._cpp_mm is not None:
            for idx, maneuver in enumerate(self.impulsive_maneuvers):
                executed = bool(maneuver.executed)
                if executed != self._maneuver_executed_cache[idx]:
                    self._cpp_mm.mark_maneuver_executed(idx, executed)
                    self._maneuver_executed_cache[idx] = executed
            due_indices = self._cpp_mm.get_due_impulsive_maneuvers(
                float(current_time),
                float(atol),
            )
            return [self.impulsive_maneuvers[i] for i in due_indices]

        due_maneuvers = []

        for maneuver in self.impulsive_maneuvers:
            if maneuver.executed:
                continue

            if np.isclose(
                current_time,
                maneuver.time,
                rtol=0.0,
                atol=atol,
            ):
                due_maneuvers.append(maneuver)

            elif current_time > maneuver.time + atol:
                raise RuntimeError(
                    f"Maneuver scheduled at t={maneuver.time} was missed. "
                    f"Current simulation time is t={current_time}. "
                    "Ensure maneuver times align with simulation time steps."
                )

            else:
                # Maneuvers are sorted chronologically.
                break

        return due_maneuvers

    def reset_transitions(self) -> None:
        """Reset all registered stateful transition conditions."""
        if self._cpp_mm is not None:
            self._cpp_mm.reset_transitions()
        for phase_transitions in self.transitions.values():
            for transition in phase_transitions.values():
                cond = transition["condition"]
                if isinstance(cond, TransitionConditionBase) and getattr(cond, "_cpp_impl", None) is None:
                    cond.reset()

    def _resolve_current_time(self, simulation_data, spacecraft) -> float:
        if spacecraft is not None and getattr(spacecraft, "spacecraft_data", None) is not None:
            return float(spacecraft.spacecraft_data.t)
        spacecrafts = getattr(simulation_data, "spacecrafts", None)
        if spacecrafts and len(spacecrafts) == 1:
            sd = getattr(spacecrafts[0], "spacecraft_data", None)
            if sd is not None:
                return float(sd.t)
        return float(getattr(simulation_data, "t", 0.0))

    def _fire_transition(
        self,
        from_phase: str,
        target_phase: MissionPhase,
        transition_name: str,
        on_transition: Callable | None,
        simulation_data,
        spacecraft,
        cpp_already_updated: bool,
    ) -> tuple[bool, dict]:
        print("Ptopagation time 1:", self.current_phase.dt_propagation)
        self.current_phase = target_phase
        print("Ptopagation time 2:", self.current_phase.dt_propagation)

        self.phase_entry_time = self._resolve_current_time(simulation_data, spacecraft)

        if self._cpp_mm is not None and not cpp_already_updated:
            self._cpp_mm.notify_phase_changed_from_python(
                target_phase.name,
                simulation_data,
                spacecraft,
            )
        elif self._cpp_mm is None:
            for tr in self.transitions.get(target_phase.name, {}).values():
                cond = tr["condition"]
                if isinstance(cond, TransitionConditionBase):
                    cond.on_phase_enter(
                        simulation_data,
                        spacecraft=spacecraft,
                        current_phase_name=target_phase.name,
                        phase_entry_time=self.phase_entry_time,
                    )

        if on_transition is not None:
            on_transition(simulation_data)

        info = {
            "from_phase": from_phase,
            "to_phase": self.current_phase.name,
            "via": transition_name,
        }

        if self.verbose:
            print(
                f"Transitioned from '{from_phase}' "
                f"to '{self.current_phase.name}' "
                f"via '{transition_name}'."
                f"Propagation time 3 {self.current_phase.dt_propagation} seconds."
            )

        return True, info

    def update(
        self,
        simulation_data: SimulationData,
        spacecraft=None,
    ) -> tuple[bool, dict | None]:
        """
        Evaluate mission phase transitions and update the current phase.

        Parameters
        ----------
        simulation_data : SimulationData
            Current simulation data used to evaluate transition conditions.
        spacecraft : Spacecraft, optional
            Owning spacecraft instance, passed automatically by
            ``Spacecraft.update_mission_manager`` to populate C++
            ``TransitionContext`` telemetry.

        Returns
        -------
        tuple of (bool, dict or None)
            A tuple containing a boolean indicating whether a phase transition
            occurred and transition information when a transition takes place.
            The transition information contains the source phase, target phase,
            and transition name.
        """
        current_phase = self.current_phase.name

        if current_phase not in self.transitions:
            return False, None

        # Fast path: all outgoing transitions for current_phase are C++
        if self._cpp_mm is not None:
            if self._cpp_mm.current_phase != current_phase:
                self._cpp_mm.set_current_phase(current_phase, self.phase_entry_time)

            if self._cpp_mm.can_fast_path_current_phase():
                fired = self._cpp_mm.evaluate_cpp_from_python(simulation_data, spacecraft)
                if fired is None:
                    return False, None

                edge = self.transitions[current_phase][fired.transition_name]
                return self._fire_transition(
                    from_phase=fired.from_phase,
                    target_phase=edge["target_phase"],
                    transition_name=fired.transition_name,
                    on_transition=edge.get("on_transition"),
                    simulation_data=simulation_data,
                    spacecraft=spacecraft,
                    cpp_already_updated=True,
                )

        # Mixed or pure-Python ordered evaluation
        for transition_name, transition in self.transitions[current_phase].items():
            cond = transition["condition"]
            if isinstance(cond, TransitionConditionBase):
                triggered = cond.evaluate(
                    simulation_data,
                    spacecraft=spacecraft,
                    current_phase_name=current_phase,
                    phase_entry_time=self.phase_entry_time,
                )
            else:
                triggered = bool(cond(simulation_data))

            if triggered:
                return self._fire_transition(
                    from_phase=current_phase,
                    target_phase=transition["target_phase"],
                    transition_name=transition_name,
                    on_transition=transition.get("on_transition"),
                    simulation_data=simulation_data,
                    spacecraft=spacecraft,
                    cpp_already_updated=False,
                )

        return False, None