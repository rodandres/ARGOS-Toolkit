import math
from argos.propagators.propagator_base import TranslationalPropagatorBase, RotationalPropagatorBase
import numpy as np
from time import perf_counter
from argos.solvers.solvers_base import solve, CPP_RK45_STATS
from argos.propagators.dynamic_models import (
    quaternion_dynamics,
    cr3bp,
    rel2bp,
    newton
)

from argos.frames.frames import ECI_frame, CR3BP_ROTATING_frame, NONE_frame
from argos.frames.frames_base import Frame

from argos import _cpp

from typing import TYPE_CHECKING, Self
if TYPE_CHECKING:
    from argos.core.spacecraft import Spacecraft
    from argos.general.dataclasses import SimulationData
    from argos.environments.environment_base import EnvironmentBase

from argos.general.dataclasses import PerturbationData
from argos.general_tools import compare_frames

_ZERO_VEC3 = np.zeros(3, dtype=np.float64)
_ZERO_VEC3.flags.writeable = False


def _copy_writable_vec(arr, size: int) -> np.ndarray:
    """Return a fresh writable C-contiguous float64 copy to avoid mutating aliased buffers."""
    if (
        isinstance(arr, np.ndarray)
        and arr.dtype == np.float64
        and arr.shape == (size,)
        and arr.flags.c_contiguous
    ):
        return arr.copy()
    return np.ascontiguousarray(arr, dtype=np.float64).copy()


def _is_zero_vec3(vec) -> bool:
    return vec[0] == 0.0 and vec[1] == 0.0 and vec[2] == 0.0


class NativeRotationalPropagator(RotationalPropagatorBase):
    """
    Propagate spacecraft rotational dynamics using a native numerical solver.

    The rotational state consists of the attitude quaternion and angular
    velocity. Quaternion dynamics are integrated together with the rigid-body
    rotational equations of motion.

    Parameters
    ----------
    integration_method : str, optional
        Numerical solver identifier (``"CPP_RK45"``, ``"NATIVE_RK45"``, or
        ``"SCIPY_RK45"``). Defaults to ``"CPP_RK45"``.
    propagation_frame : Frame, optional
        Reference frame in which rotational dynamics are propagated.
        Defaults to ``ECI_frame``.
    """
    def __init__(self, integration_method: str = "CPP_RK45", propagation_frame: Frame = ECI_frame):
        super().__init__(integration_method)

        if self.using_cpp:
            self.dynamic_model = "QUATERNION_DYNAMICS"
        else:
            self.dynamic_model = quaternion_dynamics

        self._check_propagation_frame(propagation_frame)

        self.propagation_frame = propagation_frame

        # ================================================================
        # Profiling & Solver Stats
        # ================================================================

        self.enable_profiling = True
        self.record_solver_stats = False

        self.profile = {
            "prepare": 0.0,
            "solve": 0.0,
            "state_end": 0.0,
            "state_assignment": 0.0,
            "evaluate_dynamics": 0.0,
            "acceleration_assignment": 0.0,
            "calls": 0,
        }

    def _check_propagation_frame(self, frame):
        if isinstance(frame, Frame):
            return
        else:
            raise TypeError(
                f"Invalid propagation frame: {frame}. "
                f"Expected a Frame object."
            )

    def evaluate_dynamics(
        self,
        t_end,
        state_end,
        I,
        I_inv,
        exerted_torque,
        disturbance_torque,
    ):
        """
        Evaluate the rotational dynamics at a given state.

        When the C++ backend is active, the state is explicitly converted
        to a contiguous float64 NumPy array before crossing the pybind11
        boundary.
        """

        if self.using_cpp:

            state_end = np.ascontiguousarray(
                state_end,
                dtype=np.float64,
            )

            derivative = _cpp.evaluate_rotational_dynamics(
                state_end,
                t_end,
                I,
                I_inv,
                exerted_torque,
                disturbance_torque,
                self.dynamic_model,
            )

            return derivative

        else:

            derivative = self.dynamic_model(
                t_end,
                state_end,
                I,
                I_inv,
                exerted_torque,
                disturbance_torque,
            )

        return derivative

    def propagate(
            self,
            spacecraft: Spacecraft,
            simulation_data: SimulationData,
            environment: EnvironmentBase,
        ):
        """
        Propagate the spacecraft rotational state over the current
        propagation interval.

        Parameters
        ----------
        spacecraft : Spacecraft
            Spacecraft whose rotational state is propagated.
        simulation_data : SimulationData
            Current simulation data and maximum simulation time.
        environment : EnvironmentBase
            Environment model associated with the simulation.
        """
        do_profile = self.enable_profiling
        if do_profile:
            t0_prof = perf_counter()

        sc_data = spacecraft.spacecraft_data
        true_state = sc_data.true_state
        exerted_data = sc_data.exerted_data

        I = spacecraft.inertia_tensor
        I_inv = spacecraft.inertia_tensor_inv
        exerted_torque = exerted_data.torque
        exerted_torque_frame = exerted_data.frame
        prop_frame = self.propagation_frame

        disturbance_torque = environment.get_perturbation_torque()

        t_now = float(sc_data.t)
        dt = float(sc_data.current_propagation_dt)
        t_end = t_now + dt
        max_t = float(simulation_data.max_sim_time)
        if t_end > max_t:
            t_end = max_t

        # ================================================================
        # Fast C++ stepper path (copy-on-write isolation via refcount check)
        # ================================================================
        if self.using_cpp:
            if do_profile:
                t1_prof = perf_counter()
                self.profile["prepare"] += t1_prof - t0_prof

            diff = t_end - t_now
            if diff < 0.0:
                diff = -diff
            h_max = diff if diff > dt else dt
            if h_max < 1e-6:
                h_max = 1e-6

            record_stats = self.record_solver_stats
            if record_stats:
                t_solve_start = perf_counter()

            stats = _cpp.step_rotational_state(
                true_state,
                t_now,
                t_end,
                I,
                I_inv,
                exerted_torque,
                exerted_torque_frame is prop_frame,
                spacecraft.transforms_manager,
                exerted_torque_frame,
                prop_frame,
                disturbance_torque,
                dt,
                1e-6,
                h_max,
                1e-6,
                1e-9,
                False,
                100000,
                record_stats,
            )

            if record_stats and stats is not None:
                nfev, accepted_steps, rejected_steps = stats
                CPP_RK45_STATS.add(
                    nfev=int(nfev),
                    accepted_steps=int(accepted_steps),
                    rejected_steps=int(rejected_steps),
                    elapsed_time=perf_counter() - t_solve_start,
                )

            if do_profile:
                t2_prof = perf_counter()
                self.profile["solve"] += t2_prof - t1_prof
                self.profile["calls"] += 1
            return

        # ================================================================
        # Pure-Python / SciPy solver path
        # ================================================================
        if exerted_torque_frame is prop_frame or _is_zero_vec3(exerted_torque):
            exerted_torque_transformed = exerted_torque
        else:
            exerted_torque_transformed = spacecraft.transforms_manager.transform_vector(
                exerted_torque,
                source_frame=exerted_torque_frame,
                target_frame=prop_frame,
            )
        disturbance_torque_transformed = disturbance_torque
        q = true_state.attitude
        omega = true_state.angular_velocity
        state = np.concatenate((q, omega))

        if do_profile:
            t1_prof = perf_counter()
            self.profile["prepare"] += t1_prof - t0_prof

        sol = solve(
            self.dynamic_model,
            [t_now, t_end],
            state,
            self.integration_method,
            args=(
                I,
                I_inv,
                exerted_torque_transformed,
                disturbance_torque_transformed,
            ),
            h0=dt,
            h_adaptative=False,
        )

        if do_profile:
            t2_prof = perf_counter()
            self.profile["solve"] += t2_prof - t1_prof

        state_end = sol.y[:, -1]

        if do_profile:
            t3_prof = perf_counter()
            self.profile["state_end"] += t3_prof - t2_prof

        q_end = state_end[0:4]
        q_norm = math.sqrt(
            float(q_end[0]) * float(q_end[0])
            + float(q_end[1]) * float(q_end[1])
            + float(q_end[2]) * float(q_end[2])
            + float(q_end[3]) * float(q_end[3])
        )
        true_state.attitude = q_end / q_norm
        true_state.angular_velocity = state_end[4:7]

        if do_profile:
            t4_prof = perf_counter()
            self.profile["state_assignment"] += t4_prof - t3_prof

        angular_acceleration = self.evaluate_dynamics(
            t_end,
            state_end,
            I,
            I_inv,
            exerted_torque_transformed,
            disturbance_torque_transformed,
        )[4:7]

        if do_profile:
            t5_prof = perf_counter()
            self.profile["evaluate_dynamics"] += t5_prof - t4_prof

        true_state.angular_acceleration = angular_acceleration

        if do_profile:
            t6_prof = perf_counter()
            self.profile["acceleration_assignment"] += t6_prof - t5_prof
            self.profile["calls"] += 1

    # ====================================================================
    # Profiling
    # ====================================================================

    def reset_profile(self):
        """Reset all accumulated propagation profiling measurements."""

        self.profile = {
            "prepare": 0.0,
            "solve": 0.0,
            "state_end": 0.0,
            "state_assignment": 0.0,
            "evaluate_dynamics": 0.0,
            "acceleration_assignment": 0.0,
            "calls": 0,
        }

    def print_profile(self):
        """
        Print the accumulated profiling results.

        The reported percentages are relative to the total measured
        time inside ``propagate()``.
        """

        calls = self.profile["calls"]

        if calls == 0:
            print("\nNo propagation calls were recorded.")
            return

        timings = {
            key: value
            for key, value in self.profile.items()
            if key != "calls"
        }

        total = sum(timings.values())

        print()
        print("=" * 72)
        print("NativeRotationalPropagator Profile")
        print("=" * 72)

        print(f"Calls: {calls}")
        print()

        print(
            f"{'Stage':<25}"
            f"{'Time [s]':>12}"
            f"{'Percent':>12}"
            f"{'Per call [ms]':>16}"
        )

        print("-" * 72)

        for key, value in timings.items():

            percentage = (
                100.0 * value / total
                if total > 0.0
                else 0.0
            )

            per_call = (
                1000.0 * value / calls
                if calls > 0
                else 0.0
            )

            print(
                f"{key:<25}"
                f"{value:>12.6f}"
                f"{percentage:>11.2f}%"
                f"{per_call:>16.6f}"
            )

        print("-" * 72)

        print(
            f"{'TOTAL':<25}"
            f"{total:>12.6f}"
            f"{100.0:>11.2f}%"
            f"{1000.0 * total / calls:>16.6f}"
        )

        print("=" * 72)

    def initialize(self, simulation_data):
        """
        Initialize the native rotational propagator.

        Parameters
        ----------
        simulation_data : SimulationData
            Current simulation data used during initialization.
        """
        # Implement any initialization logic needed for the native rotational propagator
        pass

SUPPORTED_DYNAMICS = ["REL2BP", "CR3BP", "NEWTON"]


class NativeTranslationalPropagator(TranslationalPropagatorBase):
    """
    Propagate spacecraft translational dynamics using a native numerical
    solver.

    The propagator supports two-body relative dynamics (``"REL2BP"``), the
    circular restricted three-body problem (``"CR3BP"``), and a pure Newtonian
    force model with externally applied forces.

    Parameters
    ----------
    orbital_model : str, optional
        Orbital dynamics model identifier (e.g., ``"REL2BP"``, ``"CR3BP"``,
        or ``None`` for force-only Newtonian dynamics).
    integration_method : str, optional
        Numerical solver identifier (``"CPP_RK45"``, ``"NATIVE_RK45"``, or
        ``"SCIPY_RK45"``). Defaults to ``"CPP_RK45"``.
    propagation_frame : Frame or str, optional
        Reference frame used for translational propagation. If ``None``, a
        default frame matching ``orbital_model`` is selected.
    """

    def __init__(
        self,
        orbital_model: str | None = None,
        integration_method: str = "CPP_RK45",
        propagation_frame: str | None = None
    ):
        super().__init__(integration_method)

        self.dynamic_model = None
        self.orbital_model = None
        self.orbital_model_arguments = ()
        self.propagation_frame = None
        self._cpp_orbital_model_code = 0
        self._cpp_mu = 0.0
        self._cpp_length_factor = 1.0
        self._cpp_time_factor = 1.0

        self._set_orbital_model(orbital_model)
        if propagation_frame is not None:
            if not isinstance(propagation_frame, Frame):
                raise TypeError(
                    f"Invalid propagation frame: {propagation_frame}. "
                    f"Expected a Frame object."
                )
            self.propagation_frame = propagation_frame
        self._set_dynamics()

        # ================================================================
        # Profiling & Solver Stats
        # ================================================================

        self.enable_profiling = True
        self.record_solver_stats = False

        self.profile = {
            "prepare": 0.0,
            "solve": 0.0,
            "state_end": 0.0,
            "state_assignment": 0.0,
            "evaluate_dynamics": 0.0,
            "acceleration_assignment": 0.0,
            "calls": 0,
        }

    # ====================================================================
    # Configuration
    # ====================================================================

    def _set_orbital_model(self, orbital_model: str | None):
        """
        Select the translational dynamics model.

        Parameters
        ----------
        orbital_model : str, optional
            Dynamics model to use.

        Raises
        ------
        ValueError
            If the selected dynamics model is not supported.
        """

        if (
            orbital_model not in SUPPORTED_DYNAMICS
            and orbital_model is not None
        ):
            raise ValueError(
                f"Unsupported dynamics model: {orbital_model}. "
                f"Supported models are: {SUPPORTED_DYNAMICS}"
            )

        if orbital_model == "REL2BP":

            self.orbital_model = rel2bp

            if self.using_cpp:
                self.orbital_model = "REL2BP"

            mu = 6.67430e-11 * 5.972e24

            self.orbital_model_arguments = (mu,)
            self._cpp_orbital_model_code = 1
            self._cpp_mu = float(mu)
            self._cpp_length_factor = 1.0
            self._cpp_time_factor = 1.0
            self.propagation_frame = ECI_frame

        elif orbital_model == "CR3BP":

            self.orbital_model = cr3bp

            if self.using_cpp:
                self.orbital_model = "CR3BP"

            # Earth-Moon CR3BP parameters
            mu = 1.215e-2
            length_factor = 384400.0e3
            time_factor = (
                27.321661 / (2.0 * np.pi) * 24 * 3600
            )

            self.orbital_model_arguments = (
                mu,
                length_factor,
                time_factor,
            )
            self._cpp_orbital_model_code = 2
            self._cpp_mu = float(mu)
            self._cpp_length_factor = float(length_factor)
            self._cpp_time_factor = float(time_factor)

            self.propagation_frame = CR3BP_ROTATING_frame

        else:
            self._cpp_orbital_model_code = 0
            self._cpp_mu = 0.0
            self._cpp_length_factor = 1.0
            self._cpp_time_factor = 1.0
            self.propagation_frame = NONE_frame
            
    def _set_dynamics(self):

        if self.using_cpp:
            self.dynamic_model = "NEWTON"
        else:
            self.dynamic_model = newton

    # ====================================================================
    # Dynamics evaluation
    # ====================================================================

    def evaluate_dynamics(
        self,
        t_end,
        state_end,
        mass,
        exerted_force,
        disturbance_force,
    ):
        """
        Evaluate the translational dynamics at a given state.

        When the C++ backend is active, the state is explicitly converted
        to a contiguous float64 NumPy array before crossing the pybind11
        boundary.
        """

        if self.using_cpp:

            if self.orbital_model == "CR3BP":

                mu, length_factor, time_factor = (
                    self.orbital_model_arguments
                )

            elif self.orbital_model == "REL2BP":

                mu = self.orbital_model_arguments[0]
                length_factor = 1.0
                time_factor = 1.0

            else:

                mu = 0.0
                length_factor = 1.0
                time_factor = 1.0

            state_end = np.ascontiguousarray(
                state_end,
                dtype=np.float64,
            )

            derivative = _cpp.evaluate_translational_dynamics(
                state_end,
                t_end,
                mass,
                exerted_force,
                disturbance_force,
                self.dynamic_model,
                self.orbital_model,
                mu,
                length_factor,
                time_factor,
            )

            return derivative

        else:

            derivative = self.dynamic_model(
                t_end,
                state_end,
                mass,
                exerted_force,
                disturbance_force,
                self.orbital_model,
                self.orbital_model_arguments,
            )

        return derivative

    # ====================================================================
    # Propagation
    # ====================================================================

    def propagate(
        self,
        spacecraft,
        simulation_data,
        environment,
    ):
        """
        Propagate the spacecraft translational state over the current
        propagation interval.

        Parameters
        ----------
        spacecraft : Spacecraft
            Spacecraft whose translational state is propagated.
        simulation_data : SimulationData
            Current simulation data and maximum simulation time.
        environment : EnvironmentBase
            Environment model associated with the simulation.
        """
        do_profile = self.enable_profiling
        if do_profile:
            t0_prof = perf_counter()

        sc_data = spacecraft.spacecraft_data
        true_state = sc_data.true_state
        exerted_data = sc_data.exerted_data

        mass = float(spacecraft.mass)
        exerted_force = exerted_data.force
        exerted_force_frame = exerted_data.frame
        prop_frame = self.propagation_frame

        t_now = float(sc_data.t)
        dt = float(sc_data.current_propagation_dt)
        t_end = t_now + dt
        max_t = float(simulation_data.max_sim_time)
        if t_end > max_t:
            t_end = max_t

        # ================================================================
        # Fast C++ stepper path (copy-on-write isolation via refcount check)
        # ================================================================
        if self.using_cpp:
            if do_profile:
                t1_prof = perf_counter()
                self.profile["prepare"] += t1_prof - t0_prof

            diff = t_end - t_now
            if diff < 0.0:
                diff = -diff
            h_max = diff if diff > dt else dt
            if h_max < 1e-6:
                h_max = 1e-6

            record_stats = self.record_solver_stats
            if record_stats:
                t_solve_start = perf_counter()

            stats = _cpp.step_translational_state(
                true_state,
                t_now,
                t_end,
                mass,
                exerted_force,
                exerted_force_frame is prop_frame,
                spacecraft.transforms_manager,
                exerted_force_frame,
                prop_frame,
                _ZERO_VEC3,
                self._cpp_orbital_model_code,
                self._cpp_mu,
                self._cpp_length_factor,
                self._cpp_time_factor,
                dt,
                1e-6,
                h_max,
                1e-6,
                1e-9,
                True,
                100000,
                record_stats,
            )

            if record_stats and stats is not None:
                nfev, accepted_steps, rejected_steps = stats
                CPP_RK45_STATS.add(
                    nfev=int(nfev),
                    accepted_steps=int(accepted_steps),
                    rejected_steps=int(rejected_steps),
                    elapsed_time=perf_counter() - t_solve_start,
                )

            if do_profile:
                t2_prof = perf_counter()
                self.profile["solve"] += t2_prof - t1_prof
                self.profile["calls"] += 1
            return

        # ================================================================
        # Pure-Python / SciPy solver path
        # ================================================================
        if exerted_force_frame is prop_frame or _is_zero_vec3(exerted_force):
            exerted_force_transformed = exerted_force
        else:
            exerted_force_transformed = spacecraft.transforms_manager.transform_vector(
                exerted_force,
                source_frame=exerted_force_frame,
                target_frame=prop_frame,
            )
        disturbance_force_transformed = _ZERO_VEC3
        position = true_state.position
        velocity = true_state.velocity
        state = np.concatenate((position, velocity))

        if do_profile:
            t1_prof = perf_counter()
            self.profile["prepare"] += t1_prof - t0_prof

        sol = solve(
            self.dynamic_model,
            [t_now, t_end],
            state,
            self.integration_method,
            args=(
                mass,
                exerted_force_transformed,
                disturbance_force_transformed,
                self.orbital_model,
                self.orbital_model_arguments,
            ),
            h0=dt,
            h_adaptative=True,
        )

        if do_profile:
            t2_prof = perf_counter()
            self.profile["solve"] += t2_prof - t1_prof

        state_end = sol.y[:, -1]

        if do_profile:
            t3_prof = perf_counter()
            self.profile["state_end"] += t3_prof - t2_prof

        true_state.position = state_end[0:3]
        true_state.velocity = state_end[3:6]

        if do_profile:
            t4_prof = perf_counter()
            self.profile["state_assignment"] += t4_prof - t3_prof

        acceleration = self.evaluate_dynamics(
            t_end,
            state_end,
            mass,
            exerted_force_transformed,
            disturbance_force_transformed,
        )[3:6]

        if do_profile:
            t5_prof = perf_counter()
            self.profile["evaluate_dynamics"] += t5_prof - t4_prof

        true_state.acceleration = acceleration

        if do_profile:
            t6_prof = perf_counter()
            self.profile["acceleration_assignment"] += t6_prof - t5_prof
            self.profile["calls"] += 1

    # ====================================================================
    # Profiling
    # ====================================================================

    def reset_profile(self):
        """Reset all accumulated propagation profiling measurements."""

        self.profile = {
            "prepare": 0.0,
            "solve": 0.0,
            "state_end": 0.0,
            "state_assignment": 0.0,
            "evaluate_dynamics": 0.0,
            "acceleration_assignment": 0.0,
            "calls": 0,
        }

    def print_profile(self):
        """
        Print the accumulated profiling results.

        The reported percentages are relative to the total measured
        time inside ``propagate()``.
        """

        calls = self.profile["calls"]

        if calls == 0:
            print("\nNo propagation calls were recorded.")
            return

        timings = {
            key: value
            for key, value in self.profile.items()
            if key != "calls"
        }

        total = sum(timings.values())

        print()
        print("=" * 72)
        print("NativeTranslationalPropagator Profile")
        print("=" * 72)

        print(f"Calls: {calls}")
        print()

        print(
            f"{'Stage':<25}"
            f"{'Time [s]':>12}"
            f"{'Percent':>12}"
            f"{'Per call [ms]':>16}"
        )

        print("-" * 72)

        for key, value in timings.items():

            percentage = (
                100.0 * value / total
                if total > 0.0
                else 0.0
            )

            per_call = (
                1000.0 * value / calls
                if calls > 0
                else 0.0
            )

            print(
                f"{key:<25}"
                f"{value:>12.6f}"
                f"{percentage:>11.2f}%"
                f"{per_call:>16.6f}"
            )

        print("-" * 72)

        print(
            f"{'TOTAL':<25}"
            f"{total:>12.6f}"
            f"{100.0:>11.2f}%"
            f"{1000.0 * total / calls:>16.6f}"
        )

        print("=" * 72)