import warnings

import numpy as np

from argos.actuators.actuators_base import ActuatorBase
from argos.general.dataclasses import ActuatorOutput

_ZERO_VEC = np.zeros(3, dtype=float)
_ZERO_VEC.setflags(write=False)


class RCSThruster(ActuatorBase):
    def __init__(
        self,
        nominal_thrust: float,
        position: np.ndarray | None = None,
        direction: np.ndarray | None = None,
        command_mode: str = "PWM",
        modulation_window: float = 0.5,
        minimum_on_time: float = 0.01,
        activation_threshold: float = 0.0,
        override_torque_value: float | None = None,
        name: str = None,
    ):
        """
        Model a spacecraft reaction control system (RCS) thruster.

        The thruster generates force along a specified direction and the
        corresponding torque about the spacecraft center of mass. Commands can
        be executed using either pulse-width modulation (PWM) or bang-bang
        control.

        Parameters
        ----------
        nominal_thrust : float
            Nominal thrust produced by the thruster [N].
        position : ndarray, shape (3,), optional
            Thruster position relative to the spacecraft center of mass [m].
            Defaults to the origin.
        direction : ndarray, shape (3,), optional
            Thrust direction vector. The vector is normalized during initialization. Defaults to the positive X-axis.
        command_mode : str, optional
            Command execution mode. Supported values are ``"PWM"`` and
            ``"bangbang"``.
        modulation_window : float, optional
            Duration of the PWM modulation window [s].
        minimum_on_time : float, optional
            Minimum valve opening time required to activate the thrusfter [s].
        activation_threshold : float, optional
            Minimum commanded force required to activate the thruster in
            bang-bang mode [N].
        override_torque_value : float, optional
            Torque value used instead of the torque computed from the
            thruster position and generated force.
        name : str, optional
            Thruster identifier.
        """

        super().__init__(name=name)

        self.nominal_thrust = nominal_thrust
        if position is None:
            self.position = np.zeros(3, dtype=float)  # Default position at the origin
        else:
            self.position = np.asarray(position, dtype=float)

        if direction is None:
            self.direction = np.array(
                [1.0, 0.0, 0.0], dtype=float
            )  # Default direction along the X-axis
        else:
            self.direction = np.asarray(direction, dtype=float)

        self.command_mode = command_mode

        self.modulation_window = modulation_window
        self.minimum_on_time = minimum_on_time

        self.activation_threshold = activation_threshold

        dir_norm = float(np.linalg.norm(self.direction))
        if dir_norm == 0.0:
            raise ValueError("Direction vector cannot be zero.")
        self.direction = self.direction / dir_norm  # Normalize the direction vector

        self.override_torque_value = override_torque_value
        if self.override_torque_value is None:
            self.override_torque = False
        else:
            self.override_torque = True

        self._check_initialization()

        self._nominal_force_vec = np.ascontiguousarray(
            self.nominal_thrust * self.direction, dtype=float
        )
        if self.override_torque:
            self._nominal_torque_vec = np.ascontiguousarray(
                self.override_torque_value * self.direction, dtype=float
            )
        else:
            self._nominal_torque_vec = np.ascontiguousarray(
                np.cross(self.position, self._nominal_force_vec), dtype=float
            )

        # ==========================================================
        # Internal actuator state
        # ==========================================================

        self.on_time = 0.0
        self.command_active = False

        self._cpp_bank = None
        self._cpp_index = -1
        self._cpp_sync_faults_cb = None
        self._cpp_use_python_faults = False
        self._command_time = 0.0

        if self.command_mode == "PWM":
            self._compute_command = self._compute_pwm_command
            self._update_method = self._update_pwm_method

        elif self.command_mode == "bangbang":
            self._compute_command = self._compute_bangbang_command
            self._update_method = self._update_bangbang_method

    @property
    def command_time(self) -> float | None:
        if self._cpp_bank is not None:
            return self._cpp_bank.get_command_time(self._cpp_index)
        return self._command_time

    @command_time.setter
    def command_time(self, value: float | None):
        if self._cpp_bank is not None:
            self._cpp_bank.set_command_time(
                self._cpp_index,
                None if value is None else float(value),
            )
        else:
            self._command_time = value

    def _attach_cpp_bank(self, bank, index: int, sync_faults_cb):
        if self._cpp_bank is not None:
            self._detach_cpp_bank()
        cmd_time = self._command_time
        bank.set_command(index, float(self.on_time), bool(self.command_active))
        if cmd_time is not None:
            bank.set_command_time(index, float(cmd_time))
        self._cpp_bank = bank
        self._cpp_index = index
        self._cpp_sync_faults_cb = sync_faults_cb
        self._cpp_use_python_faults = False

    def _detach_cpp_bank(self):
        if self._cpp_bank is None:
            return
        self._command_time = self._cpp_bank.get_command_time(self._cpp_index)
        raw_f, raw_tau = self._cpp_bank.get_raw_output(self._cpp_index)
        self._actual_force = np.array(raw_f, dtype=float, copy=True)
        self._actual_torque = np.array(raw_tau, dtype=float, copy=True)
        self._cpp_bank = None
        self._cpp_index = -1
        self._cpp_sync_faults_cb = None
        self._cpp_use_python_faults = False

    def _check_initialization(self):
        if self.nominal_thrust < 0:
            raise ValueError("Nominal thrust must be positive.")

        if self.override_torque and self.override_torque_value is not None:
            if np.any(np.asarray(self.override_torque_value) < 0):
                raise ValueError("Override torque value must be positive.")

            if np.linalg.norm(self.direction) == 0:
                raise ValueError("Direction vector cannot be zero when override torque is enabled.")

        if self.modulation_window <= 0:
            raise ValueError("Modulation window must be positive.")

        if self.minimum_on_time < 0:
            raise ValueError("Minimum on time must be non-negative.")

        if self.activation_threshold < 0:
            raise ValueError("Activation threshold must be non-negative.")

        if self.command_mode not in ["PWM", "bangbang"]:
            raise ValueError("Command mode must be either 'PWM' or 'bangbang'.")

        if self.minimum_on_time > self.modulation_window:
            raise ValueError("Minimum on time cannot be greater than modulation window.")

        if np.linalg.norm(self.direction) == 0:
            raise ValueError("Direction vector cannot be zero.")

    def set_command(
        self, desired_force: float
    ):  # Saves the value of force or torque command for later application.
        """
        Set the commanded thrust force.

        The commanded force is converted into the configured actuator command
        mode. Negative force commands are clipped to zero after issuing a
        warning.

        Parameters
        ----------
        desired_force : float
            Commanded thrust force [N].

        Raises
        ------
        ValueError
            If `desired_force` is not a scalar value.
        """
        if isinstance(desired_force, bool) or not isinstance(
            desired_force, (int, float, np.floating, np.integer)
        ):
            if not np.isscalar(desired_force):
                raise ValueError("Desired force must be a scalar value.")

        if desired_force < 0:
            warnings.warn(
                "Warning: Desired force is negative. Setting to zero. Check the control allocation logic.",
                stacklevel=2,
            )
            desired_force = 0.0

        self._compute_command(desired_force)
        if self._cpp_bank is not None:
            self._cpp_bank.set_command(
                self._cpp_index, float(self.on_time), bool(self.command_active)
            )
        else:
            self._command_time = None

    def update(self, local_time: float):
        """
        Update the thruster output for the current simulation time.

        If the actuator command is inactive, the generated force and torque are
        reset to zero. Otherwise, the configured command execution method is
        evaluated using the current local time.

        Parameters
        ----------
        local_time : float
            Current actuator-local simulation time [s].
        """
        if self._cpp_bank is not None:
            if self._cpp_sync_faults_cb is not None:
                self._cpp_sync_faults_cb()
            self._cpp_bank.update_single(self._cpp_index, float(local_time))
            return

        if not self.command_active:
            self._actual_force = _ZERO_VEC
            self._actual_torque = _ZERO_VEC
            return

        if self._command_time is None:
            self._command_time = local_time

        self._update_method(local_time)

    def get_output(self) -> ActuatorOutput:
        """
        Return the current actuator output.

        Returns
        -------
        ActuatorOutput
            Current force and torque generated by the actuator.
        """
        if self._cpp_bank is not None:
            if self._cpp_sync_faults_cb is not None:
                self._cpp_sync_faults_cb()
            if self._cpp_use_python_faults:
                raw_f, raw_tau = self._cpp_bank.get_raw_output(self._cpp_index)
                return self.fault_injector.apply(
                    ActuatorOutput(force=raw_f, torque=raw_tau),
                    context=None,
                )
            out_f, out_tau = self._cpp_bank.get_output(self._cpp_index)
            return ActuatorOutput(force=out_f, torque=out_tau)
        return super().get_output()

    # ==========================================================
    # Internal command models
    # ==========================================================

    def _compute_pwm_command(self, commanded_input: float):
        """
        Compute PWM valve opening time.
        """
        if self.override_torque:
            duty_cycle = commanded_input / self.override_torque_value
        else:
            duty_cycle = commanded_input / self.nominal_thrust

        if duty_cycle < 0.0:
            duty_cycle = 0.0
        elif duty_cycle > 1.0:
            duty_cycle = 1.0

        self.on_time = float(duty_cycle * self.modulation_window)
        self.command_active = True

        if self.on_time < self.minimum_on_time:
            self.on_time = 0.0
            self.command_active = False

    def _compute_bangbang_command(self, commanded_input: float):
        """
        Compute bang-bang firing state.
        """
        self.command_active = bool(commanded_input >= self.activation_threshold)

    def _update_pwm_method(self, local_time: float):
        if (local_time - self._command_time) < self.on_time:
            self._actual_force = self._nominal_force_vec
            self._actual_torque = self._nominal_torque_vec
        else:
            self._actual_force = _ZERO_VEC
            self._actual_torque = _ZERO_VEC

    def _update_bangbang_method(self, local_time: float):
        if self.command_active:
            self._actual_force = self._nominal_force_vec
            self._actual_torque = self._nominal_torque_vec
        else:
            self._actual_force = _ZERO_VEC
            self._actual_torque = _ZERO_VEC

    def print_information(self):
        """
        Print the thruster configuration and current actuator status.

        The displayed information includes actuator availability and control
        status, nominal thrust, position, thrust direction, command mode,
        timing parameters, activation threshold, and torque override settings.
        """
        print("RCS Thruster Information:")
        print(f"Is controllable: {self.controllable}")
        print(f"Is available: {self.available}")
        print(f"Has been used: {self.used}")
        print(f"Nominal Thrust: {self.nominal_thrust} N")
        print(f"Position: {self.position}")
        print(f"Direction: {self.direction}")
        print(f"Command Mode: {self.command_mode}")
        print(f"Modulation Window: {self.modulation_window} s")
        print(f"Minimum On Time: {self.minimum_on_time} s")
        print(f"Activation Threshold: {self.activation_threshold} N")
        print("Override Torque Enabled: {}".format("Yes" if self.override_torque else "No"))
        if self.override_torque:
            print(f"Override Torque Value: {self.override_torque_value} Nm")
