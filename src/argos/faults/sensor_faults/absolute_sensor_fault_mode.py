import copy
import os

import numpy as np

from argos.faults.fault_base import FaultMode
from argos.general_tools import get_state_at


class AbsoluteSensorCompleteLoss(FaultMode):
    """
    Fault mode that simulates a complete loss of sensor output.

    When activated, the fault mode returns a zeroed array of the same shape as
    the input value for all applications until the fault is deactivated.
    """

    def __init__(
        self,
        spacecraft_position_loss=True,
        spacecraft_velocity_loss=True,
        spacecraft_acceleration_loss=True,
        spacecraft_attitude_loss=True,
        spacecraft_angular_velocity_loss=True,
        spacecraft_angular_acceleration_loss=True,
        target_position_loss=True,
        target_velocity_loss=True,
        target_acceleration_loss=True,
        target_attitude_loss=True,
        target_angular_velocity_loss=True,
        target_angular_acceleration_loss=True,
    ):
        super().__init__()

        self.spacecraft_position_loss = spacecraft_position_loss
        self.spacecraft_velocity_loss = spacecraft_velocity_loss
        self.spacecraft_acceleration_loss = spacecraft_acceleration_loss
        self.spacecraft_attitude_loss = spacecraft_attitude_loss
        self.spacecraft_angular_velocity_loss = spacecraft_angular_velocity_loss
        self.spacecraft_angular_acceleration_loss = spacecraft_angular_acceleration_loss
        self.target_position_loss = target_position_loss
        self.target_velocity_loss = target_velocity_loss
        self.target_acceleration_loss = target_acceleration_loss
        self.target_attitude_loss = target_attitude_loss
        self.target_angular_velocity_loss = target_angular_velocity_loss
        self.target_angular_acceleration_loss = target_angular_acceleration_loss

    def on_activate(self):
        """
        Activate the fault mode.
        """
        pass

    def on_deactivate(self):
        """
        Deactivate the fault mode.
        """
        pass

    def apply(self, value, context=None):
        """
        Apply the complete sensor loss fault to an input value.

        Parameters
        ----------
        value : np.ndarray
            Sensor value to be affected by the fault.
        context : object, optional
            Additional context available to the fault mode. It is not used by
            this fault mode.

        Returns
        -------
        np.ndarray
            Zeroed array of the same shape as the input value.
        """
        sc_data = copy.deepcopy(value[0])
        target_data = copy.deepcopy(value[1])

        sc_pos = copy.deepcopy(sc_data[0])
        sc_vel = copy.deepcopy(sc_data[1])
        sc_acc = copy.deepcopy(sc_data[2])
        sc_att = copy.deepcopy(sc_data[3])
        sc_ang_vel = copy.deepcopy(sc_data[4])
        sc_ang_acc = copy.deepcopy(sc_data[5])
        target_pos = copy.deepcopy(target_data[0])
        target_vel = copy.deepcopy(target_data[1])
        target_acc = copy.deepcopy(target_data[2])
        target_att = copy.deepcopy(target_data[3])
        target_ang_vel = copy.deepcopy(target_data[4])
        target_ang_acc = copy.deepcopy(target_data[5])

        if self.spacecraft_position_loss:
            sc_pos *= 0
        if self.spacecraft_velocity_loss:
            sc_vel *= 0
        if self.spacecraft_acceleration_loss:
            sc_acc *= 0
        if self.spacecraft_attitude_loss:
            sc_att *= 0
        if self.spacecraft_angular_velocity_loss:
            sc_ang_vel *= 0
        if self.spacecraft_angular_acceleration_loss:
            sc_ang_acc *= 0
        if self.target_position_loss:
            target_pos *= 0
        if self.target_velocity_loss:
            target_vel *= 0
        if self.target_acceleration_loss:
            target_acc *= 0
        if self.target_attitude_loss:
            target_att *= 0
        if self.target_angular_velocity_loss:
            target_ang_vel *= 0
        if self.target_angular_acceleration_loss:
            target_ang_acc *= 0

        return [sc_pos, sc_vel, sc_acc, sc_att, sc_ang_vel, sc_ang_acc], [
            target_pos,
            target_vel,
            target_acc,
            target_att,
            target_ang_vel,
            target_ang_acc,
        ]


class AbsoluteSensorIncreasedNoise(FaultMode):
    """
    Fault mode that simulates increased noise in sensor output.

    When activated, the fault mode adds Gaussian noise to the input value for
    all applications until the fault is deactivated.
    """

    def __init__(
        self,
        spacecraft_position_noise_std_dev: float | np.ndarray | None = None,
        spacecraft_velocity_noise_std_dev: float | np.ndarray | None = None,
        spacecraft_acceleration_noise_std_dev: float | np.ndarray | None = None,
        spacecraft_attitude_noise_std_dev: float | np.ndarray | None = None,
        spacecraft_angular_velocity_noise_std_dev: float | np.ndarray | None = None,
        spacecraft_angular_acceleration_noise_std_dev: float | np.ndarray | None = None,
        target_position_noise_std_dev: float | np.ndarray | None = None,
        target_velocity_noise_std_dev: float | np.ndarray | None = None,
        target_acceleration_noise_std_dev: float | np.ndarray | None = None,
        target_attitude_noise_std_dev: float | np.ndarray | None = None,
        target_angular_velocity_noise_std_dev: float | np.ndarray | None = None,
        target_angular_acceleration_noise_std_dev: float | np.ndarray | None = None,
    ):
        super().__init__()

        if spacecraft_position_noise_std_dev is None:
            spacecraft_position_noise_std_dev = 0.0
        elif isinstance(spacecraft_position_noise_std_dev, (int, float)):
            spacecraft_position_noise_std_dev = np.array([spacecraft_position_noise_std_dev] * 3)

        if spacecraft_velocity_noise_std_dev is None:
            spacecraft_velocity_noise_std_dev = 0.0
        elif isinstance(spacecraft_velocity_noise_std_dev, (int, float)):
            spacecraft_velocity_noise_std_dev = np.array([spacecraft_velocity_noise_std_dev] * 3)

        if spacecraft_acceleration_noise_std_dev is None:
            spacecraft_acceleration_noise_std_dev = 0.0
        elif isinstance(spacecraft_acceleration_noise_std_dev, (int, float)):
            spacecraft_acceleration_noise_std_dev = np.array(
                [spacecraft_acceleration_noise_std_dev] * 3
            )

        if spacecraft_attitude_noise_std_dev is None:
            spacecraft_attitude_noise_std_dev = 0.0
        elif isinstance(spacecraft_attitude_noise_std_dev, (int, float)):
            spacecraft_attitude_noise_std_dev = np.array([spacecraft_attitude_noise_std_dev] * 4)

        if spacecraft_angular_velocity_noise_std_dev is None:
            spacecraft_angular_velocity_noise_std_dev = 0.0
        elif isinstance(spacecraft_angular_velocity_noise_std_dev, (int, float)):
            spacecraft_angular_velocity_noise_std_dev = np.array(
                [spacecraft_angular_velocity_noise_std_dev] * 3
            )

        if spacecraft_angular_acceleration_noise_std_dev is None:
            spacecraft_angular_acceleration_noise_std_dev = 0.0
        elif isinstance(spacecraft_angular_acceleration_noise_std_dev, (int, float)):
            spacecraft_angular_acceleration_noise_std_dev = np.array(
                [spacecraft_angular_acceleration_noise_std_dev] * 3
            )

        if target_position_noise_std_dev is None:
            target_position_noise_std_dev = 0.0
        elif isinstance(target_position_noise_std_dev, (int, float)):
            target_position_noise_std_dev = np.array([target_position_noise_std_dev] * 3)

        if target_velocity_noise_std_dev is None:
            target_velocity_noise_std_dev = 0.0
        elif isinstance(target_velocity_noise_std_dev, (int, float)):
            target_velocity_noise_std_dev = np.array([target_velocity_noise_std_dev] * 3)

        if target_acceleration_noise_std_dev is None:
            target_acceleration_noise_std_dev = 0.0
        elif isinstance(target_acceleration_noise_std_dev, (int, float)):
            target_acceleration_noise_std_dev = np.array([target_acceleration_noise_std_dev] * 3)

        if target_attitude_noise_std_dev is None:
            target_attitude_noise_std_dev = 0.0
        elif isinstance(target_attitude_noise_std_dev, (int, float)):
            target_attitude_noise_std_dev = np.array([target_attitude_noise_std_dev] * 4)

        if target_angular_velocity_noise_std_dev is None:
            target_angular_velocity_noise_std_dev = 0.0
        elif isinstance(target_angular_velocity_noise_std_dev, (int, float)):
            target_angular_velocity_noise_std_dev = np.array(
                [target_angular_velocity_noise_std_dev] * 3
            )

        if target_angular_acceleration_noise_std_dev is None:
            target_angular_acceleration_noise_std_dev = 0.0
        elif isinstance(target_angular_acceleration_noise_std_dev, (int, float)):
            target_angular_acceleration_noise_std_dev = np.array(
                [target_angular_acceleration_noise_std_dev] * 3
            )

        self.spacecraft_position_noise_std_dev = spacecraft_position_noise_std_dev
        self.spacecraft_velocity_noise_std_dev = spacecraft_velocity_noise_std_dev
        self.spacecraft_acceleration_noise_std_dev = spacecraft_acceleration_noise_std_dev
        self.spacecraft_attitude_noise_std_dev = spacecraft_attitude_noise_std_dev
        self.spacecraft_angular_velocity_noise_std_dev = spacecraft_angular_velocity_noise_std_dev
        self.spacecraft_angular_acceleration_noise_std_dev = (
            spacecraft_angular_acceleration_noise_std_dev
        )
        self.target_position_noise_std_dev = target_position_noise_std_dev
        self.target_velocity_noise_std_dev = target_velocity_noise_std_dev
        self.target_acceleration_noise_std_dev = target_acceleration_noise_std_dev
        self.target_attitude_noise_std_dev = target_attitude_noise_std_dev
        self.target_angular_velocity_noise_std_dev = target_angular_velocity_noise_std_dev
        self.target_angular_acceleration_noise_std_dev = target_angular_acceleration_noise_std_dev

    def on_activate(self):
        """
        Activate the fault mode.
        """
        pass

    def on_deactivate(self):
        """
        Deactivate the fault mode.
        """
        pass

    def apply(self, value, context=None):
        """
        Apply the increased noise fault to an input value.

        Parameters
        ----------
        value : np.ndarray
            Sensor value to be affected by the fault.
        context : object, optional
            Additional context available to the fault mode. It is not used by
            this fault mode.

        Returns
        -------
        np.ndarray
            Sensor value with added Gaussian noise.
        """

        sc_data = copy.deepcopy(value[0])
        target_data = copy.deepcopy(value[1])

        sc_pos = copy.deepcopy(sc_data[0])
        sc_vel = copy.deepcopy(sc_data[1])
        sc_acc = copy.deepcopy(sc_data[2])
        sc_att = copy.deepcopy(sc_data[3])
        sc_ang_vel = copy.deepcopy(sc_data[4])
        sc_ang_acc = copy.deepcopy(sc_data[5])
        target_pos = copy.deepcopy(target_data[0])
        target_vel = copy.deepcopy(target_data[1])
        target_acc = copy.deepcopy(target_data[2])
        target_att = copy.deepcopy(target_data[3])
        target_ang_vel = copy.deepcopy(target_data[4])
        target_ang_acc = copy.deepcopy(target_data[5])

        # Add Gaussian noise to each component based on the specified standard deviations
        sc_pos_noise = sc_pos + np.random.normal(
            0, self.spacecraft_position_noise_std_dev, sc_pos.shape
        )
        sc_vel_noise = sc_vel + np.random.normal(
            0, self.spacecraft_velocity_noise_std_dev, sc_vel.shape
        )
        sc_acc_noise = sc_acc + np.random.normal(
            0, self.spacecraft_acceleration_noise_std_dev, sc_acc.shape
        )
        sc_att_noise = sc_att + np.random.normal(
            0, self.spacecraft_attitude_noise_std_dev, sc_att.shape
        )
        sc_ang_vel_noise = sc_ang_vel + np.random.normal(
            0, self.spacecraft_angular_velocity_noise_std_dev, sc_ang_vel.shape
        )
        sc_ang_acc_noise = sc_ang_acc + np.random.normal(
            0, self.spacecraft_angular_acceleration_noise_std_dev, sc_ang_acc.shape
        )
        target_pos_noise = target_pos + np.random.normal(
            0, self.target_position_noise_std_dev, target_pos.shape
        )
        target_vel_noise = target_vel + np.random.normal(
            0, self.target_velocity_noise_std_dev, target_vel.shape
        )
        target_acc_noise = target_acc + np.random.normal(
            0, self.target_acceleration_noise_std_dev, target_acc.shape
        )
        target_att_noise = target_att + np.random.normal(
            0, self.target_attitude_noise_std_dev, target_att.shape
        )
        target_ang_vel_noise = target_ang_vel + np.random.normal(
            0, self.target_angular_velocity_noise_std_dev, target_ang_vel.shape
        )
        target_ang_acc_noise = target_ang_acc + np.random.normal(
            0, self.target_angular_acceleration_noise_std_dev, target_ang_acc.shape
        )

        sc_data_noisy = [
            sc_pos_noise,
            sc_vel_noise,
            sc_acc_noise,
            sc_att_noise,
            sc_ang_vel_noise,
            sc_ang_acc_noise,
        ]
        target_data_noisy = [
            target_pos_noise,
            target_vel_noise,
            target_acc_noise,
            target_att_noise,
            target_ang_vel_noise,
            target_ang_acc_noise,
        ]

        return sc_data_noisy, target_data_noisy


class AbsoluteSensorDelayedMeasurement(FaultMode):
    """
    Fault mode that simulates a delayed sensor measurement.

    When activated, the fault mode returns the input value from a previous
    time step for all applications until the fault is deactivated.
    """

    def __init__(
        self,
        delay_steps=3,
        delay_spacecraft_position=True,
        delay_spacecraft_velocity=True,
        delay_spacecraft_acceleration=True,
        delay_spacecraft_attitude=True,
        delay_spacecraft_angular_velocity=True,
        delay_spacecraft_angular_acceleration=True,
        delay_target_position=True,
        delay_target_velocity=True,
        delay_target_acceleration=True,
        delay_target_attitude=True,
        delay_target_angular_velocity=True,
        delay_target_angular_acceleration=True,
    ):
        super().__init__()

        self.delay_steps = delay_steps
        self.delay_spacecraft_position = delay_spacecraft_position
        self.delay_spacecraft_velocity = delay_spacecraft_velocity
        self.delay_spacecraft_acceleration = delay_spacecraft_acceleration
        self.delay_spacecraft_attitude = delay_spacecraft_attitude
        self.delay_spacecraft_angular_velocity = delay_spacecraft_angular_velocity
        self.delay_spacecraft_angular_acceleration = delay_spacecraft_angular_acceleration
        self.delay_target_position = delay_target_position
        self.delay_target_velocity = delay_target_velocity
        self.delay_target_acceleration = delay_target_acceleration
        self.delay_target_attitude = delay_target_attitude
        self.delay_target_angular_velocity = delay_target_angular_velocity
        self.delay_target_angular_acceleration = delay_target_angular_acceleration

    def on_activate(self):
        """
        Activate the fault mode.
        """

    def on_deactivate(self):
        """
        Deactivate the fault mode.
        """

    def apply(self, value, context=None):
        """
        Apply the delayed measurement fault to an input value.

        Parameters
        ----------
        value : np.ndarray
            Sensor value to be affected by the fault.
        context : object, optional
            Additional context available to the fault mode. It is not used by
            this fault mode.

        Returns
        -------
        np.ndarray
            Delayed sensor value.
        """

        sim_history = context["history"]
        spacecraft_data = context["spacecraft_data"]
        parent_spacecraft = context["parent_spacecraft"]

        # current tick
        current_tick = spacecraft_data.tick

        # get the delayed value from the simulation history
        delayed_tick = current_tick - self.delay_steps

        if delayed_tick < 0:
            chunk_file = os.path.join(
                sim_history.data_file_path,
                f"{parent_spacecraft.name}_history_chunk_{sim_history.chunk_index - 1}.npz",
            )

            with np.load(chunk_file) as chunk_data:
                t_delayed = chunk_data["t"][delayed_tick]  # Last time in the previous chunk
        else:
            t_delayed = sim_history.spacecrafts_history[parent_spacecraft.name].t[delayed_tick]

        if delayed_tick < 0:
            raise ValueError(
                f"Cannot apply delayed measurement fault: delay of {self.delay_steps} steps exceeds available history."
            )

        # Get the delayed state from the simulation history
        sc_delayed_state = get_state_at(sim_history, parent_spacecraft.name, t_delayed)
        target_delayed_state = None
        if spacecraft_data.target_name is not None:
            target_delayed_state = get_state_at(sim_history, spacecraft_data.target_name, t_delayed)

        sc_pos = (
            sc_delayed_state.position if self.delay_spacecraft_position else value[0][0]
        )  # Use current value if not delaying position
        sc_vel = (
            sc_delayed_state.velocity if self.delay_spacecraft_velocity else value[0][1]
        )  # Use current value if not delaying velocity
        sc_acc = (
            sc_delayed_state.acceleration if self.delay_spacecraft_acceleration else value[0][2]
        )  # Use current value if not delaying acceleration
        sc_att = (
            sc_delayed_state.attitude if self.delay_spacecraft_attitude else value[0][3]
        )  # Use current value if not delaying attitude
        sc_ang_vel = (
            sc_delayed_state.angular_velocity
            if self.delay_spacecraft_angular_velocity
            else value[0][4]
        )  # Use current value if not delaying angular velocity
        sc_ang_acc = (
            sc_delayed_state.angular_acceleration
            if self.delay_spacecraft_angular_acceleration
            else value[0][5]
        )  # Use current value if not delaying angular acceleration

        sc_delayed_data = [sc_pos, sc_vel, sc_acc, sc_att, sc_ang_vel, sc_ang_acc]

        if target_delayed_state is not None:
            target_delayed_data = [
                target_delayed_state.position,
                target_delayed_state.velocity,
                target_delayed_state.acceleration,
                target_delayed_state.attitude,
                target_delayed_state.angular_velocity,
                target_delayed_state.angular_acceleration,
            ]

            target_pos = (
                target_delayed_state.position if self.delay_target_position else value[1][0]
            )  # Use current value if not delaying position
            target_vel = (
                target_delayed_state.velocity if self.delay_target_velocity else value[1][1]
            )  # Use current value if not delaying velocity
            target_acc = (
                target_delayed_state.acceleration if self.delay_target_acceleration else value[1][2]
            )  # Use current value if not delaying acceleration
            target_att = (
                target_delayed_state.attitude if self.delay_target_attitude else value[1][3]
            )  # Use current value if not delaying attitude
            target_ang_vel = (
                target_delayed_state.angular_velocity
                if self.delay_target_angular_velocity
                else value[1][4]
            )  # Use current value if not delaying angular velocity
            target_ang_acc = (
                target_delayed_state.angular_acceleration
                if self.delay_target_angular_acceleration
                else value[1][5]
            )  # Use current value if not delaying angular acceleration

            target_delayed_data = [
                target_pos,
                target_vel,
                target_acc,
                target_att,
                target_ang_vel,
                target_ang_acc,
            ]

        else:
            target_delayed_data = [
                value[1][0],  # Position
                value[1][1],  # Velocity
                value[1][2],  # Acceleration
                value[1][3],  # Attitude (quaternion)
                value[1][4],  # Angular velocity
                value[1][5],  # Angular acceleration
            ]

        return sc_delayed_data, target_delayed_data


class AbsoluteSensorStuckMeasurement(FaultMode):
    """
    Fault mode that simulates a stuck sensor measurement.

    When activated, the fault mode returns the last valid input value for all
    applications until the fault is deactivated.
    """

    def __init__(
        self,
        stuck_spacecraft_position=True,
        stuck_spacecraft_velocity=True,
        stuck_spacecraft_acceleration=True,
        stuck_spacecraft_attitude=True,
        stuck_spacecraft_angular_velocity=True,
        stuck_spacecraft_angular_acceleration=True,
        stuck_target_position=True,
        stuck_target_velocity=True,
        stuck_target_acceleration=True,
        stuck_target_attitude=True,
        stuck_target_angular_velocity=True,
        stuck_target_angular_acceleration=True,
    ):
        super().__init__()

        self.stuck_spacecraft_position = stuck_spacecraft_position
        self.stuck_spacecraft_velocity = stuck_spacecraft_velocity
        self.stuck_spacecraft_acceleration = stuck_spacecraft_acceleration
        self.stuck_spacecraft_attitude = stuck_spacecraft_attitude
        self.stuck_spacecraft_angular_velocity = stuck_spacecraft_angular_velocity
        self.stuck_spacecraft_angular_acceleration = stuck_spacecraft_angular_acceleration
        self.stuck_target_position = stuck_target_position
        self.stuck_target_velocity = stuck_target_velocity
        self.stuck_target_acceleration = stuck_target_acceleration
        self.stuck_target_attitude = stuck_target_attitude
        self.stuck_target_angular_velocity = stuck_target_angular_velocity
        self.stuck_target_angular_acceleration = stuck_target_angular_acceleration

        self.last_valid_value = None

    def on_activate(self):
        """
        Activate the fault mode.
        """
        self.last_valid_value = None

    def on_deactivate(self):
        """
        Deactivate the fault mode.
        """
        self.last_valid_value = None

    def apply(self, value, context=None):
        """
        Apply the stuck measurement fault independently to each component.
        """

        if self.last_valid_value is None:
            self.last_valid_value = copy.deepcopy(value)

        sc_pos = (
            copy.deepcopy(self.last_valid_value[0][0])
            if self.stuck_spacecraft_position
            else copy.deepcopy(value[0][0])
        )
        sc_vel = (
            copy.deepcopy(self.last_valid_value[0][1])
            if self.stuck_spacecraft_velocity
            else copy.deepcopy(value[0][1])
        )
        sc_acc = (
            copy.deepcopy(self.last_valid_value[0][2])
            if self.stuck_spacecraft_acceleration
            else copy.deepcopy(value[0][2])
        )
        sc_att = (
            copy.deepcopy(self.last_valid_value[0][3])
            if self.stuck_spacecraft_attitude
            else copy.deepcopy(value[0][3])
        )
        sc_ang_vel = (
            copy.deepcopy(self.last_valid_value[0][4])
            if self.stuck_spacecraft_angular_velocity
            else copy.deepcopy(value[0][4])
        )
        sc_ang_acc = (
            copy.deepcopy(self.last_valid_value[0][5])
            if self.stuck_spacecraft_angular_acceleration
            else copy.deepcopy(value[0][5])
        )

        target_pos = (
            copy.deepcopy(self.last_valid_value[1][0])
            if self.stuck_target_position
            else copy.deepcopy(value[1][0])
        )
        target_vel = (
            copy.deepcopy(self.last_valid_value[1][1])
            if self.stuck_target_velocity
            else copy.deepcopy(value[1][1])
        )
        target_acc = (
            copy.deepcopy(self.last_valid_value[1][2])
            if self.stuck_target_acceleration
            else copy.deepcopy(value[1][2])
        )
        target_att = (
            copy.deepcopy(self.last_valid_value[1][3])
            if self.stuck_target_attitude
            else copy.deepcopy(value[1][3])
        )
        target_ang_vel = (
            copy.deepcopy(self.last_valid_value[1][4])
            if self.stuck_target_angular_velocity
            else copy.deepcopy(value[1][4])
        )
        target_ang_acc = (
            copy.deepcopy(self.last_valid_value[1][5])
            if self.stuck_target_angular_acceleration
            else copy.deepcopy(value[1][5])
        )

        sc_data = [sc_pos, sc_vel, sc_acc, sc_att, sc_ang_vel, sc_ang_acc]
        target_data = [
            target_pos,
            target_vel,
            target_acc,
            target_att,
            target_ang_vel,
            target_ang_acc,
        ]

        return [sc_data, target_data]


class AbsoluteSensorIntermittentLoss(FaultMode):
    """
    Fault mode that simulates intermittent loss of sensor output.

    When activated, the fault mode randomly returns either the input value or
    a zeroed array of the same shape for all applications until the fault is
    deactivated.
    """

    def __init__(
        self,
        loss_probability=0.5,
        spacecraft_position_loss=True,
        spacecraft_velocity_loss=True,
        spacecraft_acceleration_loss=True,
        spacecraft_attitude_loss=True,
        spacecraft_angular_velocity_loss=True,
        spacecraft_angular_acceleration_loss=True,
        target_position_loss=True,
        target_velocity_loss=True,
        target_acceleration_loss=True,
        target_attitude_loss=True,
        target_angular_velocity_loss=True,
        target_angular_acceleration_loss=True,
    ):
        super().__init__()
        self.loss_probability = loss_probability
        self.spacecraft_position_loss = spacecraft_position_loss
        self.spacecraft_velocity_loss = spacecraft_velocity_loss
        self.spacecraft_acceleration_loss = spacecraft_acceleration_loss
        self.spacecraft_attitude_loss = spacecraft_attitude_loss
        self.spacecraft_angular_velocity_loss = spacecraft_angular_velocity_loss
        self.spacecraft_angular_acceleration_loss = spacecraft_angular_acceleration_loss
        self.target_position_loss = target_position_loss
        self.target_velocity_loss = target_velocity_loss
        self.target_acceleration_loss = target_acceleration_loss
        self.target_attitude_loss = target_attitude_loss
        self.target_angular_velocity_loss = target_angular_velocity_loss
        self.target_angular_acceleration_loss = target_angular_acceleration_loss

    def on_activate(self):
        """
        Activate the fault mode.
        """
        pass

    def on_deactivate(self):
        """
        Deactivate the fault mode.
        """
        pass

    def apply(self, value, context=None):
        """
        Apply the intermittent loss fault to an input value.

        Parameters
        ----------
        value : np.ndarray
            Sensor value to be affected by the fault.
        context : object, optional
            Additional context available to the fault mode. It is not used by
            this fault mode.

        Returns
        -------
        np.ndarray
            Either the original sensor value or a zeroed array of the same shape,
            based on the specified loss probability.
        """
        loss_occurred = np.random.rand() < self.loss_probability
        if loss_occurred:
            sc_pos = np.zeros_like(value[0][0]) if self.spacecraft_position_loss else value[0][0]
            sc_vel = np.zeros_like(value[0][1]) if self.spacecraft_velocity_loss else value[0][1]
            sc_acc = (
                np.zeros_like(value[0][2]) if self.spacecraft_acceleration_loss else value[0][2]
            )
            sc_att = np.zeros_like(value[0][3]) if self.spacecraft_attitude_loss else value[0][3]
            sc_ang_vel = (
                np.zeros_like(value[0][4]) if self.spacecraft_angular_velocity_loss else value[0][4]
            )
            sc_ang_acc = (
                np.zeros_like(value[0][5])
                if self.spacecraft_angular_acceleration_loss
                else value[0][5]
            )

            target_pos = np.zeros_like(value[1][0]) if self.target_position_loss else value[1][0]
            target_vel = np.zeros_like(value[1][1]) if self.target_velocity_loss else value[1][1]
            target_acc = (
                np.zeros_like(value[1][2]) if self.target_acceleration_loss else value[1][2]
            )
            target_att = np.zeros_like(value[1][3]) if self.target_attitude_loss else value[1][3]
            target_ang_vel = (
                np.zeros_like(value[1][4]) if self.target_angular_velocity_loss else value[1][4]
            )
            target_ang_acc = (
                np.zeros_like(value[1][5]) if self.target_angular_acceleration_loss else value[1][5]
            )

            return [sc_pos, sc_vel, sc_acc, sc_att, sc_ang_vel, sc_ang_acc], [
                target_pos,
                target_vel,
                target_acc,
                target_att,
                target_ang_vel,
                target_ang_acc,
            ]
        else:
            return value
