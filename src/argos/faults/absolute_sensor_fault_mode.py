import copy
import numpy as np
from argos.faults.fault_base import FaultMode

class AbsoluteSensorCompleteLoss(FaultMode):
    """
    Fault mode that simulates a complete loss of sensor output.

    When activated, the fault mode returns a zeroed array of the same shape as
    the input value for all applications until the fault is deactivated.
    """
    def __init__(self,
                 spacecraft_position_loss = True,
                 spacecraft_velocity_loss = True,
                 spacecraft_acceleration_loss = True,
                 spacecraft_attitude_loss = True,
                 spacecraft_angular_velocity_loss = True,
                 spacecraft_angular_acceleration_loss = True,
                 target_position_loss = True,
                 target_velocity_loss = True,
                 target_acceleration_loss = True,
                 target_attitude_loss = True,
                 target_angular_velocity_loss = True,
                 target_angular_acceleration_loss = True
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
        context, optional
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

        return [sc_pos, sc_vel, sc_acc, sc_att, sc_ang_vel, sc_ang_acc], \
               [target_pos, target_vel, target_acc, target_att, target_ang_vel, target_ang_acc]


class AbsoluteSensorIncreasedNoise(FaultMode):
    """
    Fault mode that simulates increased noise in sensor output.

    When activated, the fault mode adds Gaussian noise to the input value for
    all applications until the fault is deactivated.
    """
    def __init__(self,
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
                 target_angular_acceleration_noise_std_dev: float | np.ndarray | None = None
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
            spacecraft_acceleration_noise_std_dev = np.array([spacecraft_acceleration_noise_std_dev] * 3)
        
        if spacecraft_attitude_noise_std_dev is None:
            spacecraft_attitude_noise_std_dev = 0.0
        elif isinstance(spacecraft_attitude_noise_std_dev, (int, float)):
            spacecraft_attitude_noise_std_dev = np.array([spacecraft_attitude_noise_std_dev] * 4)

        if spacecraft_angular_velocity_noise_std_dev is None:
            spacecraft_angular_velocity_noise_std_dev = 0.0
        elif isinstance(spacecraft_angular_velocity_noise_std_dev, (int, float)):
            spacecraft_angular_velocity_noise_std_dev = np.array([spacecraft_angular_velocity_noise_std_dev] * 3)

        if spacecraft_angular_acceleration_noise_std_dev is None:
            spacecraft_angular_acceleration_noise_std_dev = 0.0
        elif isinstance(spacecraft_angular_acceleration_noise_std_dev, (int, float)):
            spacecraft_angular_acceleration_noise_std_dev = np.array([spacecraft_angular_acceleration_noise_std_dev] * 3)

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
            target_angular_velocity_noise_std_dev = np.array([target_angular_velocity_noise_std_dev] * 3)

        if target_angular_acceleration_noise_std_dev is None:
            target_angular_acceleration_noise_std_dev = 0.0
        elif isinstance(target_angular_acceleration_noise_std_dev, (int, float)):
            target_angular_acceleration_noise_std_dev = np.array([target_angular_acceleration_noise_std_dev] * 3)

        

        self.spacecraft_position_noise_std_dev = spacecraft_position_noise_std_dev
        self.spacecraft_velocity_noise_std_dev = spacecraft_velocity_noise_std_dev
        self.spacecraft_acceleration_noise_std_dev = spacecraft_acceleration_noise_std_dev
        self.spacecraft_attitude_noise_std_dev = spacecraft_attitude_noise_std_dev
        self.spacecraft_angular_velocity_noise_std_dev = spacecraft_angular_velocity_noise_std_dev
        self.spacecraft_angular_acceleration_noise_std_dev = spacecraft_angular_acceleration_noise_std_dev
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
        context, optional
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
        sc_pos_noise = sc_pos + np.random.normal(0, self.spacecraft_position_noise_std_dev, sc_pos.shape)
        sc_vel_noise = sc_vel + np.random.normal(0, self.spacecraft_velocity_noise_std_dev, sc_vel.shape)
        sc_acc_noise = sc_acc + np.random.normal(0, self.spacecraft_acceleration_noise_std_dev, sc_acc.shape)
        sc_att_noise = sc_att + np.random.normal(0, self.spacecraft_attitude_noise_std_dev, sc_att.shape)
        sc_ang_vel_noise = sc_ang_vel + np.random.normal(0, self.spacecraft_angular_velocity_noise_std_dev, sc_ang_vel.shape)
        sc_ang_acc_noise = sc_ang_acc + np.random.normal(0, self.spacecraft_angular_acceleration_noise_std_dev, sc_ang_acc.shape)
        target_pos_noise = target_pos + np.random.normal(0, self.target_position_noise_std_dev, target_pos.shape)
        target_vel_noise = target_vel + np.random.normal(0, self.target_velocity_noise_std_dev, target_vel.shape)
        target_acc_noise = target_acc + np.random.normal(0, self.target_acceleration_noise_std_dev, target_acc.shape)
        target_att_noise = target_att + np.random.normal(0, self.target_attitude_noise_std_dev, target_att.shape)
        target_ang_vel_noise = target_ang_vel + np.random.normal(0, self.target_angular_velocity_noise_std_dev, target_ang_vel.shape)
        target_ang_acc_noise = target_ang_acc + np.random.normal(0, self.target_angular_acceleration_noise_std_dev, target_ang_acc.shape)        

        sc_data_noisy = [sc_pos_noise, sc_vel_noise, sc_acc_noise, sc_att_noise, sc_ang_vel_noise, sc_ang_acc_noise]
        target_data_noisy = [target_pos_noise, target_vel_noise, target_acc_noise, target_att_noise, target_ang_vel_noise, target_ang_acc_noise]
                
        return sc_data_noisy, target_data_noisy