import copy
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