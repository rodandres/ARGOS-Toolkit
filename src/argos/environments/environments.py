import numpy as np

from argos.environments.environment_base import EnvironmentBase

_ZERO_TORQUE = np.zeros(3, dtype=np.float64)
_ZERO_TORQUE.flags.writeable = False


class ClassicalEnvironment(EnvironmentBase):
    def __init__(self):
        super().__init__()

    def get_perturbation_torque(self):
        return _ZERO_TORQUE  # No perturbation torque in classical environment
