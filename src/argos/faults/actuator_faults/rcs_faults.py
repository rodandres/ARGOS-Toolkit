import numpy as np
from argos.faults.fault_base import FaultMode

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from argos.general.dataclasses import ActuatorOutput    

class RCSThrusterCompleteLoss(FaultMode):    
    def __init__(self):
        self.active = False
    
    def on_activate(self):
        """
        Perform subclass-specific actions when the fault is activated.
        """
        pass
    
    def on_deactivate(self):
        """
        Perform subclass-specific actions when the fault is deactivated.
        """
        pass
    
    def apply(self, value: ActuatorOutput, context=None):
        """
        Apply the fault behavior to a component value.

        Parameters
        ----------
        value
            Value received from the affected component.
        context, optional
            Additional context available to the fault mode.

        Returns
        -------
        object
            Fault-modified value.
        """
        if self.active:
            return ActuatorOutput(
                force= np.zeros(3),
                torque= np.zeros(3)
            )

        return value

class RCSThrusterPartialLoss(FaultMode):
    def __init__(self, loss_factor: float):
        self.active = False
        self.loss_factor = loss_factor
    
    def on_activate(self):
        """
        Perform subclass-specific actions when the fault is activated.
        """
        pass
    
    def on_deactivate(self):
        """
        Perform subclass-specific actions when the fault is deactivated.
        """
        pass
    
    def apply(self, value: ActuatorOutput, context=None):
        """
        Apply the fault behavior to a component value.

        Parameters
        ----------
        value
            Value received from the affected component.
        context, optional
            Additional context available to the fault mode.

        Returns
        -------
        object
            Fault-modified value.
        """
        if self.active:
            return ActuatorOutput(
                force= value.force * self.loss_factor,
                torque= value.torque * self.loss_factor
            )

        return value

