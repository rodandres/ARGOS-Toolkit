import copy

from argos.faults.fault_manager import FaultMode
from argos.general.dataclasses import ActuatorOutput


class FaultInjector:
    """
    Manage and apply multiple fault modes to a component value.

    Faults are applied sequentially in the order in which they were added.
    """
    def __init__(self):
        self.faults = []
        self._on_change_callbacks: list = []

    def register_on_change(self, callback):
        """
        Register a callback invoked whenever the fault list or activation state changes.
        """
        if callback not in self._on_change_callbacks:
            self._on_change_callbacks.append(callback)

    def unregister_on_change(self, callback):
        """
        Unregister a previously registered change callback. No-op if not present.
        """
        try:
            self._on_change_callbacks.remove(callback)
        except ValueError:
            pass

    def _notify_change(self):
        for callback in list(self._on_change_callbacks):
            callback()

    def add_fault(self, fault: FaultMode):
        """
        Add a fault mode to the injector.

        Parameters
        ----------
        fault : FaultMode
            Fault mode to add to the injector.
        """        
        self.faults.append(fault)
        self._notify_change()

    def remove_fault(self, fault: FaultMode):
        """
        Remove a fault mode from the injector.

        Parameters
        ----------
        fault : FaultMode
            Fault mode to remove.
        """
        self.faults.remove(fault)
        self._notify_change()

    def activate_fault(self, fault: FaultMode):
        """
        Activate a fault mode.

        Parameters
        ----------
        fault : FaultMode
            Fault mode to activate.
        """
        if fault not in self.faults:
            raise ValueError("Fault mode not registered with the injector.")        
        if not fault.active:            
            fault.activate()
        self._notify_change()

    def deactivate_fault(self, fault: FaultMode):
        """
        Deactivate a fault mode.

        Parameters
        ----------
        fault : FaultMode
            Fault mode to deactivate.
        """
        if fault not in self.faults:
            raise ValueError("Fault mode not registered with the injector.")
        if fault.active:
            fault.deactivate()
        self._notify_change()

    def apply(self, value, context=None):
        """
        Apply all registered fault modes sequentially.

        Parameters
        ----------
        value : object
            Original component value to which the faults are applied.
        context : object, optional
            Additional context passed to each fault mode.

        Returns
        -------
        object
            Value after all registered fault modes have been applied.
        """                
        if not self.faults:
            return value

        copied = False
        val_to_return = value
        for fault in self.faults:
            if fault.active:
                if not copied:
                    if isinstance(value, ActuatorOutput):
                        val_to_return = ActuatorOutput(
                            force=value.force.copy(),
                            torque=value.torque.copy(),
                            frame=value.frame,
                        )
                    else:
                        val_to_return = copy.deepcopy(value)
                    copied = True
                val_to_return = fault.apply(val_to_return, context)

        return val_to_return