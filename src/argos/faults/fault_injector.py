import copy

from argos.faults.fault_manager import FaultMode

class FaultInjector:
    """
    Manage and apply multiple fault modes to a component value.

    Faults are applied sequentially in the order in which they were added.
    """
    def __init__(self):
        self.faults = []

    def add_fault(self, fault: FaultMode):
        """
        Add a fault mode to the injector.

        Parameters
        ----------
        fault : FaultMode
            Fault mode to add to the injector.
        """        
        self.faults.append(fault)

    def remove_fault(self, fault: FaultMode):
        """
        Remove a fault mode from the injector.

        Parameters
        ----------
        fault : FaultMode
            Fault mode to remove.
        """
        self.faults.remove(fault)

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

    def apply(self, value, context=None):
        """
        Apply all registered fault modes sequentially.

        Parameters
        ----------
        value
            Original component value to which the faults are applied.
        context, optional
            Additional context passed to each fault mode.

        Returns
        -------
        object
            Value after all registered fault modes have been applied.
        """                
                
        val_to_return = copy.deepcopy(value)
        for fault in self.faults:            
            if fault.active:                
                val_to_return = fault.apply(val_to_return, context)

        return val_to_return