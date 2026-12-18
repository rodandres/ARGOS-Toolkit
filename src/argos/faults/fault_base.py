from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


class FaultMode(ABC):
    """
    Abstract base class for spacecraft fault modes.

    A fault mode defines how a fault is activated, deactivated, and applied
    to a component value.
    """

    def __init__(self):
        self.active = False

    def activate(self):
        """
        Activate the fault mode.

        Sets the fault mode to active and calls the subclass-specific activation
        hook.
        """
        self.active = True
        self.on_activate()

    def deactivate(self):
        """
        Deactivate the fault mode.

        Calls the subclass-specific deactivation hook and sets the fault mode
        to inactive.
        """
        self.active = False
        self.on_deactivate()

    @abstractmethod
    def on_activate(self):
        """
        Perform subclass-specific actions when the fault is activated.
        """
        pass

    @abstractmethod
    def on_deactivate(self):
        """
        Perform subclass-specific actions when the fault is deactivated.
        """
        pass

    @abstractmethod
    def apply(self, value, context=None):
        """
        Apply the fault behavior to a component value.

        Parameters
        ----------
        value : object
            Value received from the affected component.
        context : object, optional
            Additional context available to the fault mode.

        Returns
        -------
        object
            Fault-modified value.
        """
        return value


@dataclass
class FaultEvent:
    """
    Define the conditions and fault mode associated with a fault event.

    Attributes
    ----------
    event_name : str
        Unique name identifying the fault event.
    component_name : str
        Name of the spacecraft component affected by the fault.
    fault_mode : FaultMode
        Fault mode applied when the event is activated.
    activation_condition : callable
        Function that receives the simulation data and returns whether the
        fault event should be activated.
    deactivation_condition : callable, optional
        Function that receives the simulation data and returns whether the
        fault event should be deactivated.
    active : bool
        Current activation state of the fault event.
    """

    event_name: str
    component_name: str
    fault_mode: FaultMode
    activation_condition: Callable[..., Any]
    deactivation_condition: Callable[..., Any] | None = None

    @property
    def active(self) -> bool:
        """Whether the underlying fault mode is currently active."""
        return bool(self.fault_mode.active)
