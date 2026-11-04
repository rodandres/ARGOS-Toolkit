from argos.faults.fault_base import FaultMode, FaultEvent

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from argos.general.dataclasses import SimulationData
    from argos.core.spacecraft import Spacecraft

class FaultManager:
    """
    Manage fault events associated with a spacecraft.

    The fault manager evaluates fault activation and deactivation
    conditions during the simulation and applies the corresponding fault
    modes to spacecraft sensors and actuators.
    """
    def __init__(self, spacecraft: Spacecraft):
        self.fault_events: list[FaultEvent] = []
        self.spacecraft: Spacecraft = spacecraft

    def _check_event(self, fault_event: FaultEvent):
        if not callable(fault_event.activation_condition):
            raise TypeError(
                f"Activation condition for fault event on component '{fault_event.component_name}' must be callable."
            )
        if fault_event.deactivation_condition is not None and not callable(fault_event.deactivation_condition):
            raise TypeError(
                f"Deactivation condition for fault event on component '{fault_event.component_name}' must be callable."
            )

        for sensor in self.spacecraft.sensors:
            if sensor.name == fault_event.component_name:
                if not isinstance(fault_event.fault_mode, FaultMode):
                    raise TypeError(
                        f"Fault mode for sensor '{sensor.name}' must be an instance of FaultMode."
                    )
                break

        for actuator in self.spacecraft.actuators:
            if actuator.name == fault_event.component_name:
                if not isinstance(fault_event.fault_mode, FaultMode):
                    raise TypeError(
                        f"Fault mode for actuator '{actuator.name}' must be an instance of FaultMode."
                    )
                break

        if fault_event in self.fault_events:
            raise ValueError(
                f"Fault event '{fault_event.event_name}' already added."
            )

        for event in self.fault_events:
            if event.event_name == fault_event.event_name:
                raise ValueError(
                    f"Fault event name '{fault_event.event_name}' already exists."
                )

    def _get_component(self, component_name):
        for sensor in self.spacecraft.sensors:
            if sensor.name == component_name:
                return sensor

        for actuator in self.spacecraft.actuators:
            if actuator.name == component_name:
                return actuator

        raise ValueError(f"Component '{component_name}' not found.")

    def add_fault_events(self, fault_event: FaultEvent | list[FaultEvent]):
        """
        Add one or more fault events to the fault manager.

        Parameters
        ----------
        fault_event : FaultEvent or list of FaultEvent
            Fault event or events to add.

        Raises
        ------
        TypeError
            If an activation or deactivation condition is not callable, or if
            the fault mode is incompatible with the target component.
        ValueError
            If an event or event name has already been added.
        """
        if isinstance(fault_event, list):
            for event in fault_event:
                self._check_event(event)
                self.fault_events.append(event)
        else:
            self._check_event(fault_event)
            self.fault_events.append(fault_event)

    def remove_fault_event(self, fault_event: FaultEvent):
        """
        Remove a fault event from the fault manager.

        Parameters
        ----------
        fault_event : FaultEvent
            Fault event to remove.

        Raises
        ------
        ValueError
            If the fault event is not registered with the fault manager.
        """
        if fault_event not in self.fault_events:
            raise ValueError(
                f"Fault event '{fault_event.event_name}' not found."
            )
        
        self.fault_events.remove(fault_event)

    def set_faults(self):
        for event in self.fault_events:
            component = self._get_component(event.component_name)            
            component.fault_injector.add_fault(event.fault_mode)

    def update(self, simulation_data: SimulationData):
        """
        Evaluate and update all registered fault events.

        Activation and deactivation conditions are evaluated using the current
        simulation data. When a condition is satisfied, the corresponding fault
        mode is added to or removed from the affected component's fault
        injector.

        Parameters
        ----------
        simulation_data : SimulationData
            Current simulation data used to evaluate fault event conditions.
        """
        for fault_event in self.fault_events:            

            if (
                not fault_event.fault_mode.active
                and fault_event.activation_condition(simulation_data)
            ):                
                component = self._get_component(fault_event.component_name)                
                component.fault_injector.activate_fault(fault_event.fault_mode)

            elif (
                fault_event.fault_mode.active
                and fault_event.deactivation_condition is not None
                and fault_event.deactivation_condition(simulation_data)):

                component = self._get_component(fault_event.component_name)
                component.fault_injector.deactivate_fault(fault_event.fault_mode)
                self.remove_fault_event(fault_event)
                

    def show_faults_info(self):
        """
        Print the current status of all registered fault events.

        If no fault events are registered, an informational message is printed.
        """
        if not self.fault_events:
            print("No fault events added.")
            return

        print("="*50)
        print("Fault Events:")
        for event in self.fault_events:            
            status = "Active" if event.active else "Inactive"
            print("="*15)
            print(f"  - Event Name: {event.event_name}")
            print(f"    Component: {event.component_name}")
            print(f"    Fault Mode: {type(event.fault_mode).__name__}")
            print(f"    Status: {status}")