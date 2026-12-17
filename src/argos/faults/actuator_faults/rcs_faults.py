import copy
import numpy as np
from argos.faults.fault_base import FaultMode

from typing import TYPE_CHECKING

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
        context : object, optional
            Additional context available to the fault mode.

        Returns
        -------
        object
            Fault-modified value.
        """
        if self.active:
            #print("RCS thruster complete loss fault active")
            #print(f"Original force value: {value.force}")
            #print(f"Original torque value: {value.torque}")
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
        context : object, optional
            Additional context available to the fault mode.

        Returns
        -------
        object
            Fault-modified value.
        """
        if self.active:
            return ActuatorOutput(
                force= value.force * (1-self.loss_factor),
                torque= value.torque * (1-self.loss_factor)
            )

        return value

# class RCSThrusterStuck(FaultMode):
#     def __init__(self, stuck_on=True,
#                  force_stuck = True, torque_stuck = True):
#         self.active = False
#         self.stuck_on = stuck_on # if true, means it will be stuck on, if false, it will be stuck off, if at the time of activation the value is 0, it will be stuck from the next on value
#         self.force_stuck = force_stuck
#         self.torque_stuck = torque_stuck

#         self.last_valid_force = None
#         self.last_valid_torque = None


#     def on_activate(self):
#         """
#         Perform subclass-specific actions when the fault is activated.
#         """
#         self.last_valid_force = None
#         self.last_valid_torque = None

    
#     def on_deactivate(self):
#         """
#         Perform subclass-specific actions when the fault is deactivated.
#         """
#         self.last_valid_force = None
#         self.last_valid_torque = None

    
#     def apply(self, value: ActuatorOutput, context=None):
#         """
#         Apply the fault behavior to a component value.

#         Parameters
#         ----------
#         value
#             Value received from the affected component.
#         context : object, optional
#             Additional context available to the fault mode.

#         Returns
#         -------
#         object
#             Fault-modified value.
#         """        
#         if not self.active:
#             return value

#         # Initialize stuck values
#         if self.stuck_on:

#             if self.force_stuck and self.last_valid_force is None:
#                 if not np.allclose(value.force, 0):
#                     self.last_valid_force = np.asarray(value.force, dtype=float).copy()

#             if self.torque_stuck and self.last_valid_torque is None:
#                 if not np.allclose(value.torque, 0):
#                     self.last_valid_torque = np.asarray(value.torque, dtype=float).copy()

#         else:

#             if self.force_stuck and self.last_valid_force is None:
#                 self.last_valid_force = np.zeros(3)

#             if self.torque_stuck and self.last_valid_torque is None:
#                 self.last_valid_torque = np.zeros(3)

#         # Apply fault
#         force = (
#             self.last_valid_force
#             if self.force_stuck
#             else value.force
#         )

#         torque = (
#             self.last_valid_torque
#             if self.torque_stuck
#             else value.torque
#         )

#         return ActuatorOutput(
#             force=force,
#             torque=torque
#         )

class RCSThrusterStuck(FaultMode):

    def __init__(
        self,
        stuck_on=True,
        force_stuck=True,
        torque_stuck=True,
        verbose: bool = False,
    ):
        self.active = False
        self.verbose = verbose

        self.stuck_on = stuck_on
        self.force_stuck = force_stuck
        self.torque_stuck = torque_stuck

        self.last_valid_force = None
        self.last_valid_torque = None

    def on_activate(self):
        self.last_valid_force = None
        self.last_valid_torque = None

    def on_deactivate(self):
        self.last_valid_force = None
        self.last_valid_torque = None

    def apply(self, value: ActuatorOutput, context=None):

        if not self.active:
            return value

        current_force = np.asarray(value.force, dtype=float)
        current_torque = np.asarray(value.torque, dtype=float)

        # =====================================================
        # STUCK ON
        # =====================================================
        if self.stuck_on:

            # Capture first non-zero force
            if self.force_stuck and self.last_valid_force is None:

                if np.any(current_force != 0.0):
                    self.last_valid_force = current_force.copy()

                    if self.verbose:
                        print(
                            f"[STUCK ON] Force captured: "
                            f"{self.last_valid_force}"
                        )

            # Capture first non-zero torque
            if self.torque_stuck and self.last_valid_torque is None:

                if np.any(current_torque != 0.0):
                    self.last_valid_torque = current_torque.copy()

                    if self.verbose:
                        print(
                            f"[STUCK ON] Torque captured: "
                            f"{self.last_valid_torque}"
                        )

        # =====================================================
        # STUCK OFF
        # =====================================================
        else:

            if self.force_stuck and self.last_valid_force is None:
                self.last_valid_force = np.zeros(3, dtype=float)

            if self.torque_stuck and self.last_valid_torque is None:
                self.last_valid_torque = np.zeros(3, dtype=float)

        # =====================================================
        # APPLY FAULT
        # =====================================================

        force = current_force
        torque = current_torque

        if self.force_stuck and self.last_valid_force is not None:
            force = self.last_valid_force

        if self.torque_stuck and self.last_valid_torque is not None:
            torque = self.last_valid_torque

        #print(
        #    f"[STUCK] Force: {force}, Torque: {torque}"
        #)

        return ActuatorOutput(
            force=np.asarray(force, dtype=float).copy(),
            torque=np.asarray(torque, dtype=float).copy()
        )