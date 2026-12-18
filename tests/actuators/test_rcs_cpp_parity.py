"""Parity and integration tests for C++ RCSThrusterBank vs Python RCSThruster."""

import numpy as np
import pytest

from argos.actuators.actuators_base import ActuatorBase
from argos.actuators.RCS import RCSThruster
from argos.core.spacecraft import Spacecraft
from argos.faults.actuator_faults.rcs_faults import (
    RCSThrusterCompleteLoss,
    RCSThrusterPartialLoss,
    RCSThrusterStuck,
)
from argos.faults.fault_base import FaultMode
from argos.faults.fault_injector import FaultInjector
from argos.general.dataclasses import ActuatorOutput


def _make_spacecraft(actuators: list[ActuatorBase]) -> Spacecraft:
    """Create a minimal Spacecraft hosting the given actuators."""
    initial_state = np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        dtype=float,
    )
    return Spacecraft(
        name="ParitySC",
        mass=100.0,
        initial_state=initial_state,
        inertia_tensor=np.eye(3),
        actuators=actuators,
        verbose=False,
    )


def _step_and_assert_parity(
    py_thrusters: list[RCSThruster],
    cpp_thrusters: list[RCSThruster],
    sc: Spacecraft,
    t: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance standalone Python thrusters and C++ bank Spacecraft at time t and assert parity."""
    py_force = np.zeros(3, dtype=float)
    py_torque = np.zeros(3, dtype=float)
    for pt in py_thrusters:
        pt.update(t)
        out = pt.get_output()
        py_force += out.force
        py_torque += out.torque

    sc.spacecraft_data.t = t
    sc.compute_actuation(None)
    cpp_force = sc.spacecraft_data.exerted_data.force
    cpp_torque = sc.spacecraft_data.exerted_data.torque

    np.testing.assert_allclose(cpp_force, py_force, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cpp_torque, py_torque, rtol=1e-12, atol=1e-12)

    for pt, ct in zip(py_thrusters, cpp_thrusters):
        ct_out = ct.get_output()
        pt_out = pt.get_output()
        np.testing.assert_allclose(ct_out.force, pt_out.force, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ct_out.torque, pt_out.torque, rtol=1e-12, atol=1e-12)
        if pt.command_time is None:
            assert ct.command_time is None
        else:
            assert ct.command_time == pytest.approx(pt.command_time, rel=0.0, abs=1e-15)

    return cpp_force.copy(), cpp_torque.copy()


class _GainScaleFault(FaultMode):
    """Custom FaultMode subclass to exercise Python fallback on bank-attached RCSThruster."""

    def __init__(self, scale: float):
        self.active = False
        self.scale = scale

    def on_activate(self):
        pass

    def on_deactivate(self):
        pass

    def apply(self, value: ActuatorOutput, context=None):
        if not self.active:
            return value
        return ActuatorOutput(
            force=value.force * self.scale,
            torque=value.torque * self.scale,
            frame=value.frame,
        )


class _DummyWheel(ActuatorBase):
    """Custom ActuatorBase subclass to verify mixed non-RCS fallback alongside C++ bank."""

    def __init__(self, name: str = "wheel"):
        super().__init__(name=name)
        self.cmd_torque = np.zeros(3, dtype=float)
        self.last_t = None

    def set_command(self, command):
        self.cmd_torque = np.asarray(command, dtype=float)

    def update(self, local_time: float):
        self.last_t = local_time
        self._actual_force = np.zeros(3, dtype=float)
        self._actual_torque = self.cmd_torque.copy()

    def print_information(self):
        pass


class _CustomRCSSubclass(RCSThruster):
    """RCSThruster subclass (not exact RCSThruster type) routed to non-RCS fallback."""

    pass


# ============================================================================
# PWM & Bang-Bang Parity
# ============================================================================


class TestRCSCppActuationParity:
    def test_pwm_timing_parity_and_restart(self):
        kwargs = dict(
            nominal_thrust=100.0,
            position=np.array([1.5, -0.5, 2.0]),
            direction=np.array([3.0, 4.0, 0.0]),
            command_mode="PWM",
            modulation_window=1.0,
            minimum_on_time=0.1,
            name="pwm_1",
        )
        py_t = RCSThruster(**kwargs)
        cpp_t = RCSThruster(**kwargs)
        sc = _make_spacecraft([cpp_t])
        assert cpp_t._cpp_bank is not None

        # Below minimum_on_time -> inactive
        py_t.set_command(5.0)  # duty=0.05 -> on_time=0.05 < 0.1
        cpp_t.set_command(5.0)
        f, tau = _step_and_assert_parity([py_t], [cpp_t], sc, t=0.0)
        np.testing.assert_allclose(f, np.zeros(3))
        np.testing.assert_allclose(tau, np.zeros(3))

        # Exact minimum_on_time -> active for [0, 0.1)
        py_t.set_command(10.0)  # on_time=0.1
        cpp_t.set_command(10.0)
        f, _ = _step_and_assert_parity([py_t], [cpp_t], sc, t=1.0)
        assert np.linalg.norm(f) == pytest.approx(100.0)
        _step_and_assert_parity([py_t], [cpp_t], sc, t=1.05)  # mid-pulse
        f_end, _ = _step_and_assert_parity([py_t], [cpp_t], sc, t=1.1)  # exact on_time -> off
        np.testing.assert_allclose(f_end, np.zeros(3))
        _step_and_assert_parity([py_t], [cpp_t], sc, t=1.5)  # after pulse

        # Restarted command with new on_time=0.4
        py_t.set_command(40.0)
        cpp_t.set_command(40.0)
        assert cpp_t.command_time is None
        _step_and_assert_parity([py_t], [cpp_t], sc, t=2.0)  # captures command_time=2.0
        _step_and_assert_parity([py_t], [cpp_t], sc, t=2.2)  # mid-pulse
        _step_and_assert_parity([py_t], [cpp_t], sc, t=2.4)  # exact on_time
        _step_and_assert_parity([py_t], [cpp_t], sc, t=2.6)  # after pulse

    def test_bangbang_mode_parity(self):
        kwargs = dict(
            nominal_thrust=50.0,
            position=np.array([0.0, 2.0, -1.0]),
            direction=np.array([0.0, 0.0, 1.0]),
            command_mode="bangbang",
            activation_threshold=12.5,
            name="bb_1",
        )
        py_t = RCSThruster(**kwargs)
        cpp_t = RCSThruster(**kwargs)
        sc = _make_spacecraft([cpp_t])

        # Below threshold -> off
        py_t.set_command(12.4)
        cpp_t.set_command(12.4)
        f, _ = _step_and_assert_parity([py_t], [cpp_t], sc, t=0.1)
        np.testing.assert_allclose(f, np.zeros(3))

        # At threshold -> on
        py_t.set_command(12.5)
        cpp_t.set_command(12.5)
        f, _ = _step_and_assert_parity([py_t], [cpp_t], sc, t=0.2)
        np.testing.assert_allclose(f, [0.0, 0.0, 50.0])

        # Above threshold -> on
        py_t.set_command(80.0)
        cpp_t.set_command(80.0)
        _step_and_assert_parity([py_t], [cpp_t], sc, t=0.3)

        # Deactivation with 0.0 when threshold=12.5
        py_t.set_command(0.0)
        cpp_t.set_command(0.0)
        f, _ = _step_and_assert_parity([py_t], [cpp_t], sc, t=0.4)
        np.testing.assert_allclose(f, np.zeros(3))

    def test_override_torque_and_nonzero_lever_arm_parity(self):
        lever_kwargs = dict(
            nominal_thrust=40.0,
            position=np.array([1.2, -2.5, 0.7]),
            direction=np.array([1.0, 2.0, -2.0]),
            command_mode="PWM",
            modulation_window=0.5,
            name="lever",
        )
        override_kwargs = dict(
            nominal_thrust=0.0,
            position=np.array([10.0, 10.0, 10.0]),
            direction=np.array([0.0, -1.0, 0.0]),
            override_torque_value=1805.0,
            command_mode="PWM",
            modulation_window=0.5,
            name="override",
        )
        py_list = [RCSThruster(**lever_kwargs), RCSThruster(**override_kwargs)]
        cpp_list = [RCSThruster(**lever_kwargs), RCSThruster(**override_kwargs)]
        sc = _make_spacecraft(cpp_list)

        py_list[0].set_command(20.0)
        cpp_list[0].set_command(20.0)
        py_list[1].set_command(902.5)
        cpp_list[1].set_command(902.5)

        f, tau = _step_and_assert_parity(py_list, cpp_list, sc, t=0.0)
        expected_lever_f = 40.0 * (np.array([1.0, 2.0, -2.0]) / 3.0)
        expected_lever_tau = np.cross(np.array([1.2, -2.5, 0.7]), expected_lever_f)
        expected_override_tau = 1805.0 * np.array([0.0, -1.0, 0.0])
        np.testing.assert_allclose(f, expected_lever_f, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            tau, expected_lever_tau + expected_override_tau, rtol=1e-12, atol=1e-12
        )

        # After pulse ends
        _step_and_assert_parity(py_list, cpp_list, sc, t=0.3)


# ============================================================================
# Fault Modes Parity & Stacking
# ============================================================================


class TestRCSFaultParity:
    @pytest.mark.parametrize("via_direct_activate", [False, True])
    def test_complete_and_partial_loss_lifecycle(self, via_direct_activate):
        kwargs = dict(
            nominal_thrust=100.0,
            position=np.array([1.0, 0.0, 0.0]),
            direction=np.array([0.0, 1.0, 0.0]),
            command_mode="bangbang",
            name="t_loss",
        )
        py_t = RCSThruster(**kwargs)
        cpp_t = RCSThruster(**kwargs)
        sc = _make_spacecraft([cpp_t])

        py_complete = RCSThrusterCompleteLoss()
        cpp_complete = RCSThrusterCompleteLoss()
        py_partial = RCSThrusterPartialLoss(loss_factor=0.35)
        cpp_partial = RCSThrusterPartialLoss(loss_factor=0.35)

        py_t.fault_injector.add_fault(py_partial)
        py_t.fault_injector.add_fault(py_complete)
        cpp_t.fault_injector.add_fault(cpp_partial)
        cpp_t.fault_injector.add_fault(cpp_complete)

        py_t.set_command(100.0)
        cpp_t.set_command(100.0)
        _step_and_assert_parity([py_t], [cpp_t], sc, t=0.1)

        def _toggle(inj, fault, active):
            if via_direct_activate:
                fault.activate() if active else fault.deactivate()
            else:
                inj.activate_fault(fault) if active else inj.deactivate_fault(fault)

        # Activate partial loss
        _toggle(py_t.fault_injector, py_partial, True)
        _toggle(cpp_t.fault_injector, cpp_partial, True)
        f, _ = _step_and_assert_parity([py_t], [cpp_t], sc, t=0.2)
        np.testing.assert_allclose(f, [0.0, 65.0, 0.0])

        # Activate complete loss on top
        _toggle(py_t.fault_injector, py_complete, True)
        _toggle(cpp_t.fault_injector, cpp_complete, True)
        f, _ = _step_and_assert_parity([py_t], [cpp_t], sc, t=0.3)
        np.testing.assert_allclose(f, np.zeros(3))

        # Deactivate complete loss -> partial remains
        _toggle(py_t.fault_injector, py_complete, False)
        _toggle(cpp_t.fault_injector, cpp_complete, False)
        f, _ = _step_and_assert_parity([py_t], [cpp_t], sc, t=0.4)
        np.testing.assert_allclose(f, [0.0, 65.0, 0.0])

        # Re-activate complete loss
        _toggle(py_t.fault_injector, py_complete, True)
        _toggle(cpp_t.fault_injector, cpp_complete, True)
        f, _ = _step_and_assert_parity([py_t], [cpp_t], sc, t=0.5)
        np.testing.assert_allclose(f, np.zeros(3))

    @pytest.mark.parametrize("stuck_on", [True, False])
    @pytest.mark.parametrize(
        "force_stuck,torque_stuck",
        [(True, True), (True, False), (False, True)],
    )
    @pytest.mark.parametrize("via_direct_activate", [False, True])
    def test_stuck_fault_combos_and_reactivation(
        self, stuck_on, force_stuck, torque_stuck, via_direct_activate
    ):
        kwargs = dict(
            nominal_thrust=60.0,
            position=np.array([0.0, 0.0, 2.0]),
            direction=np.array([1.0, 0.0, 0.0]),
            command_mode="PWM",
            modulation_window=1.0,
            name="t_stuck",
        )
        py_t = RCSThruster(**kwargs)
        cpp_t = RCSThruster(**kwargs)
        sc = _make_spacecraft([cpp_t])

        py_stuck = RCSThrusterStuck(
            stuck_on=stuck_on, force_stuck=force_stuck, torque_stuck=torque_stuck
        )
        cpp_stuck = RCSThrusterStuck(
            stuck_on=stuck_on, force_stuck=force_stuck, torque_stuck=torque_stuck
        )
        py_t.fault_injector.add_fault(py_stuck)
        cpp_t.fault_injector.add_fault(cpp_stuck)

        # Command active for [0, 0.5)
        py_t.set_command(30.0)
        cpp_t.set_command(30.0)

        def _toggle(inj, fault, active):
            if via_direct_activate:
                fault.activate() if active else fault.deactivate()
            else:
                inj.activate_fault(fault) if active else inj.deactivate_fault(fault)

        # Activate during active pulse (t=0.1)
        _toggle(py_t.fault_injector, py_stuck, True)
        _toggle(cpp_t.fault_injector, cpp_stuck, True)
        _step_and_assert_parity([py_t], [cpp_t], sc, t=0.1)

        # After pulse ends (t=0.7) -> stuck_on keeps captured force/torque, stuck_off keeps 0
        _step_and_assert_parity([py_t], [cpp_t], sc, t=0.7)

        # Command turned off -> still stuck on/off
        py_t.set_command(0.0)
        cpp_t.set_command(0.0)
        _step_and_assert_parity([py_t], [cpp_t], sc, t=1.0)

        # Deactivate -> returns to nominal (0)
        _toggle(py_t.fault_injector, py_stuck, False)
        _toggle(cpp_t.fault_injector, cpp_stuck, False)
        _step_and_assert_parity([py_t], [cpp_t], sc, t=1.1)

        # Re-activate while output is 0 -> must not reuse stale captured values
        _toggle(py_t.fault_injector, py_stuck, True)
        _toggle(cpp_t.fault_injector, cpp_stuck, True)
        _step_and_assert_parity([py_t], [cpp_t], sc, t=1.2)

        # New pulse starts -> stuck_on captures fresh value at t=1.3 and holds after pulse
        py_t.set_command(30.0)
        cpp_t.set_command(30.0)
        _step_and_assert_parity([py_t], [cpp_t], sc, t=1.3)
        _step_and_assert_parity([py_t], [cpp_t], sc, t=1.9)

    def test_stacked_faults_order_and_isolated_reset(self):
        """Verify PartialLoss + Stuck vs Stuck + PartialLoss and isolated Stuck reset."""
        kwargs = dict(
            nominal_thrust=100.0,
            position=np.array([0.0, 1.0, 0.0]),
            direction=np.array([0.0, 0.0, 1.0]),
            command_mode="PWM",
            modulation_window=1.0,
            name="stacked",
        )

        # Order A: PartialLoss(0.4) -> Stuck(stuck_on=True) -> CompleteLoss
        py_a = RCSThruster(**kwargs)
        cpp_a = RCSThruster(**kwargs)
        sc_a = _make_spacecraft([cpp_a])

        p_a_py, s_a_py, c_a_py = (
            RCSThrusterPartialLoss(0.4),
            RCSThrusterStuck(stuck_on=True),
            RCSThrusterCompleteLoss(),
        )
        p_a_cpp, s_a_cpp, c_a_cpp = (
            RCSThrusterPartialLoss(0.4),
            RCSThrusterStuck(stuck_on=True),
            RCSThrusterCompleteLoss(),
        )
        for f in (p_a_py, s_a_py, c_a_py):
            py_a.fault_injector.add_fault(f)
        for f in (p_a_cpp, s_a_cpp, c_a_cpp):
            cpp_a.fault_injector.add_fault(f)

        py_a.set_command(50.0)
        cpp_a.set_command(50.0)

        py_a.fault_injector.activate_fault(p_a_py)
        py_a.fault_injector.activate_fault(s_a_py)
        cpp_a.fault_injector.activate_fault(p_a_cpp)
        cpp_a.fault_injector.activate_fault(s_a_cpp)

        # Captures scaled value (60 N) inside Stuck
        f1, _ = _step_and_assert_parity([py_a], [cpp_a], sc_a, t=0.1)
        np.testing.assert_allclose(f1, [0.0, 0.0, 60.0])

        # Deactivating PartialLoss must NOT reset Stuck's captured value
        py_a.fault_injector.deactivate_fault(p_a_py)
        cpp_a.fault_injector.deactivate_fault(p_a_cpp)
        f2, _ = _step_and_assert_parity([py_a], [cpp_a], sc_a, t=0.8)  # pulse ended -> still 60 N
        np.testing.assert_allclose(f2, [0.0, 0.0, 60.0])

        # CompleteLoss on top zeroes output, but deactivating it restores Stuck's 60 N
        py_a.fault_injector.activate_fault(c_a_py)
        cpp_a.fault_injector.activate_fault(c_a_cpp)
        _step_and_assert_parity([py_a], [cpp_a], sc_a, t=0.9)
        py_a.fault_injector.deactivate_fault(c_a_py)
        cpp_a.fault_injector.deactivate_fault(c_a_cpp)
        f3, _ = _step_and_assert_parity([py_a], [cpp_a], sc_a, t=1.0)
        np.testing.assert_allclose(f3, [0.0, 0.0, 60.0])

        # Order B: Stuck(stuck_on=True) -> PartialLoss(0.4)
        py_b = RCSThruster(**kwargs)
        cpp_b = RCSThruster(**kwargs)
        sc_b = _make_spacecraft([cpp_b])
        s_b_py, p_b_py = RCSThrusterStuck(stuck_on=True), RCSThrusterPartialLoss(0.4)
        s_b_cpp, p_b_cpp = RCSThrusterStuck(stuck_on=True), RCSThrusterPartialLoss(0.4)
        py_b.fault_injector.add_fault(s_b_py)
        py_b.fault_injector.add_fault(p_b_py)
        cpp_b.fault_injector.add_fault(s_b_cpp)
        cpp_b.fault_injector.add_fault(p_b_cpp)

        py_b.set_command(50.0)
        cpp_b.set_command(50.0)
        py_b.fault_injector.activate_fault(s_b_py)
        cpp_b.fault_injector.activate_fault(s_b_cpp)
        # Stuck captures 100 N first; PartialLoss inactive
        _step_and_assert_parity([py_b], [cpp_b], sc_b, t=0.1)
        # Activate PartialLoss after pulse ends -> scales Stuck's 100 N to 60 N
        py_b.fault_injector.activate_fault(p_b_py)
        cpp_b.fault_injector.activate_fault(p_b_cpp)
        fb, _ = _step_and_assert_parity([py_b], [cpp_b], sc_b, t=0.8)
        np.testing.assert_allclose(fb, [0.0, 0.0, 60.0])


# ============================================================================
# Fallbacks & Observability
# ============================================================================


class TestRCSFallbacksAndObservability:
    def test_custom_fault_mode_fallback_alongside_healthy_cpp_thrusters(self):
        py_healthy = RCSThruster(nominal_thrust=20.0, direction=np.array([1.0, 0.0, 0.0]), name="h")
        py_custom = RCSThruster(nominal_thrust=30.0, direction=np.array([0.0, 1.0, 0.0]), name="c")
        cpp_healthy = RCSThruster(
            nominal_thrust=20.0, direction=np.array([1.0, 0.0, 0.0]), name="h"
        )
        cpp_custom = RCSThruster(nominal_thrust=30.0, direction=np.array([0.0, 1.0, 0.0]), name="c")

        sc = _make_spacecraft([cpp_healthy, cpp_custom])

        f_py = _GainScaleFault(0.25)
        f_cpp = _GainScaleFault(0.25)
        py_custom.fault_injector.add_fault(f_py)
        cpp_custom.fault_injector.add_fault(f_cpp)
        py_custom.fault_injector.activate_fault(f_py)
        cpp_custom.fault_injector.activate_fault(f_cpp)

        for t in (py_healthy, py_custom, cpp_healthy, cpp_custom):
            t.set_command(t.nominal_thrust)

        f, _ = _step_and_assert_parity(
            [py_healthy, py_custom], [cpp_healthy, cpp_custom], sc, t=0.05
        )
        np.testing.assert_allclose(f, [20.0, 7.5, 0.0])
        assert cpp_healthy._cpp_use_python_faults is False
        assert cpp_custom._cpp_use_python_faults is True

        # Removing custom fault restores C++ fast path
        py_custom.fault_injector.remove_fault(f_py)
        cpp_custom.fault_injector.remove_fault(f_cpp)
        f_restored, _ = _step_and_assert_parity(
            [py_healthy, py_custom], [cpp_healthy, cpp_custom], sc, t=0.10
        )
        np.testing.assert_allclose(f_restored, [20.0, 30.0, 0.0])
        assert cpp_custom._cpp_use_python_faults is False

    def test_custom_actuator_base_and_rcs_subclass_fallback(self):
        rcs = RCSThruster(
            nominal_thrust=40.0,
            position=np.array([0.0, 0.0, 0.0]),
            direction=np.array([1.0, 0.0, 0.0]),
            command_mode="bangbang",
            name="rcs",
        )
        sub_rcs = _CustomRCSSubclass(
            nominal_thrust=15.0,
            direction=np.array([0.0, 0.0, 1.0]),
            command_mode="bangbang",
            name="sub_rcs",
        )
        wheel = _DummyWheel(name="rw")

        sc = _make_spacecraft([rcs, sub_rcs, wheel])
        assert rcs._cpp_bank is not None
        assert sub_rcs._cpp_bank is None
        assert len(sc._non_rcs_actuators) == 2

        rcs.set_command(40.0)
        sub_rcs.set_command(15.0)
        wheel.set_command([0.0, 2.5, 0.0])

        sc.spacecraft_data.t = 0.5
        sc.compute_actuation(None)

        np.testing.assert_allclose(sc.spacecraft_data.exerted_data.force, [40.0, 0.0, 15.0])
        np.testing.assert_allclose(sc.spacecraft_data.exerted_data.torque, [0.0, 2.5, 0.0])
        assert wheel.last_t == 0.5

    def test_mid_simulation_observability_and_command_time_setter(self):
        thruster = RCSThruster(
            nominal_thrust=80.0,
            position=np.array([0.0, 2.0, 0.0]),
            direction=np.array([1.0, 0.0, 0.0]),
            command_mode="PWM",
            modulation_window=1.0,
            name="obs",
        )
        sc = _make_spacecraft([thruster])

        thruster.set_command(40.0)  # on_time = 0.5
        assert thruster.command_time is None

        sc.spacecraft_data.t = 10.0
        sc.compute_actuation(None)
        assert thruster.command_time == pytest.approx(10.0)
        out = thruster.get_output()
        np.testing.assert_allclose(out.force, [80.0, 0.0, 0.0])
        np.testing.assert_allclose(out.torque, [0.0, 0.0, -160.0])

        # Override command_time via property setter so window shifts past on_time
        thruster.command_time = 9.0
        assert thruster.command_time == pytest.approx(9.0)
        sc.spacecraft_data.t = 10.1
        sc.compute_actuation(None)
        out_off = thruster.get_output()
        np.testing.assert_allclose(out_off.force, np.zeros(3))
        np.testing.assert_allclose(out_off.torque, np.zeros(3))

        # Reset command_time to None -> recaptures on next update
        thruster.command_time = None
        assert thruster.command_time is None
        sc.spacecraft_data.t = 10.2
        sc.compute_actuation(None)
        assert thruster.command_time == pytest.approx(10.2)
        np.testing.assert_allclose(thruster.get_output().force, [80.0, 0.0, 0.0])


# ============================================================================
# FaultInjector Fast-Path Tests
# ============================================================================


class TestFaultInjectorFastPath:
    def test_empty_faults_returns_same_object(self):
        injector = FaultInjector()
        out = ActuatorOutput(
            force=np.array([1.0, 2.0, 3.0]),
            torque=np.array([4.0, 5.0, 6.0]),
        )
        result = injector.apply(out)
        assert result is out

    def test_inactive_faults_return_same_object_without_copy(self):
        injector = FaultInjector()
        injector.add_fault(RCSThrusterPartialLoss(0.5))
        injector.add_fault(RCSThrusterCompleteLoss())

        out = ActuatorOutput(
            force=np.array([1.0, 2.0, 3.0]),
            torque=np.array([4.0, 5.0, 6.0]),
        )
        result = injector.apply(out)
        assert result is out
        np.testing.assert_allclose(out.force, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(out.torque, [4.0, 5.0, 6.0])

    def test_active_fault_defensive_copy_does_not_mutate_caller_input(self):
        class _InPlaceMutatingFault(FaultMode):
            def __init__(self):
                self.active = False

            def on_activate(self):
                pass

            def on_deactivate(self):
                pass

            def apply(self, value, context=None):
                if isinstance(value, ActuatorOutput):
                    value.force[:] = -999.0
                    value.torque[:] = -888.0
                elif isinstance(value, dict):
                    value["x"] = -999.0
                return value

        injector = FaultInjector()
        fault = _InPlaceMutatingFault()
        injector.add_fault(fault)
        injector.activate_fault(fault)

        # ActuatorOutput fast-copy path
        orig_force = np.array([10.0, 20.0, 30.0])
        orig_torque = np.array([1.0, 2.0, 3.0])
        out = ActuatorOutput(force=orig_force, torque=orig_torque)
        res = injector.apply(out)
        assert res is not out
        np.testing.assert_allclose(orig_force, [10.0, 20.0, 30.0])
        np.testing.assert_allclose(orig_torque, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(res.force, [-999.0, -999.0, -999.0])

        # Generic deepcopy fallback path
        payload = {"x": 42.0}
        res_dict = injector.apply(payload)
        assert res_dict is not payload
        assert payload["x"] == 42.0
        assert res_dict["x"] == -999.0
