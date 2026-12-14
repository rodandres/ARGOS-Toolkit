"""Built-in dual-backend (C++/Python) mission transition conditions and C++ plugin wrapper."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from argos import _cpp


_VALID_COMPARISONS = ("<", "<=", ">", ">=")


def _validate_comparison(comparison: str) -> str:
    if comparison not in _VALID_COMPARISONS:
        raise ValueError(
            f"Unsupported comparison operator '{comparison}'. "
            f"Expected one of {_VALID_COMPARISONS}."
        )
    return comparison


def _validate_backend(backend: str) -> str:
    if backend not in ("cpp", "python"):
        raise ValueError(f"backend must be 'cpp' or 'python', got '{backend}'.")
    return backend


def _compare_scalar(lhs: float, rhs: float, comparison: str) -> bool:
    if comparison == "<":
        return lhs < rhs
    if comparison == "<=":
        return lhs <= rhs
    if comparison == ">":
        return lhs > rhs
    if comparison == ">=":
        return lhs >= rhs
    raise ValueError(f"Unsupported comparison operator '{comparison}'.")


def _resolve_self_spacecraft(simulation_data, spacecraft):
    if spacecraft is not None:
        return spacecraft
    spacecrafts = getattr(simulation_data, "spacecrafts", None)
    if spacecrafts and len(spacecrafts) == 1:
        return spacecrafts[0]
    return None


def _resolve_time(simulation_data, spacecraft) -> float:
    sc = _resolve_self_spacecraft(simulation_data, spacecraft)
    if sc is not None and getattr(sc, "spacecraft_data", None) is not None:
        return float(sc.spacecraft_data.t)
    return float(getattr(simulation_data, "t", 0.0))


def _find_spacecraft_by_name(simulation_data, name: str):
    for sc in getattr(simulation_data, "spacecrafts", ()) or ():
        if getattr(sc, "name", None) == name:
            return sc
    return None


class TransitionConditionBase(ABC):
    """
    Abstract base class for mission phase transition conditions.

    Subclasses are callable (``condition(simulation_data) -> bool``) and may
    optionally expose a C++ implementation via ``self._cpp_impl`` for zero-overhead
    evaluation inside :class:`~argos.core.mission_manager.MissionManager`.
    """

    def __init__(self):
        self._cpp_impl = None

    @abstractmethod
    def evaluate(
        self,
        simulation_data,
        spacecraft=None,
        current_phase_name: str = "",
        phase_entry_time: float = 0.0,
    ) -> bool:
        """Evaluate whether the transition condition is satisfied."""

    def __call__(
        self,
        simulation_data,
        spacecraft=None,
        current_phase_name: str = "",
        phase_entry_time: float = 0.0,
    ) -> bool:
        return bool(
            self.evaluate(
                simulation_data,
                spacecraft=spacecraft,
                current_phase_name=current_phase_name,
                phase_entry_time=phase_entry_time,
            )
        )

    def on_phase_enter(
        self,
        simulation_data,
        spacecraft=None,
        current_phase_name: str = "",
        phase_entry_time: float = 0.0,
    ) -> None:
        """Optional hook invoked when entering the source phase of this transition."""
        if self._cpp_impl is not None:
            self._cpp_impl.on_phase_enter_from_python(
                simulation_data,
                spacecraft,
                current_phase_name,
                float(phase_entry_time),
            )

    def reset(self) -> None:
        """Reset internal stateful condition data."""
        if self._cpp_impl is not None:
            self._cpp_impl.reset()

    @abstractmethod
    def copy(self) -> TransitionConditionBase:
        """Return an independent deep copy of the transition condition."""


class TimeTransition(TransitionConditionBase):
    """
    Trigger a phase transition based on current simulation/spacecraft time [s].

    Parameters
    ----------
    time_threshold : float
        Threshold time [s].
    comparison : {"<", "<=", ">", ">="}, optional
        Comparison operator applied as ``t <op> time_threshold``. Defaults to ``">="``.
    backend : {"cpp", "python"}, optional
        Execution backend. Defaults to ``"cpp"``.
    """

    def __init__(
        self,
        time_threshold: float,
        comparison: str = ">=",
        backend: str = "cpp",
    ):
        super().__init__()
        self.time_threshold = float(time_threshold)
        self.comparison = _validate_comparison(comparison)
        self.backend = _validate_backend(backend)
        if self.backend == "cpp":
            self._cpp_impl = _cpp.CppTimeTransition(self.time_threshold, self.comparison)

    def evaluate(
        self,
        simulation_data,
        spacecraft=None,
        current_phase_name: str = "",
        phase_entry_time: float = 0.0,
    ) -> bool:
        if self._cpp_impl is not None:
            return bool(
                self._cpp_impl.evaluate_from_python(
                    simulation_data,
                    spacecraft,
                    current_phase_name,
                    float(phase_entry_time),
                )
            )
        t = _resolve_time(simulation_data, spacecraft)
        return _compare_scalar(t, self.time_threshold, self.comparison)

    def copy(self) -> TimeTransition:
        return TimeTransition(
            time_threshold=self.time_threshold,
            comparison=self.comparison,
            backend=self.backend,
        )


class PhaseDurationTransition(TransitionConditionBase):
    """
    Trigger a phase transition based on elapsed time in the current phase [s].

    Parameters
    ----------
    duration : float
        Elapsed phase duration threshold [s].
    comparison : {"<", "<=", ">", ">="}, optional
        Comparison operator applied as ``(t - phase_entry_time) <op> duration``.
        Defaults to ``">="``.
    backend : {"cpp", "python"}, optional
        Execution backend. Defaults to ``"cpp"``.
    """

    def __init__(
        self,
        duration: float,
        comparison: str = ">=",
        backend: str = "cpp",
    ):
        super().__init__()
        self.duration = float(duration)
        self.comparison = _validate_comparison(comparison)
        self.backend = _validate_backend(backend)
        if self.backend == "cpp":
            self._cpp_impl = _cpp.CppPhaseDurationTransition(self.duration, self.comparison)

    def evaluate(
        self,
        simulation_data,
        spacecraft=None,
        current_phase_name: str = "",
        phase_entry_time: float = 0.0,
    ) -> bool:
        if self._cpp_impl is not None:
            return bool(
                self._cpp_impl.evaluate_from_python(
                    simulation_data,
                    spacecraft,
                    current_phase_name,
                    float(phase_entry_time),
                )
            )
        t = _resolve_time(simulation_data, spacecraft)
        return _compare_scalar(t - float(phase_entry_time), self.duration, self.comparison)

    def copy(self) -> PhaseDurationTransition:
        return PhaseDurationTransition(
            duration=self.duration,
            comparison=self.comparison,
            backend=self.backend,
        )


class RelativeDistanceTransition(TransitionConditionBase):
    """
    Trigger a phase transition based on relative Euclidean distance [m].

    Compares the spacecraft's position against either a target spacecraft
    (defaults to ``spacecraft.spacecraft_data.target_name`` when ``target_name``
    is omitted) or a fixed 3D ``reference_point``.

    Parameters
    ----------
    threshold : float
        Distance threshold [m].
    comparison : {"<", "<=", ">", ">="}, optional
        Comparison operator applied as ``distance <op> threshold``. Defaults to ``"<="``.
    target_name : str, optional
        Name of the target spacecraft to measure distance against.
    reference_point : np.ndarray, shape (3,), optional
        Fixed 3D reference position [m]. Takes precedence over ``target_name``.
    use_navigation : bool, optional
        If True, use estimated ``navigation_data`` instead of ``true_state``.
    backend : {"cpp", "python"}, optional
        Execution backend. Defaults to ``"cpp"``.
    """

    def __init__(
        self,
        threshold: float,
        comparison: str = "<=",
        target_name: str | None = None,
        reference_point: np.ndarray | Sequence[float] | None = None,
        use_navigation: bool = False,
        backend: str = "cpp",
    ):
        super().__init__()
        self.threshold = float(threshold)
        self.comparison = _validate_comparison(comparison)
        self.target_name = target_name or ""
        self.reference_point = (
            None
            if reference_point is None
            else np.asarray(reference_point, dtype=np.float64).reshape(3)
        )
        self.use_navigation = bool(use_navigation)
        self.backend = _validate_backend(backend)
        if self.backend == "cpp":
            self._cpp_impl = _cpp.CppRelativeDistanceTransition(
                self.threshold,
                self.comparison,
                self.target_name,
                self.reference_point,
                self.use_navigation,
            )

    def evaluate(
        self,
        simulation_data,
        spacecraft=None,
        current_phase_name: str = "",
        phase_entry_time: float = 0.0,
    ) -> bool:
        if self._cpp_impl is not None:
            return bool(
                self._cpp_impl.evaluate_from_python(
                    simulation_data,
                    spacecraft,
                    current_phase_name,
                    float(phase_entry_time),
                )
            )

        sc = _resolve_self_spacecraft(simulation_data, spacecraft)
        if sc is None:
            raise ValueError("RelativeDistanceTransition requires a spacecraft context.")

        sd = sc.spacecraft_data
        self_pos = (
            np.asarray(sd.navigation_data.spacecraft_state.position, dtype=np.float64)
            if self.use_navigation
            else np.asarray(sd.true_state.position, dtype=np.float64)
        )

        if self.reference_point is not None:
            ref_pos = self.reference_point
        elif self.use_navigation and not self.target_name:
            ref_pos = np.asarray(sd.navigation_data.target_state.position, dtype=np.float64)
        else:
            resolved_target = self.target_name or (sd.target_name or "")
            if not resolved_target:
                raise ValueError(
                    "RelativeDistanceTransition requires a target_name, spacecraft target, or reference_point."
                )
            target_sc = _find_spacecraft_by_name(simulation_data, resolved_target)
            if target_sc is None:
                raise ValueError(f"Target spacecraft '{resolved_target}' not found.")
            ref_pos = np.asarray(target_sc.spacecraft_data.true_state.position, dtype=np.float64)

        dist = float(np.linalg.norm(self_pos - ref_pos))
        return _compare_scalar(dist, self.threshold, self.comparison)

    def copy(self) -> RelativeDistanceTransition:
        return RelativeDistanceTransition(
            threshold=self.threshold,
            comparison=self.comparison,
            target_name=self.target_name or None,
            reference_point=None if self.reference_point is None else self.reference_point.copy(),
            use_navigation=self.use_navigation,
            backend=self.backend,
        )


class RelativeVelocityTransition(TransitionConditionBase):
    """
    Trigger a phase transition based on relative speed [m/s].

    Parameters
    ----------
    threshold : float
        Relative speed threshold [m/s].
    comparison : {"<", "<=", ">", ">="}, optional
        Comparison operator applied as ``rel_speed <op> threshold``. Defaults to ``"<="``.
    target_name : str, optional
        Name of the target spacecraft to measure relative speed against.
    reference_velocity : np.ndarray, shape (3,), optional
        Fixed 3D reference velocity [m/s]. Takes precedence over ``target_name``.
    use_navigation : bool, optional
        If True, use estimated ``navigation_data`` instead of ``true_state``.
    backend : {"cpp", "python"}, optional
        Execution backend. Defaults to ``"cpp"``.
    """

    def __init__(
        self,
        threshold: float,
        comparison: str = "<=",
        target_name: str | None = None,
        reference_velocity: np.ndarray | Sequence[float] | None = None,
        use_navigation: bool = False,
        backend: str = "cpp",
    ):
        super().__init__()
        self.threshold = float(threshold)
        self.comparison = _validate_comparison(comparison)
        self.target_name = target_name or ""
        self.reference_velocity = (
            None
            if reference_velocity is None
            else np.asarray(reference_velocity, dtype=np.float64).reshape(3)
        )
        self.use_navigation = bool(use_navigation)
        self.backend = _validate_backend(backend)
        if self.backend == "cpp":
            self._cpp_impl = _cpp.CppRelativeVelocityTransition(
                self.threshold,
                self.comparison,
                self.target_name,
                self.reference_velocity,
                self.use_navigation,
            )

    def evaluate(
        self,
        simulation_data,
        spacecraft=None,
        current_phase_name: str = "",
        phase_entry_time: float = 0.0,
    ) -> bool:
        if self._cpp_impl is not None:
            return bool(
                self._cpp_impl.evaluate_from_python(
                    simulation_data,
                    spacecraft,
                    current_phase_name,
                    float(phase_entry_time),
                )
            )

        sc = _resolve_self_spacecraft(simulation_data, spacecraft)
        if sc is None:
            raise ValueError("RelativeVelocityTransition requires a spacecraft context.")

        sd = sc.spacecraft_data
        self_vel = (
            np.asarray(sd.navigation_data.spacecraft_state.velocity, dtype=np.float64)
            if self.use_navigation
            else np.asarray(sd.true_state.velocity, dtype=np.float64)
        )

        if self.reference_velocity is not None:
            ref_vel = self.reference_velocity
        elif self.use_navigation and not self.target_name:
            ref_vel = np.asarray(sd.navigation_data.target_state.velocity, dtype=np.float64)
        else:
            resolved_target = self.target_name or (sd.target_name or "")
            if not resolved_target:
                raise ValueError(
                    "RelativeVelocityTransition requires a target_name, spacecraft target, or reference_velocity."
                )
            target_sc = _find_spacecraft_by_name(simulation_data, resolved_target)
            if target_sc is None:
                raise ValueError(f"Target spacecraft '{resolved_target}' not found.")
            ref_vel = np.asarray(target_sc.spacecraft_data.true_state.velocity, dtype=np.float64)

        rel_speed = float(np.linalg.norm(self_vel - ref_vel))
        return _compare_scalar(rel_speed, self.threshold, self.comparison)

    def copy(self) -> RelativeVelocityTransition:
        return RelativeVelocityTransition(
            threshold=self.threshold,
            comparison=self.comparison,
            target_name=self.target_name or None,
            reference_velocity=(
                None if self.reference_velocity is None else self.reference_velocity.copy()
            ),
            use_navigation=self.use_navigation,
            backend=self.backend,
        )


class AllOfTransition(TransitionConditionBase):
    """Logical AND combinator over a sequence of transition conditions."""

    def __init__(self, conditions: Sequence, backend: str = "cpp"):
        super().__init__()
        self.conditions = list(conditions)
        if not self.conditions:
            raise ValueError("AllOfTransition requires at least one child condition.")
        self.backend = _validate_backend(backend)
        if self.backend == "cpp" and all(
            getattr(c, "_cpp_impl", None) is not None for c in self.conditions
        ):
            self._cpp_impl = _cpp.CppAllOfTransition([c._cpp_impl for c in self.conditions])

    def evaluate(
        self,
        simulation_data,
        spacecraft=None,
        current_phase_name: str = "",
        phase_entry_time: float = 0.0,
    ) -> bool:
        if self._cpp_impl is not None:
            return bool(
                self._cpp_impl.evaluate_from_python(
                    simulation_data,
                    spacecraft,
                    current_phase_name,
                    float(phase_entry_time),
                )
            )
        for cond in self.conditions:
            if isinstance(cond, TransitionConditionBase):
                if not cond.evaluate(
                    simulation_data,
                    spacecraft=spacecraft,
                    current_phase_name=current_phase_name,
                    phase_entry_time=phase_entry_time,
                ):
                    return False
            else:
                if not cond(simulation_data):
                    return False
        return True

    def on_phase_enter(
        self,
        simulation_data,
        spacecraft=None,
        current_phase_name: str = "",
        phase_entry_time: float = 0.0,
    ) -> None:
        if self._cpp_impl is not None:
            super().on_phase_enter(
                simulation_data, spacecraft, current_phase_name, phase_entry_time
            )
            return
        for cond in self.conditions:
            if isinstance(cond, TransitionConditionBase):
                cond.on_phase_enter(
                    simulation_data, spacecraft, current_phase_name, phase_entry_time
                )

    def reset(self) -> None:
        if self._cpp_impl is not None:
            super().reset()
            return
        for cond in self.conditions:
            if isinstance(cond, TransitionConditionBase):
                cond.reset()

    def copy(self) -> AllOfTransition:
        return AllOfTransition(
            [c.copy() if isinstance(c, TransitionConditionBase) else c for c in self.conditions],
            backend=self.backend,
        )


class AnyOfTransition(TransitionConditionBase):
    """Logical OR combinator over a sequence of transition conditions."""

    def __init__(self, conditions: Sequence, backend: str = "cpp"):
        super().__init__()
        self.conditions = list(conditions)
        if not self.conditions:
            raise ValueError("AnyOfTransition requires at least one child condition.")
        self.backend = _validate_backend(backend)
        if self.backend == "cpp" and all(
            getattr(c, "_cpp_impl", None) is not None for c in self.conditions
        ):
            self._cpp_impl = _cpp.CppAnyOfTransition([c._cpp_impl for c in self.conditions])

    def evaluate(
        self,
        simulation_data,
        spacecraft=None,
        current_phase_name: str = "",
        phase_entry_time: float = 0.0,
    ) -> bool:
        if self._cpp_impl is not None:
            return bool(
                self._cpp_impl.evaluate_from_python(
                    simulation_data,
                    spacecraft,
                    current_phase_name,
                    float(phase_entry_time),
                )
            )
        for cond in self.conditions:
            if isinstance(cond, TransitionConditionBase):
                if cond.evaluate(
                    simulation_data,
                    spacecraft=spacecraft,
                    current_phase_name=current_phase_name,
                    phase_entry_time=phase_entry_time,
                ):
                    return True
            else:
                if cond(simulation_data):
                    return True
        return False

    def on_phase_enter(
        self,
        simulation_data,
        spacecraft=None,
        current_phase_name: str = "",
        phase_entry_time: float = 0.0,
    ) -> None:
        if self._cpp_impl is not None:
            super().on_phase_enter(
                simulation_data, spacecraft, current_phase_name, phase_entry_time
            )
            return
        for cond in self.conditions:
            if isinstance(cond, TransitionConditionBase):
                cond.on_phase_enter(
                    simulation_data, spacecraft, current_phase_name, phase_entry_time
                )

    def reset(self) -> None:
        if self._cpp_impl is not None:
            super().reset()
            return
        for cond in self.conditions:
            if isinstance(cond, TransitionConditionBase):
                cond.reset()

    def copy(self) -> AnyOfTransition:
        return AnyOfTransition(
            [c.copy() if isinstance(c, TransitionConditionBase) else c for c in self.conditions],
            backend=self.backend,
        )


class CppTransitionCondition(TransitionConditionBase):
    """
    Python wrapper around a user-authored C++ ``argos::mission::TransitionConditionBase``.
    """

    def __init__(self, cpp_impl: _cpp.CppTransitionConditionBase):
        super().__init__()
        if not isinstance(cpp_impl, _cpp.CppTransitionConditionBase):
            raise TypeError(
                "cpp_impl must be an instance of argos._cpp.CppTransitionConditionBase."
            )
        self._cpp_impl = cpp_impl

    @classmethod
    def from_library(
        cls,
        library_path: str | os.PathLike,
        params: dict | None = None,
        **param_kwargs,
    ) -> CppTransitionCondition:
        merged = dict(params) if params is not None else {}
        merged.update(param_kwargs)
        impl = _cpp.load_transition_plugin(
            str(Path(library_path).expanduser().resolve()), merged
        )
        return cls(impl)

    @classmethod
    def from_source(
        cls,
        sources: str | os.PathLike | Sequence[str | os.PathLike],
        *,
        params: dict | None = None,
        include_dirs: Iterable[str | os.PathLike] | None = None,
        library_dirs: Iterable[str | os.PathLike] | None = None,
        libraries: Iterable[str] | None = None,
        extra_compile_args: Iterable[str] | None = None,
        extra_link_args: Iterable[str] | None = None,
        build_type: str = "Release",
        compiler: str | None = None,
        output_dir: str | os.PathLike | None = None,
        force_rebuild: bool = False,
        **param_kwargs,
    ) -> CppTransitionCondition:
        from argos.cpp.compiler import compile_plugin

        lib_path = compile_plugin(
            sources,
            output_dir=output_dir,
            include_dirs=include_dirs,
            library_dirs=library_dirs,
            libraries=libraries,
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
            build_type=build_type,
            compiler=compiler,
            force_rebuild=force_rebuild,
        )
        return cls.from_library(lib_path, params=params, **param_kwargs)

    def evaluate(
        self,
        simulation_data,
        spacecraft=None,
        current_phase_name: str = "",
        phase_entry_time: float = 0.0,
    ) -> bool:
        return bool(
            self._cpp_impl.evaluate_from_python(
                simulation_data,
                spacecraft,
                current_phase_name,
                float(phase_entry_time),
            )
        )

    def copy(self) -> CppTransitionCondition:
        return CppTransitionCondition(self._cpp_impl.clone())
