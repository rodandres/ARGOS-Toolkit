"""Python wrappers for C++ GNC plugins and built-in C++ GNC algorithms."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from argos import _cpp
from argos.controllers.controller_base import ControlAllocatorBase, ControllerBase
from argos.cpp.compiler import compile_plugin, is_shared_library_path
from argos.frames.frames import BODY_frame, NONE_frame
from argos.frames.frames_base import Frame
from argos.general.dataclasses import (
    ControlOutput,
    GuidanceOutput,
    NavigationOutput,
    SimulationData,
    StateVariables,
)
from argos.guidance.guidance_base import GuidanceBase
from argos.navigation.navigation_base import NavigationBase


_KNOWN_FRAMES: dict[str, Frame] = {
    BODY_frame.name: BODY_frame,
    NONE_frame.name: NONE_frame,
}


def _resolve_frame(name: str, default: Frame = NONE_frame) -> Frame:
    if not name:
        return default
    frame = _KNOWN_FRAMES.get(name)
    if frame is not None:
        return frame
    return default


def cpp_state_to_python(cpp_state: _cpp.GncStateVariables) -> StateVariables:
    return StateVariables(
        position=np.asarray(cpp_state.position, dtype=np.float64),
        velocity=np.asarray(cpp_state.velocity, dtype=np.float64),
        acceleration=np.asarray(cpp_state.acceleration, dtype=np.float64),
        attitude=np.asarray(cpp_state.attitude, dtype=np.float64),
        angular_velocity=np.asarray(cpp_state.angular_velocity, dtype=np.float64),
        angular_acceleration=np.asarray(cpp_state.angular_acceleration, dtype=np.float64),
        translational_frame=_resolve_frame(cpp_state.translational_frame, NONE_frame),
        rotational_frame=_resolve_frame(cpp_state.rotational_frame, NONE_frame),
    )


def cpp_nav_to_python(cpp_nav: _cpp.GncNavigationOutput) -> NavigationOutput:
    return NavigationOutput(
        spacecraft_state=cpp_state_to_python(cpp_nav.spacecraft_state),
        target_state=cpp_state_to_python(cpp_nav.target_state),
        frame=_resolve_frame(cpp_nav.frame, NONE_frame),
    )


def cpp_guid_to_python(cpp_guid: _cpp.GncGuidanceOutput) -> GuidanceOutput:
    return GuidanceOutput(
        state=cpp_state_to_python(cpp_guid.state),
        frame=_resolve_frame(cpp_guid.frame, NONE_frame),
    )


def cpp_ctrl_to_python(cpp_ctrl: _cpp.GncControlOutput) -> ControlOutput:
    return ControlOutput(
        force=np.asarray(cpp_ctrl.force, dtype=np.float64),
        torque=np.asarray(cpp_ctrl.torque, dtype=np.float64),
        frame=_resolve_frame(cpp_ctrl.frame, BODY_frame),
    )


def _split_build_and_params(
    params: dict | None,
    kwargs: dict,
) -> tuple[dict, dict]:
    build_keys = {
        "output_dir",
        "include_dirs",
        "library_dirs",
        "libraries",
        "extra_compile_args",
        "extra_link_args",
        "build_type",
        "compiler",
        "force_rebuild",
    }
    build_kwargs: dict = {}
    merged_params: dict = dict(params) if params is not None else {}
    for k, v in kwargs.items():
        if k in build_keys:
            build_kwargs[k] = v
        else:
            merged_params[k] = v
    return build_kwargs, merged_params


def _resolve_library_path(
    path_or_sources: str | os.PathLike | Sequence[str | os.PathLike],
    build_kwargs: dict,
) -> Path:
    if isinstance(path_or_sources, (str, os.PathLike)) and is_shared_library_path(path_or_sources):
        lib_path = Path(path_or_sources).expanduser().resolve()
        if not lib_path.is_file():
            raise FileNotFoundError(f"C++ plugin shared library not found: {lib_path}")
        return lib_path
    return compile_plugin(path_or_sources, **build_kwargs)


class CppNavigation(NavigationBase):
    """
    Python wrapper around a C++ ``argos::gnc::NavigationBase`` implementation.

    Instances are full :class:`~argos.navigation.navigation_base.NavigationBase`
    objects and are executed directly inside the C++ GNC pipeline when attached
    to a :class:`~argos.core.spacecraft.Spacecraft`.
    """

    def __init__(self, cpp_impl: _cpp.CppNavigationBase):
        self._cpp_impl = cpp_impl
        super().__init__()

    def _check_initialization(self):
        if not isinstance(self._cpp_impl, _cpp.CppNavigationBase):
            raise TypeError("cpp_impl must be an instance of argos._cpp.CppNavigationBase.")

    @classmethod
    def from_library(
        cls,
        library_path: str | os.PathLike,
        params: dict | None = None,
        **param_kwargs,
    ) -> CppNavigation:
        merged = dict(params) if params is not None else {}
        merged.update(param_kwargs)
        impl = _cpp.load_navigation_plugin(str(Path(library_path).expanduser().resolve()), merged)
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
    ) -> CppNavigation:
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

    def estimate(self, sensors: list) -> NavigationOutput:
        return cpp_nav_to_python(self._cpp_impl.estimate_from_python_sensors(sensors))

    def reset(self) -> None:
        self._cpp_impl.reset()

    def copy(self) -> CppNavigation:
        return CppNavigation(self._cpp_impl.clone())


class CppGuidance(GuidanceBase):
    """
    Python wrapper around a C++ ``argos::gnc::GuidanceBase`` implementation.
    """

    def __init__(self, cpp_impl: _cpp.CppGuidanceBase):
        self._cpp_impl = cpp_impl
        super().__init__()

    def _check_initialization(self):
        if not isinstance(self._cpp_impl, _cpp.CppGuidanceBase):
            raise TypeError("cpp_impl must be an instance of argos._cpp.CppGuidanceBase.")

    @classmethod
    def from_library(
        cls,
        library_path: str | os.PathLike,
        params: dict | None = None,
        **param_kwargs,
    ) -> CppGuidance:
        merged = dict(params) if params is not None else {}
        merged.update(param_kwargs)
        impl = _cpp.load_guidance_plugin(str(Path(library_path).expanduser().resolve()), merged)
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
    ) -> CppGuidance:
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

    def compute_reference(
        self,
        navigationdata: NavigationOutput,
        simulation_data: SimulationData,
    ) -> GuidanceOutput:
        return cpp_guid_to_python(
            self._cpp_impl.compute_reference_from_python(navigationdata, simulation_data)
        )

    def reset(self) -> None:
        self._cpp_impl.reset()

    def copy(self) -> CppGuidance:
        return CppGuidance(self._cpp_impl.clone())


class CppController(ControllerBase):
    """
    Python wrapper around a C++ ``argos::gnc::ControllerBase`` implementation.
    """

    def __init__(self, cpp_impl: _cpp.CppControllerBase):
        self._cpp_impl = cpp_impl
        super().__init__()

    def _check_initialization(self):
        if not isinstance(self._cpp_impl, _cpp.CppControllerBase):
            raise TypeError("cpp_impl must be an instance of argos._cpp.CppControllerBase.")

    @classmethod
    def from_library(
        cls,
        library_path: str | os.PathLike,
        params: dict | None = None,
        **param_kwargs,
    ) -> CppController:
        merged = dict(params) if params is not None else {}
        merged.update(param_kwargs)
        impl = _cpp.load_controller_plugin(str(Path(library_path).expanduser().resolve()), merged)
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
    ) -> CppController:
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

    def compute_control(
        self,
        navigation_output: NavigationOutput,
        guidance_output: GuidanceOutput,
    ) -> ControlOutput:
        return cpp_ctrl_to_python(
            self._cpp_impl.compute_control_from_python(navigation_output, guidance_output)
        )

    def reset(self) -> None:
        self._cpp_impl.reset()

    def copy(self) -> CppController:
        return CppController(self._cpp_impl.clone())


class CppControlAllocator(ControlAllocatorBase):
    """
    Python wrapper around a C++ ``argos::gnc::ControlAllocatorBase`` implementation.
    """

    def __init__(self, cpp_impl: _cpp.CppControlAllocatorBase):
        self._cpp_impl = cpp_impl
        self.actuators = []
        self._synced_actuators_ref = None
        self._synced_actuators_len = -1
        super().__init__()

    def _check_initialization(self):
        if not isinstance(self._cpp_impl, _cpp.CppControlAllocatorBase):
            raise TypeError(
                "cpp_impl must be an instance of argos._cpp.CppControlAllocatorBase."
            )

    @classmethod
    def from_library(
        cls,
        library_path: str | os.PathLike,
        params: dict | None = None,
        **param_kwargs,
    ) -> CppControlAllocator:
        merged = dict(params) if params is not None else {}
        merged.update(param_kwargs)
        impl = _cpp.load_allocator_plugin(str(Path(library_path).expanduser().resolve()), merged)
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
    ) -> CppControlAllocator:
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

    def set_actuators(self, actuators: list):
        super().set_actuators(actuators)
        self._cpp_impl.set_actuators_from_python(actuators)
        self._synced_actuators_ref = actuators
        self._synced_actuators_len = len(actuators) if actuators is not None else 0

    def allocate(self, control_output: ControlOutput):
        actuators = self.actuators
        act_len = len(actuators) if actuators is not None else 0
        if (
            self._synced_actuators_ref is not actuators
            or self._synced_actuators_len != act_len
        ):
            self._cpp_impl.set_actuators_from_python(actuators)
            self._synced_actuators_ref = actuators
            self._synced_actuators_len = act_len
        commands = self._cpp_impl.allocate_from_python(control_output)
        for actuator, cmd in zip(actuators, commands):
            actuator.set_command(float(cmd))

    def reset(self) -> None:
        self._cpp_impl.reset()

    def copy(self) -> CppControlAllocator:
        cloned = CppControlAllocator(self._cpp_impl.clone())
        if self.actuators:
            cloned.set_actuators(list(self.actuators))
        return cloned


def load_navigation(
    path_or_sources: str | os.PathLike | Sequence[str | os.PathLike],
    *,
    params: dict | None = None,
    **kwargs,
) -> CppNavigation:
    """Load a C++ Navigation plugin from a ``.cpp`` source file (JIT-compiled & cached) or shared library."""
    build_kwargs, merged_params = _split_build_and_params(params, kwargs)
    lib_path = _resolve_library_path(path_or_sources, build_kwargs)
    return CppNavigation.from_library(lib_path, params=merged_params)


def load_guidance(
    path_or_sources: str | os.PathLike | Sequence[str | os.PathLike],
    *,
    params: dict | None = None,
    **kwargs,
) -> CppGuidance:
    """Load a C++ Guidance plugin from a ``.cpp`` source file (JIT-compiled & cached) or shared library."""
    build_kwargs, merged_params = _split_build_and_params(params, kwargs)
    lib_path = _resolve_library_path(path_or_sources, build_kwargs)
    return CppGuidance.from_library(lib_path, params=merged_params)


def load_controller(
    path_or_sources: str | os.PathLike | Sequence[str | os.PathLike],
    *,
    params: dict | None = None,
    **kwargs,
) -> CppController:
    """Load a C++ Controller plugin from a ``.cpp`` source file (JIT-compiled & cached) or shared library."""
    build_kwargs, merged_params = _split_build_and_params(params, kwargs)
    lib_path = _resolve_library_path(path_or_sources, build_kwargs)
    return CppController.from_library(lib_path, params=merged_params)


def load_allocator(
    path_or_sources: str | os.PathLike | Sequence[str | os.PathLike],
    *,
    params: dict | None = None,
    **kwargs,
) -> CppControlAllocator:
    """Load a C++ Control Allocator plugin from a ``.cpp`` source file (JIT-compiled & cached) or shared library."""
    build_kwargs, merged_params = _split_build_and_params(params, kwargs)
    lib_path = _resolve_library_path(path_or_sources, build_kwargs)
    return CppControlAllocator.from_library(lib_path, params=merged_params)


def load_transition(
    path_or_sources: str | os.PathLike | Sequence[str | os.PathLike],
    *,
    params: dict | None = None,
    **kwargs,
):
    """Load a C++ MissionManager transition plugin from a ``.cpp`` source file (JIT-compiled & cached) or shared library."""
    from argos.core.transitions import CppTransitionCondition

    build_kwargs, merged_params = _split_build_and_params(params, kwargs)
    lib_path = _resolve_library_path(path_or_sources, build_kwargs)
    return CppTransitionCondition.from_library(lib_path, params=merged_params)
