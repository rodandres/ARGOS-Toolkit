"""
Attitude plotting and 3D orientation animation helpers.

All functions use the shared styling utilities from
:mod:`argos.visualization.style` and support headless execution via
``show=False`` and ``save_path=...``.
"""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from argos.math import euler_from_quaternion, quaternion_error, quaternion_to_DCM
from argos.visualization.style import (
    ACCENT_COLOR,
    LINE_COLOR,
    SECONDARY_COLOR,
    can_show_plots,
    finalize_figure,
    style_3d_axes,
    style_axes,
    style_figure,
)


def _normalize_quaternions(q: np.ndarray) -> np.ndarray:
    """Normalize a 1D (4,) or 2D (N, 4) scalar-last quaternion array."""
    arr = np.asarray(q, dtype=float)
    if arr.ndim == 1:
        norm = np.linalg.norm(arr)
        return arr / norm if norm > 0.0 else arr.copy()
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    return arr / norms


def plot_frames(
    q1: np.ndarray,
    q2: np.ndarray,
    *,
    show: bool = True,
    save_path: Path | str | None = None,
    dpi: int = 150,
) -> tuple[Figure, Any]:
    """
    Plot two 3D body-frame orientations against the reference triad.

    Parameters
    ----------
    q1 : np.ndarray, shape (4,)
        Initial attitude quaternion (scalar-last ``[qx, qy, qz, qw]``).
    q2 : np.ndarray, shape (4,)
        Target attitude quaternion (scalar-last ``[qx, qy, qz, qw]``).
    show : bool, optional
        Display the figure if an interactive backend is active.
    save_path : Path or str, optional
        If provided, save the figure to this path.
    dpi : int, optional
        Resolution in dots per inch when saving.

    Returns
    -------
    tuple[Figure, Any]
        Created Matplotlib figure and 3D axes.
    """
    q1_n = _normalize_quaternions(q1)
    q2_n = _normalize_quaternions(q2)

    origin = np.zeros(3)
    basis = np.eye(3)
    basis1 = quaternion_to_DCM(q1_n) @ basis
    basis2 = quaternion_to_DCM(q2_n) @ basis
    euler1 = np.rad2deg(euler_from_quaternion(q1_n))
    euler2 = np.rad2deg(euler_from_quaternion(q2_n))

    fig = plt.figure(figsize=(8, 8))
    style_figure(fig)
    ax = fig.add_subplot(111, projection="3d")

    axis_names = ["X", "Y", "Z"]
    for idx, color in enumerate(["r", "g", "b"]):
        ax.quiver(*origin, *basis[:, idx], color=color, linestyle="dashed", alpha=0.3)
        ax.quiver(
            *origin, *basis1[:, idx], color=color, linewidth=2, label=f"Initial {axis_names[idx]}"
        )
        ax.quiver(
            *origin,
            *basis2[:, idx],
            color=color,
            linestyle="dotted",
            linewidth=2,
            label=f"Target {axis_names[idx]}",
        )

    title = (
        "Attitude Comparison\n"
        f"Initial Euler [deg]: R={euler1[0]:.1f}, P={euler1[1]:.1f}, Y={euler1[2]:.1f}\n"
        f"Target Euler [deg]: R={euler2[0]:.1f}, P={euler2[1]:.1f}, Y={euler2[2]:.1f}"
    )
    style_3d_axes(ax, title=title, xlabel="X", ylabel="Y", zlabel="Z")
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.set_box_aspect([1, 1, 1])
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()

    finalize_figure(fig, show=show, save_path=save_path, dpi=dpi)
    return fig, ax


def plot_euler_angles(
    time: np.ndarray,
    quaternions: np.ndarray,
    *,
    reference_quaternions: np.ndarray | None = None,
    degrees: bool = True,
    title: str = "Euler Angles vs Time",
    show: bool = True,
    save_path: Path | str | None = None,
    dpi: int = 150,
) -> tuple[Figure, np.ndarray]:
    """
    Plot roll, pitch, and yaw Euler angles derived from a quaternion trajectory.

    Parameters
    ----------
    time : np.ndarray, shape (N,)
        Time vector [s].
    quaternions : np.ndarray, shape (N, 4)
        Scalar-last quaternion trajectory ``[qx, qy, qz, qw]``.
    reference_quaternions : np.ndarray, shape (N, 4) or (4,), optional
        Optional reference quaternion (constant or trajectory).
    degrees : bool, optional
        If True (default), plot angles in degrees; otherwise radians.
    title : str, optional
        Figure title.
    show : bool, optional
        Display the figure if an interactive backend is active.
    save_path : Path or str, optional
        If provided, save the figure to this path.
    dpi : int, optional
        Resolution in dots per inch when saving.

    Returns
    -------
    tuple[Figure, np.ndarray]
        Created Matplotlib figure and array of 3 subplot axes.
    """
    t = np.asarray(time, dtype=float)
    q_norm = _normalize_quaternions(quaternions)
    eulers = np.array([euler_from_quaternion(q) for q in q_norm])
    scale = 180.0 / np.pi if degrees else 1.0
    unit = "deg" if degrees else "rad"
    eulers = eulers * scale

    ref_eulers = None
    if reference_quaternions is not None:
        q_ref = _normalize_quaternions(reference_quaternions)
        if q_ref.ndim == 1:
            ref_eulers = np.tile(euler_from_quaternion(q_ref) * scale, (len(t), 1))
        else:
            ref_eulers = np.array([euler_from_quaternion(q) for q in q_ref]) * scale

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    style_figure(fig)
    labels = ["Roll", "Pitch", "Yaw"]

    for idx, ax in enumerate(axes):
        style_axes(
            ax,
            title=title if idx == 0 else None,
            xlabel="Time [s]" if idx == 2 else None,
            ylabel=f"{labels[idx]} [{unit}]",
        )
        ax.plot(t, eulers[:, idx], color=LINE_COLOR, linewidth=1.6, label="Actual")
        if ref_eulers is not None:
            ax.plot(
                t,
                ref_eulers[:, idx],
                color=ACCENT_COLOR,
                linestyle="--",
                linewidth=1.3,
                label="Reference",
            )
        ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    finalize_figure(fig, show=show, save_path=save_path, dpi=dpi)
    return fig, axes


def plot_attitude_error(
    time: np.ndarray,
    quaternions: np.ndarray,
    desired_quaternion: np.ndarray,
    *,
    degrees: bool = True,
    title: str = "Attitude Error vs Time",
    show: bool = True,
    save_path: Path | str | None = None,
    dpi: int = 150,
) -> tuple[Figure, Any]:
    """
    Plot the principal rotation angle error between actual and desired attitude.

    Parameters
    ----------
    time : np.ndarray, shape (N,)
        Time vector [s].
    quaternions : np.ndarray, shape (N, 4)
        Actual scalar-last quaternion trajectory.
    desired_quaternion : np.ndarray, shape (4,) or (N, 4)
        Desired scalar-last quaternion (constant or per-sample).
    degrees : bool, optional
        If True (default), plot error angle in degrees; otherwise radians.
    title : str, optional
        Axes title.
    show : bool, optional
        Display the figure if an interactive backend is active.
    save_path : Path or str, optional
        If provided, save the figure to this path.
    dpi : int, optional
        Resolution in dots per inch when saving.

    Returns
    -------
    tuple[Figure, Any]
        Created Matplotlib figure and axes.
    """
    t = np.asarray(time, dtype=float)
    q_act = _normalize_quaternions(quaternions)
    q_des = _normalize_quaternions(desired_quaternion)

    angles = np.empty(len(t), dtype=float)
    for i in range(len(t)):
        qd = q_des if q_des.ndim == 1 else q_des[i]
        q_err = quaternion_error(q_act[i], qd)
        qw = float(np.clip(abs(q_err[3]), 0.0, 1.0))
        angles[i] = 2.0 * np.arccos(qw)

    if degrees:
        angles = np.rad2deg(angles)
    unit = "deg" if degrees else "rad"

    fig, ax = plt.subplots(figsize=(10, 4.5))
    style_figure(fig)
    style_axes(ax, title=title, xlabel="Time [s]", ylabel=f"Error Angle [{unit}]")
    ax.plot(t, angles, color=ACCENT_COLOR, linewidth=1.8, label="Principal Error Angle")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()

    finalize_figure(fig, show=show, save_path=save_path, dpi=dpi)
    return fig, ax


def plot_attitude_states(
    results: dict[str, np.ndarray],
    q_desired: np.ndarray | None = None,
    *,
    show: bool = True,
    save_path: Path | str | None = None,
    dpi: int = 150,
) -> tuple[Figure, np.ndarray]:
    """
    Plot attitude quaternion components and body angular velocity from a results dict.

    Parameters
    ----------
    results : dict of str to np.ndarray
        Dictionary containing ``"time"``, ``"q"``, and ``"w"`` (and optionally
        ``"q_measured"`` and ``"w_measured"``).
    q_desired : np.ndarray, shape (4,), optional
        Optional desired scalar-last quaternion for sign alignment and overlay.
    show : bool, optional
        Display the figure if an interactive backend is active.
    save_path : Path or str, optional
        If provided, save the figure to this path.
    dpi : int, optional
        Resolution in dots per inch when saving.

    Returns
    -------
    tuple[Figure, np.ndarray]
        Created Matplotlib figure and array of 7 subplot axes (4 quaternion + 3 omega).
    """
    t = np.asarray(results["time"], dtype=float)
    q = _normalize_quaternions(results["q"])
    w = np.asarray(results["w"], dtype=float)

    q_meas = _normalize_quaternions(results["q_measured"]) if "q_measured" in results else None
    w_meas = np.asarray(results["w_measured"], dtype=float) if "w_measured" in results else None

    q_des_norm = _normalize_quaternions(q_desired) if q_desired is not None else None
    q_aligned = q.copy()
    q_meas_aligned = q_meas.copy() if q_meas is not None else None
    if q_des_norm is not None:
        for i in range(len(t)):
            if np.dot(q_aligned[i], q_des_norm) < 0.0:
                q_aligned[i] = -q_aligned[i]
            if q_meas_aligned is not None and np.dot(q_meas_aligned[i], q_des_norm) < 0.0:
                q_meas_aligned[i] = -q_meas_aligned[i]

    fig, axes = plt.subplots(7, 1, figsize=(10, 12), sharex=True)
    style_figure(fig)

    q_labels = ["qx", "qy", "qz", "qw"]
    for i in range(4):
        ax = axes[i]
        style_axes(ax, title="Attitude State vs Time" if i == 0 else None, ylabel=q_labels[i])
        ax.plot(t, q_aligned[:, i], color=LINE_COLOR, label="Actual")
        if q_meas_aligned is not None:
            ax.plot(t, q_meas_aligned[:, i], color=SECONDARY_COLOR, linestyle=":", label="Measured")
        if q_des_norm is not None:
            ax.axhline(q_des_norm[i], color=ACCENT_COLOR, linestyle="--", label="Desired")
        if i == 0:
            ax.legend(loc="best", fontsize=8)

    w_labels = ["ωx [rad/s]", "ωy [rad/s]", "ωz [rad/s]"]
    for i in range(3):
        ax = axes[4 + i]
        style_axes(
            ax,
            xlabel="Time [s]" if i == 2 else None,
            ylabel=w_labels[i],
        )
        ax.plot(t, w[:, i], color=LINE_COLOR, label="Actual")
        if w_meas is not None:
            ax.plot(t, w_meas[:, i], color=SECONDARY_COLOR, linestyle=":", label="Measured")
        if i == 0:
            ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    finalize_figure(fig, show=show, save_path=save_path, dpi=dpi)
    return fig, axes


def plot_torques(
    results: dict[str, np.ndarray],
    *,
    show: bool = True,
    save_path: Path | str | None = None,
    dpi: int = 150,
) -> tuple[Figure, np.ndarray]:
    """
    Plot commanded control torque and applied actuator torque vs time.

    Parameters
    ----------
    results : dict of str to np.ndarray
        Dictionary containing ``"time"``, ``"tau_control"``, and ``"tau_applied"``.
    show : bool, optional
        Display the figure if an interactive backend is active.
    save_path : Path or str, optional
        If provided, save the figure to this path.
    dpi : int, optional
        Resolution in dots per inch when saving.

    Returns
    -------
    tuple[Figure, np.ndarray]
        Created Matplotlib figure and array of 3 subplot axes.
    """
    t = np.asarray(results["time"], dtype=float)
    tau_control = np.asarray(results["tau_control"], dtype=float)
    tau_applied = np.asarray(results["tau_applied"], dtype=float)
    labels = ["τx", "τy", "τz"]
    colors = ["r", "g", "b"]

    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    style_figure(fig)
    for idx, ax in enumerate(axes):
        style_axes(
            ax,
            title=f"{labels[idx]} vs Time",
            xlabel="Time [s]" if idx == 2 else None,
            ylabel="Torque [N·m]",
        )
        ax.plot(t, tau_control[:, idx], color=colors[idx], label=f"Control {labels[idx]}")
        ax.plot(
            t,
            tau_applied[:, idx],
            linestyle="--",
            color=colors[idx],
            alpha=0.8,
            label=f"Applied {labels[idx]}",
        )
        ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    finalize_figure(fig, show=show, save_path=save_path, dpi=dpi)
    return fig, axes


def animate_attitude(
    results: dict[str, np.ndarray],
    q_desired: np.ndarray | None = None,
    *,
    interval: int = 20,
    frame_skip: int = 10,
    show: bool = True,
) -> FuncAnimation | None:
    """
    Animate spacecraft 3D body-frame evolution over time.

    Parameters
    ----------
    results : dict of str to np.ndarray
        Dictionary containing ``"time"`` and ``"q"``.
    q_desired : np.ndarray, shape (4,), optional
        Optional desired attitude quaternion to overlay as dotted axes.
    interval : int, optional
        Delay between animation frames [ms].
    frame_skip : int, optional
        Stride between plotted samples.
    show : bool, optional
        Display the animation if an interactive backend is active.

    Returns
    -------
    FuncAnimation or None
        Animation object when an interactive backend is active, else ``None``.
    """
    t = np.asarray(results["time"], dtype=float)
    q_hist = _normalize_quaternions(results["q"])
    r_desired = (
        quaternion_to_DCM(_normalize_quaternions(q_desired)) if q_desired is not None else None
    )

    fig = plt.figure(figsize=(8, 8))
    style_figure(fig)
    ax = fig.add_subplot(111, projection="3d")
    style_3d_axes(ax, title="Attitude Animation", xlabel="X", ylabel="Y", zlabel="Z")

    def update(frame: int) -> None:
        ax.cla()
        body_axes = quaternion_to_DCM(q_hist[frame]) @ np.eye(3)
        origin = np.zeros(3)
        basis = np.eye(3)
        for idx, color in enumerate(["r", "g", "b"]):
            ax.quiver(*origin, *basis[:, idx], color=color, linestyle="dashed", alpha=0.3)
            if r_desired is not None:
                ax.quiver(*origin, *r_desired[:, idx], color=color, linestyle=":", alpha=0.6)
            ax.quiver(*origin, *body_axes[:, idx], color=color, linewidth=2)
        ax.set_xlim([-1, 1])
        ax.set_ylim([-1, 1])
        ax.set_zlim([-1, 1])
        ax.set_title(f"Attitude Animation\nt = {t[frame]:.2f} s")
        ax.set_box_aspect([1, 1, 1])

    if not show or not can_show_plots():
        plt.close(fig)
        return None

    animation = FuncAnimation(
        fig,
        update,
        frames=range(0, len(t), max(1, frame_skip)),
        interval=interval,
        repeat=True,
    )
    plt.show()
    return animation
