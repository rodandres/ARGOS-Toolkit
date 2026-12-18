import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import argos.visualization as viz
from argos.frames.frames import BODY_frame, ECI_frame
from argos.general.data_save import SimulationHistory
from argos.general.dataclasses import SpacecraftData

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _assert_valid_png(path: Path) -> None:
    assert path.exists(), f"Expected PNG file at {path}"
    data = path.read_bytes()
    assert len(data) > 100
    assert data.startswith(PNG_MAGIC)


@pytest.fixture()
def sample_metadata(tmp_path):
    """Create a tiny SimulationHistory exported to CSV for plotting smoke tests."""
    history = SimulationHistory(
        chunk_size=16,
        data_file_path=str(tmp_path / "npz"),
        auto_convert_to_csv=True,
        csv_folder_path=str(tmp_path / "csv"),
        cleanup_tmp=False,
        verbose=False,
    )
    history.add_spacecraft_history("SC1")

    for step in range(10):
        t = float(step) * 0.5
        q = Rotation.from_euler("xyz", [0.05 * t, -0.03 * t, 0.1 * t]).as_quat()
        data = SpacecraftData()
        data.t = t
        data.tick = step
        data.true_state.position = np.array([10.0 * t, 5.0 * np.sin(t), 2.0 * np.cos(t)])
        data.true_state.velocity = np.array([10.0, 5.0 * np.cos(t), -2.0 * np.sin(t)])
        data.true_state.attitude = q
        data.true_state.angular_velocity = np.array([0.05, -0.03, 0.1])
        data.true_state.translational_frame = ECI_frame
        data.true_state.rotational_frame = ECI_frame

        data.navigation_data.spacecraft_state.position = data.true_state.position + 0.1
        data.navigation_data.spacecraft_state.velocity = data.true_state.velocity
        data.navigation_data.spacecraft_state.attitude = q
        data.navigation_data.spacecraft_state.angular_velocity = data.true_state.angular_velocity

        data.guidance_data.state.position = np.array([10.0 * t, 0.0, 0.0])
        data.guidance_data.state.velocity = np.array([10.0, 0.0, 0.0])
        data.guidance_data.state.attitude = np.array([0.0, 0.0, 0.0, 1.0])
        data.guidance_data.state.angular_velocity = np.zeros(3)

        data.control_data.force = np.array([1.0, -0.5, 0.25])
        data.control_data.torque = np.array([0.1, -0.05, 0.02])
        data.control_data.frame = BODY_frame

        data.exerted_data.force = np.array([0.95, -0.45, 0.20])
        data.exerted_data.torque = np.array([0.09, -0.05, 0.02])
        data.exerted_data.frame = BODY_frame

        history.record_spacecraft("SC1", data)

    return history.finalize()


def test_visualization_public_exports():
    for name in (
        "style_figure",
        "style_axes",
        "style_3d_axes",
        "finalize_figure",
        "can_show_plots",
        "plot_trajectory_xy",
        "plot_trajectory_3d",
        "plot_position",
        "plot_velocity",
        "plot_attitude_quaternions",
        "plot_angular_velocity",
        "plot_control_result",
        "plot_L_points",
        "plot_frames",
        "plot_euler_angles",
        "plot_attitude_error",
        "plot_attitude_states",
        "plot_torques",
        "animate_attitude",
    ):
        assert hasattr(viz, name), f"Missing export: {name}"


def test_trajectories_smoke(tmp_path, sample_metadata):
    out_dir = tmp_path / "plots"
    viz.plot_trajectory_xy(
        "SC1",
        sample_metadata,
        save=True,
        show=False,
        output_dir=out_dir,
        filename="traj_xy.png",
        dpi=72,
    )
    _assert_valid_png(out_dir / "traj_xy.png")

    viz.plot_trajectory_3d(
        "SC1",
        sample_metadata,
        save=True,
        show=False,
        output_dir=out_dir,
        filename="traj_3d.png",
        dpi=72,
    )
    _assert_valid_png(out_dir / "traj_3d.png")


def test_state_variables_smoke(tmp_path, sample_metadata):
    out_dir = tmp_path / "plots"
    for fn, fname in [
        (viz.plot_position, "pos.png"),
        (viz.plot_velocity, "vel.png"),
        (viz.plot_attitude_quaternions, "quat.png"),
        (viz.plot_angular_velocity, "omega.png"),
    ]:
        fn(
            "SC1",
            sample_metadata,
            save=True,
            show=False,
            output_dir=out_dir,
            filename=fname,
            dpi=72,
        )
        _assert_valid_png(out_dir / fname)


def test_gnc_smoke(tmp_path, sample_metadata):
    out_dir = tmp_path / "plots"
    viz.plot_control_result(
        "SC1",
        sample_metadata,
        save=True,
        show=False,
        output_dir=out_dir,
        filename="control.png",
        dpi=72,
    )
    _assert_valid_png(out_dir / "control.png")


def test_astro_graphs_smoke(tmp_path):
    out_dir = tmp_path / "plots"
    viz.plot_L_points(
        mu=0.01215,
        show=False,
        save=True,
        output_dir=out_dir,
        filename="l_points.png",
        dpi=72,
    )
    _assert_valid_png(out_dir / "l_points.png")


def test_attitude_graphs_smoke(tmp_path):
    out_dir = tmp_path / "plots"
    t = np.linspace(0.0, 5.0, 20)
    q = np.array(
        [Rotation.from_euler("xyz", [0.1 * ti, -0.05 * ti, 0.2 * ti]).as_quat() for ti in t]
    )
    q_des = Rotation.from_euler("xyz", [0.2, 0.0, 0.3]).as_quat()
    w = np.tile([0.1, -0.05, 0.2], (len(t), 1))
    tau_c = np.tile([0.05, -0.02, 0.01], (len(t), 1))
    tau_a = tau_c * 0.9

    viz.plot_frames(q[0], q_des, show=False, save_path=out_dir / "frames.png", dpi=72)
    _assert_valid_png(out_dir / "frames.png")

    viz.plot_euler_angles(
        t, q, reference_quaternions=q_des, show=False, save_path=out_dir / "euler.png", dpi=72
    )
    _assert_valid_png(out_dir / "euler.png")

    viz.plot_attitude_error(t, q, q_des, show=False, save_path=out_dir / "att_err.png", dpi=72)
    _assert_valid_png(out_dir / "att_err.png")

    results = {
        "time": t,
        "q": q,
        "w": w,
        "q_measured": q,
        "w_measured": w,
        "tau_control": tau_c,
        "tau_applied": tau_a,
    }
    viz.plot_attitude_states(
        results, q_desired=q_des, show=False, save_path=out_dir / "att_states.png", dpi=72
    )
    _assert_valid_png(out_dir / "att_states.png")

    viz.plot_torques(results, show=False, save_path=out_dir / "torques.png", dpi=72)
    _assert_valid_png(out_dir / "torques.png")

    anim = viz.animate_attitude(results, q_desired=q_des, show=False)
    assert anim is None
