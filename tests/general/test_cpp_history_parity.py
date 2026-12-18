from pathlib import Path

import numpy as np

from argos.frames.frames import BODY_frame, CR3BP_ROTATING_frame, ECI_frame, NONE_frame
from argos.frames.frames_base import Frame
from argos.general.data_save import (
    SimulationHistory,
    SpacecraftHistory,
)
from argos.general.dataclasses import SpacecraftData
from argos.general_tools import get_state_at


def _make_sample_data(step: int, frames_cycle: bool = True) -> SpacecraftData:
    data = SpacecraftData()
    data.t = 0.5 * step
    data.tick = step

    data.true_state.position = np.array([1.0 + step, 2.0 + step, 3.0 + step], dtype=np.float64)
    data.true_state.velocity = np.array([0.1 * step, -0.2 * step, 0.3 * step], dtype=np.float64)
    data.true_state.acceleration = np.array(
        [1e-3 * step, 2e-3 * step, -3e-3 * step], dtype=np.float64
    )
    q = np.array([0.1 * step, 0.2, -0.1, 1.0], dtype=np.float64)
    data.true_state.attitude = q / np.linalg.norm(q)
    data.true_state.angular_velocity = np.array([0.01 * step, -0.02, 0.03], dtype=np.float64)
    data.true_state.angular_acceleration = np.array([1e-4, -2e-4, 3e-4 * step], dtype=np.float64)

    if frames_cycle and step % 2 == 1:
        data.true_state.translational_frame = ECI_frame
        data.true_state.rotational_frame = ECI_frame
    else:
        data.true_state.translational_frame = CR3BP_ROTATING_frame
        data.true_state.rotational_frame = CR3BP_ROTATING_frame

    data.navigation_data.spacecraft_state.position = data.true_state.position + 0.01
    data.navigation_data.spacecraft_state.velocity = data.true_state.velocity - 0.001
    data.navigation_data.spacecraft_state.acceleration = data.true_state.acceleration * 0.5
    data.navigation_data.spacecraft_state.attitude = data.true_state.attitude.copy()
    data.navigation_data.spacecraft_state.angular_velocity = data.true_state.angular_velocity + 1e-4
    data.navigation_data.spacecraft_state.angular_acceleration = (
        data.true_state.angular_acceleration.copy()
    )
    data.navigation_data.spacecraft_state.translational_frame = CR3BP_ROTATING_frame
    data.navigation_data.spacecraft_state.rotational_frame = BODY_frame

    data.navigation_data.target_state.position = np.array([-5.0, 6.0, -7.0]) + step
    data.navigation_data.target_state.velocity = np.array([0.5, -0.5, 0.25])
    data.navigation_data.target_state.attitude = np.array([0, 0, 0, 1])  # int64 default check
    data.navigation_data.target_state.translational_frame = CR3BP_ROTATING_frame
    data.navigation_data.target_state.rotational_frame = NONE_frame

    data.guidance_data.state.position = np.array([10.0, 20.0, 30.0]) + step
    data.guidance_data.state.velocity = np.array([1.0, 2.0, 3.0])
    data.guidance_data.state.attitude = np.array([0.0, 0.0, 0.0, 1.0])
    data.guidance_data.state.translational_frame = ECI_frame
    data.guidance_data.state.rotational_frame = Frame(name="LVLH", inertial=False, origin="Target")

    data.control_data.force = np.array([1.5, -2.5, 3.5]) * (step + 1)
    data.control_data.torque = np.array([0.1, 0.2, -0.3])
    data.control_data.frame = BODY_frame

    data.exerted_data.force = data.control_data.force * 0.9
    data.exerted_data.torque = data.control_data.torque * 0.9
    data.exerted_data.frame = BODY_frame

    return data


def test_split_recording_matches_record_all_npz_and_csv(tmp_path):
    dir_full = tmp_path / "full"
    dir_split = tmp_path / "split"
    csv_full = tmp_path / "csv_full"
    csv_split = tmp_path / "csv_split"

    h_full = SimulationHistory(
        chunk_size=4,
        data_file_path=str(dir_full),
        auto_convert_to_csv=True,
        csv_folder_path=str(csv_full),
    )
    h_split = SimulationHistory(
        chunk_size=4,
        data_file_path=str(dir_split),
        auto_convert_to_csv=True,
        csv_folder_path=str(csv_split),
    )
    h_full.add_spacecraft_history("Chaser")
    h_split.add_spacecraft_history("Chaser")

    for step in range(10):
        d = _make_sample_data(step)
        h_full.record_spacecraft("Chaser", d)
        h_split.record_spacecraft_true_state("Chaser", d)
        h_split.record_spacecraft_rest_of_data("Chaser", d)

    meta_full = h_full.finalize()
    meta_split = h_split.finalize()

    assert meta_full.chunk_count["Chaser"] == meta_split.chunk_count["Chaser"] == 3

    for c in range(3):
        f1 = Path(meta_full.data_file_path) / f"Chaser_history_chunk_{c}.npz"
        f2 = Path(meta_split.data_file_path) / f"Chaser_history_chunk_{c}.npz"
        with np.load(f1, allow_pickle=False) as d1, np.load(f2, allow_pickle=False) as d2:
            assert set(d1.files) == set(d2.files)
            for key in d1.files:
                assert d1[key].dtype == d2[key].dtype, f"dtype mismatch on {key} chunk {c}"
                assert np.array_equal(d1[key], d2[key]), f"value mismatch on {key} chunk {c}"

    csv1 = (csv_full / f"simulation_{meta_full.unique_id}" / "Chaser.csv").read_text(
        encoding="utf-8"
    )
    csv2 = (csv_split / f"simulation_{meta_split.unique_id}" / "Chaser.csv").read_text(
        encoding="utf-8"
    )
    assert csv1 == csv2


def test_static_rest_mode_produces_bit_identical_npz_and_csv(tmp_path):
    dir_norm = tmp_path / "norm"
    dir_stat = tmp_path / "stat"
    csv_norm = tmp_path / "csv_norm"
    csv_stat = tmp_path / "csv_stat"

    h_norm = SimulationHistory(
        chunk_size=5,
        data_file_path=str(dir_norm),
        auto_convert_to_csv=True,
        csv_folder_path=str(csv_norm),
    )
    h_stat = SimulationHistory(
        chunk_size=5,
        data_file_path=str(dir_stat),
        auto_convert_to_csv=True,
        csv_folder_path=str(csv_stat),
    )
    h_norm.add_spacecraft_history("Target")
    h_stat.add_spacecraft_history("Target")
    h_stat.spacecrafts_history["Target"].set_static_rest(True)

    # Passive spacecraft: only true_state changes; rest-of-data stays at defaults
    for step in range(12):
        d = SpacecraftData()
        d.t = float(step) * 0.25
        d.tick = step
        d.true_state.position = np.array([100.0 + step, -200.0, 300.0 * step], dtype=np.float64)
        d.true_state.velocity = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        d.true_state.translational_frame = CR3BP_ROTATING_frame
        d.true_state.rotational_frame = NONE_frame

        h_norm.record_spacecraft_true_state("Target", d)
        h_norm.record_spacecraft_rest_of_data("Target", d)
        h_stat.record_spacecraft_true_state("Target", d)
        h_stat.record_spacecraft_rest_of_data("Target", d)

    meta_norm = h_norm.finalize()
    meta_stat = h_stat.finalize()

    for c in range(meta_norm.chunk_count["Target"]):
        f1 = Path(meta_norm.data_file_path) / f"Target_history_chunk_{c}.npz"
        f2 = Path(meta_stat.data_file_path) / f"Target_history_chunk_{c}.npz"
        with np.load(f1, allow_pickle=False) as d1, np.load(f2, allow_pickle=False) as d2:
            for key in d1.files:
                assert d1[key].dtype == d2[key].dtype, f"dtype mismatch on {key}"
                assert np.array_equal(d1[key], d2[key]), f"value mismatch on {key}"

    csv1 = (csv_norm / f"simulation_{meta_norm.unique_id}" / "Target.csv").read_text(
        encoding="utf-8"
    )
    csv2 = (csv_stat / f"simulation_{meta_stat.unique_id}" / "Target.csv").read_text(
        encoding="utf-8"
    )
    assert csv1 == csv2


def test_static_rest_mid_chunk_disable_preserves_prior_rows(tmp_path):
    h = SpacecraftHistory(spacecraft_name="SC", chunk_size=6, data_file_path=str(tmp_path))
    h.set_static_rest(True)

    for step in range(3):
        d = SpacecraftData()
        d.t = float(step)
        d.tick = step
        d.true_state.position = np.array([float(step), 0.0, 0.0])
        h.record_true_state(d)
        h.record_rest_of_data(d)

    # Disable static_rest mid-chunk (e.g. mission phase transition enables GNC)
    h.set_static_rest(False)
    d3 = _make_sample_data(3)
    h.record_true_state(d3)
    h.record_rest_of_data(d3)
    h.flush()

    with np.load(tmp_path / "SC_history_chunk_0.npz", allow_pickle=False) as saved:
        for r in range(3):
            assert np.array_equal(saved["estimated_sc_attitude"][r], [0.0, 0.0, 0.0, 1.0])
            assert saved["control_frame"][r] == "BODY"
        assert np.array_equal(saved["control_force"][3], d3.control_data.force)


def test_get_state_at_works_with_cpp_history_buffer(tmp_path):
    history = SimulationHistory(
        chunk_size=10, data_file_path=str(tmp_path), auto_convert_to_csv=False
    )
    history.add_spacecraft_history("Target")

    for step in range(5):
        d = _make_sample_data(step, frames_cycle=False)
        history.record_spacecraft_true_state("Target", d)
        history.record_spacecraft_rest_of_data("Target", d)
    # Record true state for the current in-progress tick (matches Simulation loop order)
    history.record_spacecraft_true_state("Target", _make_sample_data(5, frames_cycle=False))

    # Exact match
    st_exact = get_state_at(history, "Target", 1.0)
    assert np.allclose(st_exact.position, [3.0, 4.0, 5.0])
    assert st_exact.translational_frame == "CR3BP_ROTATING"

    # Interpolated match
    st_interp = get_state_at(history, "Target", 0.75)
    assert np.allclose(st_interp.position, [2.5, 3.5, 4.5])
    assert st_interp.translational_frame == "CR3BP_ROTATING"
