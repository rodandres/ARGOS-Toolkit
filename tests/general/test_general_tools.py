import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from argos.frames.frames import CR3BP_ROTATING_frame, ECI_frame
from argos.general.data_save import SimulationHistory
from argos.general.dataclasses import SpacecraftData
from argos.general_tools import get_state_at


def _make_sample(step: int, dt: float = 1.0) -> SpacecraftData:
    """Create a deterministic SpacecraftData sample with linear motion and z-axis rotation."""
    t = step * dt
    angle = 0.1 * t  # rad around z-axis
    quat = Rotation.from_euler("z", angle).as_quat()  # scalar-last [qx, qy, qz, qw]

    data = SpacecraftData()
    data.t = t
    data.tick = step
    data.true_state.position = np.array([10.0 * t, 20.0 * t, 30.0 * t], dtype=np.float64)
    data.true_state.velocity = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    data.true_state.acceleration = np.array([0.1 * t, 0.2 * t, 0.3 * t], dtype=np.float64)
    data.true_state.attitude = quat
    data.true_state.angular_velocity = np.array([0.0, 0.0, 0.1], dtype=np.float64)
    data.true_state.angular_acceleration = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    data.true_state.translational_frame = ECI_frame
    data.true_state.rotational_frame = CR3BP_ROTATING_frame
    return data


def _build_multi_chunk_history(tmp_path, n_samples: int = 10, chunk_size: int = 3):
    """Populate a SimulationHistory spanning multiple flushed NPZ chunks."""
    history = SimulationHistory(
        chunk_size=chunk_size,
        data_file_path=str(tmp_path),
        auto_convert_to_csv=False,
    )
    history.add_spacecraft_history("SC1")
    for step in range(n_samples):
        history.record_spacecraft("SC1", _make_sample(step, dt=1.0))
    return history


def test_get_state_at_multi_chunk_exact_lookup(tmp_path):
    # 10 samples with chunk_size=3 -> chunks 0 (t=0,1,2), 1 (t=3,4,5), 2 (t=6,7,8), in-memory (t=9)
    history = _build_multi_chunk_history(tmp_path, n_samples=10, chunk_size=3)

    for t_query in [0.0, 2.0, 3.0, 5.0, 6.0, 8.0, 9.0]:
        st = get_state_at(history, "SC1", t_query)
        np.testing.assert_allclose(st.position, [10.0 * t_query, 20.0 * t_query, 30.0 * t_query])
        expected_q = Rotation.from_euler("z", 0.1 * t_query).as_quat()
        np.testing.assert_allclose(st.attitude, expected_q, atol=1e-12)
        assert st.translational_frame == "ECI"
        assert st.rotational_frame == "CR3BP_ROTATING"
        assert type(st.translational_frame) is str
        assert type(st.rotational_frame) is str


def test_get_state_at_intra_chunk_interpolation(tmp_path):
    # 11 samples with chunk_size=3 -> chunk 0 (0,1,2), chunk 1 (3,4,5), chunk 2 (6,7,8), mem (9,10)
    history = _build_multi_chunk_history(tmp_path, n_samples=11, chunk_size=3)

    for t_query in [0.25, 1.5, 4.75, 7.2, 9.5]:
        st = get_state_at(history, "SC1", t_query)
        np.testing.assert_allclose(
            st.position, [10.0 * t_query, 20.0 * t_query, 30.0 * t_query], atol=1e-12
        )
        expected_q = Rotation.from_euler("z", 0.1 * t_query).as_quat()
        # Quaternions q and -q represent the same rotation
        assert np.allclose(st.attitude, expected_q, atol=1e-12) or np.allclose(
            st.attitude, -expected_q, atol=1e-12
        )
        assert st.translational_frame == "ECI"
        assert st.rotational_frame == "CR3BP_ROTATING"


def test_get_state_at_cross_chunk_boundary_interpolation(tmp_path):
    # chunk 0: [0,1,2], chunk 1: [3,4,5], chunk 2: [6,7,8], in-memory: [9]
    history = _build_multi_chunk_history(tmp_path, n_samples=10, chunk_size=3)

    # Disk-to-disk boundaries: (2, 3) and (5, 6); disk-to-memory boundary: (8, 9)
    for t_query in [2.5, 5.25, 8.75]:
        st = get_state_at(history, "SC1", t_query)
        np.testing.assert_allclose(
            st.position, [10.0 * t_query, 20.0 * t_query, 30.0 * t_query], atol=1e-12
        )
        expected_q = Rotation.from_euler("z", 0.1 * t_query).as_quat()
        assert np.allclose(st.attitude, expected_q, atol=1e-12) or np.allclose(
            st.attitude, -expected_q, atol=1e-12
        )
        assert st.translational_frame == "ECI"
        assert st.rotational_frame == "CR3BP_ROTATING"


def test_get_state_at_when_in_memory_chunk_just_flushed(tmp_path):
    # 6 samples with chunk_size=3 -> chunks 0 and 1 flushed, in-memory buffer empty (index=0)
    history = _build_multi_chunk_history(tmp_path, n_samples=6, chunk_size=3)
    assert history.spacecrafts_history["SC1"].index == 0

    st_exact = get_state_at(history, "SC1", 5.0)
    np.testing.assert_allclose(st_exact.position, [50.0, 100.0, 150.0])

    st_boundary = get_state_at(history, "SC1", 2.5)
    np.testing.assert_allclose(st_boundary.position, [25.0, 50.0, 75.0])

    with pytest.raises(ValueError):
        get_state_at(history, "SC1", 5.5)


def test_get_state_at_out_of_range_and_unknown_spacecraft(tmp_path):
    history = _build_multi_chunk_history(tmp_path, n_samples=10, chunk_size=3)

    with pytest.raises(ValueError, match="not found"):
        get_state_at(history, "UNKNOWN", 1.0)

    with pytest.raises(ValueError):
        get_state_at(history, "SC1", -0.5)

    with pytest.raises(ValueError):
        get_state_at(history, "SC1", 9.5)
