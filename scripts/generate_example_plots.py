"""Generate static high-DPI example plots for the MkDocs documentation.

Runs each runnable example script under ``examples/py/`` with a headless
Matplotlib backend (``Agg``), intercepts ``matplotlib.pyplot.show`` to export
selected figures to ``docs/assets/examples/``, and cleans up any temporary
simulation output folders created during execution.

Usage
-----
    python scripts/generate_example_plots.py
"""

from __future__ import annotations

import os
import runpy
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = PROJECT_ROOT / "examples" / "py"
OUTPUT_DIR = PROJECT_ROOT / "docs" / "assets" / "examples"
DPI = 180

# Map each example script to {show_call_index: output_filename}
EXAMPLE_PLOT_SPECS: list[tuple[str, dict[int, str]]] = [
    (
        "example_1.py",
        {
            0: "example_1_attitude_quaternions.png",
            3: "example_1_control_result.png",
        },
    ),
    (
        "example_2.py",
        {
            3: "example_2_trajectory_3d.png",
            5: "example_2_state_comparison.png",
        },
    ),
    (
        "example_3.py",
        {
            0: "example_3_cr3bp_trajectory.png",
            1: "example_3_position.png",
        },
    ),
    (
        "example_4.py",
        {
            0: "example_4_attitude_quaternions.png",
            6: "example_4_trajectory_3d.png",
        },
    ),
    (
        "example_5_faults_and_maneuvers.py",
        {
            0: "example_5_attitude_quaternions.png",
            2: "example_5_velocity_maneuver.png",
        },
    ),
    (
        "example_6_cpp_gnc_and_transitions.py",
        {
            0: "example_6_attitude_quaternions.png",
            1: "example_6_angular_velocity.png",
        },
    ),
    (
        "Continuation of Lyapunov and Halo Orbit Families.py",
        {
            0: "cr3bp_lyapunov_halo_families.png",
        },
    ),
]


def run_and_capture(script_name: str, fig_map: dict[int, str]) -> None:
    """Execute an example script in a temporary directory and save selected figures."""
    script_path = EXAMPLES_DIR / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Example script not found: {script_path}")

    print(f"[generate_example_plots] Running {script_name} ...")
    counter = {"idx": 0}
    saved: list[str] = []
    import argos.visualization.style as viz_style

    original_show = plt.show
    original_can_show = viz_style.can_show_plots

    def _capture_show(*args, **kwargs):
        idx = counter["idx"]
        counter["idx"] += 1
        fig = plt.gcf()
        if idx in fig_map:
            out_path = OUTPUT_DIR / fig_map[idx]
            fig.savefig(
                out_path,
                dpi=DPI,
                bbox_inches="tight",
                facecolor=fig.get_facecolor(),
            )
            saved.append(out_path.name)
        plt.close(fig)

    plt.show = _capture_show
    viz_style.can_show_plots = lambda: True
    prev_cwd = Path.cwd()
    try:
        with tempfile.TemporaryDirectory(prefix="argos_plot_gen_") as tmpdir:
            os.chdir(tmpdir)
            runpy.run_path(str(script_path), run_name="__main__")
    finally:
        os.chdir(prev_cwd)
        plt.show = original_show
        viz_style.can_show_plots = original_can_show
        plt.close("all")

    missing = set(fig_map.values()) - set(saved)
    if missing:
        raise RuntimeError(
            f"{script_name} only triggered {counter['idx']} plt.show() calls; "
            f"missing expected figures: {sorted(missing)}"
        )
    print(f"  -> Saved: {', '.join(saved)} (captured from {counter['idx']} plots)")


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for script_name, fig_map in EXAMPLE_PLOT_SPECS:
        run_and_capture(script_name, fig_map)
    print(f"[generate_example_plots] Done. Figures written to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
