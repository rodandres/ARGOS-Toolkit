<span class="argos-kicker">05 // USER GUIDE <span class="argos-kicker-sep">//</span> <span class="argos-kicker-sub">DATA PERSISTENCE &amp; PLOTTING</span></span>

# Simulation History & Visualization

ARGOS decouples simulation execution from post-processing so long, high-rate simulations stay memory-bounded.

---

## 1. How `SimulationHistory` Works

During `Simulation.simulate()`, each spacecraft's telemetry (true state, navigation, guidance, control, exerted forces/torques, and phase transition events) is buffered in fixed-size chunks and flushed progressively to compressed `.npz` files under a temporary directory.

When `sim.simulate()` finishes, it calls `finalize()` and returns a `SimulationHistoryMetadata` object pointing to:

- **`simulation_history_metadata.json`**: spacecraft list, chunk paths, CSV paths, and simulation parameters.
- **Per-spacecraft `.npz` chunks** (and `<Spacecraft>_transition_events.json`).
- **Per-spacecraft `.csv` files** (when `auto_save_csv=True`).

```python
from argos.core.simulation import Simulation

sim = Simulation(
    max_sim_time=600.0,
    environment=env,
    auto_save_csv=True,   # Export clean CSVs at end of run
    cleanup_tmp=True,     # Remove temporary NPZ chunks after CSV export
)

metadata = sim.simulate()
```

### Querying Historical States (`get_state_at`)

Use `argos.general_tools.get_state_at` to retrieve or interpolate a spacecraft's state at an arbitrary timestamp (with linear interpolation for vectors and SLERP for attitude quaternions):

```python
from argos.general_tools import get_state_at

state_at_100s = get_state_at(sim.simulation_data, "SC1", target_time=100.0)
```

---

## 2. Built-in Visualization Utilities

All plotting functions under `argos.visualization` accept either a single spacecraft name (`"SC1"`) or a list of names (`["SC1", "SC2"]`) together with `metadata`:

| Module | Key Functions | Purpose |
|---|---|---|
| `argos.visualization.trajectories` | `plot_trajectory`, `plot_trajectory_3d`, `plot_trajectory_xy`, `plot_trajectory_xz`, `plot_trajectory_yz` | 2D projections and 3D orbital trajectories (with optional central body sphere/marker) |
| `argos.visualization.state_variables` | `plot_position`, `plot_velocity`, `plot_attitude_quaternions`, `plot_angular_velocity` | Time-series plots of translational and rotational state components |
| `argos.visualization.attitude_graphs` | `plot_euler_angles`, `plot_attitude_error` | Euler-angle evolution and quaternion attitude error |
| `argos.visualization.gnc` | `plot_control_result`, `plot_state_comparison` | Commanded vs. exerted control and multi-spacecraft / nav-vs-true comparisons |
| `argos.visualization.astro_graphs` | CR3BP & orbit-family plots | Periodic orbit families and cislunar trajectories |

```python
from argos.visualization.state_variables import plot_attitude_quaternions, plot_angular_velocity
from argos.visualization.trajectories import plot_trajectory_3d
from argos.visualization.gnc import plot_control_result

plot_attitude_quaternions("Spacecraft_1", metadata, show=True)
plot_angular_velocity("Spacecraft_1", metadata, show=True)
plot_control_result("Spacecraft_1", metadata, show=True)
plot_trajectory_3d(["SC1", "SC2"], metadata, body="Earth", show=True)
```

!!! tip "Headless / Batch Execution"
    When running scripts on a server or in CI without a display, set `MPLBACKEND=Agg` in your environment and pass `show=False` (or save figures explicitly).
