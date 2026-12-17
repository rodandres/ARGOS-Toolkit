"""
Public visualization API for ARGOS Toolkit.

Re-exports the primary trajectory, state-variable, GNC, CR3BP astrodynamics,
and attitude plotting functions along with shared styling helpers.
"""

from argos.visualization.astro_graphs import (
    graph_effective_potential_2d,
    graph_effective_potential_3d,
    plot_L_points,
    plot_beta_evolution,
    plot_eigenvalues,
    plot_family_summary,
    plot_halo,
    plot_lyapunov_family,
    zvc_plot,
)
from argos.visualization.attitude_graphs import (
    animate_attitude,
    plot_attitude_error,
    plot_attitude_states,
    plot_euler_angles,
    plot_frames,
    plot_torques,
)
from argos.visualization.gnc import (
    plot_control_result,
    plot_state_comparison,
)
from argos.visualization.state_variables import (
    plot_angular_velocity,
    plot_attitude_quaternions,
    plot_position,
    plot_velocity,
)
from argos.visualization.style import (
    can_show_plots,
    finalize_figure,
    style_3d_axes,
    style_axes,
    style_colorbar,
    style_figure,
)
from argos.visualization.trajectories import (
    plot_trajectory,
    plot_trajectory_3d,
    plot_trajectory_xy,
    plot_trajectory_xz,
    plot_trajectory_yz,
)

__all__ = [
    # Styling
    "can_show_plots",
    "finalize_figure",
    "style_3d_axes",
    "style_axes",
    "style_colorbar",
    "style_figure",
    # Trajectories
    "plot_trajectory",
    "plot_trajectory_3d",
    "plot_trajectory_xy",
    "plot_trajectory_xz",
    "plot_trajectory_yz",
    # State variables
    "plot_angular_velocity",
    "plot_attitude_quaternions",
    "plot_position",
    "plot_velocity",
    # GNC
    "plot_control_result",
    "plot_state_comparison",
    # CR3BP astrodynamics
    "graph_effective_potential_2d",
    "graph_effective_potential_3d",
    "plot_L_points",
    "plot_beta_evolution",
    "plot_eigenvalues",
    "plot_family_summary",
    "plot_halo",
    "plot_lyapunov_family",
    "zvc_plot",
    # Attitude
    "animate_attitude",
    "plot_attitude_error",
    "plot_attitude_states",
    "plot_euler_angles",
    "plot_frames",
    "plot_torques",
]
