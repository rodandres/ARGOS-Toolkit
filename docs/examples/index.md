<span class="argos-kicker">EXAMPLES <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">RUNNABLE SCENARIOS</span></span>

# Examples Overview

All examples are available in both **percent-format Python scripts** (`examples/py/`) and synchronized **Jupyter notebooks** (`examples/ipynb/`).

| # | Example | Key Capabilities Demonstrated | Files |
|---|---|---|---|
| **01** | [Attitude Control](example_1.md) | 6-thruster RCS, `AbsoluteSensor`, `ConstantReferenceGuidance`, `PDAttitudeController`, `BasicRCSAllocator`, `NativeRotationalPropagator` (`CPP_RK45`) | `example_1.py` · `.ipynb` |
| **02** | [Multi-Spacecraft Translational](example_2.md) | Multiple spacecraft with independent step sizes (`dt=5 s` vs `10 s`), `REL2BP`, target tracking (`target_name`), 2D/3D trajectory plots | `example_2.py` · `.ipynb` |
| **03** | [CR3BP Trajectory Propagation](example_3.md) | Normalized-to-SI CR3BP conversion, Earth–Moon NRHO propagation (`orbital_model="CR3BP"`, `CPP_RK45`) | `example_3.py` · `.ipynb` |
| **04** | [Mission Phase Transitions](example_4.md) | Multi-phase `MissionManager`, `TimeTransition`, multi-sensor switching (`sensor_to_be_use=2`), coupled 6-DOF propagation | `example_4.py` · `.ipynb` |
| **05** | [Faults & Impulsive Maneuvers](example_5.md) | `ImpulsiveManeuver` delta-v burn, `FaultManager`, `FaultEvent`, `RCSThrusterPartialLoss` activation & recovery | `example_5_faults_and_maneuvers.py` · `.ipynb` |
| **06** | [C++ GNC & Custom Transitions](example_6.md) | `backend="python"` vs `backend="cpp"` benchmark, JIT-compiled custom C++17 controller (`load_controller`) & transition (`load_transition`), `profile=True` | `example_6_cpp_gnc_and_transitions.py` · `.ipynb` |
| **CR3BP** | [Lyapunov & Halo Continuation](cr3bp_continuation.md) | Lagrange points, differential correction, bifurcation detection, pseudo-arclength continuation to NRHOs | `Continuation of Lyapunov and Halo Orbit Families.py` · `.ipynb` |

!!! tip "Running Examples Headlessly"
    To run any Python example without opening interactive Matplotlib windows:
    ```bash
    MPLBACKEND=Agg python examples/py/example_1.py
    ```
