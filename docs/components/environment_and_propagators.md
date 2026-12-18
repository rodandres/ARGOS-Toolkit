<span class="argos-kicker">BUILT-IN COMPONENTS <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">ENVIRONMENT &amp; PROPAGATORS</span></span>

# Environment & Propagators

To simulate a spacecraft's motion, you pair an **Environment** (which provides external physical context) with one or two **Propagators** (one for orbital/translational motion and one for attitude/rotational motion).

---

## `ClassicalEnvironment`

`ClassicalEnvironment` provides the shared space environment for your `Simulation`, including external perturbation torque hooks.

```python
from argos.environments.environments import ClassicalEnvironment

env = ClassicalEnvironment()
```

---

## `NativeTranslationalPropagator`

Integrates the spacecraft's 3D position and velocity $(\mathbf{r}, \mathbf{v})$ under your chosen orbital dynamics model plus any net actuator forces.

| `orbital_model` | Physical Model | Typical Use Case |
|---|---|---|
| `"REL2BP"` | Relative Two-Body Problem (Earth gravity by default) | LEO, MEO, GEO, and Earth-centered rendezvous |
| `"CR3BP"` | Earth–Moon Circular Restricted Three-Body Problem | Cislunar trajectories, Lyapunov, Halo, and NRHO orbits |
| `"NEWTON"` (or `None`) | Pure Newtonian $\mathbf{a} = \mathbf{F}/m$ (no central gravity) | Deep-space proximity operations or isolated force tests |

```python
from argos.propagators.native_propagator import NativeTranslationalPropagator

# Earth two-body orbit using the fast C++ RK45 solver
leo_prop = NativeTranslationalPropagator(
    orbital_model="REL2BP",
    integration_method="CPP_RK45",
)

# Earth-Moon cislunar CR3BP propagation
cislunar_prop = NativeTranslationalPropagator(
    orbital_model="CR3BP",
    integration_method="CPP_RK45",
)
```

---

## `NativeRotationalPropagator`

Integrates rigid-body attitude dynamics using **scalar-last quaternions** $[q_x, q_y, q_z, q_w]$ and angular velocity $\boldsymbol{\omega}$ under Euler's equations with actuator and environmental torques.

```python
from argos.frames.frames import ENU_inertial_frame
from argos.propagators.native_propagator import NativeRotationalPropagator

rot_prop = NativeRotationalPropagator(
    integration_method="CPP_RK45",
    propagation_frame=ENU_inertial_frame,
)
```

---

## Choosing a Numerical Solver (`integration_method`)

Both native propagators accept the same `integration_method` parameter:

| Option | Engine | When to Use |
|---|---|---|
| `"CPP_RK45"` *(default)* | Compiled C++17 Runge–Kutta–Fehlberg | Best for almost all simulations, fast and accurate |
| `"NATIVE_RK45"` | Pure Python RK45 | Useful for debugging or step-by-step inspection in Python |
| `"SCIPY_RK45"` | `scipy.integrate.solve_ivp` | Useful for cross-checking against SciPy's adaptive solver |

---

## Reference Frames

ARGOS includes predefined reference frames in `argos.frames.frames` that you can pass to propagators and inspect on state outputs:

- `BODY_frame`, Spacecraft body-fixed frame (where actuator forces and torques are summed).
- `ENU_inertial_frame`, Inertial reference frame for attitude and orbital propagation.
- `CR3BP_frame`, Rotating Earth–Moon synodic frame.
- `NONE_frame`, Unassigned frame placeholder.
