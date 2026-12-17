<span class="argos-kicker">06 // USER GUIDE <span class="argos-kicker-sep">//</span> <span class="argos-kicker-sub">CR3BP &amp; ORBIT FAMILIES</span></span>

# Cislunar Astrodynamics (CR3BP)

The `argos.cislunar_astrodynamics` package provides standalone tools for studying the Earth–Moon Circular Restricted Three-Body Problem (CR3BP), computing Lagrange points, propagating State Transition Matrices (STMs), and continuing planar Lyapunov and 3D Halo / NRHO orbit families.

---

## 1. Normalized Units vs. SI Units

Unlike the main GNC `Simulation` engine (which operates in strict SI units), `argos.cislunar_astrodynamics` uses **canonical dimensionless CR3BP units** where the Earth–Moon distance $L^*$, total system mass $M^*$, and mean angular rate $n$ are normalized to $1$.

<div class="argos-definition" markdown="1">
<div class="argos-definition__title">DEFINITION 01 // EARTH-MOON CR3BP NORMALIZATION</div>

$$
\mu = \frac{m_2}{m_1 + m_2} \approx 0.01215, \qquad
L^* = 384{,}400\;\text{km}, \qquad
T^* = \frac{27.321661 \times 86{,}400}{2\pi}\;\text{s}
$$

$$
\mathbf{r}_{\text{SI}} = L^* \,\mathbf{r}_{\text{nd}}, \qquad
\mathbf{v}_{\text{SI}} = \frac{L^*}{T^*} \,\mathbf{v}_{\text{nd}}, \qquad
t_{\text{SI}} = T^* \, t_{\text{nd}}
$$

</div>

<div class="argos-definition" markdown="1">
<div class="argos-definition__title">DEFINITION 02 // EFFECTIVE POTENTIAL &amp; JACOBI CONSTANT</div>

$$
U^*(x, y, z) = \frac{1}{2}(x^2 + y^2) + \frac{1 - \mu}{r_1} + \frac{\mu}{r_2}, \qquad
C = 2 U^*(x, y, z) - \left(\dot{x}^2 + \dot{y}^2 + \dot{z}^2\right)
$$

</div>

---

## 2. Core Capabilities

| Module | Key Functions | Purpose |
|---|---|---|
| `argos.cislunar_astrodynamics.cr3bp_engine` | `cr3bp`, `find_L_points`, `jacobi_constant`, `effective_potential`, `linearized_dynamics`, `eigenvalues_on_L_points`, `stm_dynamics` | Equations of motion, collinear/triangular Lagrange points, Jacobi integral, and STM propagation |
| `argos.cislunar_astrodynamics.lyapunov_halo_engine` | `differential_correction`, `continue_lyapunov_family`, `seed_halo_from_bifurcation`, `continue_halo_family` | Differential correction, bifurcation detection, and pseudo-arclength continuation to NRHOs |

---

## 3. Bridging CR3BP Orbits into Full 6-DOF Simulations

Once you compute a periodic orbit initial condition `(x0, 0, z0, 0, ydot0, 0)` in normalized CR3BP units, convert it to SI units and pass it directly into `NativeTranslationalPropagator(orbital_model="CR3BP", integration_method="CPP_RK45")`:

```python
import numpy as np
from argos.propagators.native_propagator import NativeTranslationalPropagator

MU = 1.215e-2
LENGTH_FACTOR = 384400.0e3
TIME_FACTOR_SEC = 27.321661 / (2.0 * np.pi) * 24 * 3600

r0_si = np.array([1.02262383, 0.0, -0.18250869]) * LENGTH_FACTOR
v0_si = np.array([0.0, -0.10456466, 0.0]) * LENGTH_FACTOR / TIME_FACTOR_SEC

prop = NativeTranslationalPropagator(
    orbital_model="CR3BP",
    integration_method="CPP_RK45",
)
```

See both related walkthroughs:
- [Example 3, CR3BP Trajectory Propagation](../examples/example_3.md)
- [CR3BP Lyapunov & Halo Orbit Continuation](../examples/cr3bp_continuation.md)
