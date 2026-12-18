<span class="argos-kicker">PROJECT <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">AUTHORSHIP &amp; RESEARCH</span></span>

# Citation & Related Publications

If you use **ARGOS Toolkit** in academic research, theses, conference papers, or engineering studies, please cite the software using the metadata below.

---

## Creator & Maintainer

**Andrés Felipe Rodríguez Acosta**

Aerospace Engineering student focused on spacecraft Guidance, Navigation, and Control (GNC), cislunar astrodynamics, Rendezvous and Proximity Operations and Docking (RPOD), Model-Based Systems Engineering (MBSE), embedded electronics, and rocketry.

- **Personal Website:** [rodandres.github.io](https://rodandres.github.io/)
- **GitHub:** [@rodandres](https://github.com/rodandres)
- **LinkedIn:** [Andrés Felipe Rodríguez Acosta](https://www.linkedin.com/in/andr%C3%A9s-felipe-rodr%C3%ADguez-acosta-8a2b761a7/)

---

## How to Cite ARGOS Toolkit

This repository includes a machine-readable [`CITATION.cff`](https://github.com/rodandres/ARGOS-GNC-Toolkit/blob/main/CITATION.cff) file at the root, enabling GitHub's built-in **"Cite this repository"** button.

### BibTeX

```bibtex
@software{rodriguez_acosta_2026_argos,
  author       = {Rodríguez Acosta, Andrés Felipe},
  title        = {{ARGOS Toolkit: Aerospace Research for GNC Operational Scenarios}},
  version      = {0.1.0},
  year         = {2026},
  publisher    = {GitHub},
  url          = {https://github.com/rodandres/ARGOS-GNC-Toolkit},
  license      = {Apache-2.0}
}
```

### APA / Plain Text

> Rodríguez Acosta, A. F. (2026). *ARGOS Toolkit: Aerospace Research for GNC Operational Scenarios* (Version 0.1.0) [Computer software]. GitHub. https://github.com/rodandres/ARGOS-GNC-Toolkit

!!! note "Zenodo DOI & Companion Paper"
    A permanent **Zenodo DOI** will be minted upon the first tagged GitHub Release (`v0.1.0`) and added to `CITATION.cff` and this page. A companion research publication detailing the mission-oriented GNC simulation architecture, cislunar RPOD workflows, and MBSE integration is currently in preparation.

---

## Related Articles & Technical References

The mathematical formulations, numerical methods, and systems-engineering concepts implemented in ARGOS draw upon established spacecraft GNC, astrodynamics, and MBSE literature:

### Spacecraft Attitude Dynamics & GNC
- **Markley, F. L., & Crassidis, J. L.** (2014). *Fundamentals of Spacecraft Attitude Determination and Control*. Springer. (Quaternion kinematics, rigid-body Euler equations, attitude error representations, and PD/PID attitude control.)
- **Wie, B.** (2008). *Space Vehicle Dynamics and Control* (2nd ed.). AIAA Education Series. (Quaternion feedback control, thruster control allocation, and rigid-body dynamics.)
- **Fehse, W.** (2003). *Automated Rendezvous and Docking of Spacecraft*. Cambridge University Press. (Mission phases, RPOD operational concepts, safety/fault considerations, and relative navigation.)

### Cislunar Astrodynamics & CR3BP
- **Szebehely, V.** (1967). *Theory of Orbits: The Restricted Problem of Three Bodies*. Academic Press. (CR3BP equations of motion, Jacobi constant, and collinear/triangular Lagrange points.)
- **Howell, K. C.** (1984). Three-dimensional, periodic, 'halo' orbits. *Celestial Mechanics*, 32(1), 53–71. (Differential correction, State Transition Matrix formulation, and Halo orbit family continuation.)
- **Koon, W. S., Lo, M. W., Marsden, J. E., & Ross, S. D.** (2011). *Dynamical Systems, the Three-Body Problem and Space Mission Design*. Marsden Books. (Lyapunov/Halo families, invariant manifolds, and cislunar trajectory design.)

### Numerical Integration & Systems Engineering
- **Dormand, J. R., & Prince, P. J.** (1980). A family of embedded Runge–Kutta formulae. *Journal of Computational and Applied Mathematics*, 6(1), 19–26. (Adaptive RK45(4) integrator implemented in both Python and C++17.)
- **Roques, P.** (2018). *Systems Architecture Modeling with the Arcadia Method: A Practical Guide to Capella*. ISTE Press / Elsevier. (MBSE methodology guiding ARGOS's mission-oriented architecture and planned Capella integration.)
