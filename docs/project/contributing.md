<span class="argos-kicker">PROJECT <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">COMMUNITY &amp; DEVELOPERS</span></span>

# Contributing to ARGOS Toolkit

Thank you for your interest in contributing to **ARGOS Toolkit** (*Aerospace Research for GNC Operational Scenarios*)!

!!! info "Current Project Stage"
    ARGOS is developed as part of an ongoing academic and aerospace research initiative. Community involvement through **bug reports, feature proposals, algorithm discussions, technical references, and documentation improvements** is strongly encouraged via [GitHub Issues](https://github.com/rodandres/ARGOS-GNC-Toolkit/issues). Before starting work on a large code contribution or Pull Request, please open an issue first to align on scope and architecture.

---

## Ways to Contribute

- **Bug Reports:** Report unexpected numerical, physical, or API behavior with a minimal reproducible script, OS, and Python version.
- **Feature & Algorithm Proposals:** Suggest new perturbation models, sensors, actuators, estimation filters, FDIR strategies, or astrodynamics tools.
- **Documentation & Examples:** Fix typos, clarify mathematical formulations, or share new mission scenarios.
- **Code & Tests:** Submit clean, well-tested Pull Requests for approved issues or items from the **[Future Work & Roadmap](roadmap_and_limitations.md)**.

---

## Local Development Setup

### Prerequisites

- **Python 3.11 – 3.14**
- **C++17 compiler** (`g++`, `clang++`, or MSVC) and **CMake**
- **Git**

### 1. Clone & Create a Virtual Environment

```bash
git clone https://github.com/rodandres/ARGOS-GNC-Toolkit.git
cd ARGOS-GNC-Toolkit
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

### 2. Install Editable Package with Dev & Docs Extras

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev,docs]"
```

This builds the C++17 `argos._cpp` extension via `scikit-build-core` and installs `pytest`, `ruff`, and `mkdocs-material`.

### 3. Rebuilding After C++17 Changes

Any edits under `cpp/argos/` or `CMakeLists.txt` require rebuilding the compiled pybind11 extension before running tests:

```bash
python -m pip install -e . --no-build-isolation
```

---

## Quality Gates & Verification

All Pull Requests are validated automatically by GitHub Actions (`.github/workflows/tests.yml` and `.github/workflows/docs.yml`). Run the same checks locally before pushing:

### Linting & Formatting (`ruff`)

```bash
ruff check src tests
ruff format --check src tests
```

To automatically format and apply safe lint fixes:

```bash
ruff format src tests
ruff check --fix src tests
```

### Automated Test Suite (`pytest`)

```bash
MPLBACKEND=Agg pytest -q
```

Useful targeted test commands:

```bash
pytest tests/test_imports.py -q        # Verify clean module imports
pytest tests/propagators/ -q           # Propagator & solver tests
pytest tests/cpp/ -q                   # C++17 backend & parity tests
pytest tests/integration/ -q           # End-to-end GNC & mission pipelines
```

### Documentation Build (`mkdocs`)

If you added or moved Python modules under `src/argos/`, refresh the generated API pages first:

```bash
python scripts/generate_api_docs.py
```

Then run a strict build (zero warnings allowed):

```bash
mkdocs build --strict
```

To preview locally with live reload:

```bash
mkdocs serve
```

---

## Architectural Invariants

Every contribution must respect the core engineering conventions of ARGOS:

| Invariant | Requirement |
| :--- | :--- |
| **Units** | Strict SI (`m`, `s`, `kg`, `rad`, `N`, `N·m`) across all simulation modules (`cislunar_astrodynamics` uses normalized CR3BP units). |
| **Quaternions** | Scalar-last `[qx, qy, qz, qw]` everywhere (matching `scipy.spatial.transform.Rotation` and C++ `quaternion_dynamics`). |
| **State Ordering** | 13-state `[pos(3), vel(3), quat(4), omega(3)]`; translational `[r(3), v(3)]`; rotational `[q(4), omega(3)]`. |
| **Decoupled Extensibility** | New components must subclass their `*Base` ABC and avoid importing `Simulation` at runtime (use `TYPE_CHECKING` for annotations). |
| **Dual-Backend Parity** | Performance-critical models ported to `cpp/argos/` must include parity unit tests matching the Python reference to tight numerical tolerance. |
| **Docstrings** | Use NumPy-style docstrings for all public APIs so `mkdocstrings` renders clean reference pages. |

For the repository-level checklist, see [`CONTRIBUTING.md`](https://github.com/rodandres/ARGOS-GNC-Toolkit/blob/main/CONTRIBUTING.md) in the repository root.
