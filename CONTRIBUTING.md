# Contributing to ARGOS Toolkit

Thank you for your interest in **ARGOS Toolkit** (*Aerospace Research for GNC Operational Scenarios*)!

> **Note on Current Project Stage:** ARGOS is developed as part of an ongoing academic and research project. Community feedback, bug reports, feature proposals, algorithm discussions, and technical references are warmly welcomed via [GitHub Issues](https://github.com/rodandres/ARGOS-GNC-Toolkit/issues). Before opening a Pull Request for a major feature or architectural change, please open an issue first to align on design and scope.

---

## Ways to Contribute

- **Report bugs** or unexpected numerical/simulation behavior via GitHub Issues (include a minimal reproducible script and your Python/OS version).
- **Propose new features, GNC algorithms, or dynamics models** (e.g., perturbations, sensors, actuators, estimation filters, FDIR strategies).
- **Improve documentation, tutorials, or examples** (typos, mathematical clarifications, new mission scenarios).
- **Contribute code & tests** for approved issues, bug fixes, or roadmap items.

---

## Local Development Setup

### Prerequisites

- **Python 3.11 – 3.14**
- **C++17 compiler** (`g++`, `clang++`, or MSVC on Windows) and **CMake** (installed automatically by `scikit-build-core` if needed)
- **Git**

### 1. Clone and Create a Virtual Environment

```bash
git clone https://github.com/rodandres/ARGOS-GNC-Toolkit.git
cd ARGOS-GNC-Toolkit
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 2. Install in Editable Mode with Dev & Docs Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev,docs]"
```

This compiles the C++17 `argos._cpp` extension via `scikit-build-core` and installs `pytest`, `ruff`, and `mkdocs-material`.

### 3. Rebuilding After C++17 Changes

Whenever you modify files under `cpp/argos/` or `CMakeLists.txt`, rebuild the extension before running tests:

```bash
python -m pip install -e . --no-build-isolation
```

---

## Code Quality, Testing & Documentation Checks

Before submitting a Pull Request, please verify all checks locally:

### Linting & Formatting (`ruff`)

```bash
ruff check src tests
ruff format --check src tests
```

To auto-format and apply safe fixes:

```bash
ruff format src tests
ruff check --fix src tests
```

### Running the Test Suite (`pytest`)

```bash
MPLBACKEND=Agg pytest -q
```

You can also target a specific subsystem or verify clean module imports:

```bash
pytest tests/test_imports.py -q
pytest tests/propagators/ -q
pytest tests/cpp/ -q
```

### Building the Documentation (`mkdocs`)

If you added or moved Python modules under `src/argos/`, regenerate the API reference pages first:

```bash
python scripts/generate_api_docs.py
```

Then verify a strict documentation build with zero warnings:

```bash
mkdocs build --strict
```

To preview the documentation live in your browser:

```bash
mkdocs serve
```

---

## Architectural Conventions

To keep ARGOS modular, fast, and maintainable, please follow these core invariants:

1. **Strict SI Units:** Use meters (`m`), seconds (`s`), kilograms (`kg`), radians (`rad`), Newtons (`N`), and Newton-meters (`N·m`) across all simulation modules (`cislunar_astrodynamics` uses normalized CR3BP units).
2. **Scalar-Last Quaternions:** Always represent attitude quaternions as `[qx, qy, qz, qw]` (matching `scipy.spatial.transform.Rotation` and C++ `quaternion_dynamics`).
3. **Decoupled Extensibility:** New sensors, actuators, GNC laws, propagators, environments, and fault modes must subclass their corresponding `*Base` ABC and avoid importing `Simulation` at runtime (use `TYPE_CHECKING` for type hints).
4. **Python + C++17 Parity:** Any performance-critical model added to `cpp/argos/` must include unit tests verifying numerical parity against its Python counterpart.
5. **NumPy-Style Docstrings:** Document public classes, methods, and functions using NumPy-style docstrings for `mkdocstrings` compatibility.
6. **Package Naming:** Preserve exact module names (e.g., `argos.environments`).

---

## Pull Request Checklist

- [ ] Linked to an existing GitHub Issue (or clearly motivated in the PR description).
- [ ] New functionality includes unit tests (and integration tests where applicable).
- [ ] `ruff check src tests` and `ruff format --check src tests` pass with zero errors.
- [ ] `MPLBACKEND=Agg pytest -q` passes completely.
- [ ] `mkdocs build --strict` passes with zero warnings (if docs or public APIs changed).
- [ ] Updated `CHANGELOG.md` under `[Unreleased]` if appropriate.
