"""Generate MkDocs API reference pages under ``docs/api/``.

This script scans ``src/argos/`` (including nested subpackages and top-level
modules) and refreshes ``docs/api/*.md``. It intentionally does **not**
overwrite ``mkdocs.yml`` or ``docs/index.md``.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src" / "argos"
DOCS_DIR = PROJECT_ROOT / "docs"
API_DIR = DOCS_DIR / "api"

ACRONYMS = {
    "rcs": "RCS",
    "cr3bp": "CR3BP",
    "rk45": "RK45",
    "cpp": "C++",
    "gnc": "GNC",
    "sdk": "SDK",
}

PACKAGE_TITLES = {
    "cpp": "C++ GNC SDK & Plugin Loader",
    "environments": "Environments",
}


def module_import_path(file_path: Path) -> str:
    """Return the dotted Python import path for a module under ``src/argos``."""
    relative = file_path.relative_to(SRC_DIR).with_suffix("")
    return "argos." + ".".join(relative.parts)


def display_name(name: str) -> str:
    """Convert a snake_case or kebab-case identifier into a clean title."""
    words = name.replace("-", "_").split("_")
    formatted = [ACRONYMS.get(w.lower(), w.capitalize()) for w in words if w]
    return " ".join(formatted)


def generate_package_page(package_path: Path) -> tuple[str, str]:
    """Generate a Markdown API reference page for a package and its subpackages."""
    filename = f"{package_path.name}.md"
    page_title = PACKAGE_TITLES.get(package_path.name, display_name(package_path.name))

    modules = sorted(
        path
        for path in package_path.rglob("*.py")
        if path.name != "__init__.py" and "__pycache__" not in path.parts
    )

    lines = [
        '<span class="argos-kicker">API REFERENCE <span class="argos-kicker-sep">&middot;</span>'
        f' <span class="argos-kicker-sub">argos.{package_path.name}</span></span>',
        "",
        f"# {page_title}",
        "",
    ]

    for module in modules:
        mod_import = module_import_path(module)
        rel_parts = module.relative_to(package_path).with_suffix("").parts
        section_title = " / ".join(display_name(part) for part in rel_parts)
        lines.extend(
            [
                f"## {section_title}",
                "",
                f"::: {mod_import}",
                "",
            ]
        )

    (API_DIR / filename).write_text("\n".join(lines), encoding="utf-8")
    return page_title, f"api/{filename}"


def generate_top_level_modules_page() -> tuple[str, str]:
    """Generate the API page for top-level modules (`argos.math`, `argos.general_tools`)."""
    top_modules = sorted(
        path
        for path in SRC_DIR.glob("*.py")
        if path.name != "__init__.py" and not path.name.startswith("_")
    )

    lines = [
        '<span class="argos-kicker">API REFERENCE <span class="argos-kicker-sep">&middot;</span>'
        ' <span class="argos-kicker-sub">argos.math &amp; general_tools</span></span>',
        "",
        "# Math & General Tools",
        "",
    ]

    for module in top_modules:
        mod_import = module_import_path(module)
        lines.extend(
            [
                f"## {display_name(module.stem)}",
                "",
                f"::: {mod_import}",
                "",
            ]
        )

    filename = "math_and_tools.md"
    (API_DIR / filename).write_text("\n".join(lines), encoding="utf-8")
    return "Math & Tools", f"api/{filename}"


def generate_api_index() -> None:
    """Generate the API Reference overview page."""
    content = """<span class="argos-kicker">API REFERENCE <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">AUTO-GENERATED</span></span>

# API Reference

The API reference is generated directly from the ARGOS Toolkit source code and its NumPy-style docstrings via `mkdocstrings`.

## Package Map by Architectural Layer

| Layer | Package | Purpose |
|---|---|---|
| **L0 — Foundations** | [`argos.frames`](frames.md) | Immutable `Frame` definitions and per-spacecraft rigid `TransformsManager` |
| **L0 — Foundations** | [`argos.math` & `general_tools`](math_and_tools.md) | Quaternion/Euler/DCM conversions, attitude error, history lookup & SLERP |
| **L0 — Foundations** | [`argos.environments`](environments.md) | `EnvironmentBase` and `ClassicalEnvironment` perturbation models |
| **L0 — Foundations** | [`argos.maneuvers`](maneuvers.md) | `ImpulsiveManeuver` scheduled instant delta-v definitions |
| **L0 — Foundations** | [`argos.cislunar_astrodynamics`](cislunar_astrodynamics.md) | Standalone CR3BP equations, STM, differential correction & continuation |
| **L1 — Data & Numerics** | [`argos.general`](general.md) | Shared `@dataclass(slots=True)` DTOs, chunked `SimulationHistory`, constants |
| **L1 — Data & Numerics** | [`argos.solvers`](solvers.md) | Unified `solve()` dispatcher (`CPP_RK45`, `NATIVE_RK45`, `SCIPY_RK45`) |
| **L1 — Data & Numerics** | [`argos.cpp`](cpp.md) | C++17 GNC/Transition plugin compiler, SDK paths, and Python wrappers |
| **L2 — Subsystems** | [`argos.faults`](faults.md) | `FaultMode`, `FaultEvent`, `FaultInjector`, `FaultManager`, sensor/RCS faults |
| **L2 — Subsystems** | [`argos.sensors`](sensors.md) | `SensorBase`, error models, `Accelerometer`, `Gyroscope`, `AbsoluteSensor` |
| **L2 — Subsystems** | [`argos.actuators`](actuators.md) | `ActuatorBase` and `RCSThruster` (PWM / bang-bang, C++ `RCSThrusterBank`) |
| **L2 — Subsystems** | [`argos.navigation`](navigation.md) | `NavigationBase`, `IdealNavigation`, `CustomNavigation` |
| **L2 — Subsystems** | [`argos.guidance`](guidance.md) | `GuidanceBase`, `ConstantReferenceGuidance`, `CustomGuidanceLaw` |
| **L2 — Subsystems** | [`argos.controllers`](controllers.md) | `ControllerBase`, PD controllers, `ControlAllocatorBase`, RCS allocators |
| **L2 — Subsystems** | [`argos.propagators`](propagators.md) | Native translational/rotational propagators and EOM functions |
| **L3 — Orchestration** | [`argos.core`](core.md) | `Simulation`, `Spacecraft`, `MissionManager`, and built-in C++ transitions |
| **L3 — Output** | [`argos.visualization`](visualization.md) | Matplotlib trajectory, attitude, GNC, state, and CR3BP plotting utilities |

!!! note "Regenerating API Stubs"
    Run `python script.py` from the repository root whenever you add or move Python modules under `src/argos/`. The script only refreshes `docs/api/*.md` and leaves `mkdocs.yml` and `docs/index.md` untouched.
"""
    (API_DIR / "index.md").write_text(content, encoding="utf-8")


def discover_packages() -> list[Path]:
    """Discover all top-level packages under ``src/argos``."""
    return [
        path
        for path in sorted(SRC_DIR.iterdir())
        if path.is_dir() and (path / "__init__.py").exists() and path.name != "__pycache__"
    ]


def main() -> None:
    """Refresh all Markdown files under ``docs/api/``."""
    API_DIR.mkdir(parents=True, exist_ok=True)
    generate_api_index()

    pages: list[tuple[str, str]] = [generate_top_level_modules_page()]
    for package in discover_packages():
        pages.append(generate_package_page(package))

    print("API reference pages refreshed under docs/api/:")
    for title, rel_path in pages:
        print(f"  - {title}: {rel_path}")


if __name__ == "__main__":
    main()
