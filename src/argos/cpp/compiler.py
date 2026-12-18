"""Cross-platform JIT compiler and SDK path helpers for ARGOS C++ GNC plugins."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path

import argos

_PLUGIN_ABI_VERSION = 1


def _shared_lib_extension() -> str:
    system = platform.system()
    if system == "Windows":
        return ".dll"
    if system == "Darwin":
        return ".dylib"
    return ".so"


def is_shared_library_path(path: str | os.PathLike) -> bool:
    """Return True if *path* has a platform shared library suffix."""
    suffix = Path(path).suffix.lower()
    return suffix in {".so", ".dylib", ".dll"}


def get_include_dir() -> Path:
    """
    Return the directory containing the public ARGOS C++ GNC SDK headers.

    Returns
    -------
    pathlib.Path
        Path to the directory containing ``argos/types.hpp``, ``argos/plugin.hpp``,
        and ``argos/gnc/*.hpp``.
    """
    pkg_dir = Path(argos.__file__).resolve().parent
    installed = pkg_dir / "include"
    if (installed / "argos" / "plugin.hpp").is_file():
        return installed

    # Editable-install fallback pointing directly to the repository checkout.
    repo_candidate = pkg_dir.parent.parent / "cpp" / "include"
    if (repo_candidate / "argos" / "plugin.hpp").is_file():
        return repo_candidate

    raise FileNotFoundError(
        "Could not locate ARGOS C++ SDK headers (argos/plugin.hpp). "
        "Reinstall argos-gnc to install the C++ SDK headers."
    )


def get_cmake_dir() -> Path:
    """
    Return the directory containing ``argosConfig.cmake`` for ``find_package(argos)``.

    Returns
    -------
    pathlib.Path
        Path to the CMake package configuration directory.
    """
    pkg_dir = Path(argos.__file__).resolve().parent
    installed = pkg_dir / "cmake"
    if (installed / "argosConfig.cmake").is_file():
        return installed

    repo_candidate = pkg_dir.parent.parent / "cpp" / "cmake"
    if (repo_candidate / "argosConfig.cmake").is_file():
        return repo_candidate

    raise FileNotFoundError(
        "Could not locate argosConfig.cmake. "
        "Reinstall argos-gnc to install CMake configuration files."
    )


def get_default_cache_dir() -> Path:
    """Return the default directory used to cache JIT-compiled C++ plugins."""
    env_dir = os.environ.get("ARGOS_CPP_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    if platform.system() == "Windows":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "argos" / "cpp_plugins"

    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "argos" / "cpp_plugins"


def _detect_compiler(compiler: str | None) -> str:
    if compiler:
        found = shutil.which(compiler)
        if found:
            return found
        if Path(compiler).is_file():
            return str(Path(compiler))
        raise RuntimeError(f"Requested C++ compiler '{compiler}' was not found.")

    env_cxx = os.environ.get("CXX")
    if env_cxx:
        found = shutil.which(env_cxx)
        if found:
            return found

    candidates = (
        ["cl", "clang++", "g++"] if platform.system() == "Windows" else ["g++", "clang++", "c++"]
    )
    for cand in candidates:
        found = shutil.which(cand)
        if found:
            return found

    raise RuntimeError(
        "No C++17 compiler found on PATH. Install g++, clang++, or MSVC cl, "
        "or set the CXX environment variable."
    )


def _is_msvc(compiler_path: str) -> bool:
    name = Path(compiler_path).name.lower()
    return name in {"cl", "cl.exe"}


def _normalize_sources(
    sources: str | os.PathLike | Sequence[str | os.PathLike],
) -> list[Path]:
    if isinstance(sources, (str, os.PathLike)):
        items = [sources]
    else:
        items = list(sources)
    if not items:
        raise ValueError("At least one C++ source file must be provided.")

    resolved: list[Path] = []
    for item in items:
        p = Path(item).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"C++ source file not found: {p}")
        resolved.append(p)
    return resolved


def _compute_cache_key(
    sources: list[Path],
    include_dir: Path,
    compiler_path: str,
    build_type: str,
    include_dirs: list[str],
    library_dirs: list[str],
    libraries: list[str],
    extra_compile_args: list[str],
    extra_link_args: list[str],
) -> str:
    hasher = hashlib.sha256()
    hasher.update(f"abi={_PLUGIN_ABI_VERSION}\n".encode())
    hasher.update(f"platform={sys.platform}-{platform.machine()}\n".encode())
    hasher.update(f"compiler={compiler_path}\n".encode())
    hasher.update(f"build_type={build_type}\n".encode())

    for group_name, values in (
        ("inc", include_dirs),
        ("libdir", library_dirs),
        ("libs", libraries),
        ("cflags", extra_compile_args),
        ("ldflags", extra_link_args),
    ):
        hasher.update(f"{group_name}={'|'.join(values)}\n".encode())

    # Hash ARGOS SDK headers so SDK updates invalidate cached plugins.
    sdk_root = include_dir / "argos"
    for hdr in sorted(sdk_root.rglob("*.hpp")):
        hasher.update(str(hdr.relative_to(include_dir)).encode())
        hasher.update(hdr.read_bytes())

    # Hash user source files.
    for src in sources:
        hasher.update(str(src).encode())
        hasher.update(src.read_bytes())

    return hasher.hexdigest()[:24]


def compile_plugin(
    sources: str | os.PathLike | Sequence[str | os.PathLike],
    *,
    output_dir: str | os.PathLike | None = None,
    include_dirs: Iterable[str | os.PathLike] | None = None,
    library_dirs: Iterable[str | os.PathLike] | None = None,
    libraries: Iterable[str] | None = None,
    extra_compile_args: Iterable[str] | None = None,
    extra_link_args: Iterable[str] | None = None,
    build_type: str = "Release",
    compiler: str | None = None,
    force_rebuild: bool = False,
) -> Path:
    """
    Compile one or more C++17 source files into an ARGOS GNC plugin shared library.

    Compiled binaries are cached by a SHA-256 hash of the source files, ARGOS SDK
    headers, compiler path, and build flags so repeated loads skip recompilation.

    Parameters
    ----------
    sources : str, Path, or sequence of str/Path
        One or more C++ source files (e.g. ``"my_controller.cpp"``).
    output_dir : str or Path, optional
        Cache/output directory for the compiled shared library. Defaults to
        ``~/.cache/argos/cpp_plugins`` (or ``ARGOS_CPP_CACHE_DIR``).
    include_dirs : iterable of str or Path, optional
        Additional include directories (e.g. Eigen headers).
    library_dirs : iterable of str or Path, optional
        Additional library search directories.
    libraries : iterable of str, optional
        Additional libraries to link against.
    extra_compile_args : iterable of str, optional
        Additional compiler flags.
    extra_link_args : iterable of str, optional
        Additional linker flags.
    build_type : {"Release", "Debug"}, optional
        Optimization / debug level. Defaults to ``"Release"``.
    compiler : str, optional
        Explicit C++ compiler executable name or path.
    force_rebuild : bool, optional
        If True, recompile even when a cached library already exists.

    Returns
    -------
    pathlib.Path
        Absolute path to the compiled shared library.
    """
    if build_type not in ("Release", "Debug"):
        raise ValueError(f"build_type must be 'Release' or 'Debug', got '{build_type}'.")

    src_paths = _normalize_sources(sources)
    sdk_include = get_include_dir()
    compiler_path = _detect_compiler(compiler)

    inc_list = [str(sdk_include)] + [
        str(Path(p).expanduser().resolve()) for p in (include_dirs or ())
    ]
    lib_dir_list = [str(Path(p).expanduser().resolve()) for p in (library_dirs or ())]
    lib_list = list(libraries or ())
    cflags = list(extra_compile_args or ())
    ldflags = list(extra_link_args or ())

    cache_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else get_default_cache_dir()
    )
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_key = _compute_cache_key(
        src_paths,
        sdk_include,
        compiler_path,
        build_type,
        inc_list,
        lib_dir_list,
        lib_list,
        cflags,
        ldflags,
    )
    stem = src_paths[0].stem
    ext = _shared_lib_extension()
    target_path = cache_dir / f"{stem}_{cache_key}{ext}"

    if target_path.is_file() and not force_rebuild:
        return target_path

    # Compile into a temp file in the same directory, then atomically replace.
    fd, tmp_name = tempfile.mkstemp(prefix=f".{stem}_", suffix=ext, dir=cache_dir)
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        if _is_msvc(compiler_path):
            opt_flags = ["/O2", "/DNDEBUG"] if build_type == "Release" else ["/Od", "/Zi"]
            cmd = [
                compiler_path,
                "/nologo",
                "/std:c++17",
                "/EHsc",
                "/LD",
                *opt_flags,
                *[f"/I{d}" for d in inc_list],
                *cflags,
                *[str(s) for s in src_paths],
                f"/Fe:{tmp_path}",
                "/link",
                *[f"/LIBPATH:{d}" for d in lib_dir_list],
                *lib_list,
                *ldflags,
            ]
        else:
            opt_flags = ["-O3", "-DNDEBUG"] if build_type == "Release" else ["-O0", "-g"]
            system = platform.system()
            shared_flag = ["-dynamiclib"] if system == "Darwin" else ["-shared"]
            platform_flags = (
                ["-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"]
                if system == "Windows"
                else ["-fPIC", "-fvisibility=hidden"]
            )
            cmd = [
                compiler_path,
                "-std=c++17",
                *platform_flags,
                *opt_flags,
                *shared_flag,
                *[f"-I{d}" for d in inc_list],
                *cflags,
                *[str(s) for s in src_paths],
                "-o",
                str(tmp_path),
                *[f"-L{d}" for d in lib_dir_list],
                *[f"-l{lib}" for lib in lib_list],
                *ldflags,
            ]

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to compile C++ GNC plugin ({src_paths[0].name}).\n"
                f"Command: {' '.join(cmd)}\n"
                f"Stdout:\n{proc.stdout}\n"
                f"Stderr:\n{proc.stderr}"
            )

        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return target_path
