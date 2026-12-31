"""Build the optional zero-OpenMP C++20 + embedded-PTX CUDA Driver kernels."""

from __future__ import annotations

import functools
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:
    try:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
    except ImportError:
        _bdist_wheel = None

ROOT = Path(__file__).resolve().parent
CSRC = ROOT / "csrc" / "fissure_native.cpp"


def _lib_ext() -> str:
    sysname = platform.system()
    if sysname == "Windows":
        return ".dll"
    return ".dylib" if sysname == "Darwin" else ".so"


def _compiler() -> list[str] | None:
    if os.environ.get("FISSURE_PURE_PYTHON", "").strip().lower() in ("1", "true", "yes"):
        return None
    if platform.system() == "Windows":
        for exe in ("clang++", "cl", "g++"):
            if shutil.which(exe):
                return [exe]
        return None
    cxx = os.environ.get("CXX")
    if cxx and shutil.which(cxx):
        return [cxx]
    for exe in ("clang++", "c++", "g++"):
        if shutil.which(exe):
            return [exe]
    return None


PURE = "FISSURE is installed without its compiled kernels and needs numba: pip install 'fissure-cluster[fallback]'"


@functools.lru_cache(maxsize=None)
def _built() -> Path | None:
    """The folder with the compiled libraries, or None. Compiled once: whether this works decides how the wheel is tagged."""
    if not CSRC.exists():
        return None
    cc = _compiler()
    if not cc:
        if "sdist" not in sys.argv:
            warnings.warn(f"No C++20 compiler found. {PURE}", stacklevel=2)
        return None

    _built.folder = tempfile.TemporaryDirectory(prefix="fissure-build-")  # kept until the build ends
    out_dir = Path(_built.folder.name)
    sysname = platform.system()
    machine = platform.machine().lower()
    ext = _lib_ext()

    if sysname == "Windows" and cc[0] == "cl":
        targets = [("libfissure", ["/std:c++20", "/O2", "/fp:precise", "/LD", "/EHsc"])]
    elif machine in ("x86_64", "amd64"):
        common = ["-std=c++20", "-O3", "-ffp-contract=off", "-fno-math-errno", "-fno-trapping-math", "-fPIC", "-shared"]
        link = ["-pthread", "-ldl", "-s"] if sysname == "Linux" else (["-pthread"] if sysname == "Darwin" else [])
        targets = [
            ("libfissure", common + link),
            ("libfissure_x86-64-v3", common + ["-march=x86-64-v3"] + link),
            ("libfissure_x86-64-v4", common + ["-march=x86-64-v4"] + link),
        ]
    else:
        common = ["-std=c++20", "-O3", "-ffp-contract=off", "-fno-math-errno", "-fno-trapping-math", "-fPIC", "-shared"]
        link = ["-pthread", "-ldl", "-s"] if sysname == "Linux" else (["-pthread"] if sysname == "Darwin" else [])
        targets = [("libfissure", common + link)]

    for name, flags in targets:
        dest = out_dir / f"{name}{ext}"
        if sysname == "Windows" and cc[0] == "cl":
            cmd = [cc[0], *flags, str(CSRC), f"/Fe:{dest}"]
        else:
            cmd = [cc[0], *flags, str(CSRC), "-o", str(dest)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode:
            dest.unlink(missing_ok=True)
            said = (res.stderr or res.stdout)[-400:]
            if name == "libfissure":  # what every machine of this kind can run
                warnings.warn(f"The kernels did not compile. {PURE}\n{said}", stacklevel=2)
                return None
            warnings.warn(f"Optional native target {name} failed to build: {said}", stacklevel=2)
    return out_dir


class build_py(_build_py):
    def run(self):
        super().run()
        built = _built()
        if built:
            out_dir = Path(self.build_lib) / "fissure" / "_native"
            out_dir.mkdir(parents=True, exist_ok=True)
            for library in sorted(built.glob(f"*{_lib_ext()}")):
                shutil.copy2(library, out_dir)


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        # Compile once: earlier steps, which only collect metadata, run in a process of their own.
        return _built() is not None if {"bdist_wheel", "editable_wheel"} & set(sys.argv) else _compiler() is not None


cmdclass = {"build_py": build_py}
if _bdist_wheel is not None:
    class bdist_wheel(_bdist_wheel):
        def get_tag(self):
            py, abi, plat = super().get_tag()
            if self.distribution.has_ext_modules():
                return "py3", "none", plat
            return "py3", "none", "any"

    cmdclass["bdist_wheel"] = bdist_wheel


setup(cmdclass=cmdclass, distclass=BinaryDistribution)
