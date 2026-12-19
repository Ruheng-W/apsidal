"""Optional portable C++20 accelerator build for apsidal (Apple Clang & GCC safe)."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _compiler_supports_flag(compiler, flag: str) -> bool:
    """Probe whether the active C++ compiler and linker accept a flag."""
    if os.environ.get("APSIDAL_NO_OPENMP", "") == "1" and "openmp" in flag:
        return False
    if sys.platform == "darwin" and flag == "-fopenmp":
        return False
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "probe.cpp"
        src.write_text("int main() { return 0; }\n", encoding="utf-8")
        try:
            objs = compiler.compile([str(src)], output_dir=td, extra_postargs=["-std=c++20", flag])
            compiler.link_executable(objs, str(Path(td) / "probe"), extra_postargs=[flag])
            return True
        except Exception:
            return False


class OptionalCppBuildExt(build_ext):
    """Build the optional C++20 ctypes shared library without breaking pure-Python installs."""

    def build_extensions(self) -> None:
        if os.environ.get("APSIDAL_PURE_PYTHON", "") == "1":
            return
        use_openmp = _compiler_supports_flag(self.compiler, "-fopenmp")
        for ext in self.extensions:
            cflags = ["-std=c++20", "-O3", "-fPIC"]
            lflags: list[str] = []
            if sys.platform != "win32":
                cflags.extend(["-Wall", "-Wextra"])
            if use_openmp:
                cflags.append("-fopenmp")
                lflags.append("-fopenmp")
            ext.extra_compile_args = cflags
            ext.extra_link_args = lflags
        try:
            super().build_extensions()
        except Exception as exc:
            print(f"[apsidal] Optional C++20 accelerator skipped ({exc}); using exact NumPy backend.")

    def get_export_symbols(self, ext):
        # Shared library is loaded via ctypes (extern "C" symbols), not PyInit_.
        return []

    def get_ext_filename(self, ext_name: str) -> str:
        parts = ext_name.split(".")
        suffix = ".dylib" if sys.platform == "darwin" else (".pyd" if sys.platform == "win32" else ".so")
        return os.path.join(*parts[:-1], f"libapsidal_core{suffix}")


ext_modules = []
if os.environ.get("APSIDAL_PURE_PYTHON", "") != "1":
    ext_modules.append(
        Extension(
            "apsidal._core",
            sources=["src/apsidal/csrc/apsidal_core.cpp"],
            language="c++",
            optional=True,
        )
    )

setup(ext_modules=ext_modules, cmdclass={"build_ext": OptionalCppBuildExt})
