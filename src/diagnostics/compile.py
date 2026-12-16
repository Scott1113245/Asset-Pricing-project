"""Compile the small C++ path solver together with the existing node builder."""

from pathlib import Path
import os
import subprocess
import shlex

here = Path(__file__).resolve().parent
cache = here.parents[1] / "data/cache/diagnostics"
cache.mkdir(parents=True, exist_ok=True)
library = cache / ("paths.dll" if os.name == "nt" else "paths.so")
flags = ["-static"] if os.name == "nt" else ["-fPIC"]
subprocess.run(
    [
        os.environ.get("CXX", "g++"),
        "-std=c++17",
        "-O3",
        "-shared",
        *flags,
        *shlex.split(os.environ.get("CXXFLAGS", "")),
        "src/diagnostics/path.cpp",
        "src/cross_sections/nodes.cpp",
        "-o",
        str(library.relative_to(here.parents[1])),
    ],
    cwd=here.parents[1],
    check=True,
)
