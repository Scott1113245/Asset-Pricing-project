"""Compile pinned, reviewed collaborator routines. No author data or binaries distributed."""

import os, subprocess, shutil, hashlib
from pathlib import Path
from prepare import ROOT, OUT

REPO = Path(os.environ.get("US_REPO", ROOT.parents[1])).resolve()
REV = "6197eb23efd4e8565afa51db7a32fd55335a3a51"


def compile_core():
    files = {
        "src/cross_sections/nodes.cpp": "7c2ee0b75ac5b46f125411b6d15983c45220bf40c073ccd6e38189102f187bd6",
        "src/diagnostics/path.cpp": "e26dea9dc2908d2f5d25285460a7b91ea5d4c6c870bd0bf8a3ab7a0fd893f41f",
    }
    text = ""
    for name, h in files.items():
        src = (REPO / name).read_text()
        if h not in [
            hashlib.sha256(s.encode()).hexdigest() for s in (src, src.replace("\n", "\r\n"))
        ]:
            raise ValueError(name)
        text += src + "\n"
    win = os.name == "nt"
    if win:
        text = text.replace('extern "C" int', 'extern "C" __declspec(dllexport) int')
    code = OUT / "core.cpp"
    code.write_text(text)
    compiler = os.getenv("CXX") or shutil.which("g++") or shutil.which("clang++")
    cmd = [compiler] if compiler else [os.environ.get("ZIG", "zig"), "c++"]
    env = dict(
        os.environ,
        ZIG_GLOBAL_CACHE_DIR=str(OUT / "zig-cache"),
        ZIG_LOCAL_CACHE_DIR=str(OUT / "zig-local"),
    )
    subprocess.run(
        cmd
        + [
            "-std=c++17",
            "-shared",
            "-O3",
            "-DNDEBUG",
            "-fPIC",
            code.name,
            "-o",
            "core.dll" if win else "core.so",
        ],
        env=env,
        check=True,
        cwd=OUT,
    )


if __name__ == "__main__":
    compile_core()
