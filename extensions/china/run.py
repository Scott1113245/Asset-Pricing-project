"""Local China extension. Without arguments, verify only the checked-in results."""

from pathlib import Path
import argparse
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        nargs="?",
        default="check",
        choices=["check", "figures", "full", "verify-native", "compare"],
    )
    p.add_argument("--work-dir", type=Path, default=ROOT / "local")
    p.add_argument(
        "--data-dir", type=Path, help="CSMAR CSV/ZIP directory including the factor workbook"
    )
    p.add_argument("--other", type=Path, help="Second private work directory for compare")
    p.add_argument("--native", action="store_true", help="Compile and use C++ for full runs")
    args = p.parse_args()
    if args.native and args.mode != "full":
        p.error("--native requires full")
    work = args.work_dir.expanduser().resolve()
    if args.mode in ("full", "compare", "verify-native"):
        if work.is_relative_to(ROOT.parents[1]) and not work.is_relative_to(ROOT / "local"):
            p.error("Keep raw derivatives in extensions/china/local or outside this repository")
    env = dict(
        os.environ,
        CHINA_WORK=str(work),
        CHINA_NATIVE=str(int(args.native)),
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
    )
    if args.data_dir:
        env["CSMAR_DIR"] = str(args.data_dir.expanduser().resolve())
    elif env.get("CSMAR_DIR"):
        env["CSMAR_DIR"] = str(Path(env["CSMAR_DIR"]).expanduser().resolve())
    if env.get("US_REPO"):
        env["US_REPO"] = str(Path(env["US_REPO"]).expanduser().resolve())

    def stage(name, *argv):
        print(f"Running {name}", flush=True)
        subprocess.run(
            [sys.executable, "-B", "-u", str(ROOT / (name + ".py")), *map(str, argv)],
            cwd=ROOT,
            env=env,
            check=True,
        )

    if args.mode == "check":
        stage("tests/check_results", ROOT / "results")
    elif args.mode == "figures":
        stage("src/report", ROOT / "results")
        stage("tests/check_results", ROOT / "results")
    elif args.mode == "compare":
        if args.other is None or args.other.resolve() == work:
            p.error("Give a distinct --other directory")
        stage("tests/check_rerun", args.other.resolve())
    elif args.mode == "verify-native":
        stage("src/compile_core")
        stage("tests/verify_core")
    else:
        if args.native:
            stage("src/compile_core")
        for name in (
            "src/prepare",
            "src/candidates",
            "src/fit_china",
            "tests/audit",
            "src/evaluate",
            "src/sensitivity",
            "src/year_check",
            "src/export_tables",
        ):
            stage(name)
        stage("src/report", work / "results")
        stage("tests/check_results", work / "results")


if __name__ == "__main__":
    main()
