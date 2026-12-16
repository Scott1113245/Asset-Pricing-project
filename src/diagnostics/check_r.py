"""Run the original cross-language check on new large-stock matrices. R 4.x and lars required."""

from base import *
import subprocess

r = HERE / "original_check.R"
script = r.read_text(encoding="utf-8-sig")
with ZipFile(ROOT / "original/code/Code.zip") as z:
    for name in ["2_AP_Pruning/lasso.R", "3_Metrics_Collection/SDF_TimeSeries_Regressions.R"]:
        (TMP / Path(name).name).write_bytes(z.read(name))
(TMP / "size_cross.R").write_text(script, encoding="utf-8")
subprocess.run(
    [os.getenv("AP_RSCRIPT") or os.getenv("RSCRIPT", "Rscript"), "--vanilla", "size_cross.R"],
    cwd=TMP,
    check=True,
)
for item in ["R_final", "R_grid", "R_weights"]:
    (RES / ("large_" + item + ".csv")).write_bytes((TMP / (item + ".csv")).read_bytes())
