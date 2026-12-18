"""Compare two complete runs. Usage: python check_rerun.py path/to/second/work-directory"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prepare import OUT
import numpy as np, pandas as pd


def compare(other):
    records = []
    for (
        f
    ) in "table test weights params intervals expanded expanded_ci robust cross periods holdings nodes coverage USA".split():
        x = pd.read_csv(OUT / (f + ".csv"))
        y = pd.read_csv(other / (f + ".csv"))
        assert x.shape == y.shape
        col = x.select_dtypes("number").columns
        for c in x.columns.difference(col):
            pd.testing.assert_series_equal(x[c], y[c])
        err = (x[col] - y[col]).abs().max().max()
        np.testing.assert_allclose(x[col], y[col], rtol=1e-8, atol=1e-9)
        records.append((f, len(x), err))
    t = pd.DataFrame(records, columns=["output", "rows", "max_absolute_difference"])
    print(t)
    t.to_csv(OUT / "rerun_check.csv", index=False)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
