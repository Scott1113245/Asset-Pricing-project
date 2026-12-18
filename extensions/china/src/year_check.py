"""Leave one calendar year out of the test period, holding fitted weights fixed."""

import numpy as np
import pandas as pd
from prepare import OUT


def year_check():
    test = pd.read_csv(OUT / "test.csv", index_col=0)
    assert list(test.index) == list(pd.period_range("2017-01", "2025-12", freq="M").astype(str))
    rows = []
    for year in [0, *range(2017, 2026)]:
        a = test.loc[~test.index.str.startswith(str(year) + "-")]
        assert len(a) == (96 if year else 108)
        row = dict(omit_year=year, n=len(a))
        for pool in ["Full", "Ex30"]:
            for model in ["AP10", "AP40", "TS32", "TS64"]:
                y = a[pool + "_" + model + "_refit"]
                assert np.isfinite(y).all()
                row[pool + "_" + model] = y.mean() / y.std(ddof=1)
            row[pool + "_gap"] = row[pool + "_AP40"] - row[pool + "_TS64"]
        row["D"] = row["Full_gap"] - row["Ex30_gap"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "omit_year.csv", index=False)


if __name__ == "__main__":
    year_check()
