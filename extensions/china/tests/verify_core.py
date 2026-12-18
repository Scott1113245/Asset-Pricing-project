"""Verify the portable version against the two pinned C++ routines without overwriting tables."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from candidates import CUTS, subset, library, matrix, SCALE
from prepare import OUT
from fit_china import data, MODELS, basis
from engine import bind


def verify():
    so = library()
    ref = bind(so)
    panel = pd.read_csv(OUT / "panel.csv.gz", dtype={"Stkcd": str})
    r = pd.read_csv(OUT / "test.csv", index_col=0)
    w = pd.read_csv(OUT / "weights.csv")
    records = []
    for pool in list(CUTS) + ["AltFull", "AltEx30"]:
        alt = pool.startswith("Alt")
        x = data(pool.removeprefix("Alt"), alt)
        err = 0.0
        n = 0
        if not alt:
            for i, (dt, g) in enumerate(panel.groupby("month")):
                a = matrix(subset(g, pool), g.rf.iloc[0], so)
                err = max(err, np.max(abs(a["AP"] - x["AP"][i])))
                n += 1507
        assert err < 1e-10
        print(pool, "candidates", n, err, flush=True)
        for start in range(0, 108, 12) if pool in ["Full", "Ex30"] else [0]:
            for m, counts in [("AP", [10, 40]), ("TS32", [32]), ("TS64", [64])]:
                if alt and m != "TS64":
                    continue
                scale = SCALE if m == "AP" else np.ones(counts[0])
                a = x[m]
                fitted, _ = ref["fit"](a[start : start + 204], scale, counts)
                for k, (w0, b, l0, l2, sc) in fitted.items():
                    name = m + str(k) if m == "AP" else m
                    ww = w[
                        (w["sample"] == pool)
                        & (w.model == name)
                        & (w.year == 2017 + start // 12)
                        & (w.version == "refit")
                    ]
                    wb = np.zeros(len(scale))
                    wb[ww["index"]] = ww.coefficient
                    ye = a[start + 204 :] @ b
                    v = r[pool + "_" + name + ("_refit" if start == 0 else "_rolling")].to_numpy()[
                        start:
                    ]
                    if start:
                        v = v[:12]
                    diff = max(abs(ye[: len(v)] - v))
                    wd = max(abs(b - wb))
                    records.append([pool, start, name, err, wd, diff])
                    assert diff < 1e-8 and wd < 1e-7, (pool, start, name, diff, wd)
    v = pd.DataFrame(
        records, columns="sample start_offset model node_error weight_error return_error".split()
    )
    print(v.max())
    v.to_csv(OUT / "native_check.csv", index=False)


if __name__ == "__main__":
    verify()
