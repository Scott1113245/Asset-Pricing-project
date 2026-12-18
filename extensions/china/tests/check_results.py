"""Fast consistency checks on released aggregates. No raw returns or CSMAR required."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from report import figure_data, MODELS, POOLS


def check(base):
    if not __debug__:
        raise RuntimeError("Do not run checks with Python -O")

    def load(f, diag=False):
        return pd.read_csv(base / ("diagnostics" if diag else "tables") / (f + ".csv"))

    tbl = load("table")
    assert not tbl.duplicated(["pool", "model"]).any()
    t = tbl.pivot(index="pool", columns="model", values="sr").loc[POOLS, MODELS]
    assert len(tbl) == 20 and np.isfinite(t).all().all()
    np.testing.assert_allclose(tbl.mean_pct / tbl.vol_pct, tbl.sr, atol=1e-9)
    ci = load("intervals")
    assert set(ci.block) == {3, 6, 12} and (ci.low <= ci.high).all()
    i = ci.pivot(index="contrast", columns="block", values="estimate")

    def eq(a, b):
        np.testing.assert_allclose(
            np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=1e-9, rtol=1e-8
        )

    for pool in POOLS:
        for a in ("AP10", "AP40"):
            for b in ("TS32", "TS64"):
                eq(i.loc[pool + "_" + a + "-" + b], t.loc[pool, a] - t.loc[pool, b])
    for version, d in load("robust").groupby("version"):
        rows = d.set_index("pool")
        gaps = rows.AP40 - rows.TS64
        for key in ("Full", "Ex30"):
            eq(i.loc[version + "_" + key], gaps[key])
            if version == "refit":
                eq(rows.loc[key, MODELS], t.loc[key])
        eq(i.loc[version + "_D"], gaps.Full - gaps.Ex30)
    x = load("cross").set_index(["pool", "weights"])
    for key in ("Full", "Ex30"):
        eq(x.loc[(key, key), MODELS].values, t.loc[key].values)
    z = load("omit_year").set_index("omit_year")
    assert (
        list(z.index) == [0, *range(2017, 2026)]
        and z.loc[0, "n"] == 108
        and (z.iloc[1:].n == 96).all()
    )
    eq(z.D, z.Full_gap - z.Ex30_gap)
    for key in ("Full", "Ex30"):
        eq(z[key + "_gap"], z[key + "_AP40"] - z[key + "_TS64"])
        for m in MODELS:
            eq(z.loc[0, key + "_" + m], t.loc[key, m])
    a = load("expanded").pivot(index="pool", columns="model", values="sr")
    eq(load("expanded_ci").estimate, (a.AP40 - a.TS64).Full - (a.AP40 - a.TS64).Ex30)
    w = load("weights", True)
    params = load("params", True)
    assert len(params) == 94 and not params.duplicated(["sample", "model", "test_start"]).any()
    assert np.isclose(params.l0.values[:, None], np.arange(19) * 0.05).any(1).all()
    assert np.isclose(params.l2.values[:, None], np.logspace(-5, -8, 13), atol=1e-15).any(1).all()
    assert not w.duplicated(["sample", "year", "model", "version", "node"]).any()
    assert np.isfinite(w.coefficient).all() and (w.coefficient != 0).all()
    expected = {(r.sample, int(r.test_start[:4]), r.model) for r in params.itertuples()}
    actual = set()
    for (sample, year, m, tag), g in w.groupby(["sample", "year", "model", "version"]):
        assert len(g) == int(m[2:])
        eq(abs(g.coefficient.sum()), 1.0)
        if tag == "refit":
            actual.add((sample, year, m))
    assert actual == expected
    cov = load("coverage", True)
    assert not cov.duplicated(["sample", "month"]).any()
    for p, cut in zip(POOLS, [0, 10, 20, 30, 40]):
        g = cov[cov["sample"] == p]
        assert len(g) == 312 and (g.used <= g.kept).all()
        eq(g.kept, g.eligible - (g.eligible * cut // 100))
    h = load("holdings", True)
    assert len(h) == 20 and (h["count"] == 108).all() and h.max_error.max() < 1e-9
    for name, df in figure_data(base):
        path = base / "figures" / name
        pd.testing.assert_frame_equal(
            pd.read_csv(path.with_suffix(".csv")), df, check_dtype=False, atol=1e-10
        )
        assert path.with_suffix(".png").read_bytes().startswith(b"\x89PNG")
        assert "<svg" in path.with_suffix(".svg").read_text(encoding="utf8")
    print(f"OK: 20 portfolios, 94 fits, 5 figures, 9 omitted years. D={z.loc[0,'D']:.6f}")


if __name__ == "__main__":
    check(
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results"
    )
