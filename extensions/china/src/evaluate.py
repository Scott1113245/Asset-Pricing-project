"""All displayed ratios are monthly. All bootstrap draws are paired in calendar time."""

import pandas as pd, numpy as np
from prepare import OUT
from compile_core import REPO
from fit_china import MODELS, basis, data

POOLS = ["Full", "Ex10", "Ex20", "Ex30", "Ex40"]


def sr(x):
    return x.mean(axis=0) / x.std(axis=0, ddof=1)


def metrics(y, raw, ff):
    out = dict(sr=sr(y), mean_pct=y.mean() * 100, vol_pct=y.std(ddof=1) * 100)
    for key, cols in [("FF3", "mkt smbff3 hmlff3"), ("FF5", "mkt smbff5 hmlff5 rmw cma")]:
        X = np.column_stack((np.ones(len(y)), ff[cols.split()]))
        response = np.column_stack((y / y.mean(), raw))
        b, _, rank, _ = np.linalg.lstsq(X, response, rcond=None)
        assert rank == X.shape[1]
        e = response[:, 0] - X @ b[:, 0]
        se = np.sqrt(e @ e / (len(e) - rank) * np.linalg.inv(X.T @ X)[0, 0])
        u = e * np.linalg.pinv(X)[0]
        nw = np.sqrt(u @ u + 2 * sum((1 - k / 7) * (u[k:] @ u[:-k]) for k in range(1, 7)))
        n = raw.shape[1]
        a = b[0, 1:]
        mu = raw.mean(0)
        fit = 100 * (1 - n / (n - rank) * (a @ a) / (mu @ mu))
        out.update(
            {
                key + "_alpha": b[0, 0],
                key + "_t": b[0, 0] / se,
                key + "_HAC6": b[0, 0] / nw,
                key + "_xs_pct": fit,
            }
        )
    return out


def american():
    d = REPO / "results/tables"
    t = pd.read_csv(d / "TableI.csv")
    r = pd.read_csv(d / "diagnostics/test_returns.csv", index_col=0)
    assert len(r) == 276 and r.index[[0, -1]].tolist() == [199401, 201612]
    t["model"] = t.method.replace("AP Trees", "AP") + t.n_assets.astype(str)
    for m in MODELS:
        v = t[(t.model == m) & (t.metric == "sr_monthly")].iloc[0]
        np.testing.assert_allclose(
            [sr(r[m + "_refit360"]), sr(r[m + "_train240"])],
            [v.author_refit_value, v.replication_value],
            atol=1e-9,
        )
    t[t.factor_model.fillna("").isin(["", "FF3", "FF5"])][
        [
            "model",
            "metric",
            "factor_model",
            "unit",
            "paper_value",
            "author_refit_value",
            "replication_value",
        ]
    ].to_csv(OUT / "USA.csv", index=False)


def inference(series, keys, blocks=(3, 6, 12)):
    results = []
    for b in blocks:
        rng = np.random.default_rng(20261216 + b)
        n = 108
        idx = ((rng.integers(n, size=(5000, (n + b - 1) // b, 1)) + np.arange(b)) % n).reshape(
            5000, -1
        )[:, :n]
        scores = {}
        for label, y in series.items():
            a = np.asarray(y)
            scores[label] = np.r_[sr(a), sr(a[idx].T)]
        for name, terms in keys.items():
            vec = sum(sign * scores[k] for sign, k in terms)
            lo, hi = np.quantile(vec[1:], [0.025, 0.975])
            results.append([name, b, vec[0], lo, hi])
    return pd.DataFrame(results, columns="contrast block estimate low high".split())


def evaluate():
    american()
    r = pd.read_csv(OUT / "test.csv", index_col=0)
    ff = pd.read_csv(OUT / "factors.csv", index_col=0).iloc[204:]
    assert ff.index.equals(r.index) and len(r) == 108 and not r.isna().any().any()
    w = pd.read_csv(OUT / "weights.csv").query("year==2017")

    def weights(key, m, tag="refit"):
        return w[(w["sample"] == key) & (w.model == m) & (w.version == tag)]

    rows = []
    cross = []
    series = {}
    keys = {}
    for key in POOLS:
        d = data(key)
        for m in MODELS:
            wt = weights(key, m)
            raw = d[basis(m)][204:, wt["index"].to_numpy()]
            y = raw @ wt.coefficient.to_numpy()
            np.testing.assert_allclose(y, r[key + "_" + m + "_refit"], atol=1e-10)
            rows.append(dict(pool=key, model=m, **metrics(y, raw, ff)))
            series[key + m] = y
            if key in ["Full", "Ex30"]:
                for source in ["Full", "Ex30"]:
                    z = weights(source, m)
                    y = d[basis(m)][204:, z["index"].to_numpy()] @ z.coefficient.to_numpy()
                    series[key + source + m] = y
                    cross.append([key, source, m, sr(y)])
    pd.DataFrame(rows).to_csv(OUT / "table.csv", index=False)
    pd.DataFrame(cross, columns="pool weights model sr".split()).pivot(
        index=["pool", "weights"], columns="model", values="sr"
    ).to_csv(OUT / "cross.csv")
    cap = pd.read_csv(OUT / "cap.csv", index_col=0, header=[0, 1])
    assert cap.index.equals(r.index)
    cases = ["refit", "train", "rolling", "cash_missing", "alt_empty", "cap100", "wFull", "wEx30"]

    def pick(a, m, v):
        if v == "cash_missing":
            return r["Cash" + a + "_" + m + "_refit"]
        if v == "alt_empty":
            return r[("Alt" if m == "TS64" else "") + a + "_" + m + "_refit"]
        if v == "cap100":
            return cap[a, m]
        if v.startswith("w"):
            return series[a + v[1:] + m]
        return r[a + "_" + m + "_" + v]

    rob = []
    for v in cases:
        terms = []
        for a in ["Full", "Ex30"]:
            y = {m: pick(a, m, v) for m in MODELS}
            for m, z in y.items():
                series[v + a + m] = z
            rob.append(dict(version=v, pool=a, **{m: sr(z) for m, z in y.items()}))
            pair = [(1, v + a + "AP40"), (-1, v + a + "TS64")]
            keys[v + "_" + a] = pair
            terms.extend([(s if a == "Full" else -s, k) for s, k in pair])
        keys[v + "_D"] = terms
    for a in POOLS:
        for ap in ["AP40", "AP10"]:
            for ts in ["TS64", "TS32"]:
                keys[a + "_" + ap + "-" + ts] = [(1, a + ap), (-1, a + ts)]
        if a != "Full":
            keys["D_" + a] = [(1, "FullAP40"), (-1, "FullTS64"), (-1, a + "AP40"), (1, a + "TS64")]
        if a in ["Full", "Ex30"]:
            for m in MODELS:
                keys["rolling_gain_" + a + "_" + m] = [(1, "rolling" + a + m), (-1, a + m)]
    for m in MODELS:
        keys["drop_" + m] = [(1, "Full" + m), (-1, "Ex30" + m)]
    pd.DataFrame(rob).to_csv(OUT / "robust.csv", index=False)
    ci = inference(series, keys)
    ci.to_csv(OUT / "intervals.csv", index=False)
    dates = r.index.to_numpy()
    sub = []
    for i in [0, 36, 72]:
        for a in ["Full", "Ex30"]:
            sub.append(
                dict(
                    start=dates[i],
                    end=dates[i + 35],
                    pool=a,
                    **{m: sr(series[a + m][i : i + 36]) for m in MODELS}
                )
            )
    pd.DataFrame(sub).to_csv(OUT / "periods.csv", index=False)
    print(
        ci.query(
            "block==6 and (contrast.str.endswith('_D') or contrast.str.startswith('drop'))",
            engine="python",
        )
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    evaluate()
