"""FF5 checks. Use raw percent-per-month coefficients for economic magnitudes."""

from base import *


def ols_hac(series, X, lags=(0, 6, 12, 24)):
    x = np.column_stack([np.ones(len(X)), X])
    b = np.linalg.lstsq(x, series, rcond=None)[0]
    e = series - x @ b
    inv = np.linalg.inv(x.T @ x)
    se = np.sqrt((e @ e) * inv[0, 0] / (len(x) - x.shape[1]))
    out = dict(months=len(x), sr=sr(series), alpha_pct=100 * b[0], se_pct=se * 100, t_ols=b[0] / se)
    u = (x @ inv[:, 0]) * e
    for k in lags:
        variance = u @ u + 2 * sum((1 - h / (k + 1)) * (u[h:] @ u[:-h]) for h in range(1, k + 1))
        sd = np.sqrt(variance)
        out["t_nw" + str(k)] = b[0] / sd
        out["se_nw" + str(k) + "_pct"] = sd * 100
    return out


def main():
    y = pd.read_csv(RES / "screen_cross_returns.csv")
    assert list(y.month) == DATES[360:]
    F[fmap((3, 4))["FF5"]].iloc[360:].to_csv(TMP / "factors_276.csv", index_label="month")
    table = []
    for k in y.columns[1:]:
        for window, slice_ in [("all", slice(None)), ("first", slice(None, 138)), ("last", slice(138, None))]:
            table.append(dict(key=k, period=window, **ols_hac(y[k].values[slice_], ff5[slice_])))
    t = pd.DataFrame(table)
    t.to_csv(RES / "ff5_robust.csv", index=False)
    d = pd.read_csv(RES / "size_results.csv").query("case=='market100'").set_index("model")
    w = pd.read_csv(RES / "size_selection.csv").query("case=='market100'").set_index(["model", "id"]).weight
    wr = pd.read_csv(RES / "large_R_weights.csv").set_index(["model", "idx0"]).weight
    assert w.sort_index().index.to_list() == wr.sort_index().index.to_list()
    a = pd.read_csv(RES / "large_R_final.csv")
    out = []
    for row in a.itertuples():
        q = d.loc[row.model]
        diff = (wr.loc[row.model].sort_index() - w.loc[row.model].sort_index()).abs().max()
        errs = dict(
            model=row.model,
            benchmark=row.factors,
            weights=diff,
            SR=abs(q.sr - row.sr),
            alpha=abs(q["alpha_" + row.factors] - row.alpha),
            t=abs(q["t_" + row.factors] - row.t),
            valid=abs(q.validation_sr - row.valid),
        )
        out.append(errs)
    check = pd.DataFrame(out)
    assert check.shape[0] == 16 and check.iloc[:, 2:].values.max() < 1e-8
    check.to_csv(RES / "r_vs_python.csv", index=False)
    print(check.iloc[:, 2:].max())
    print(t[t.key.isin(["AP10_screened_screened", "AP40_screened_screened"])].round(4).to_string(index=False))
    num = []
    for f in [
        "market50",
        "market75",
        "market100",
        "market125",
        "market150",
        "market200",
        "complete100",
        "returns100",
        "top6000",
    ]:
        a = np.load(TMP / (f + ".npz"))
        for lab in ["tree", "ts32", "ts64"]:
            num.append(dict(case=f, assets=lab, empty=int(a[lab + "_empty"]), total=int(a[lab].size)))
    pd.DataFrame(num).to_csv(RES / "empty_assets.csv", index=False)
    print(pd.DataFrame(num).query("case=='market100'"))


if __name__ == "__main__":
    main()
