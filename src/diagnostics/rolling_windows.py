from base import *


def rolling(x, s):
    # For each trailing 240-month sample compute all 247 forecasts; score each
    # candidate on the previous 120 one-step-ahead forecasts only.
    z = x * s
    lm = np.r_[np.logspace(-5, -8, 13), 0.0]
    atten = np.arange(19) * 0.05
    forecast = []
    for t in range(240, len(x)):
        window = z[t - 240 : t]
        mu = window.mean(axis=0)
        e, v = np.linalg.eigh(np.cov(window, rowvar=False))
        ok = e > 1e-10
        v = v[:, ok]
        e = e[ok]
        target = np.stack([mu, np.ones(len(mu)) * mu.mean()], axis=1)
        rotated = (v.T @ target)[None, :, :] / (e[None, :, None] + lm[:, None, None])
        numer = np.einsum("d,jdi->ji", z[t] @ v, rotated)
        denom = np.einsum("d,jdi->ji", s @ v, rotated)
        r = (numer[:, 0, None] + numer[:, 1, None] * atten) / np.abs(
            denom[:, 0, None] + denom[:, 1, None] * atten
        )
        forecast.append(r)
    forecast = np.array(forecast)
    series = []
    for k in range(120, len(forecast)):
        scores = sr(forecast[k - 120 : k, :13, :])
        j, i = np.unravel_index(np.argmax(scores), scores.shape)
        series.append(
            [
                DATES[k + 240],
                lm[j],
                atten[i],
                forecast[k, j, i],
                forecast[k, 13, i],
                forecast[k, j, 0],
                forecast[k, 13, 0],
            ]
        )
    return pd.DataFrame(
        series, columns=["date", "lambda2", "lambda0", "both", "mean_only", "ridge_only", "neither"]
    )


def main():
    rows = []
    monthly = dict(month=DATES[360:])
    paired = []
    old = pd.read_csv(TAB / "rolling_SR.csv").set_index(["id", "model"])
    for g in range(1, 37):
        path0 = CACHE / f"g{g:02}"
        x = np.load(path0 / "candidates.npz")
        tab = pd.read_csv(path0 / "weights.csv")
        for name in ["AP10", "AP40", "TS32", "TS64"]:
            for which in (["train240", "refit360"] if name.startswith("AP") else ["refit360"]):
                w = tab[(tab.model == name) & (tab.window == which)]
                ids = w.idx0.to_numpy(int)
                z = x["tree" if name.startswith("AP") else name.lower()][:, ids]
                s = S[ids] if name.startswith("AP") else np.ones(len(ids))
                r = rolling(z, s)
                assert r.date.to_list() == DATES[360:]
                h = r.both.values
                a = z[360:] @ w.weight.to_numpy()
                if which == "refit360" and name in ("AP40", "TS64"):
                    np.testing.assert_allclose(sr(h), old.loc[(g, name), "both"], atol=1e-9, rtol=0)
                key = f"{g:02}_{name}_{which}"
                monthly[key + "_rolling"] = h
                monthly[key + "_static"] = a
                rows.append(
                    dict(
                        group=g,
                        model=name,
                        window=which,
                        key=key,
                        static=sr(a),
                        rolling=sr(h),
                        change=sr(h) - sr(a),
                    )
                )
        if g % 6 == 0:
            print(g, flush=True)
    v = pd.DataFrame(rows)
    q = pd.DataFrame(monthly)
    for (name, which), f in v.groupby(["model", "window"]):
        a = q[f.key + "_static"].to_numpy()
        b = q[f.key + "_rolling"].to_numpy()
        paired.append(
            dict(
                model=name,
                window=which,
                static=f["static"].mean(),
                rolling=f["rolling"].mean(),
                higher=sum(f.change > 0),
                **ci_diff(b, a),
            )
        )
    v.to_csv(RES / "rolling_groups.csv", index=False)
    q.to_csv(RES / "rolling_test.csv", index=False)
    a = pd.DataFrame(paired)
    a.to_csv(RES / "rolling_summary.csv", index=False)
    print(a.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
