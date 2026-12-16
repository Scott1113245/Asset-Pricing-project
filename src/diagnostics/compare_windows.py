"""Compare Figure 9 under matched 10/40 node counts and common weight windows."""

from base import *

MDS = ["DL-LS", "DL-MV", "RF-LS", "RF-MV"]


def refit(x):
    # A ten-year estimated-weight window and 5+5 split identical to prediction MV.
    m = moment(x[240:300], S)
    v = moment(x[240:360], S)
    q = {}
    for j in range(13):
        for i in range(19):
            for k, w in path(m, i, j, [10, 40], S).items():
                sc = sr(x[300:360] @ w)
                if k not in q or sc > q[k][0]:
                    q[k] = sc, i, j
    for k, (sc, i, j) in q.items():
        w = path(v, i, j, [k], S)[k]
        yield k, x[360:] @ w, dict(lambda0=L0[i], lambda2=L2[j], valid=sc)


def main():
    t = pd.read_csv(RES / "ml_results.csv").query("group>0 and variant=='full_grid'")
    old = pd.read_csv(RES / "ml_results.csv").query("group>0 and variant=='old'")
    rf = pd.read_csv(TAB / "prediction_monthly.csv", usecols=["month"] + t.key.tolist())
    assert rf.month.to_list() == DATES[360:]
    monthly = {"month": DATES[360:]}
    tab = []
    for g in range(1, 37):
        d = CACHE / f"g{g:02}"
        x = np.load(d / "candidates.npz")["tree"]
        r = pd.read_csv(d / "test_returns.csv")
        assert r.month.to_list() == DATES[360:]
        for k, y, settings in refit(x):
            for window, y1, kwargs in [(120, y, settings), (360, r[f"AP{k}_refit360"].to_numpy(), {})]:
                key = f"{g:02}_AP{k}_{window}"
                monthly[key] = y1
                tab.append(dict(group=g, key=key, window=window, model=f"AP{k}", **stats(y1), **kwargs))
        if g % 6 == 0:
            print(g, flush=True)
    dt = pd.DataFrame(tab)
    dt.to_csv(RES / "ap_window.csv", index=False)
    rt = pd.DataFrame(monthly)
    rt.to_csv(RES / "ap_window_monthly.csv", index=False)
    v = pd.read_csv(TAB / "cross_sections.csv")
    combos = []
    wins = []
    for k in [10, 40]:
        ap = f"AP{k}"
        vt = f"V{k}"
        z0 = dt.query("window==360 and model==@ap").set_index("group")
        z1 = dt.query("window==120 and model==@ap").set_index("group")
        y0 = rt[z0.key].values
        y1 = rt[z1.key].values
        combos.append(
            dict(
                tree=ap, new=ap + "_120", reference=ap + "_360", higher=sum(z1.sr > z0.sr), **ci_diff(y1, y0)
            )
        )
        for md in MDS:
            a = t[t.model == md].set_index("group").sort_index()
            np.testing.assert_array_equal(z1.index, a.index)
            combos.append(
                dict(
                    tree=ap,
                    new=ap + "_120",
                    reference=md,
                    higher=sum(z1.sr > a.sr),
                    **ci_diff(y1, rf[a.key].values),
                )
            )
        for ver, frame in [("old", old), ("full_grid", t)]:
            for w, z in [(360, z0), (120, z1)]:
                q = frame.pivot(index="group", columns="model", values="sr")
                q[ap] = z.sr
                if w == 360:
                    q[vt] = v[v.model == vt].set_index("id").sr
                q["winner"] = q.idxmax(axis=1)
                for i, row in q.iterrows():
                    wins.append(
                        dict(
                            group=i,
                            nodes=k,
                            window=w,
                            variant=ver,
                            AP=row[ap],
                            V=row.get(vt),
                            winner=row.winner,
                            **row[MDS].to_dict(),
                        )
                    )
    pd.DataFrame(combos).to_csv(RES / "ap_window_intervals.csv", index=False)
    pd.DataFrame(wins).to_csv(RES / "fig9_ranks.csv", index=False)


if __name__ == "__main__":
    main()
