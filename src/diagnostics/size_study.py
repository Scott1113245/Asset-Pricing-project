"""Rebuild both size screens from stock rows, retaining the official factor dates."""

from base import *
import io, csv

M = PAIRS[15]
assert M == (3, 4)
parts = ["tree", "ts32", "ts64"]
models = ["AP10", "AP40", "TS32", "TS64"]
idname = list(labels.values())
baseline = np.load(CACHE / "g16/candidates.npz")


def aggregate(a, ids, p):
    wt = np.bincount(ids, weights=a[:, 1], minlength=p)
    return np.column_stack(
        [
            np.divide(
                np.bincount(ids, weights=a[:, 1] * a[:, j], minlength=p),
                wt,
                out=np.full(p, np.nan),
                where=wt > 0,
            )
            for j in (0, 4)
        ]
    )


def build(z):
    z = np.ascontiguousarray(z)
    assert len(z) > 64 and np.isfinite(z).all()
    buf = np.empty((1507, 3))
    assert SO.nodes(z, len(z), buf) == 1507
    b = np.empty_like(buf)
    b[order] = buf
    tail = 4 * ntile(z[:, 2], 4) + ntile(z[:, 3], 4)
    return [b[:, :2].copy()] + [aggregate(z, 16 * ntile(z[:, 1], k) + tail, 16 * k) for k in (2, 4)]


def prep():
    caps = {}
    with ZipFile(ARCHIVE) as z, z.open("characteristics/LME.csv") as f:
        rows = csv.reader(io.TextIOWrapper(f))
        next(rows)
        for row in rows:
            dt = int(row[0][:6])
            if dt >= 196401:
                caps[dt] = np.fromiter((float(i) for i in row[1:] if i != "NA"), float).sum()
    assert list(caps) == DATES
    # In the threshold experiments 1 bp of market value equals 0.01%.
    for ref, bp in [
        ("market", 1.0),
        ("returns", 1.0),
        ("complete", 1.0),
        ("top600", 0.0),
        ("market", 0.50),
        ("market", 0.75),
        ("market", 1.25),
        ("market", 1.5),
        ("market", 2.0),
    ]:
        tag = ref + str(int(round(100 * bp)))
        mats = [[], [], []]
        counts = []
        for i, dt in enumerate(DATES):
            raw = np.load(STOCKS / f"{dt}.npy")
            a = raw[:, [0, 1, 4, 5, 11]]
            a = a[np.isfinite(a).all(axis=1)]
            cap = {
                "market": caps[dt],
                "returns": raw[:, 1].sum(),
                "complete": a[:, 1].sum(),
                "top600": np.nan,
            }[ref]
            if ref == "top600":
                # Fixed-count scenario after eligibility, distinct from a relative-cap threshold.
                keep = np.argsort(-a[:, 1], kind="stable")[: min(600, len(a))]
                keep = np.sort(keep)
            else:
                keep = np.flatnonzero(a[:, 1] > bp * cap / 10000)
            for ns, r in zip(mats, build(a[keep])):
                ns.append(r[:, 0])
            counts.append(
                dict(
                    case=tag,
                    month=dt,
                    denominator=ref,
                    share_bp=bp,
                    eligible=len(a),
                    kept=len(keep),
                    coverage=a[keep, 1].sum() / caps[dt],
                    denominator_fraction=cap / caps[dt],
                )
            )
        data = {}
        for lab, ss in zip(parts, mats):
            x = np.stack(ss) - RF[:, None]
            data[lab] = np.nan_to_num(x, nan=0.0)
            data[lab + "_empty"] = np.sum(~np.isfinite(x))
        np.savez(TMP / (tag + ".npz"), **data)
        if tag == "market100":
            for lab in parts:
                data[lab].T.astype("<f8").tofile(TMP / (lab + ".bin"))
            F.to_csv(TMP / "tradable_factors.csv")
            pd.DataFrame({"s": S}).to_csv(TMP / "paths.csv", index=False)
        pd.DataFrame(counts).to_csv(TMP / ("counts_" + tag + ".csv"), index=False)
        print("Stock screen", tag, int(np.mean([q["kept"] for q in counts])), flush=True)
    for ref in ["market", "complete"]:
        ranks = [[], [], []]
        for t, dt in enumerate(DATES[:360]):
            v = np.load(STOCKS / f"{dt}.npy")[:, [0, 1, 4, 5, 11]]
            a = v[np.isfinite(v).all(axis=1)]
            if ref == "complete":
                a[:, 4] = (pd.Series(a[:, 1]).rank().values - 1) / (len(a) - 1)
            for lab, r, v in zip(parts, ranks, build(a)):
                np.testing.assert_allclose(
                    np.nan_to_num(v[:, 0] - RF[t]), baseline[lab][t], rtol=0, atol=1e-11
                )
                r.append(v[:, 1])
        np.savez(TMP / ("rank_" + ref + ".npz"), **dict(zip(parts, [np.stack(r) for r in ranks])))
        print("Ranks", ref, flush=True)


def analyze():
    counts = pd.concat([pd.read_csv(x) for x in sorted(TMP.glob("counts_*.csv"))], ignore_index=True)
    counts.to_csv(RES / "size_universe.csv", index=False)
    rows = []
    weights = []
    monthly = dict(month=DATES[360:])
    nodes = []
    saved = {}
    candidates = []

    def model_fit(case, source, lab, ids, ref, cut):
        x = source[lab][:, ids]
        isap = lab == "tree"
        sc = S[ids] if isap else np.ones(len(ids))
        if len(ids) < 1:
            raise ValueError("no basis assets")
        fitres, grid = fit(x[:360], sc, [10, 40] if isap else [len(ids)])
        for k, (wt, w, l0, l2, vsr) in fitres.items():
            mod = "AP" + str(k) if isap else lab.upper()
            sel = np.flatnonzero(w)
            test = x[360:, sel]
            y = test @ w[sel]
            key = case + "_" + mod
            monthly[key] = y
            vec = np.zeros(source[lab].shape[1])
            vec[ids] = w
            saved[key] = (vec, y)
            row = dict(
                case=case,
                model=mod,
                ref=ref,
                cut=cut,
                kept=len(ids),
                lambda0=l0,
                lambda2=l2,
                validation_sr=vsr,
            )
            row.update(metrics(y, test, M))
            row.update(stats(y))
            row["wrong_column_t"] = (
                ols(y / y.mean(), F.iloc[360:, [0, 1, 2, 4, 5]].values)[0]
                / ols(y / y.mean(), F.iloc[360:, [0, 1, 2, 4, 5]].values)[1]
            )
            rows.append(row)
            for h in sel:
                j = int(ids[h])
                weights.append(
                    dict(case=case, model=mod, id=j, node=idname[j] if isap else str(j + 1), weight=w[h])
                )
            if mod == "AP10":
                a, se = ols(test, ff5)
                mu = test.mean(0)
                sq = a @ a
                for v, h in enumerate(sel):
                    j = int(ids[h])
                    nodes.append(
                        dict(
                            case=case,
                            node=idname[j],
                            weight=w[h],
                            mean_pct=mu[v] * 100,
                            alpha_pct=a[v] * 100,
                            t=a[v] / se[v],
                            share_sq_alpha=a[v] ** 2 / sq,
                            share_mean_sq=mu[v] ** 2 / (mu @ mu),
                            penalty_pp=250 * a[v] ** 2 / (mu @ mu),
                        )
                    )
                np.testing.assert_allclose(100 - 250 * sq / (mu @ mu), row["r2_FF5"], atol=1e-8)

    for ref in ["market", "complete"]:
        with np.load(TMP / ("rank_" + ref + ".npz")) as ranks:
            for cutoff in [0.30, 0.40, 0.50]:
                case = "rank_" + ref + str(round(cutoff * 100))
                for lab in parts:
                    v = np.nanmean(ranks[lab], axis=0)
                    ids = np.flatnonzero(v > cutoff)
                    model_fit(case, baseline, lab, ids, ref, cutoff)
                    if cutoff == 0.40:
                        for j, x in enumerate(v):
                            candidates.append([ref, lab, j, x, int(x > cutoff)])
        print("Rank fits", ref, flush=True)
    for case, v in counts.groupby("case"):
        with np.load(TMP / (case + ".npz")) as src:
            for lab in parts:
                model_fit(
                    case, src, lab, np.arange(src[lab].shape[1]), v.denominator.iloc[0], v.share_bp.iloc[0]
                )
        print("Full fits", case, flush=True)
    table = pd.DataFrame(rows)
    old = pd.read_csv(TAB / "TableIII.csv")
    for tag, lab in [("rank_market40", "A"), ("market100", "B")]:
        a = table[table.case == tag].set_index("model").loc[models]
        b = old[old.panel == lab].set_index("model").loc[models]
        for col in ["sr", "alpha_FF5", "t_FF5", "r2_FF5"]:
            np.testing.assert_allclose(a[col], b[col], rtol=0, atol=1e-8)
    assert len(table) == 60
    table.to_csv(RES / "size_results.csv", index=False)
    pd.DataFrame(candidates, columns=["ref", "basis", "idx0", "avg_rank", "keep"]).to_csv(
        RES / "rank_reference.csv", index=False
    )
    pd.DataFrame(nodes).to_csv(RES / "node_errors.csv", index=False)
    pd.DataFrame(weights).to_csv(RES / "size_selection.csv", index=False)
    pd.DataFrame(monthly).to_csv(RES / "size_returns.csv", index=False)
    weights0 = pd.read_csv(CACHE / "g16/weights.csv").query("window=='refit360'")
    subsets = []
    monthly2 = dict(month=DATES[360:])
    ci = []
    sel = table[table.case == "market100"].set_index("model")
    # Hold node paths and weights invariant for the counterfactual. Membership is recalculated.
    with np.load(TMP / "market100.npz") as src:
        for mod in models:
            lab = "tree" if mod.startswith("AP") else mod.lower()
            x = src[lab]
            orig = baseline[lab]
            j = weights0[weights0.model == mod]
            w0 = np.zeros(x.shape[1])
            w0[j.idx0] = j.weight
            w1 = saved["market100_" + mod][0]
            original = orig[360:] @ w0
            for srcname, mat in [("full", orig), ("screened", x)]:
                for wname, w in [("full", w0), ("screened", w1)]:
                    y = mat[360:] @ w
                    monthly2[mod + "_" + srcname + "_" + wname] = y
                    subsets.append(
                        dict(
                            model=mod,
                            universe=srcname,
                            weights=wname,
                            common=np.sum((w0 != 0) & (w1 != 0)),
                            **stats(y),
                        )
                    )
        for name in ["AP10", "AP40"]:
            for alt in ["TS32", "TS64"]:
                ci.append(
                    dict(
                        pair=name + "-" + alt,
                        **ci_diff(saved["market100_" + name][1], saved["market100_" + alt][1]),
                    )
                )
        grid = []
        z = src["tree"]
        b = moment(z[:360], S)
        for j in range(13):
            for i in range(19):
                for k, w in path(b, i, j, [10, 40], S).items():
                    opt = sel.loc["AP" + str(k)]
                    chosen = abs(opt.lambda0 - L0[i]) < 1e-12 and abs(opt.lambda2 - L2[j]) < 1e-15
                    grid.append(dict(k=k, lambda0=L0[i], lambda2=L2[j], chosen=chosen, **stats(z[360:] @ w)))
    pd.DataFrame(grid).to_csv(RES / "screen_grid_diagnostic.csv", index=False)
    pd.DataFrame(subsets).to_csv(RES / "screen_counterfactual.csv", index=False)
    pd.DataFrame(monthly2).to_csv(RES / "screen_cross_returns.csv", index=False)
    pd.DataFrame(ci).to_csv(RES / "screen_sr_intervals.csv", index=False)
    # Frisch-Waugh algebra, same timing and portfolio for all factor comparisons.
    coefs = []
    for case in [
        "market100",
        "returns100",
        "complete100",
        "top6000",
        "rank_market40",
        "rank_complete40",
        "full",
    ]:
        for mod in models:
            y = monthly[case + "_" + mod] if case != "full" else monthly2[mod + "_full_full"]
            X3 = np.c_[np.ones(len(y)), ff5[:, :3]]
            X5 = np.c_[np.ones(len(y)), ff5]
            coef = np.linalg.lstsq(X5, y, rcond=None)[0]
            ap, ai = np.linalg.lstsq(X3, ff5[:, 3:], rcond=None)[0][0]
            a3, se3 = ols(y, ff5[:, :3])
            a5, se5 = ols(y, ff5)
            assert abs(a3 - a5 - coef[4] * ap - coef[5] * ai) < 1e-10
            coefs.append(
                dict(
                    case=case,
                    model=mod,
                    mean_pct=y.mean() * 100,
                    FF3_a_pct=100 * a3,
                    FF3_t=a3 / se3,
                    op_beta=coef[4],
                    inv_beta=coef[5],
                    OP_spanned_pct=100 * ap * coef[4],
                    INV_spanned_pct=100 * ai * coef[5],
                    FF5_a_pct=100 * a5,
                    FF5_se_pct=100 * se5,
                    FF5_t=a5 / se5,
                )
            )
    pd.DataFrame(coefs).to_csv(RES / "factor_attribution.csv", index=False)
    print("60 refits, all 8 previous controls match. Completed.", flush=True)


if __name__ == "__main__":
    if "--summarize" not in sys.argv:
        prep()
    analyze()
