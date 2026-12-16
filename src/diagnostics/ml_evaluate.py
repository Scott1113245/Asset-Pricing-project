"""Evaluate all trained versions on the same dated months. No selection on test outcomes."""

from base import *
import itertools

SMALL = list(itertools.product((0, 6, 12, 18), (0, 4, 8, 12)))
LARGE = list(itertools.product(range(19), range(13)))


def allocate(x, ks, grid):
    s = np.ones(x.shape[1])
    m = moment(x[:60], s)
    v = moment(x[:120], s)
    for k in ks:
        best = None
        for i, j in grid:
            try:
                w = path(m, i, j, [k], s)[k]
            except RuntimeError:
                continue
            sc = sr(x[60:120] @ w)
            if best is None or sc > best[0]:
                best = (sc, i, j)
        sc, i, j = best
        w = path(v, i, j, [k], s)[k]
        yield k, x[120:] @ w, dict(lambda0=L0[i], lambda2=L2[j], validation_sr=sc)


def evaluate(benchmarks_only=False):
    training = []
    models = []
    returns = {}

    def add(g, variant, rule, md, typ, k, y, extra={}):
        key = f"{g:02}_{variant}_{rule}_{md}_{typ}_{k}"
        assert key not in returns
        returns[key] = y
        models.append(
            dict(key=key, group=g, variant=variant, rule=rule, model=md + "-" + typ, k=k, **stats(y), **extra)
        )

    def score(g, variant, md, p, grid):
        assert p.shape[0] == 396
        w = 10 if g else 50
        x = p[:, 1 : w + 1]
        np.testing.assert_equal(np.isfinite(x).all(), True)
        if g:
            np.testing.assert_allclose(x[:, -1] - x[:, 0], p[:, 0], rtol=0, atol=1e-11)
        for k, r, params in allocate(x, [10] if g else range(5, 51), grid):
            add(g, variant, "fixed", md, "MV", k, r, params)
            add(g, variant, "fixed", md, "LS", k, p[120:, 0])
        if not g and p.shape[1] > 51:
            pos = 51
            for k in range(5, 51):
                z = p[:, pos : pos + k]
                pos += k
                if k == 10:
                    np.testing.assert_allclose(z[:, -1] - z[:, 0], p[:, 0], rtol=0, atol=1e-9)
                if k == 50:
                    np.testing.assert_allclose(z, x, rtol=0, atol=1e-9)
                _, r, params = next(allocate(z, [k], grid))
                add(g, variant, "direct", md, "MV", k, r, params)
                add(g, variant, "direct", md, "LS", k, z[120:, -1] - z[120:, 0])
            assert pos == p.shape[1]

    for g in list(range(1, 37)) + [0]:
        if not benchmarks_only:
            with np.load(TMP / "120k" / f"pred{g:02}.npz") as legacy:
                for md, tag in [("RF", "RF28"), ("DL", "DL2")]:
                    score(g, "old", md, legacy[tag], SMALL)
        scopes = [("full", TMP / "full")]
        if not benchmarks_only:
            scopes.insert(0, ("240k", TMP))
        for scale, d in scopes:
            t = pd.read_csv(d / f"training{g:02}.csv")
            t["scale"] = scale
            training.append(t)
            with np.load(d / f"pred{g:02}.npz") as obj:
                for name in obj.files:
                    p = obj[name]
                    seed = name.startswith("seed")
                    md = "DL" if seed else name[:2]
                    variant = (
                        scale + "_" + name
                        if seed
                        else scale + ("_short" if name in ["RF28", "DL2"] else "_more")
                    )
                    if not benchmarks_only:
                        score(g, variant, md, p, SMALL)
                    if name in ["RF64", "DL4"] and (g or scale == "full"):
                        score(g, scale + "_grid", md, p, LARGE)
        if g % 6 == 0:
            print("evaluated group", g, flush=True)
    df = pd.DataFrame(models)
    train = pd.concat(training, ignore_index=True)
    main = df[df.variant == "full_grid"]
    assert len(main) == 512
    main.to_csv(TAB / "prediction_benchmarks.csv", index=False, lineterminator="\n")
    pd.DataFrame(dict(month=DATES[360:], **{k: returns[k] for k in main.key})).to_csv(
        TAB / "prediction_monthly.csv", index=False, lineterminator="\n"
    )
    if benchmarks_only:
        return
    ref = pd.read_csv(TAB / "cross_sections.csv").pivot(index="id", columns="model", values="sr")
    stats9 = []
    stats15 = []
    paired = []
    base9 = df[df.group != 0]
    for (ver, md), v in base9.groupby(["variant", "model"]):
        if len(v) == 1:
            continue
        t = v.set_index("group").sr
        assert len(v) == 36
        stats9.append(
            dict(
                variant=ver,
                model=md,
                mean_sr=t.mean(),
                median_sr=t.median(),
                ap40_wins=sum(ref.AP40 > t),
                v40_wins=sum(ref.V40 > t),
                mean_t=v.t_FF5.mean(),
                n=len(t),
            )
        )
    base15 = df[df.group == 0]
    for (ver, md, rule), v in base15.groupby(["variant", "model", "rule"]):
        assert len(v) == 46
        stats15.append(
            dict(
                variant=ver,
                model=md,
                rule=rule,
                mean_sr=v.sr.mean(),
                min_sr=v.sr.min(),
                max_sr=v.sr.max(),
                sr_at_30=v[v.k == 30].sr.iloc[0],
            )
        )

    def pair(frame, fig, va, vb, ra="fixed", rb="fixed"):
        def sel(ver, rule):
            return frame[(frame.variant == ver) & (frame.rule == rule)].sort_values(["group", "k"])

        for md in ["RF-LS", "RF-MV", "DL-LS", "DL-MV"]:
            a, b = [z[z.model == md] for z in [sel(va, ra), sel(vb, rb)]]
            if len(a) == 0 or len(b) == 0:
                continue
            np.testing.assert_equal(a[["group", "k"]].values, b[["group", "k"]].values)
            ya, yb = [np.column_stack([returns[k] for k in v.key]) for v in (a, b)]
            if np.array_equal(ya, yb):
                continue
            z = ci_diff(yb, ya)
            assert abs(z["delta"] - (b.sr.mean() - a.sr.mean())) < 1e-10
            paired.append(
                dict(
                    figure=fig,
                    model=md,
                    before=va,
                    after=vb,
                    from_rule=ra,
                    to_rule=rb,
                    n=len(a),
                    higher=int(np.sum(b.sr.values - a.sr.values > 1e-10)),
                    **z,
                )
            )

    for va, vb in [
        ("old", "240k_short"),
        ("240k_short", "240k_more"),
        ("240k_more", "240k_grid"),
        ("240k_short", "full_short"),
        ("full_short", "full_more"),
        ("full_more", "full_grid"),
        ("old", "full_more"),
    ]:
        pair(base9, 9, va, vb)
        pair(base15, 15, va, vb)
        pair(base15, 15, va, vb, "direct", "direct")
    for ver in base15.variant.unique():
        if "seed" not in ver:
            pair(base15, 15, ver, ver, "fixed", "direct")

    pd.DataFrame(stats9).to_csv(RES / "ml_fig9_summary.csv", index=False)
    pd.DataFrame(stats15).to_csv(RES / "ml_fig15_summary.csv", index=False)
    pd.DataFrame(paired).to_csv(RES / "ml_paired.csv", index=False)
    df.to_csv(RES / "ml_results.csv", index=False)
    train.to_csv(RES / "ml_training.csv", index=False)
    u = pd.DataFrame(dict(month=DATES[360:], **returns))
    u.to_csv(TMP / "ml_monthly.csv", index=False)
    print("Checked", len(df), "strategy series, including all 512 baseline points.", flush=True)


if __name__ == "__main__":
    evaluate("--benchmarks" in sys.argv)
