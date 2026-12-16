from estimate import *
import argparse, hashlib


def fmap(pair):
    alias = {"ST_Rev": "ST_REV", "LT_Rev": "LT_REV", "LTurnover": "Lturnover"}
    return dict(
        FF3=["Mkt-RF", "LME", "BEME"],
        FF5=["Mkt-RF", "LME", "BEME", "OP", "Investment"],
        XSF=["Mkt-RF", "LME"] + [alias.get(FEATURES[j], FEATURES[j]) for j in pair],
        FF11=list(F.columns[:11]),
    )


def ols(y, x):
    X = np.column_stack([np.ones(len(x)), x])
    Q, R = np.linalg.qr(X, mode="reduced")
    b = np.linalg.solve(R, Q.T @ y)
    resid = y - X @ b
    se = np.sqrt((resid**2).sum(0) / (len(x) - len(b)) * np.sum(np.linalg.inv(R)[0] ** 2))
    return b[0], se


def metrics(y, x, pair):
    out = dict(sr=sr(y))
    for model, cols in fmap(pair).items():
        f = F[cols].to_numpy()[360:]
        a, se = ols(y / y.mean(), f)
        out["alpha_" + model] = a
        out["t_" + model] = a / se if se > 1e-12 else np.nan
        n = x.shape[1]
        rank = len(cols) + 1
        if n > rank:
            aa, _ = ols(x, f)
            out["r2_" + model] = 100 * (1 - n / (n - rank) * sum(aa**2) / sum(x.mean(0) ** 2))
    return out


def run(i):
    start = time.time()
    d = CACHE / f"g{i:02}"
    d.mkdir(exist_ok=True, parents=True)
    pair = PAIRS[i - 1]
    tree, t32, t64 = build(i, d)
    built = time.time() - start
    rows = []
    weights = []
    allgrid = []
    returns = {"month": DATES[360:]}
    xf = F[fmap(pair)["XSF"]].to_numpy()
    for name, x, scale, ks, ids in [
        ("AP", tree, S, [10, 40], np.arange(1507)),
        ("TS", t32, np.ones(32), [32], np.arange(32)),
        ("TS", t64, np.ones(64), [64], np.arange(64)),
        ("No interaction ", tree[:, NI], S[NI], [10, 40], NI),
        ("XSF", xf, np.ones(4), [4], np.arange(4)),
    ]:
        sol, grid = fit(x[:360], scale, ks, full=name == "XSF")
        for k, ii, jj, l0, l2, v in grid:
            allgrid.append([name + str(k) if name != "XSF" else name, ii, jj, l0, l2, v])
        for k, (w, v, l0, l2, score) in sol.items():
            key = name + str(k) if name != "XSF" else name
            for tag, wt in [("train240", w), ("refit360", v)]:
                nz = np.flatnonzero(wt)
                sel = ids[nz]
                for a, j in zip(nz, sel):
                    node = list(labels.values())[j] if name in ["AP", "No interaction "] else str(j + 1)
                    weights.append([key, tag, j, node, wt[a]])
                z = x[360:, nz]
                y = z @ wt[nz]
                returns[key + "_" + tag] = y
                rows.append(
                    dict(
                        id=i,
                        group=pair_name(pair),
                        model=key,
                        window=tag,
                        lambda0=l0,
                        lambda2=l2,
                        validation_sr=score,
                        **metrics(y, z, pair),
                    )
                )
    pd.DataFrame(weights, columns=["model", "window", "idx0", "node", "weight"]).to_csv(
        d / "weights.csv", index=False
    )
    pd.DataFrame(allgrid, columns=["model", "i", "j", "lambda0", "lambda2", "validation_sr"]).to_csv(
        d / "grid.csv", index=False
    )
    pd.DataFrame(returns).to_csv(d / "test_returns.csv", index=False)
    out = pd.DataFrame(rows)
    out.to_csv(d / "metrics.csv", index=False)
    return (
        i,
        round(built, 2),
        round(time.time() - start, 2),
        out[out.window == "refit360"].sr.round(6).tolist(),
    )


def verify():
    for file, sha in [
        (ARCHIVE, "5546eb7155ec585341fd5e0d969f61d47f3b70e5e674d6aca4cb86d61534253a"),
        (ROOT / "original/code/Code.zip", "f3fdf5f9b0c0b592de759bef8c944b216b031161ed350d0d58e93954624e6aae"),
        (DEMO, "f230e95ecae93db17f60576529e8055e0992f9e3648f5d554b1eef0177283de1"),
    ]:
        with open(file, "rb") as fp:
            got = hashlib.file_digest(fp, "sha256").hexdigest()
        print(file.name, got, flush=True)
        if got != sha:
            raise ValueError("unexpected input checksum")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--ids", nargs="+", type=int, default=[16] + [x for x in range(1, 37) if x != 16])
    args = p.parse_args()
    verify()
    (ROOT / "data/cache/cross_sections").mkdir(parents=True, exist_ok=True)
    prepare()
    print("id, build seconds, total seconds, SR for AP10/AP40/TS32/TS64/NI10/NI40/XSF", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:
        for result in workers.map(run, args.ids):
            print(result, flush=True)
