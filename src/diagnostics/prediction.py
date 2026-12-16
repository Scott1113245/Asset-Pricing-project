"""Figures 9,15. Same 240/60/60/276 time split. No test-period tuning."""

from base import *
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse

SEEDS = (13477, 2025, 815, 2026)


def arrays(g, t):
    z = np.load(STOCKS / f"{DATES[t]}.npy")
    cols = [11, *range(2, 11)] if g == 0 else [11, *[j + 1 for j in PAIRS[g - 1]]]
    z = z[np.isfinite(z[:, cols]).all(1)]
    return np.column_stack([z[:, cols] * 2 - 1, z[:, :2]]).astype("f")


def sorted_port(a, idx, t, k):
    r, w = a[idx, -2:].astype("d").T
    cuts = np.arange(k) * len(idx) // k
    return np.add.reduceat(r * w, cuts) / np.add.reduceat(w, cuts) - RF[t]


def paths_for(a, idx, t, g, legacy=False):
    ten = sorted_port(a, idx, t, 10)
    fixed = np.r_[ten[-1] - ten[0], ten if g else sorted_port(a, idx, t, 50)]
    if g:
        return fixed
    if legacy:
        return np.concatenate([fixed] + [sorted_port(a, idx, t, k) for k in range(5, 51)])
    r, w = a[idx, -2:].astype("d").T
    srw = np.r_[0, np.cumsum(r * w)]
    sw = np.r_[0, np.cumsum(w)]
    k = np.arange(5, 51)
    cuts = np.concatenate([np.arange(j + 1) * len(idx) // j for j in k])
    allow = np.diff(cuts) > 0
    direct = np.diff(srw[cuts])[allow] / np.diff(sw[cuts])[allow] - RF[t]
    return np.r_[fixed, direct]


def train(g, nmax=240000, target=TMP):
    tic = time.time()
    target.mkdir(exist_ok=True)
    train = np.vstack([arrays(g, t) for t in range(240)])
    N = len(train)
    ix = np.random.default_rng(13477 + g).choice(N, min(nmax, N), replace=False)
    tr = train[ix]
    del train
    X = tr[:, :-2].copy()
    y = tr[:, -2] * 100
    val = np.vstack([arrays(g, t) for t in range(240, 300)])
    xx = val[:, :-2].copy()
    yy = val[:, -2] * 100
    del val
    fitted = []
    hyper = []
    # One forest per mtry. The short version uses its first 28 trees.
    for p in [1, X.shape[1]]:
        rf = RandomForestRegressor(
            n_estimators=64, max_depth=4, max_features=p, max_samples=26000, n_jobs=1, random_state=223 + g
        )
        rf.fit(X, y)
        for n in [28, 64]:
            pred = sum(tree.predict(xx, check_input=False) for tree in rf.estimators_[:n]) / n
            score = np.mean((pred - yy) ** 2)
            hyper.append(
                dict(
                    group=g,
                    train_pool=N,
                    sample=len(X),
                    method="RF",
                    trees=n,
                    features=p,
                    seed=223 + g,
                    mse=score,
                )
            )
            fitted.append((n, score, rf))
    forests = {n: min((u for u in fitted if u[0] == n), key=lambda u: u[1])[2] for n in (28, 64)}
    nets = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for seed in SEEDS:
            net = MLPRegressor(
                hidden_layer_sizes=(32, 16, 8),
                learning_rate_init=0.003,
                max_iter=10,
                batch_size=2048,
                random_state=seed,
                alpha=0.001,
                tol=0,
                n_iter_no_change=20,
            ).fit(X, y)
            nets.append(net)
            hyper.append(
                dict(
                    group=g,
                    train_pool=N,
                    sample=len(X),
                    method="DL",
                    trees=0,
                    features=X.shape[1],
                    seed=seed,
                    mse=np.mean((net.predict(xx) - yy) ** 2),
                )
            )
    del X, y, tr, xx, yy
    portfolios = {v: [] for v in ["RF28", "RF64", "DL2", "DL4"]}
    if g in (0, 16):
        for j in range(len(nets)):
            portfolios["seed" + str(j)] = []
    step_len = 18 if nmax == 120000 else 12
    for step in range(240, 636, step_len):
        batch = [arrays(g, j) for j in range(step, min(step + step_len, 636))]
        xx = np.vstack(batch)[:, :-2].copy()
        pp = {}
        if forests[28] is forests[64]:
            total = np.zeros(len(xx))
            for j, tree in enumerate(forests[64].estimators_, 1):
                total += tree.predict(xx, check_input=False)
                if j in (28, 64):
                    pp["RF" + str(j)] = total / j
        else:
            for n, rf in forests.items():
                pp["RF" + str(n)] = (
                    sum(tree.predict(xx, check_input=False) for tree in rf.estimators_[:n]) / n
                )
        raw = [net.predict(xx) for net in nets]
        pp.update(DL2=sum(raw[:2]) / 2, DL4=sum(raw) / 4)
        if g in (0, 16):
            for j, v in enumerate(raw):
                pp["seed" + str(j)] = v
        for key, pred in pp.items():
            ptr = 0
            for t, a in enumerate(batch, step):
                idx = np.argsort(pred[ptr : ptr + len(a)], kind="stable")
                ptr += len(a)
                portfolios[key].append(paths_for(a, idx, t, g, nmax == 120000))
    ar = {key: np.array(v) for key, v in portfolios.items()}
    for v in ar.values():
        assert v.shape == (396, 11 if g else 1316) and np.isfinite(v).all()
    pd.DataFrame(hyper).to_csv(target / f"training{g:02}.csv", index=False)
    np.savez(target / f"pred{g:02}.npz", **ar)
    return g, round(time.time() - tic, 1), N, {k: round(float(sr(v[120:, 0])), 4) for k, v in ar.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=int(os.getenv("AP_WORKERS", "3")))
    parser.add_argument("--ids", nargs="+", type=int, default=[0, 16] + [i for i in range(1, 37) if i != 16])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sample", choices=["240k", "full", "120k"], default="240k")
    opt = parser.parse_args()
    nmax = {"full": 10**9, "240k": 240000, "120k": 120000}[opt.sample]
    target = TMP if opt.sample == "240k" else TMP / opt.sample
    with ProcessPoolExecutor(opt.workers) as p:
        jobs = [
            p.submit(train, g, nmax, target)
            for g in opt.ids
            if not opt.resume or not (target / f"pred{g:02}.npz").exists()
        ]
        for job in as_completed(jobs):
            print(job.result(), flush=True)
