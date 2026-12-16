"""Shared, dated panel and private cache for the replication checks."""

from run import *

RES = TAB / "diagnostics"
TMP = CACHE / "scratch"
for k in [RES, TMP]:
    k.mkdir(parents=True, exist_ok=True)
ff5 = F[fmap((3, 4))["FF5"]].to_numpy()[360:]


def stats(y):
    a, se = ols(y, ff5)
    return dict(
        sr=sr(y),
        mean_pct=y.mean() * 100,
        sd_pct=y.std(ddof=1) * 100,
        alpha_pct=a * 100,
        se_pct=se * 100,
        t_raw=a / se,
        alpha_FF5=a / y.mean(),
        t_FF5=np.sign(y.mean()) * a / se,
    )


def ci_diff(b, a, block=12, reps=10000, seed=13477):
    # Synchronized circular block resampling across models and characteristic sets.
    b = np.asarray(b).reshape(276, -1)
    a = np.asarray(a).reshape(276, -1)
    assert b.shape == a.shape
    n = b.shape[1]
    z = np.c_[b, a]
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, 276, size=(reps, (276 + block - 1) // block))
    ids = ((starts[:, :, None] + np.arange(block)) % 276).reshape(reps, -1)[:, :276]
    w = np.zeros((reps, 276))
    np.add.at(w, (np.arange(reps)[:, None], ids), 1.0)
    mu = w @ z / 276
    sd = np.sqrt(np.maximum(1e-30, (w @ (z * z) - 276 * mu * mu) / 275))
    vs = (mu / sd)[:, :n] - (mu / sd)[:, n:]
    lo, hi = np.quantile(vs.mean(axis=1), [0.025, 0.975])
    return dict(delta=(sr(b) - sr(a)).mean(), low=lo, high=hi)
