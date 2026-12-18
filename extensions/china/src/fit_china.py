import os
import numpy as np, pandas as pd
from candidates import library, names, CUTS, SCALE
from engine import bind, portable
from prepare import OUT

MODELS = ["AP10", "AP40", "TS32", "TS64"]


def basis(m):
    return "AP" if m.startswith("AP") else m


def data(key, alt=False):
    with np.load(OUT / (key + ".npz")) as z:
        d = {m: z[m] for m in z.files}
    for m, x in d.items():
        if m == "TS64" and alt:
            v = x.reshape(len(x), 16, 4)
            x = np.where(np.isnan(v), np.nanmean(v, axis=2, keepdims=True), v).reshape(x.shape)
        d[m] = np.nan_to_num(x)
    return d


def fit_all(native=None):
    if native is None:
        native = os.environ.get("CHINA_NATIVE") == "1"
    funcs = bind(library() if native else portable())
    print("Engine", "C++" if native else "Numba", flush=True)
    dates = pd.read_csv(OUT / "factors.csv", index_col=0).index
    assert dates[144] == "2012-01" and dates[204] == "2017-01"
    configs = []
    weights = []
    grid = []
    rets = {}
    for sample in list(CUTS) + ["AltFull", "AltEx30"]:
        alt = sample.startswith("Alt")
        x = data(sample.removeprefix("Alt"), alt)
        starts = range(0, 108, 12) if sample in ["Full", "Ex30"] else [0]
        for start in starts:
            cut = start + 204
            for m, counts in [("AP", [10, 40]), ("TS32", [32]), ("TS64", [64])]:
                if alt and m != "TS64":
                    continue
                scale = SCALE if m == "AP" else np.ones(counts[0])
                pre = x[m][start:cut]
                fitted, search = funcs["fit"](pre, scale, counts)
                assert len(search) == 247 * len(counts)
                for k, i, j, l0, l2, sr in search:
                    grid.append((sample, 2017 + start // 12, m, k, l0, l2, sr))
                for k, (w0, w, l0, l2, score) in fitted.items():
                    name = m + str(k) if m == "AP" else m
                    assert np.isclose(funcs["sr"](pre[144:] @ w0), score)
                    assert np.count_nonzero(w) == k and np.isclose(abs(w.sum()), 1)
                    configs.append(
                        [
                            sample,
                            dates[start],
                            dates[start + 143],
                            dates[cut - 1],
                            dates[cut],
                            name,
                            l0,
                            l2,
                            score,
                            abs(w).sum(),
                        ]
                    )
                    for tag, wt in [("refit", w), ("train", w0)]:
                        if tag == "train" and start:
                            continue
                        for j in np.flatnonzero(wt):
                            weights.append(
                                (sample, 2017 + start // 12, name, tag, j, names(m)[j], wt[j])
                            )
                        y = x[m][cut:] @ wt
                        if start == 0:
                            rets[sample + "_" + name + "_" + tag] = y
                        if tag == "refit" and sample in ["Full", "Ex30"]:
                            rets.setdefault(sample + "_" + name + "_rolling", np.zeros(108))[
                                start : start + 12
                            ] = y[:12]
            print(sample, dates[cut], flush=True)
        pd.DataFrame(rets, index=dates[204:]).to_csv(OUT / "test.csv")
        pd.DataFrame(
            configs,
            columns="sample start train_end refit_end test_start model l0 l2 val_sr gross".split(),
        ).to_csv(OUT / "params.csv", index=False)
        pd.DataFrame(
            weights, columns="sample year model version index node coefficient".split()
        ).to_csv(OUT / "weights.csv", index=False)
    pd.DataFrame(grid, columns="sample year basis k l0 l2 val_sr".split()).to_csv(
        OUT / "grid.csv.gz", index=False
    )


if __name__ == "__main__":
    fit_all()
