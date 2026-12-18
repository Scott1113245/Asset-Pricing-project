"""Supplementary expanded grid, reselected without using the test rows."""

import os
import pandas as pd, numpy as np
from engine import bind, library, portable
from prepare import OUT
from fit_china import data, MODELS, SCALE
from evaluate import inference, sr


def fit_expanded(ref, x, scale, counts):
    mt = ref["moment"](x[:144], scale)
    mf = ref["moment"](x, scale)
    best = {}
    n = 0
    for j, l2 in enumerate(ref["L2"]):
        for i, l0 in enumerate(ref["L0"]):
            n += 1
            for k, w in ref["path"](mt, i, j, counts, scale).items():
                score = sr(x[144:] @ w)
                if k not in best or score > best[k][0]:
                    best[k] = (score, i, j, w)
    assert n == 775
    return {
        k: (w, ref["path"](mf, i, j, [k], scale)[k], ref["L0"][i], ref["L2"][j], score)
        for k, (score, i, j, w) in best.items()
    }


def sensitivity():
    ref = bind(library() if (os.environ.get("CHINA_NATIVE") == "1") else portable())
    ref["L0"] = np.arange(31) * 0.05
    ref["L2"] = np.logspace(-3, -9, 25)
    rows = []
    ys = {}
    terms = []
    for key in ["Full", "Ex30"]:
        x = data(key)
        for m, c in [("AP", [10, 40]), ("TS32", [32]), ("TS64", [64])]:
            f = fit_expanded(ref, x[m][:204], SCALE if m == "AP" else np.ones(c[0]), c)
            for k, (a, w, l0, l2, sc) in f.items():
                name = m + str(k) if m == "AP" else m
                y = x[m][204:] @ w
                rows.append([key, name, l0, l2, sc, sr(y)])
                ys[key + name] = y
        s = 1 if key == "Full" else -1
        terms.extend([(s, key + "AP40"), (-s, key + "TS64")])
    out = pd.DataFrame(rows, columns="pool model l0 l2 val_sr sr".split())
    intervals = inference(ys, {"D": terms})
    print(out, intervals)
    out.to_csv(OUT / "expanded.csv", index=False)
    intervals.to_csv(OUT / "expanded_ci.csv", index=False)


if __name__ == "__main__":
    sensitivity()
