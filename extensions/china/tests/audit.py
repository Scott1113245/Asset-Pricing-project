"""Reconstruct holdings independently with stable full sorts, verify all five stock universes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd, numpy as np
from prepare import OUT
from fit_china import MODELS
from candidates import subset, names

POOLS = ["Full", "Ex10", "Ex20", "Ex30", "Ex40"]


def audit():
    p = pd.read_csv(OUT / "panel.csv.gz", dtype={"Stkcd": str})
    assert (p.latest <= p.formdate).all() and (
        pd.PeriodIndex(p.formation, freq="M") + 1 == pd.PeriodIndex(p.month, freq="M")
    ).all()
    assert not p.duplicated(["month", "Stkcd"]).any()
    p = p[p.month >= "2017-01"]
    ret = pd.read_csv(OUT / "test.csv", index_col=0)
    w = pd.read_csv(OUT / "weights.csv").query("version=='refit' and year==2017")
    rows = []
    nodes = []
    for sample in POOLS:
        weights = {
            m: w[(w["sample"] == sample) & (w.model == m)].set_index("node").coefficient
            for m in MODELS
        }
        for month, g in p.groupby("month"):
            g = subset(g, sample).reset_index(drop=True)
            n = len(g)
            idx = np.arange(n)
            realized = g.ret.values
            cap = g.Size.values
            rf = g.rf.iloc[0]
            tiny = ~g.ex30.values
            vals = {key: g[key].to_numpy() for key in ["Size", "OP", "INV"]}

            def tiles(a, k):
                res = np.empty(n, int)
                for j, s in enumerate(np.array_split(np.argsort(a, kind="stable"), k)):
                    res[s] = j
                return res

            for m, ws in weights.items():
                stock = np.zeros(n)
                if m.startswith("AP"):
                    for node, coef in ws.items():
                        ids = idx
                        if node != "Market":
                            for tag in node.split("/"):
                                ids = ids[np.lexsort((ids, vals[tag[:-1]][ids]))]
                                ids = np.array_split(ids, 2)[int(tag[-1] == "+")]
                        share = cap[ids] / cap[ids].sum()
                        stock[ids] += share * coef
                        nodes.append((sample, m, node, coef, len(ids), share @ tiny[ids]))
                else:
                    k = int(m[2:]) // 16
                    cell = (
                        16 * tiles(vals["Size"], k)
                        + 4 * tiles(vals["OP"], 4)
                        + tiles(vals["INV"], 4)
                    )
                    stock = cap / np.bincount(cell, cap)[cell] * ws.loc[names(m)].values[cell]
                y = stock @ (realized - rf)
                diff = abs(ret.loc[month, sample + "_" + m + "_refit"] - y)
                assert diff < 1e-9, (month, sample, m, diff)
                gross = abs(stock).sum()
                rows.append(
                    [
                        sample,
                        m,
                        month,
                        diff,
                        gross,
                        abs(stock[tiny]).sum() / gross,
                        stock[tiny].sum(),
                        stock @ (np.minimum(realized, 1.0) - rf),
                    ]
                )
    a = pd.DataFrame(
        rows, columns="pool model month error gross tiny_share net_tiny cap100".split()
    )
    a.groupby(["pool", "model"]).agg(
        count=("month", "size"),
        max_error=("error", "max"),
        gross=("gross", "mean"),
        share=("tiny_share", "mean"),
        net_tiny=("net_tiny", "mean"),
    ).to_csv(OUT / "holdings.csv")
    a.pivot(index="month", columns=["pool", "model"], values="cap100").to_csv(OUT / "cap.csv")
    pd.DataFrame(nodes, columns="pool model node weight stocks share".split()).groupby(
        ["pool", "model", "node"]
    ).mean().to_csv(OUT / "nodes.csv")
    print("Rebuilt", len(rows), a.error.max(), flush=True)


if __name__ == "__main__":
    audit()
