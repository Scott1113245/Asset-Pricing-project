"""China portfolio input adapter. One row per formation stock, identified before holding returns."""

import itertools, os, ctypes as ct
import numpy as np, pandas as pd
from prepare import OUT

P = ct.c_int
D = np.ctypeslib.ndpointer(dtype="float64", flags="C_CONTIGUOUS")
CORE = OUT / ("core.dll" if os.name == "nt" else "core.so")


def library():
    so = ct.CDLL(str(CORE))
    so.path.argtypes = [P, D, D, ct.c_double, P, P, D, D]
    so.nodes.argtypes = [D, P, D]
    return so


def labels():
    seen = set()
    for perm in itertools.product("123", repeat=4):
        code = "".join(reversed(perm))
        for d in range(5):
            seq = code[:d]
            if seq in seen or (d == 4 and len(set(seq)) == 1):
                continue
            seen.add(seq)
            for bits in itertools.product("12", repeat=d):
                yield (seq, "".join(bits)), (
                    "/".join(
                        ("Size", "OP", "INV")[int(j) - 1] + ("-" if k == "1" else "+")
                        for j, k in zip(seq, bits)
                    )
                    or "Market"
                )


LABELS = dict(labels())
INDEX = {k: i for i, k in enumerate(LABELS)}
SCALE = 2.0 ** (-np.array([len(a) for a, b in LABELS]) / 2)


def walk(a="", b=""):
    yield INDEX[a, b]
    if len(a) < 4:
        for j in "123":
            if len(a) == 3 and len(set(a + j)) == 1:
                continue
            for k in "12":
                yield from walk(a + j, b + k)


ORDER = np.array(list(walk()))
assert len(set(ORDER)) == 1507


def names(m):
    if m.startswith("AP"):
        return list(LABELS.values())
    return [
        f"S{i}O{j}I{k}"
        for i in range(1, int(m[2:]) // 16 + 1)
        for j in range(1, 5)
        for k in range(1, 5)
    ]


def ntile(v, k):
    q, r = divmod(len(v), k)
    ids = np.empty(len(v), int)
    ids[np.argsort(v, kind="stable")] = np.repeat(np.arange(k), q + (np.arange(k) < r))
    return ids


def python_tree(z):
    # Independent reference with lexicographic ties. Low bin takes the extra stock.
    ranks = z[:, 1:4].argsort(axis=0, kind="stable").argsort(axis=0)
    out = np.empty(1507)
    den = z[:, 1]
    num = den * z[:, 0]

    def visit(ids, a, b):
        out[INDEX[a, b]] = num[ids].sum() / den[ids].sum()
        if len(a) == 4:
            return
        mid = (len(ids) + 1) // 2
        for j in range(3):
            key = a + str(j + 1)
            if len(key) == 4 and len(set(key)) == 1:
                continue
            pos = np.argpartition(ranks[ids, j], mid)
            visit(ids[pos[:mid]], key, b + "1")
            visit(ids[pos[mid:]], key, b + "2")

    visit(np.arange(len(z)), "", "")
    return out


def matrix(g, rf, so):
    z = np.ascontiguousarray(g[["ret", "Size", "OP", "INV", "rank_size"]].to_numpy(float))
    assert np.isfinite(z).all() and len(z) > 64
    if so is None:
        ap = python_tree(z)
    else:
        buf = np.empty((1507, 3))
        assert so.nodes(z, len(z), buf) == 1507
        ap = np.empty(1507)
        ap[ORDER] = buf[:, 0]
    ans = {"AP": ap - rf}
    tail = 4 * ntile(z[:, 2], 4) + ntile(z[:, 3], 4)
    for k in [2, 4]:
        gid = 16 * ntile(z[:, 1], k) + tail
        den = np.bincount(gid, z[:, 1], minlength=k * 16)
        num = np.bincount(gid, z[:, 1] * z[:, 0], minlength=k * 16)
        ans["TS" + str(16 * k)] = (
            np.divide(num, den, out=np.full_like(den, np.nan), where=den > 0) - rf
        )
    return ans


CUTS = {"Full": 0, "Ex30": 30, "Ex10": 10, "Ex20": 20, "Ex40": 40, "CashFull": 0, "CashEx30": 30}


def subset(g, key):
    h = g[g.rank_size > len(g) * CUTS[key] // 100].copy()
    if key.startswith("Cash"):
        h["ret"] = h.ret.fillna(h.rf)
    else:
        h = h.dropna(subset=["ret"])
    return h.sort_values("Stkcd")


def build():
    so = library() if (os.environ.get("CHINA_NATIVE") == "1") else None
    p = pd.read_csv(OUT / "panel.csv.gz", dtype={"Stkcd": str})
    counts = []
    for key, cut in CUTS.items():
        rows = []
        for dt, g in p.groupby("month"):
            sub = subset(g, key)
            a = matrix(sub, g.rf.iloc[0], so)
            rows.append(a)
            counts.append(
                dict(
                    sample=key,
                    month=dt,
                    eligible=len(g),
                    kept=len(g) - len(g) * cut // 100,
                    used=len(sub),
                    empty32=np.isnan(a["TS32"]).sum(),
                    empty64=np.isnan(a["TS64"]).sum(),
                )
            )
        np.savez(OUT / (key + ".npz"), **{m: np.stack([a[m] for a in rows]) for m in rows[0]})
        pd.DataFrame(counts).to_csv(OUT / "coverage.csv", index=False)
        print("built", key, len(rows), flush=True)


if __name__ == "__main__":
    build()
