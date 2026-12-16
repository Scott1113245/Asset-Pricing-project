"""Fresh estimates. All tuning and refitting accepts exactly the 360 pretest rows."""

import os

for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"]:
    os.environ[key] = "1"
import ctypes as ct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cross_sections"))
from panel import *

STOCKS = CACHE / "stocks"
CACHE = ROOT / "data/cache/diagnostics"
CACHE.mkdir(parents=True, exist_ok=True)
LIB = CACHE / ("paths.dll" if os.name == "nt" else "paths.so")
from scipy.linalg import svd
from concurrent.futures import ProcessPoolExecutor
import time

DEMO = ROOT / "original/demo/Data.zip"
SO = ct.CDLL(str(LIB))
ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
SO.nodes.argtypes = [ptr, ct.c_int, ptr]
SO.path.argtypes = [ct.c_int, ptr, ptr, ct.c_double, ct.c_int, ct.c_int, ptr, ptr]
L2 = np.logspace(-5, -8, 13)
L0 = np.arange(19) * 0.05
with ZipFile(DEMO) as z:
    RF = pd.read_csv(z.open("factor/rf_factor.csv"), header=None).iloc[:, 0].to_numpy() / 100
    F = pd.read_csv(z.open("factor/tradable_factors.csv")).set_index("Date")
assert list(F.index) == DATES and len(RF) == 636


def paths():
    seen = set()
    for perm in itertools.product("123", repeat=4):
        code = "".join(reversed(perm))
        for depth in range(5):
            prefix = code[:depth]
            if prefix in seen or (depth == 4 and len(set(prefix)) == 1):
                continue
            seen.add(prefix)
            for b in itertools.product("12", repeat=depth):
                yield (prefix, "".join(b)), "X" + code + ".1" + "".join(b)


labels = dict(paths())
lookup = {x: i for i, x in enumerate(labels)}


def visit(f="", s=""):
    yield lookup[f, s]
    for j in "123":
        if len(s) < 4 and not (len(s) == 3 and len(set(f + j)) == 1):
            for k in "12":
                yield from visit(f + j, s + k)


order = np.array(list(visit()))
assert len(set(order)) == len(labels) == 1507
S = 2.0 ** (-np.array([len(a) for a, b in labels]) / 2.0)
NI = np.array([i for i, (a, b) in enumerate(labels) if len(set(a)) <= 1])
assert len(NI) == 43


def ntile(v, k):
    n = len(v)
    ix = np.argsort(v, kind="stable")
    y = np.empty(n, dtype="i")
    y[ix] = np.repeat(np.arange(k), n // k + (np.arange(k) < n % k))
    return y


def build(idx, dest):
    pair = PAIRS[idx - 1]
    tree = np.empty((636, 1507))
    ts32 = np.empty((636, 32))
    ts64 = np.empty((636, 64))
    counts = []
    buf = np.empty((1507, 3))
    for t, (date, rf) in enumerate(zip(DATES, RF)):
        raw = np.load(STOCKS / f"{date}.npy")
        a = raw[:, [0, 1, pair[0] + 1, pair[1] + 1, 11]]
        a = np.ascontiguousarray(a[np.isfinite(a).all(1)])
        counts.append(len(a))
        if SO.nodes(a, len(a), buf) != 1507:
            raise ValueError("node count")
        tree[t, order] = buf[:, 0] - rf
        tail = 4 * ntile(a[:, 2], 4) + ntile(a[:, 3], 4)
        for n, x in [(2, ts32), (4, ts64)]:
            g = 16 * ntile(a[:, 1], n) + tail
            w = np.bincount(g, weights=a[:, 1], minlength=n * 16)
            num = np.bincount(g, weights=a[:, 1] * a[:, 0], minlength=n * 16)
            x[t] = np.divide(num, w, out=np.full(len(w), rf), where=w > 0) - rf
    with ZipFile(ARCHIVE) as z:
        public = pd.read_csv(
            z.open("AP-Tree 3 characteristics/" + pair_name(pair) + "_ports_10.csv")
        ).set_index("Date")
    assert list(public.index) == DATES
    names = list(labels.values())
    chosen = [names.index("X" + c) for c in public]
    error = np.max(abs(tree[:, chosen] - public.to_numpy()))
    assert error < 1e-10, (idx, error)
    np.savez(
        dest / "candidates.npz", tree=tree, ts32=ts32, ts64=ts64, counts=counts, public=chosen, error=error
    )
    return tree, ts32, ts64


def moment(x, s):
    z = x * s
    mu = z.mean(0)
    _, val, vt = svd((z - mu) / np.sqrt(len(z) - 1), full_matrices=False, check_finite=False)
    ok = val**2 > 1e-10
    V = vt[ok].T
    Z = V * val[ok]
    return np.ascontiguousarray(Z @ Z.T), V @ (V.T @ mu), V @ V.sum(axis=0) * mu.mean()


def path(m, i, j, counts, s):
    G, h, c = m
    p = len(s)
    a = np.zeros(p)
    b = np.zeros(p)
    n = SO.path(p, G, h + L0[i] * c, L2[j], counts[0], counts[-1], a, b)
    if n <= 0:
        raise RuntimeError((p, i, j, n))
    ans = {}
    for k, w in zip([counts[0], counts[-1]], [a, b]):
        w = w * s
        assert np.count_nonzero(w) == k and np.isfinite(w).all()
        ans[k] = w / abs(w.sum())
    return ans


def sr(y):
    return y.mean(0) / y.std(axis=0, ddof=1)


def fit(pre, s, counts, full=False):
    assert pre.shape[0] == 360
    a = moment(pre[:240], s)
    b = moment(pre, s)
    best = {}
    grid = []
    for j in range(13):
        for i in range(19):
            if full:
                G, h, c = a
                w = np.linalg.solve(G + np.eye(len(s)) * L2[j], h + L0[i] * c)
                W = {len(s): w / abs(w.sum())}
            else:
                W = path(a, i, j, counts, s)
            for k, w in W.items():
                sc = sr(pre[240:] @ w)
                grid.append([k, i + 1, j + 1, L0[i], L2[j], sc])
                if k not in best or best[k][0] < sc:
                    best[k] = sc, i, j, w
    ans = {}
    for k, (sc, i, j, w) in best.items():
        if full:
            G, h, c = b
            v = np.linalg.solve(G + np.eye(len(s)) * L2[j], h + L0[i] * c)
            v /= abs(v.sum())
        else:
            v = path(b, i, j, [k], s)[k]
        ans[k] = (w, v, L0[i], L2[j], sc)
    return ans, grid
