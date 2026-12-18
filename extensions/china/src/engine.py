"""Execute only the reviewed estimation functions from the pinned US repository.
The original script also opens US stock files on import, so isolate its four pure functions.
"""

import os
import ast, hashlib
import numpy as np
from scipy.linalg import svd
from compile_core import REPO
from candidates import library

L0 = np.arange(19) * 0.05
L2 = np.logspace(-5, -8, 13)


def reference():
    p = REPO / "src/diagnostics/estimate.py"
    src = p.read_text(encoding="utf8")
    if (
        hashlib.sha256(src.encode()).hexdigest()
        != "9af58184ca26d89246e8355af21a3cf03f800dcfed8c9a76824763fcdfb1c429"
    ):
        raise ValueError(
            "US estimator changed. Review the upstream functions before updating the fingerprint."
        )
    tree = ast.parse(src)
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in ("moment", "sr", "path", "fit")
    ]
    assert len(tree.body) == 4
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, int) and n.value in (240, 360):
            n.value = {240: 144, 360: 204}[n.value]
    return compile(tree, str(p), "exec")


def bind(so):
    ns = dict(np=np, svd=svd, SO=so, L0=L0, L2=L2)
    exec(reference(), ns)
    return ns


def portable():
    from numba import njit

    @njit(cache=False, error_model="numpy")
    def trace(p, G, h, ridge, low, high, small, big):
        b = np.zeros(p)
        c = h.copy()
        inside = np.zeros(p, np.bool_)
        ids = np.zeros(high, np.int64)
        signs = np.zeros(high)
        dirs = np.zeros(high)
        l = np.zeros((high, high))
        v = np.zeros(p)
        j0 = np.argmax(np.abs(h))
        level = abs(h[j0])
        k = 0
        got = False
        for step in range(8 * p):
            if j0 >= 0:
                ids[k] = j0
                inside[j0] = True
                signs[k] = 1.0 if c[j0] > 0 else -1.0
                k += 1
            if k < 1 or k > high:
                return -1
            for i in range(k):
                for j in range(i + 1):
                    z = G[ids[i], ids[j]] + (ridge if i == j else 0.0)
                    for q in range(j):
                        z -= l[i, q] * l[j, q]
                    if i == j and z <= 0:
                        return -2
                    l[i, j] = np.sqrt(z) if i == j else z / l[j, j]
                z = signs[i]
                for j in range(i):
                    z -= l[i, j] * dirs[j]
                dirs[i] = z / l[i, i]
            for i in range(k - 1, -1, -1):
                for j in range(i + 1, k):
                    dirs[i] -= l[j, i] * dirs[j]
                dirs[i] /= l[i, i]
            v[:] = 0.0
            for i in range(k):
                for j in range(p):
                    v[j] += G[ids[i], j] * dirs[i]
                v[ids[i]] += ridge * dirs[i]
            t = level
            j0 = -1
            for j in range(p):
                if not inside[j]:
                    a = (level - c[j]) / (1.0 - v[j])
                    z = (level + c[j]) / (1.0 + v[j])
                    if 1e-15 < a < t:
                        t = a
                        j0 = j
                    if 1e-15 < z < t:
                        t = z
                        j0 = j
            drop = -1
            for i in range(k):
                z = -b[ids[i]] / dirs[i]
                if 0 < z < t:
                    t = z
                    j0 = -1
                    drop = i
            for i in range(k):
                b[ids[i]] += t * dirs[i]
            for j in range(p):
                c[j] -= t * v[j]
            level -= t
            for i in range(k):
                c[ids[i]] = level * signs[i]
            if drop >= 0:
                b[ids[drop]] = 0.0
                inside[ids[drop]] = False
                for i in range(drop, k - 1):
                    ids[i] = ids[i + 1]
                    signs[i] = signs[i + 1]
                k -= 1
            if not got and k == low:
                small[:] = b
                got = True
            if got and k == high:
                big[:] = b
                return step + 1
            if j0 < 0 and drop < 0:
                return -3
        return -4

    from types import SimpleNamespace

    return SimpleNamespace(path=trace)


if __name__ == "__main__":
    d = bind(library() if (os.environ.get("CHINA_NATIVE") == "1") else portable())
    print(
        d["fit"](np.random.default_rng(9).normal(0, 0.01, (204, 32)), np.ones(32), [32])[0][32][2:]
    )
