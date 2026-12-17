"""Delete one test year at a time, holding portfolio construction fixed."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results/tables/diagnostics"
FACTORS = ["Mkt-RF", "LME", "BEME", "OP", "Investment"]


def evaluate(returns, factors):
    months = pd.period_range("1994-01", "2016-12", freq="M").strftime("%Y%m").astype(int)
    if not returns.index.equals(months) or not factors.index.is_unique:
        raise ValueError("Expected 276 ordered test months and unique factor dates")
    x = np.column_stack([np.ones(len(months)), factors.loc[months, FACTORS]])
    y = returns.to_numpy()
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Non-finite test data")
    rows = []
    for year in [0, *range(1994, 2017)]:
        keep = months // 100 != year
        X, Y = x[keep], y[keep]
        b, _, rank, _ = np.linalg.lstsq(X, Y, rcond=None)
        if rank != X.shape[1]:
            raise ValueError("Rank-deficient FF5 regression")
        variance = ((Y - X @ b) ** 2).sum(axis=0) / (len(Y) - rank)
        se = np.sqrt(variance * np.linalg.inv(X.T @ X)[0, 0])
        for name, alpha, t in zip(returns.columns, b[0], b[0] / se):
            model, universe, weights = name.split("_")
            rows.append((model, universe, weights, year, len(Y), 100 * alpha, t))
    return pd.DataFrame(rows, columns=[
        "model", "universe", "weights", "omit_year", "months", "alpha_pct", "t_raw"
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=ROOT / "original/demo/Data.zip")
    args = parser.parse_args()
    with ZipFile(args.zip) as archive:
        factors = pd.read_csv(archive.open("factor/tradable_factors.csv"), index_col="Date")
    returns = pd.read_csv(TABLES / "screen_cross_returns.csv", index_col="month")
    evaluate(returns, factors).to_csv(TABLES / "screen_years.csv", index=False, float_format="%.10f")
