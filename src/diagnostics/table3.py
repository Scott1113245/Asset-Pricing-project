"""Transcription of Table III, main paper p.2490. Absolute differences in printed units."""

import pandas as pd
import numpy as np
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "results/tables/diagnostics"
models = ["AP10", "AP40", "TS32", "TS64"]
obs = {
    "sr": [0.48, 0.45, 0.25, 0.40, 0.30, 0.22, 0.17, 0.17],
    "alpha_FF3": [0.68, 0.73, 0.47, 0.76, 0.70, 0.89, 0.77, 0.82],
    "t_FF3": [7.51, 7.64, 2.30, 6.00, 5.04, 4.27, 2.74, 2.78],
    "alpha_FF5": [0.45, 0.47, -0.11, 0.54, 0.32, 0.37, 0.16, 0.25],
    "t_FF5": [5.70, 6.11, -0.72, 4.44, 3.87, 2.57, 0.72, 1.00],
    "alpha_XSF": [0.44, 0.47, -0.11, 0.54, 0.31, 0.36, 0.14, 0.22],
    "t_XSF": [4.76, 5.04, -0.74, 4.21, 3.75, 2.49, 0.65, 0.88],
    "alpha_FF11": [0.43, 0.43, -0.25, 0.34, 0.29, 0.36, 0.18, 0.38],
    "t_FF11": [5.37, 5.27, -1.62, 2.76, 3.71, 2.45, 0.83, 1.55],
    "r2_FF3": [62, 73, 76, 86, 42, 96, 91, 90],
    "r2_FF5": [70, 85, 91, 93, 70, 98, 95, 93],
    "r2_XSF": [76, 85, 92, 93, 71, 98, 95, 93],
    "r2_FF11": [None, 86, 84, 94, None, 98, 95, 93],
}
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        import pymupdf as fitz, re

        with fitz.open(sys.argv[1]) as pdf:
            p = pdf[43].get_text().replace("−", "-")
            s = p[p.index("0.48") :].split("15406261")[0]
            source = np.array([float(i) for i in re.findall(r"-?\d+\.\d+", s)])
            target = np.array([x for values in obs.values() for x in values if x is not None])
            np.testing.assert_array_equal(source, target)
            print("Verified 102 values against PDF page 44")
table = pd.read_csv(root / "size_results.csv").set_index(["case", "model"])
rows = []
for idx, (case, model) in enumerate([(f, m) for f in ["rank_market40", "market100"] for m in models]):
    data = table.loc[(case, model)]
    for label, values in obs.items():
        target = values[idx]
        if target is None:
            continue
        rep = data[label]
        group = label.split("_")[0]
        digits = 0 if group == "r2" else 2
        rows.append(
            dict(
                case=case,
                model=model,
                metric=label,
                group=group,
                paper=target,
                estimate=rep,
                difference=rep - target,
                digits=digits,
                match=round(rep, digits) == target,
            )
        )
v = pd.DataFrame(rows)
assert len(v) == 102
v.to_csv(root / "table_III_comparison.csv", index=False)
print(v.groupby(["case", "group"]).match.agg(["size", "sum"]))
print("Total", sum(v.match), "of", len(v))
print(v[v.match][["case", "model", "metric"]].to_string(index=False))
