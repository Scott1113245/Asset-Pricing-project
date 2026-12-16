"""Checks from public portfolio returns, plus an optional author-factor regression."""

from pathlib import Path
import unittest
from zipfile import ZipFile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results/tables"
EXTRA = TAB / "diagnostics"
FIG = ROOT / "results/figures"
ZIP = ROOT / "original/demo/Data.zip"
MONTHS = [100 * y + m for y in range(1994, 2017) for m in range(1, 13)]


def monthly(path):
    frame = pd.read_csv(path, index_col="month", float_precision="round_trip")
    np.testing.assert_array_equal(frame.index, MONTHS)
    assert np.isfinite(frame.to_numpy()).all()
    return frame


def sr(returns):
    return returns.mean(axis=0) / returns.std(axis=0, ddof=1)


class DiagnosticChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(TAB / "prediction_benchmarks.csv")
        cls.y = monthly(TAB / "prediction_monthly.csv")

    def test_prediction_series(self):
        d = self.data
        self.assertEqual(len(d), 512)
        self.assertTrue(d.key.is_unique)
        self.assertEqual(set(d.key), set(self.y))
        self.assertTrue(d.variant.eq("full_grid").all())
        self.assertEqual(
            d.groupby(["rule", d.group.eq(0)]).size().to_dict(),
            {("fixed", False): 144, ("fixed", True): 184, ("direct", True): 184},
        )
        np.testing.assert_allclose(sr(self.y[d.key]), d.sr, rtol=0, atol=1e-9)
        for name in ["RF", "DL"]:
            for k, suffix in [(50, "-MV"), (10, "-LS")]:
                a = d[(d.group == 0) & (d.k == k) & (d.model == name + suffix)].set_index("rule")
                np.testing.assert_allclose(
                    self.y[a.loc["fixed", "key"]], self.y[a.loc["direct", "key"]], rtol=0, atol=1e-9
                )

    def test_figure_tables(self):
        data = self.data.query("rule=='fixed'")
        for name, key, tree_file, subset in [
            ("Figure9", "id", "cross_sections", data[data.group > 0].rename(columns={"group": "id"})),
            ("Figure15", "k", "ten_feature_grid", data[data.group == 0]),
        ]:
            fig = pd.read_csv(FIG / (name + ".csv"))
            tree = pd.read_csv(TAB / (tree_file + ".csv"))
            for metric, panel in fig.groupby("metric"):
                self.assertIn(metric, (["sr", "t_FF5"] if name == "Figure9" else ["sr"]))
                ref = pd.concat([tree, subset], ignore_index=True).set_index(["model", key])
                expected = ref.loc[panel.set_index(["model", key]).index, metric]
                np.testing.assert_allclose(panel.value, expected, atol=1e-9, rtol=0)
                self.assertEqual(set(panel[panel.model.isin(subset.model)].model), set(subset.model))

    @unittest.skipUnless(ZIP.exists(), "Requires original/demo/Data.zip")
    def test_ff5(self):
        with ZipFile(ZIP) as z:
            factors = pd.read_csv(z.open("factor/tradable_factors.csv"), index_col="Date")
        cols = ["Mkt-RF", "LME", "BEME", "OP", "Investment"]
        x = np.column_stack([np.ones(276), factors.loc[MONTHS, cols]])
        y = self.y[self.data.key].to_numpy(copy=True)
        y /= y.mean(axis=0)
        b = np.linalg.lstsq(x, y, rcond=None)[0]
        se = np.sqrt(((y - x @ b) ** 2).sum(0) / 270 * np.linalg.inv(x.T @ x)[0, 0])
        np.testing.assert_allclose(b[0] / se, self.data.t_FF5, rtol=0, atol=1e-8)


@unittest.skipUnless(
    (EXTRA / "size_results.csv").exists(), "Supplementary outputs absent in a clean baseline-only run"
)
class SensitivityChecks(unittest.TestCase):
    def test_size_screens(self):
        d = pd.read_csv(EXTRA / "size_results.csv")
        self.assertEqual(len(d), 60)
        self.assertEqual(d.case.nunique(), 15)
        keys = d.case + "_" + d.model
        np.testing.assert_allclose(sr(monthly(EXTRA / "size_returns.csv")[keys]), d.sr, atol=1e-9, rtol=0)
        table = pd.read_csv(EXTRA / "table_III_comparison.csv")
        self.assertEqual(len(table), 102)
        matches = [round(v.estimate, v.digits) == v.paper for v in table.itertuples()]
        self.assertEqual(sum(matches), 11)
        self.assertEqual(matches, table.match.tolist())
        results = d.set_index(["case", "model"])
        for row in table.itertuples():
            self.assertAlmostEqual(results.loc[(row.case, row.model), row.metric], row.estimate, places=9)
        for row in pd.read_csv(EXTRA / "large_R_final.csv").itertuples():
            fit = results.loc[("market100", row.model)]
            np.testing.assert_allclose(
                [row.sr, row.alpha, row.t],
                [fit.sr, fit["alpha_" + row.factors], fit["t_" + row.factors]],
                atol=1e-8,
                rtol=0,
            )
        a = pd.read_csv(EXTRA / "factor_attribution.csv")
        np.testing.assert_allclose(a.FF3_a_pct, a.OP_spanned_pct + a.INV_spanned_pct + a.FF5_a_pct, atol=1e-9)

    def test_rolling_and_matched_windows(self):
        d = pd.read_csv(EXTRA / "rolling_groups.csv")
        self.assertEqual(len(d), 216)
        months = monthly(EXTRA / "rolling_test.csv")
        for label in ["static", "rolling"]:
            np.testing.assert_allclose(sr(months[d.key + "_" + label]), d[label], atol=1e-9, rtol=0)
        w = pd.read_csv(EXTRA / "ap_window.csv")
        self.assertEqual(len(w), 144)
        np.testing.assert_allclose(
            sr(monthly(EXTRA / "ap_window_monthly.csv")[w.key]), w.sr, atol=1e-9, rtol=0
        )
        rank = pd.read_csv(EXTRA / "fig9_ranks.csv").query("variant=='full_grid'")
        for (n, t), count in {(10, 360): 36, (40, 360): 35, (10, 120): 35, (40, 120): 36}.items():
            r = rank[(rank.nodes == n) & (rank.window == t)]
            self.assertEqual(len(r), 36)
            self.assertEqual(
                int((r.AP > r[["V", "RF-LS", "RF-MV", "DL-LS", "DL-MV"]].max(axis=1)).sum()), count
            )

    def test_forecast_diagnostics(self):
        table = pd.read_csv(EXTRA / "ml_results.csv")
        self.assertEqual(len(table), 4704)
        self.assertTrue(table.key.is_unique)
        for row in pd.read_csv(EXTRA / "ml_fig15_summary.csv").itertuples():
            v = table[
                (table.group == 0)
                & (table.variant == row.variant)
                & (table.model == row.model)
                & (table.rule == row.rule)
            ]
            self.assertEqual(sorted(v.k), list(range(5, 51)))
            self.assertAlmostEqual(v.sr.mean(), row.mean_sr, places=10)
