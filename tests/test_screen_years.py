import unittest

import numpy as np
import pandas as pd

from src.diagnostics.screen_years import FACTORS, TABLES, evaluate


class ScreenYearsTest(unittest.TestCase):
    def test_published_outputs(self):
        data = pd.read_csv(TABLES / "screen_years.csv")
        ref = pd.read_csv(TABLES / "screen_counterfactual.csv")
        keys = ["model", "universe", "weights"]
        self.assertEqual(len(data), 16 * 24)
        for _, block in data.groupby(keys):
            self.assertEqual(sorted(block.omit_year), [0, *range(1994, 2017)])
        for year, block in data.groupby("omit_year"):
            self.assertTrue((block.months == (264 if year else 276)).all())
            for col in ["alpha_pct", "t_raw"]:
                actual = block.set_index(keys)[col].sort_index()
                expected = ref.set_index(keys)[col].sort_index()
                self.assertTrue(actual.index.equals(expected.index))
                self.assertTrue(np.isfinite(actual).all())
                if not year:
                    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)

    def test_omitted_year_cannot_affect_estimate(self):
        rng = np.random.default_rng(42)
        idx = pd.Index([100*y+m for y in range(1994, 2017) for m in range(1, 13)])
        f = pd.DataFrame(rng.normal(size=(276, 5)), index=idx, columns=FACTORS)
        y = pd.DataFrame({"AP10_full_full": rng.normal(size=276)}, index=idx)
        before = evaluate(y, f).set_index("omit_year")
        y.loc[200801:200812] += 10
        after = evaluate(y, f.iloc[::-1]).set_index("omit_year")
        self.assertEqual(before.loc[2008, "t_raw"], after.loc[2008, "t_raw"])
        self.assertNotEqual(before.loc[0, "t_raw"], after.loc[0, "t_raw"])
        with self.assertRaises(ValueError):
            evaluate(y.iloc[1:], f)
