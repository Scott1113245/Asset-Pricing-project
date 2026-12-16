"""Publication-precision comparisons and coverage of the experiment graph."""
import json
from pathlib import Path
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class PublicationChecks(unittest.TestCase):
    def test_published_precision_by_metric(self):
        table = pd.read_csv(ROOT/'results/tables/TableI.csv').dropna(subset=['paper_value'])
        for metric, digits, total, matches in [('sr_monthly', 2, 4, 4), ('alpha', 2, 16, 16),
                                              ('t_alpha', 2, 16, 2), ('xs_r2_adj', 0, 15, 15)]:
            rows = table[table.metric == metric]
            self.assertEqual(len(rows), total)
            self.assertEqual((rows.paper_value.round(digits) == rows.author_refit_value.round(digits)).sum(), matches)

    def test_comparison_curves(self):
        folder = ROOT/'results/figures'
        prediction = {'RF-LS', 'RF-MV', 'DL-LS', 'DL-MV'}
        for figure, expected in [('Figure9', {'AP10', 'V10'}),
                                 ('Figure15', {'public10', 'tree40', 'vtree10', 'vtree40'})]:
            rows = pd.read_csv(folder/f'{figure}.csv')
            self.assertEqual(len(rows), 432 if figure=='Figure9' else 368)
            key = 'id' if figure=='Figure9' else 'k'
            domain = set(range(1,37) if key=='id' else range(5,51))
            self.assertFalse(rows.duplicated(['panel','model',key]).any())
            self.assertTrue(rows.value.notna().all())
            for _, panel in rows.groupby('panel'):
                self.assertEqual(set(panel.model), expected | prediction)
                for _, group in panel.groupby('model'):
                    self.assertEqual(set(group[key]), domain)
        self.assertEqual(len(list(folder.glob('*.png'))), 18)
        self.assertFalse(list(folder.glob('*.pdf')))

    def test_stage_products_have_one_owner(self):
        graph = json.loads((ROOT/'experiments/workflow.json').read_text())
        products = [p for node in graph.values() for p in node['products']]
        self.assertEqual(len(products), len(set(products)))
        for node in graph.values():
            self.assertTrue(set(node['needs']).issubset(graph))
            for cmd in node['commands']:
                for arg in cmd:
                    if arg.startswith('src/'):
                        self.assertTrue((ROOT/arg).is_file(), arg)
