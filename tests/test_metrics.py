import unittest

import numpy as np
import pandas as pd

from src.metrics import NDCG10


class MetricTests(unittest.TestCase):
    def test_ties_linear_gain_and_macro_average(self):
        # При равенстве '10' идёт раньше '2'. Группа c не входит в среднее.
        df = pd.DataFrame({"search_id": list("abcaa"), "item_id": ["2", "1", "3", "10", "9"],
                           "target": [3, 1, 0, 1, 0]}, index=[3, 9, 8, 5, 1])
        metric = NDCG10(df)
        discount = 1 / np.log2(3)
        expected = ((1 + 3 * discount) / (3 + discount) + 1) / 2
        self.assertAlmostEqual(metric(np.zeros(5)), expected)
        self.assertEqual(metric(df.target), 1)
        with self.assertRaises(ValueError):
            metric([0, 0, np.nan, 0, 0])

    def test_cutoff(self):
        df = pd.DataFrame({"search_id": ["a"] * 11, "item_id": range(11),
                           "target": [0] * 10 + [1]})
        metric = NDCG10(df)
        self.assertEqual(metric(-np.arange(11)), 0)
        self.assertAlmostEqual(metric([1] * 9 + [0, 0.5]), 1 / np.log2(11))
