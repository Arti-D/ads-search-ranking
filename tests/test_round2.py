import unittest

import numpy as np
import pandas as pd

from src.signals import TEXT, text_features
from src.submit_round2 import combine


class ExtraFeaturesTests(unittest.TestCase):
    def features(self, query, titles, prices, ages):
        rows = text_features(query, titles, np.array(prices), np.array(ages))
        return pd.DataFrame(rows, columns=TEXT)

    def test_brand_and_number(self):
        df = self.features("айфон 15", ["iPhone 15", "iphone 14"], [100, 100], [10., 11.])
        self.assertEqual(df.compact_hit.tolist(), [True, False])
        self.assertEqual(df.number_fraction.tolist(), [1., 0.])
        self.assertEqual(df.weakest_word.iloc[1], 0.)

    def test_single_candidate(self):
        df = self.features("", [""], [0], [1.])
        self.assertTrue(np.isnan(df.age_gap_sec.iloc[0]))
        self.assertTrue(np.isnan(df.similar_price_gap.iloc[0]))
        self.assertFalse(df.compact_hit.iloc[0])
        self.assertEqual(df.same_title.iloc[0], 1)

    def test_neighbors_exclude_self(self):
        df = self.features("шкаф", ["Шкаф", "шкаф", "шкафчик"], [0, 9, 50], [1., 1., 5.])
        self.assertEqual(df.age_neighbors.tolist(), [1, 1, 0])
        self.assertAlmostEqual(df.peer_price.iloc[0], -np.log(10))
        self.assertAlmostEqual(df.peer_price.iloc[1], np.log(10))
        self.assertTrue(np.isnan(df.peer_price.iloc[2]))

    def test_blending_aligns_keys(self):
        old = pd.DataFrame({"search_id": ["a", "a"], "item_id": ["1", "2"], "score": [2., 4.]})
        new = pd.DataFrame({"search_id": ["a", "a"], "item_id": ["2", "1"], "new": [-4., 1.]})
        result = combine(new, old).set_index("item_id")
        self.assertEqual(result.at["1", "score"], 1.5)
        self.assertEqual(result.at["2", "score"], 0.)
        with self.assertRaises(ValueError):
            combine(new.iloc[:1], old)
