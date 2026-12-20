import unittest

import numpy as np
import pandas as pd

from src.candidates import BASIC_TEXT, EXTRA, match_features
from src.compare import standardized
from src.ranking import ideal_dcg
from src.semantics import embed


class RankingTests(unittest.TestCase):
    def test_gain_cutoff(self):
        target = np.array([3, 0, 1, 3] + [1] * 11 + [0])
        groups = np.repeat([0, 1, 2], [4, 11, 1])
        expected = [3 + 3 / np.log2(3) + .5, sum(1 / np.log2(np.arange(2, 12))), 0]
        np.testing.assert_allclose(ideal_dcg(groups, target), expected)

    def test_blending_per_search(self):
        groups = pd.Series(["a", "b", "b", "a", "c"])
        pred = standardized([5, 1, 1, 6, 9], groups)
        np.testing.assert_allclose(pred, [-1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2), 0])

    def test_text_numbers_and_empty(self):
        rows = match_features("Колёса R16", ["Колеса R16", "Колеса R17", ""])
        df = pd.DataFrame(rows, columns=BASIC_TEXT + EXTRA)
        self.assertEqual(df.missing_numbers.tolist(), [0, 1, 1])
        self.assertAlmostEqual(df.tfidf_cos[0], 1)
        self.assertTrue(df.bm25[0] > df.bm25[1] > df.bm25[2])
        self.assertEqual(df.trigram_cos[2], 0)
        self.assertEqual(match_features("", [""])[0][2], False)

    def test_embedding_unknown_terms(self):
        dense, _, norms = embed(["колёса", "неизвестно", ""], {"колес": 0},
                                np.array([[1., 0.]]), np.array([2.]))
        np.testing.assert_allclose(norms, [2, 0, 0])
        np.testing.assert_allclose(dense, [[1, 0], [0, 0], [0, 0]])
