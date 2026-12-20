import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import duckdb
import numpy as np
from scipy import sparse

from src.distill import ridge, weighted
from src.history import build_prior
from src.relevance import neighbor_features


class FinalFeaturesTests(unittest.TestCase):
    def test_ridge_matches_direct_solution(self):
        matrix = sparse.csr_matrix([[1., 0.], [1., 1.], [0., 1.]])
        x = weighted(matrix, np.array([1., 2.]))
        y = np.array([[1., 2.], [3., 1.], [5., 1.]])
        expected = np.linalg.solve((x.T @ x).toarray() + 2 * np.eye(2), x.T @ y)
        np.testing.assert_allclose(ridge(x, y), expected, atol=1e-6)

    def test_neighbors_exclude_self(self):
        vec = np.eye(3, dtype="f")
        stats = neighbor_features(vec, np.zeros(3), np.ones(3), np.array([1, 0, 0]), np.zeros(3))
        np.testing.assert_allclose(stats[:, 0], np.zeros(3))
        self.assertTrue(np.isnan(stats[0, 2]))
        self.assertEqual(stats[1, 2], 0.)

    def test_prior_is_strictly_earlier_and_same_item_and_day(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with duckdb.connect() as con:
                ads = con.sql("""
                    select * from (values
                    ('a','x',1,5.0000,0.2,100), ('b','x',1,5.0000,0.4,120),
                    ('c','x',1,5.0001,0.8,130), ('d','x',1,6.0000,0.3,200),
                    ('e','x',0,1.0000,0.5,50), ('f','y',1,2.0000,0.1,10)
                    ) x(search_id,item_id,day,item_age_days,pctr,price)
                """)
                ads.write_parquet(str(root / "train.parquet"))
                ads.filter("day=1").project("search_id,item_id,pctr").write_parquet(str(root / "keys.parquet"))
            with patch("src.history.CACHE", root), patch("src.history.DIR", root), \
                    patch("src.history.build", return_value=root / "keys.parquet"):
                build_prior("train", 1)
            rows = duckdb.read_parquet(str(root / "prior_train_1.parquet")).df().set_index("search_id")
            self.assertEqual(rows.prior_views.to_dict(), {"a": 0, "b": 0, "c": 0, "d": 3, "f": 0})
            self.assertAlmostEqual(rows.loc["d", "prior_pctr"], 1.4 / 3)
