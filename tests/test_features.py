import unittest

import duckdb
import numpy as np
import pandas as pd

from src.features import add_group_features, text_query


class FeatureTests(unittest.TestCase):
    def test_tokens_numbers_and_nulls(self):
        with duckdb.connect() as con:
            con.execute("""
                create table ads as
                select * from (values
                    (3, 1, 'Колёса R16', 'колеса R15'),
                    (3, 2, null, 'диски'),
                    (4, 3, 'пример', 'пример')
                ) t(day, id, query, title)
            """)
            df = con.execute(text_query("id"), [3]).df().set_index("id")
        self.assertEqual(len(df), 2)
        self.assertAlmostEqual(df.at[1, "coverage"], 2 / 3)
        self.assertEqual(df.at[1, "missing_numbers"], 1)
        self.assertTrue(np.isnan(df.at[2, "coverage"]))

    def test_groups_and_zero_price(self):
        df = pd.DataFrame(dict(search_id=["x", "y", "x"], pctr=[0.1, 0.9, 0.3],
                               price=[0, 0, 10], item_age_days=[10., 20., 30.],
                               price_vs_user_logcat_median_7d=[np.nan, np.nan, -2]))
        add_group_features(df)
        np.testing.assert_allclose(df.pctr_gap, [0.2, 0, 0])
        np.testing.assert_allclose(df.price_log_gap, [-np.log1p(5), 0, np.log1p(10)-np.log1p(5)])
        self.assertEqual(df.pctr_std.iloc[1], 0)
