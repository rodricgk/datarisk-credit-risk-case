import unittest
import pandas as pd
from solution import client_bootstrap


class BootstrapTests(unittest.TestCase):
    def test_single_class_draws_contribute_to_brier(self):
        frame = pd.DataFrame({"ID_CLIENTE": [1, 1, 2], "INADIMPLENTE": [0, 0, 1]})
        scores = pd.Series([0., 0., .5], index=[5, 6, 7])
        result = client_bootstrap(frame, scores, repeats=100, seed=42)
        self.assertLess(result["auc_repeats_valid"], 100)
        self.assertEqual(result["brier_repeats_valid"], 100)
        self.assertEqual(result["auc_95"], [1., 1.])
        self.assertEqual(result["brier_95"], [0., .25])
