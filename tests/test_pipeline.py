import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate import main as verify
from forecast import run
from prepare import main as verify_features
from inference import main as verify_inference


class ForecastTests(unittest.TestCase):
    def test_archived_metrics(self):
        verify()

    def test_feature_reconstruction(self):
        verify_features()

    def test_inference(self):
        verify_inference()

    def test_linear_forecasts(self):
        result = run(3, pd.date_range("1999-12-01", periods=3, freq="MS"), False)
        self.assertEqual(len(result), 24)
        self.assertTrue((result.train_label_end <= result.origin).all())
        self.assertFalse(result.forecast.isna().any())


if __name__ == "__main__":
    unittest.main()
