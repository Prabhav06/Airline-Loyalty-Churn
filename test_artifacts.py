import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from artifacts import FILES, REQUIRED, load_bundle, signature


class DashboardInputs(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "outputs").mkdir()
        self.frame = pd.DataFrame([{k: 1 for k in REQUIRED}])
        self.frame.to_csv(self.root / FILES[0])
        pd.DataFrame({"score": [0.8]}).to_csv(self.root / FILES[1])
        report = {"forest": {"scenarios": []}, "xgboost": {}, "xgb_mean_absolute_shap_log_odds": {}}
        (self.root / FILES[2]).write_text(json.dumps(report))

    def read(self):
        return load_bundle(self.root, signature(self.root))

    def test_valid(self):
        self.assertEqual(self.read()[1].columns.tolist(), ["importance"])

    def test_missing_column(self):
        self.frame.drop(columns=["CLV"]).to_csv(self.root / FILES[0])
        with self.assertRaisesRegex(ValueError, "CLV"):
            self.read()

    def test_range(self):
        self.frame.assign(churn_prob=2).to_csv(self.root / FILES[0])
        with self.assertRaisesRegex(ValueError, "score"):
            self.read()

    def test_duplicate_member(self):
        pd.concat([self.frame] * 2).to_csv(self.root / FILES[0])
        with self.assertRaisesRegex(ValueError, "member"):
            self.read()

    def test_stale_snapshot(self):
        old = signature(self.root)
        with (self.root / FILES[2]).open("a") as file:
            file.write(" ")
        with self.assertRaisesRegex(ValueError, "changed"):
            load_bundle(self.root, old)
