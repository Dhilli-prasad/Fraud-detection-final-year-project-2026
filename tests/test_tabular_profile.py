"""Tests for safe, configurable tabular dataset inspection."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data_exploration.tabular_profile import build_profile, load_csv


class TabularProfileTests(unittest.TestCase):
    def test_loads_csv_and_uses_the_supplied_target_name(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = Path(temporary_directory) / "claims.csv"
            pd.DataFrame({"amount": [10, 20], "label": ["N", "Y"]}).to_csv(
                csv_path, index=False
            )

            frame = load_csv(csv_path, "label")

        self.assertEqual(frame.shape, (2, 2))
        report = build_profile(frame, "label")
        self.assertEqual(report["target"]["class_counts"], {"N": 1, "Y": 1})
        self.assertEqual(report["target"]["class_imbalance_ratio_max_to_min"], 1.0)

    def test_missing_csv_raises_file_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_path = Path(temporary_directory) / "missing.csv"
            with self.assertRaises(FileNotFoundError):
                load_csv(missing_path, "label")

    def test_missing_target_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = Path(temporary_directory) / "claims.csv"
            pd.DataFrame({"amount": [10]}).to_csv(csv_path, index=False)
            with self.assertRaisesRegex(ValueError, "(?i)target column"):
                load_csv(csv_path, "label")


if __name__ == "__main__":
    unittest.main()
