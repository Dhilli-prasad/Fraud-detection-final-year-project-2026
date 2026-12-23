"""Tests for the review-only leakage audit."""

import unittest

import pandas as pd

from src.data_exploration.leakage_audit import audit_dataframe


class LeakageAuditTests(unittest.TestCase):
    def test_suspected_fields_are_reported_without_removing_columns(self) -> None:
        frame = pd.DataFrame(
            {
                "claim_id": [1, 2],
                "investigation_outcome": ["open", "closed"],
                "RepNumber": [3, 4],
                "AddressChange-Claim": ["no change", "1 year"],
                "PoliceReportFiled": ["Yes", "No"],
                "fraud_label": [0, 1],
            }
        )

        report = audit_dataframe(frame, "fraud_label")

        fields = {finding["column"] for finding in report["suspected_leakage_features"]}
        self.assertIn("claim_id", fields)
        self.assertIn("investigation_outcome", fields)
        self.assertIn("RepNumber", fields)
        self.assertIn("PoliceReportFiled", fields)
        self.assertIn("AddressChange-Claim", fields)
        self.assertEqual(report["confirmed_leakage"], [])
        self.assertFalse(report["feature_removal_performed"])
        self.assertEqual(len(frame.columns), 6)


if __name__ == "__main__":
    unittest.main()
