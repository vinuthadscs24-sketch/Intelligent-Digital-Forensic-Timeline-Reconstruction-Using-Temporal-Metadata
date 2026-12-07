import unittest
from pathlib import Path
import pandas as pd

from evaluate import evaluate_predictions
from timestamp_validation import validate_timestamps
from temporal_analysis import detect_temporal_conflicts, estimate_cross_source_offsets


ROOT = Path(__file__).resolve().parent.parent


class TestTimestompAndCrossSource(unittest.TestCase):
    def test_evtx_timestomp_detection_and_evaluation(self):
        events_df = pd.read_csv(ROOT / "data" / "evtx_timestomp.csv")
        truth_df = pd.read_csv(ROOT / "data" / "evtx_timestomp_truth.csv")

        analyzed = detect_temporal_conflicts(validate_timestamps(events_df))
        by_id = analyzed.set_index("event_id")

        self.assertEqual(by_id.loc["EVTX-0001", "temporal_flag"], "No conflict detected")
        self.assertEqual(
            by_id.loc["EVTX-0002", "temporal_flag"],
            "Timestamp manipulation indicator",
        )
        self.assertIn("1182", by_id.loc["EVTX-0002", "temporal_reason"])

        summary = evaluate_predictions(events_df, truth_df)
        self.assertEqual(summary["precision"], 1.0)
        self.assertEqual(summary["recall"], 1.0)
        self.assertEqual(summary["exact_accuracy"], 1.0)

    def test_cross_source_constant_drift_not_flagged_but_outlier_is(self):
        events_df = pd.read_csv(ROOT / "data" / "cross_source_demo.csv")
        truth_df = pd.read_csv(ROOT / "data" / "cross_source_demo_truth.csv")

        validated = validate_timestamps(events_df)
        offsets = estimate_cross_source_offsets(validated)
        self.assertEqual(len(offsets), 1)
        self.assertEqual(offsets.loc[0, "source_a"], "Disk")
        self.assertEqual(offsets.loc[0, "source_b"], "EventLog")
        self.assertEqual(offsets.loc[0, "shared_entities"], 6)
        self.assertEqual(offsets.loc[0, "median_offset_seconds"], 120.0)
        self.assertEqual(offsets.loc[0, "outlier_entities"], 1)

        analyzed = detect_temporal_conflicts(validated)
        by_id = analyzed.set_index("event_id")

        # Constant 2-minute offset on 5 baseline files must NOT be flagged
        for eid in [f"CS-{i:03d}" for i in range(1, 11)]:
            self.assertEqual(by_id.loc[eid, "temporal_flag"], "No conflict detected")

        # Outlier file backdated by 3 years must be flagged on both sources
        self.assertEqual(by_id.loc["CS-011", "temporal_flag"], "Cross-source mismatch")
        self.assertEqual(by_id.loc["CS-012", "temporal_flag"], "Cross-source mismatch")

        summary = evaluate_predictions(events_df, truth_df)
        self.assertEqual(summary["precision"], 1.0)
        self.assertEqual(summary["recall"], 1.0)
        self.assertEqual(summary["exact_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
