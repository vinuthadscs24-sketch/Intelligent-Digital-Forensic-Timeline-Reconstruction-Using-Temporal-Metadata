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

    def test_clock_anchor_segments_cross_source_offsets_into_regimes(self):
        rows = []
        for i in range(3):
            ts = pd.Timestamp("2026-10-25 09:00:00") + pd.Timedelta(minutes=i * 10)
            ent = f"C:/Case/pre_{i}.txt"
            rows.append(
                {
                    "event_id": f"PRE-D-{i}",
                    "source_type": "Disk",
                    "event_description": f"pre_{i}.txt created",
                    "timestamp_original": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "timezone": "+00:00",
                    "entity_key": ent,
                }
            )
            rows.append(
                {
                    "event_id": f"PRE-L-{i}",
                    "source_type": "EventLog",
                    "event_description": f"pre_{i}.txt created",
                    "timestamp_original": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "timezone": "+00:00",
                    "entity_key": ent,
                }
            )

        rows.append(
            {
                "event_id": "CLK-ANCHOR",
                "source_type": "EventLog",
                "event_description": "The system time was changed",
                "timestamp_original": "2026-10-25 10:00:00",
                "timezone": "+00:00",
                "entity_key": "HOST-1",
                "notes": "Event ID 4616",
            }
        )

        for i in range(3):
            ts_disk = pd.Timestamp("2026-10-25 10:10:00") + pd.Timedelta(minutes=i * 10)
            ts_log = ts_disk + pd.Timedelta(seconds=3600)
            ent = f"C:/Case/post_{i}.txt"
            rows.append(
                {
                    "event_id": f"POST-D-{i}",
                    "source_type": "Disk",
                    "event_description": f"post_{i}.txt created",
                    "timestamp_original": ts_disk.strftime("%Y-%m-%d %H:%M:%S"),
                    "timezone": "+00:00",
                    "entity_key": ent,
                }
            )
            rows.append(
                {
                    "event_id": f"POST-L-{i}",
                    "source_type": "EventLog",
                    "event_description": f"post_{i}.txt created",
                    "timestamp_original": ts_log.strftime("%Y-%m-%d %H:%M:%S"),
                    "timezone": "+00:00",
                    "entity_key": ent,
                }
            )

        rows.append(
            {
                "event_id": "POST-OUT-D",
                "source_type": "Disk",
                "event_description": "outlier.txt created",
                "timestamp_original": "2026-10-25 10:40:00",
                "timezone": "+00:00",
                "entity_key": "C:/Case/outlier.txt",
            }
        )
        rows.append(
            {
                "event_id": "POST-OUT-L",
                "source_type": "EventLog",
                "event_description": "outlier.txt created",
                "timestamp_original": "2026-10-25 13:03:20",
                "timezone": "+00:00",
                "entity_key": "C:/Case/outlier.txt",
            }
        )

        validated = validate_timestamps(pd.DataFrame(rows))
        offsets = estimate_cross_source_offsets(validated)
        self.assertIn("clock_regime", offsets.columns)
        self.assertEqual(offsets.loc[offsets["clock_regime"] == 0, "median_offset_seconds"].iloc[0], 0.0)
        self.assertEqual(offsets.loc[offsets["clock_regime"] == 1, "median_offset_seconds"].iloc[0], 3600.0)

        analyzed = detect_temporal_conflicts(validated).set_index("event_id")
        for i in range(3):
            self.assertEqual(analyzed.loc[f"PRE-D-{i}", "temporal_flag"], "No conflict detected")
            self.assertEqual(analyzed.loc[f"POST-D-{i}", "temporal_flag"], "No conflict detected")
        self.assertEqual(analyzed.loc["CLK-ANCHOR", "temporal_flag"], "Clock-change anchor")
        self.assertEqual(analyzed.loc["POST-OUT-D", "temporal_flag"], "Cross-source mismatch")
        self.assertEqual(analyzed.loc["POST-OUT-L", "temporal_flag"], "Cross-source mismatch")


if __name__ == "__main__":
    unittest.main()
