import unittest
from pathlib import Path
import pandas as pd

from session_analysis import (
    cluster_temporal_sessions,
    compute_cross_source_mad_scores,
    compute_risk_scores,
    detect_session_sequences,
)
from temporal_analysis import detect_temporal_conflicts
from timestamp_validation import validate_timestamps
from visualizations import (
    build_activity_heatmap,
    build_before_after_comparison,
    build_provenance_graph,
)


SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_events.csv"
CROSS_CSV = Path(__file__).resolve().parent.parent / "data" / "cross_source_demo.csv"


class TestSessionAndRisk(unittest.TestCase):
    def test_temporal_sessionization_and_burst_detection(self):
        rows = []
        base = pd.Timestamp("2026-10-25 09:00:00")
        # 12 events in 2 seconds -> high-density burst (6 ev/s)
        for i in range(12):
            ts = base + pd.Timedelta(milliseconds=i * 150)
            rows.append(
                {
                    "event_id": f"B-{i:02d}",
                    "source_type": "File",
                    "event_description": f"doc_{i}.txt modified",
                    "timestamp_original": ts.strftime("%Y-%m-%d %H:%M:%S.%f"),
                    "timezone": "+00:00",
                    "entity_key": f"doc_{i}.txt",
                }
            )
        # 1 isolated event 10 minutes later -> separate session
        rows.append(
            {
                "event_id": "ISO-1",
                "source_type": "System",
                "event_description": "User logout",
                "timestamp_original": "2026-10-25 09:10:00",
                "timezone": "+00:00",
                "entity_key": "user-01",
            }
        )
        df = detect_temporal_conflicts(validate_timestamps(pd.DataFrame(rows)))
        annotated, sessions = cluster_temporal_sessions(
            df, gap_seconds=60.0, burst_min_events=10, burst_rate_threshold=2.0
        )

        self.assertEqual(len(sessions), 2)
        self.assertTrue(bool(sessions.loc[0, "is_burst"]))
        self.assertEqual(sessions.loc[0, "event_count"], 12)
        self.assertFalse(bool(sessions.loc[1, "is_burst"]))
        self.assertTrue(bool(annotated.loc[0, "is_burst_session"]))
        self.assertFalse(bool(annotated.loc[12, "is_burst_session"]))

    def test_mad_scores_and_composite_entity_risk_leaderboard(self):
        df = pd.read_csv(CROSS_CSV)
        analyzed = detect_temporal_conflicts(validate_timestamps(df))
        analyzed["requires_review"] = analyzed["temporal_flag"] != "No conflict detected"

        mad_df = compute_cross_source_mad_scores(analyzed)
        self.assertEqual(len(mad_df), 6)
        outliers = mad_df[mad_df["mad_outlier"]]
        self.assertEqual(outliers["entity_key"].tolist(), ["C:/Evidence/payload.exe"])

        scored, entity_risk = compute_risk_scores(analyzed, mad_df=mad_df)
        self.assertIn("risk_score", scored.columns)
        self.assertEqual(entity_risk.loc[0, "entity_key"], "C:/Evidence/payload.exe")
        self.assertGreaterEqual(entity_risk.loc[0, "max_risk_score"], 65)
        self.assertIn(entity_risk.loc[0, "risk_level"], {"High", "Critical"})

    def test_session_sequence_detects_post_clock_change_activity(self):
        df = pd.DataFrame(
            [
                {
                    "event_id": "4616",
                    "source_type": "EventLog",
                    "event_description": "The system time was changed",
                    "timestamp_original": "2026-10-25 10:00:00",
                    "timezone": "+00:00",
                    "entity_key": "HOST-1",
                },
                {
                    "event_id": "F-1",
                    "source_type": "File",
                    "event_description": "implant.ps1 created",
                    "timestamp_original": "2026-10-25 10:03:00",
                    "timezone": "+00:00",
                    "entity_key": "C:/Temp/implant.ps1",
                },
            ]
        )
        analyzed = detect_temporal_conflicts(validate_timestamps(df))
        seqs = detect_session_sequences(analyzed, window_minutes=30.0)
        self.assertEqual(len(seqs), 1)
        self.assertEqual(seqs.loc[0, "anchor_event_id"], "4616")
        self.assertEqual(seqs.loc[0, "related_event_count"], 1)

    def test_provenance_graph_and_before_after_figures(self):
        df = pd.read_csv(SAMPLE_CSV)
        analyzed = detect_temporal_conflicts(validate_timestamps(df))
        analyzed["requires_review"] = (analyzed["timestamp_status"] != "OK") | (
            analyzed["temporal_flag"] != "No conflict detected"
        )
        analyzed["review_category"] = analyzed["temporal_flag"]
        scored, _ = compute_risk_scores(analyzed)

        prov_fig = build_provenance_graph(scored)
        self.assertIsNotNone(prov_fig)
        self.assertGreaterEqual(len(prov_fig.data), 3)

        cmp_fig = build_before_after_comparison(scored)
        self.assertIsNotNone(cmp_fig)
        # E010 (+00:00 at 03:32 -> 09:02 IST) shifts rank vs raw local 03:32!
        self.assertIn("shifted position", cmp_fig.layout.title.text)

        heat_fig = build_activity_heatmap(scored)
        self.assertIsNotNone(heat_fig)
        self.assertEqual(heat_fig.data[0].type, "heatmap")


if __name__ == "__main__":
    unittest.main()
