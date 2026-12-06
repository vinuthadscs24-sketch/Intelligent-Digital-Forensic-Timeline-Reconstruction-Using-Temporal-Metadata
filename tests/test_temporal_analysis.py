import unittest
from pathlib import Path
import pandas as pd

from timestamp_validation import validate_timestamps
from temporal_analysis import detect_temporal_conflicts, filter_events


SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_events.csv"


class TestTemporalAnalysis(unittest.TestCase):
    def test_creation_access_ordering_conflict_and_related_event(self):
        df = pd.DataFrame(
            [
                {
                    "event_id": "E_CREATE",
                    "source_type": "File",
                    "event_description": "CaseFile.docx created",
                    "timestamp_original": "2026-10-25 10:00:00",
                    "timezone": "+05:30",
                    "entity_key": "CaseFile.docx",
                },
                {
                    "event_id": "E_ACCESS",
                    "source_type": "File",
                    "event_description": "CaseFile.docx accessed",
                    "timestamp_original": "2026-10-25 09:55:00",
                    "timezone": "+05:30",
                    "entity_key": "CaseFile.docx",
                },
            ]
        )

        validated = validate_timestamps(df)
        analyzed = detect_temporal_conflicts(validated)

        self.assertEqual(
            analyzed.loc[0, "temporal_flag"],
            "Related ordering conflict",
        )
        self.assertEqual(
            analyzed.loc[1, "temporal_flag"],
            "Potential ordering conflict",
        )

    def test_blank_entity_keys_are_not_grouped_together(self):
        df = pd.DataFrame(
            [
                {
                    "event_id": "E1",
                    "source_type": "File",
                    "event_description": "FileA created",
                    "timestamp_original": "2026-10-25 10:00:00",
                    "timezone": "+05:30",
                    "entity_key": "",
                },
                {
                    "event_id": "E2",
                    "source_type": "File",
                    "event_description": "FileB accessed",
                    "timestamp_original": "2026-10-25 09:00:00",
                    "timezone": "+05:30",
                    "entity_key": "   ",
                },
            ]
        )

        validated = validate_timestamps(df)
        analyzed = detect_temporal_conflicts(validated)

        self.assertEqual(
            analyzed["temporal_flag"].tolist(),
            ["No conflict detected", "No conflict detected"],
        )

    def test_duplicate_candidates_with_and_without_entity_key(self):
        with_entity = pd.DataFrame(
            [
                {
                    "event_id": "E1",
                    "source_type": "Browser",
                    "event_description": "Visited example.test",
                    "timestamp_original": "2026-10-25 09:08:00",
                    "timezone": "+05:30",
                    "entity_key": "example.test",
                },
                {
                    "event_id": "E2",
                    "source_type": "Browser",
                    "event_description": "Visited example.test",
                    "timestamp_original": "2026-10-25 09:08:00",
                    "timezone": "+05:30",
                    "entity_key": "example.test",
                },
            ]
        )
        analyzed_with = detect_temporal_conflicts(validate_timestamps(with_entity))
        self.assertEqual(
            analyzed_with["temporal_flag"].tolist(),
            ["Duplicate candidate", "Duplicate candidate"],
        )

        without_entity = with_entity.drop(columns=["entity_key"])
        analyzed_without = detect_temporal_conflicts(validate_timestamps(without_entity))
        self.assertEqual(
            analyzed_without["temporal_flag"].tolist(),
            ["Duplicate candidate", "Duplicate candidate"],
        )

    def test_empty_dataset(self):
        df = pd.DataFrame(
            columns=[
                "event_id",
                "source_type",
                "event_description",
                "timestamp_original",
                "timezone",
            ]
        )
        analyzed = detect_temporal_conflicts(validate_timestamps(df))
        self.assertTrue(analyzed.empty)
        self.assertIn("temporal_flag", analyzed.columns)
        self.assertIn("temporal_reason", analyzed.columns)

    def test_sample_events_pipeline(self):
        df = pd.read_csv(SAMPLE_CSV)
        analyzed = detect_temporal_conflicts(validate_timestamps(df))
        by_id = analyzed.set_index("event_id")

        self.assertEqual(by_id.loc["E012", "timestamp_status"], "Invalid timestamp")
        self.assertEqual(by_id.loc["E013", "timestamp_status"], "Missing timestamp")
        self.assertEqual(by_id.loc["E014", "timestamp_status"], "Timezone unknown")

        self.assertEqual(
            by_id.loc["E016", "temporal_flag"],
            "Potential ordering conflict",
        )
        self.assertEqual(
            by_id.loc["E015", "temporal_flag"],
            "Related ordering conflict",
        )
        self.assertEqual(by_id.loc["E005", "temporal_flag"], "Duplicate candidate")
        self.assertEqual(by_id.loc["E019", "temporal_flag"], "Duplicate candidate")

        # Unusual hours alone must not be flagged
        self.assertEqual(by_id.loc["E017", "temporal_flag"], "No conflict detected")
        self.assertEqual(by_id.loc["E018", "temporal_flag"], "No conflict detected")

    def test_filter_events_by_text_categories_entity_and_date(self):
        df = pd.read_csv(SAMPLE_CSV)
        analyzed = detect_temporal_conflicts(validate_timestamps(df))
        analyzed["review_category"] = "Normal — parsed, not verified"
        analyzed.loc[
            analyzed["timestamp_status"] != "OK", "review_category"
        ] = "Timestamp issue"
        analyzed.loc[
            analyzed["temporal_flag"] == "Potential ordering conflict",
            "review_category",
        ] = "Ordering conflict"

        # Default (no filters) keeps all rows including invalid/missing timestamps
        all_rows = filter_events(analyzed)
        self.assertEqual(len(all_rows), len(analyzed))

        # Search by event ID
        by_id = filter_events(analyzed, event_id_query="e016")
        self.assertEqual(by_id["event_id"].tolist(), ["E016"])

        # Search by description (case-insensitive, literal substring)
        by_desc = filter_events(analyzed, description_query="CaseFile.docx")
        self.assertEqual(by_desc["event_id"].tolist(), ["E015", "E016"])

        # Filter by source_type + review_category
        by_src_cat = filter_events(
            analyzed,
            source_types=["File"],
            review_categories=["Ordering conflict"],
        )
        self.assertEqual(by_src_cat["event_id"].tolist(), ["E016"])

        # Filter by entity_key
        by_entity = filter_events(analyzed, entity_keys=["user-02"])
        self.assertEqual(by_entity["event_id"].tolist(), ["E017", "E018"])

        # Filter by UTC date range excludes NaT timestamps (E012, E013, E014)
        by_date = filter_events(
            analyzed,
            start_date="2026-10-24",
            end_date="2026-10-25",
        )
        self.assertNotIn("E012", by_date["event_id"].tolist())
        self.assertNotIn("E013", by_date["event_id"].tolist())
        self.assertNotIn("E014", by_date["event_id"].tolist())
        self.assertEqual(len(by_date), 17)

        # Out-of-range date returns empty DataFrame cleanly
        empty_result = filter_events(
            analyzed,
            start_date="2026-10-26",
            end_date="2026-10-27",
        )
        self.assertTrue(empty_result.empty)


if __name__ == "__main__":
    unittest.main()
