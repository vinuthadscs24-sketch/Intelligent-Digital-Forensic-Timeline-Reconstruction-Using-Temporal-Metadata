import unittest
import pandas as pd

from evaluate import run_error_injection_benchmark
from temporal_analysis import (
    detect_temporal_conflicts,
    estimate_cross_source_offsets,
    generate_investigation_report,
)
from timestamp_validation import validate_timestamps


class TestAdvancedAndPerformance(unittest.TestCase):
    def test_modified_before_created_and_traceability_fields(self):
        df = pd.DataFrame(
            [
                {
                    "event_id": "E_CR",
                    "source_type": "File",
                    "event_description": "draft.docx created",
                    "timestamp_original": "2026-10-25 14:00:00",
                    "timezone": "+00:00",
                    "entity_key": "draft.docx",
                },
                {
                    "event_id": "E_MOD",
                    "source_type": "File",
                    "event_description": "draft.docx modified",
                    "timestamp_original": "2026-10-25 13:45:00",
                    "timezone": "+00:00",
                    "entity_key": "draft.docx",
                },
            ]
        )

        analyzed = detect_temporal_conflicts(validate_timestamps(df))

        self.assertEqual(analyzed.loc[0, "temporal_flag"], "Related ordering conflict")
        self.assertEqual(analyzed.loc[0, "confidence"], "Low")
        self.assertEqual(analyzed.loc[0, "rule_id"], "RULE_ORDER_RELATED_CREATION")

        self.assertEqual(analyzed.loc[1, "temporal_flag"], "Potential ordering conflict")
        self.assertEqual(analyzed.loc[1, "confidence"], "Medium")
        self.assertEqual(analyzed.loc[1, "rule_id"], "RULE_ORDER_MODIFY_BEFORE_CREATE")

    def test_investigation_report_includes_sha256_and_disclaimer(self):
        df = pd.DataFrame(
            [
                {
                    "event_id": "E1",
                    "source_type": "File",
                    "event_description": "a.txt created",
                    "timestamp_original": "2026-10-25 10:00:00",
                    "timezone": "+00:00",
                    "entity_key": "a.txt",
                },
                {
                    "event_id": "E2",
                    "source_type": "File",
                    "event_description": "a.txt accessed",
                    "timestamp_original": "2026-10-25 09:50:00",
                    "timezone": "+00:00",
                    "entity_key": "a.txt",
                },
            ]
        )
        analyzed = detect_temporal_conflicts(validate_timestamps(df))
        analyzed["requires_review"] = analyzed["temporal_flag"] != "No conflict detected"
        offsets_df = estimate_cross_source_offsets(analyzed)

        report = generate_investigation_report(
            analyzed,
            offsets_df=offsets_df,
            source_name="case.csv",
            sha256_hex="deadbeef1234",
        )
        self.assertIn("deadbeef1234", report)
        self.assertIn("case.csv", report)
        self.assertIn("E2", report)
        self.assertIn("do not establish tampering", report)

    def test_error_injection_benchmark_scores_perfect(self):
        summary = run_error_injection_benchmark(num_baseline_entities=25)
        self.assertEqual(summary["total_evaluated"], 60)
        self.assertEqual(summary["precision"], 1.0)
        self.assertEqual(summary["recall"], 1.0)
        self.assertEqual(summary["f1"], 1.0)
        self.assertEqual(summary["exact_accuracy"], 1.0)
        self.assertTrue(summary["mismatches"].empty)


if __name__ == "__main__":
    unittest.main()
