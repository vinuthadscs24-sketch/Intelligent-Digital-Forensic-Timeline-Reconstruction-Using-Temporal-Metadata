import unittest

import pandas as pd

from api import AnalyzeRequest, analyze_events
from nlp_analysis import canonicalize_description, classify_event_descriptions
from temporal_analysis import detect_temporal_conflicts
from timestamp_validation import validate_timestamps


class TestNlpAndApi(unittest.TestCase):
    def test_nlp_classifier_catches_unseen_access_and_modify_phrasings(self):
        preds, confs = classify_event_descriptions(
            [
                "Report.docx opened for reading",
                "Config.ini overwritten and saved",
                "User login succeeded",
            ]
        )
        self.assertEqual(preds, ["access", "modify", "other"])
        self.assertTrue(all(c >= 0.6 for c in confs))

        df = pd.DataFrame(
            [
                {
                    "event_id": "N1",
                    "source_type": "File",
                    "event_description": "Report.docx generated and stored on volume",
                    "timestamp_original": "2026-11-05 10:00:00",
                    "timezone": "+00:00",
                    "entity_key": "Report.docx",
                },
                {
                    "event_id": "N2",
                    "source_type": "File",
                    "event_description": "Report.docx opened for reading",
                    "timestamp_original": "2026-11-05 09:50:00",
                    "timezone": "+00:00",
                    "entity_key": "Report.docx",
                },
                {
                    "event_id": "N3",
                    "source_type": "File",
                    "event_description": "Config.ini created",
                    "timestamp_original": "2026-11-05 11:00:00",
                    "timezone": "+00:00",
                    "entity_key": "Config.ini",
                },
                {
                    "event_id": "N4",
                    "source_type": "File",
                    "event_description": "Config.ini overwritten and saved",
                    "timestamp_original": "2026-11-05 10:55:00",
                    "timezone": "+00:00",
                    "entity_key": "Config.ini",
                },
            ]
        )
        analyzed = detect_temporal_conflicts(validate_timestamps(df))
        by_id = analyzed.set_index("event_id")

        self.assertEqual(by_id.loc["N2", "temporal_flag"], "Potential ordering conflict")
        self.assertEqual(by_id.loc["N2", "rule_id"], "RULE_ORDER_ACCESS_BEFORE_CREATE_NLP")
        self.assertEqual(by_id.loc["N1", "temporal_flag"], "Related ordering conflict")

        self.assertEqual(by_id.loc["N4", "temporal_flag"], "Potential ordering conflict")
        self.assertEqual(by_id.loc["N4", "rule_id"], "RULE_ORDER_MODIFY_BEFORE_CREATE_NLP")

        api_res = analyze_events(AnalyzeRequest(events=df.to_dict(orient="records")))
        api_by_id = {row["event_id"]: row for row in api_res["events"]}
        self.assertEqual(api_by_id["N2"]["rule_id"], "RULE_ORDER_ACCESS_BEFORE_CREATE_NLP")
        self.assertIn("RULE_ORDER_ACCESS_BEFORE_CREATE_NLP", api_by_id["N2"]["triggered_rules"])
        self.assertEqual(api_by_id["N2"]["nlp_predicted_action"], "access")

    def test_semantic_near_duplicate_detection_with_volatile_tokens(self):
        self.assertEqual(
            canonicalize_description("Chrome visited portal.test pid=412 tab=1"),
            "chrome visited portal.test <NUM> <NUM>",
        )
        df = pd.DataFrame(
            [
                {
                    "event_id": "S1",
                    "source_type": "Browser",
                    "event_description": "Chrome visited portal.test pid=412 tab=1",
                    "timestamp_original": "2026-11-05 12:00:00",
                    "timezone": "+00:00",
                    "entity_key": "portal.test",
                },
                {
                    "event_id": "S2",
                    "source_type": "Browser",
                    "event_description": "Chrome visited portal.test pid=988 tab=2",
                    "timestamp_original": "2026-11-05 12:00:02",
                    "timezone": "+00:00",
                    "entity_key": "portal.test",
                },
            ]
        )
        analyzed = detect_temporal_conflicts(validate_timestamps(df))
        self.assertEqual(
            analyzed["temporal_flag"].tolist(),
            ["Near-duplicate candidate", "Near-duplicate candidate"],
        )
        self.assertEqual(
            analyzed["rule_id"].tolist(),
            ["RULE_NLP_SEMANTIC_NEAR_DUPLICATE", "RULE_NLP_SEMANTIC_NEAR_DUPLICATE"],
        )


if __name__ == "__main__":
    unittest.main()
