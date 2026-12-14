import json
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch
import pandas as pd

from llm_summary import (
    build_llm_context,
    generate_verified_brief,
    verify_llm_summary,
)
from temporal_analysis import detect_temporal_conflicts, estimate_cross_source_offsets
from timestamp_validation import validate_timestamps


SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_events.csv"


def _load_analyzed_sample():
    df = pd.read_csv(SAMPLE_CSV)
    analyzed = detect_temporal_conflicts(validate_timestamps(df))
    analyzed["review_category"] = "Normal — parsed, not verified"
    analyzed.loc[analyzed["timestamp_status"] != "OK", "review_category"] = "Timestamp issue"
    analyzed.loc[
        analyzed["temporal_flag"] == "Potential ordering conflict",
        "review_category",
    ] = "Ordering conflict"
    analyzed.loc[
        analyzed["temporal_flag"] == "Related ordering conflict",
        "review_category",
    ] = "Related event — review"
    analyzed.loc[
        analyzed["temporal_flag"] == "Duplicate candidate",
        "review_category",
    ] = "Duplicate candidate"
    analyzed["requires_review"] = (analyzed["timestamp_status"] != "OK") | (
        analyzed["temporal_flag"] != "No conflict detected"
    )
    return analyzed


class TestLlmSummary(unittest.TestCase):
    def test_context_excludes_unflagged_events_and_offline_brief_verifies(self):
        analyzed = _load_analyzed_sample()
        offsets = estimate_cross_source_offsets(analyzed)

        ctx = build_llm_context(analyzed, offsets_df=offsets)
        self.assertEqual(ctx["summary"]["total_events"], 20)
        self.assertEqual(ctx["summary"]["events_requiring_review"], 7)

        flagged_ids = {item["event_id"] for item in ctx["flagged_events"]}
        self.assertEqual(
            flagged_ids,
            {"E005", "E012", "E013", "E014", "E015", "E016", "E019"},
        )

        brief = generate_verified_brief(analyzed, offsets_df=offsets, provider="deterministic")
        self.assertEqual(brief["provider_used"], "deterministic")
        self.assertTrue(brief["verification"]["passed"])
        self.assertEqual(
            set(brief["verification"]["verified_flagged_ids"]),
            flagged_ids,
        )

    def test_verifier_catches_fabricated_ids_and_overconfident_claims(self):
        analyzed = _load_analyzed_sample()

        bad_summary = (
            "Event E016 and fabricated event E999 show that E001 proves tampering."
        )
        ver = verify_llm_summary(bad_summary, analyzed)

        self.assertFalse(ver["passed"])
        self.assertIn("E016", ver["verified_flagged_ids"])
        self.assertIn("E001", ver["cited_normal_ids"])
        self.assertIn("E999", ver["unknown_ids"])
        self.assertIn("proves tampering", ver["unsupported_claims"])

    def test_missing_api_key_falls_back_cleanly(self):
        analyzed = _load_analyzed_sample()
        with patch.dict("os.environ", {}, clear=True):
            brief = generate_verified_brief(analyzed, provider="gemini", api_key="")
        self.assertEqual(brief["provider_used"], "deterministic")
        self.assertIn("No Gemini API key", brief["fallback_note"])
        self.assertTrue(brief["verification"]["passed"])

    def test_mocked_gemini_and_openai_calls_verify_output(self):
        analyzed = _load_analyzed_sample()

        gemini_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": "- **E016** and **E015** indicate an ordering conflict requiring review."
                            }
                        ]
                    }
                }
            ]
        }
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(gemini_payload).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp):
            brief = generate_verified_brief(analyzed, provider="gemini", api_key="fake-key")

        self.assertEqual(brief["provider_used"], "gemini")
        self.assertTrue(brief["verification"]["passed"])
        self.assertEqual(brief["verification"]["verified_flagged_ids"], ["E015", "E016"])

        openai_payload = {
            "choices": [
                {
                    "message": {
                        "content": "Review **E012**, **E013**, and **E014** for timestamp issues."
                    }
                }
            ]
        }
        mock_resp2 = MagicMock()
        mock_resp2.read.return_value = json.dumps(openai_payload).encode("utf-8")
        mock_resp2.__enter__.return_value = mock_resp2

        with patch("urllib.request.urlopen", return_value=mock_resp2):
            brief2 = generate_verified_brief(analyzed, provider="openai", api_key="fake-key")

        self.assertEqual(brief2["provider_used"], "openai")
        self.assertTrue(brief2["verification"]["passed"])
        self.assertEqual(
            brief2["verification"]["verified_flagged_ids"],
            ["E012", "E013", "E014"],
        )

    def test_enriched_context_with_sessions_risk_and_sequences_verifies(self):
        from session_analysis import (
            cluster_temporal_sessions,
            compute_risk_scores,
            detect_session_sequences,
        )

        analyzed = _load_analyzed_sample()
        analyzed, sessions_df = cluster_temporal_sessions(analyzed)
        analyzed, entity_risk_df = compute_risk_scores(analyzed)
        sequences_df = detect_session_sequences(analyzed)

        brief = generate_verified_brief(
            analyzed,
            sessions_df=sessions_df,
            entity_risk_df=entity_risk_df,
            sequences_df=sequences_df,
            provider="deterministic",
        )
        self.assertIn("Session clustering:", brief["summary_text"])
        self.assertIn("Top high-risk entities:", brief["summary_text"])
        self.assertTrue(brief["verification"]["passed"])


if __name__ == "__main__":
    unittest.main()
