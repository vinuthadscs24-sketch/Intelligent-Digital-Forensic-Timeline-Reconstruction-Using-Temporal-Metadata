from pathlib import Path
import unittest

import pandas as pd

from api import AnalyzeRequest, BriefRequest, analyze_events, app, generate_brief, health


SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_events.csv"


class TestFastApi(unittest.TestCase):
    def test_routes_registered_and_health_endpoint(self):
        route_paths = {route.path for route in app.routes}
        self.assertIn("/health", route_paths)
        self.assertIn("/analyze", route_paths)
        self.assertIn("/brief", route_paths)
        self.assertEqual(health(), {"status": "ok"})

    def test_analyze_and_brief_endpoints_with_sample_events(self):
        df = pd.read_csv(SAMPLE_CSV).fillna("")
        events = df.to_dict(orient="records")

        body = analyze_events(AnalyzeRequest(events=events))

        self.assertEqual(body["summary"]["total_events"], 20)
        self.assertEqual(body["summary"]["valid_utc_events"], 17)
        self.assertEqual(body["summary"]["timestamp_issues"], 3)
        self.assertEqual(body["summary"]["events_requiring_review"], 7)

        by_id = {row["event_id"]: row for row in body["events"]}
        self.assertEqual(by_id["E016"]["temporal_flag"], "Potential ordering conflict")
        self.assertEqual(by_id["E015"]["temporal_flag"], "Related ordering conflict")

        brief_body = generate_brief(
            BriefRequest(events=events, provider="deterministic")
        )
        self.assertEqual(brief_body["provider_used"], "deterministic")
        self.assertTrue(brief_body["verification"]["passed"])
        self.assertIn("E016", brief_body["verification"]["verified_flagged_ids"])

    def test_analyze_empty_events_list(self):
        body = analyze_events(AnalyzeRequest(events=[]))
        self.assertEqual(body["summary"]["total_events"], 0)
        self.assertEqual(body["events"], [])


if __name__ == "__main__":
    unittest.main()
