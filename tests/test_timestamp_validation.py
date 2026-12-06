import unittest
import pandas as pd

from timestamp_validation import validate_timestamps


class TestTimestampValidation(unittest.TestCase):
    def test_valid_iso_and_offset_conversion(self):
        df = pd.DataFrame(
            [
                {
                    "event_id": "E1",
                    "source_type": "System",
                    "event_description": "Login",
                    "timestamp_original": "2026-10-25 09:00:00",
                    "timezone": "+05:30",
                },
                {
                    "event_id": "E2",
                    "source_type": "Browser",
                    "event_description": "Search",
                    "timestamp_original": "2026-10-25 03:30:00",
                    "timezone": "+00:00",
                },
                {
                    "event_id": "E3",
                    "source_type": "File",
                    "event_description": "Created",
                    "timestamp_original": "25.10.2026. 09:00:00",
                    "timezone": "-04:00",
                },
            ]
        )

        result = validate_timestamps(df)

        self.assertEqual(result["timestamp_status"].tolist(), ["OK", "OK", "OK"])
        self.assertEqual(
            result.loc[0, "timestamp_utc"],
            pd.Timestamp("2026-10-25 03:30:00+00:00"),
        )
        self.assertEqual(
            result.loc[1, "timestamp_utc"],
            pd.Timestamp("2026-10-25 03:30:00+00:00"),
        )
        self.assertEqual(
            result.loc[2, "timestamp_utc"],
            pd.Timestamp("2026-10-25 13:00:00+00:00"),
        )
        # Original local clock times must be preserved
        self.assertEqual(
            result.loc[0, "timestamp_local"],
            pd.Timestamp("2026-10-25 09:00:00"),
        )

    def test_missing_and_invalid_timestamps(self):
        df = pd.DataFrame(
            [
                {
                    "event_id": "E_MISS",
                    "source_type": "System",
                    "event_description": "Blank",
                    "timestamp_original": "",
                    "timezone": "+05:30",
                },
                {
                    "event_id": "E_INV",
                    "source_type": "File",
                    "event_description": "Corrupt",
                    "timestamp_original": "not-a-time",
                    "timezone": "+05:30",
                },
                {
                    "event_id": "E_WORD",
                    "source_type": "File",
                    "event_description": "Keyword",
                    "timestamp_original": "today",
                    "timezone": "+05:30",
                },
            ]
        )

        result = validate_timestamps(df)

        self.assertEqual(
            result["timestamp_status"].tolist(),
            ["Missing timestamp", "Invalid timestamp", "Invalid timestamp"],
        )
        self.assertTrue(result["timestamp_utc"].isna().all())
        self.assertTrue(result["timestamp_local"].isna().all())

    def test_unknown_and_unsupported_timezones_not_guessed(self):
        df = pd.DataFrame(
            [
                {
                    "event_id": "E_UNK",
                    "source_type": "Browser",
                    "event_description": "Visit",
                    "timestamp_original": "2026-10-25 09:40:00",
                    "timezone": "UNKNOWN",
                },
                {
                    "event_id": "E_BLANK_TZ",
                    "source_type": "Browser",
                    "event_description": "Visit",
                    "timestamp_original": "2026-10-25 09:40:00",
                    "timezone": "",
                },
                {
                    "event_id": "E_BAD_TZ",
                    "source_type": "Browser",
                    "event_description": "Visit",
                    "timestamp_original": "2026-10-25 09:40:00",
                    "timezone": "Mars/Olympus",
                },
            ]
        )

        result = validate_timestamps(df)

        self.assertEqual(
            result["timestamp_status"].tolist(),
            ["Timezone unknown", "Timezone unknown", "Invalid/unsupported timezone"],
        )
        self.assertTrue(result["timestamp_utc"].isna().all())
        self.assertTrue(result["timestamp_local"].notna().all())

    def test_embedded_timezone_mismatch_is_noted(self):
        df = pd.DataFrame(
            [
                {
                    "event_id": "E_EMB",
                    "source_type": "System",
                    "event_description": "Sync",
                    "timestamp_original": "2026-10-25T09:00:00Z",
                    "timezone": "+05:30",
                }
            ]
        )

        result = validate_timestamps(df)

        self.assertEqual(result.loc[0, "timestamp_status"], "OK")
        self.assertEqual(
            result.loc[0, "timestamp_utc"],
            pd.Timestamp("2026-10-25 09:00:00+00:00"),
        )
        self.assertIn("differs", result.loc[0, "timezone_check"])

    def test_empty_dataframe(self):
        df = pd.DataFrame(
            columns=[
                "event_id",
                "source_type",
                "event_description",
                "timestamp_original",
                "timezone",
            ]
        )

        result = validate_timestamps(df)

        self.assertTrue(result.empty)
        self.assertIn("timestamp_utc", result.columns)
        self.assertIn("timestamp_local", result.columns)
        self.assertIn("timestamp_status", result.columns)
        self.assertIn("timezone_check", result.columns)


if __name__ == "__main__":
    unittest.main()
