import unittest
import pandas as pd

from report_pdf import generate_pdf_report
from temporal_analysis import (
    detect_temporal_conflicts,
    estimate_cross_source_offsets,
    estimate_event_drift_adjustment,
    filter_events,
    generate_investigation_report,
)
from timestamp_validation import validate_timestamps


class TestForensicRulesExtended(unittest.TestCase):
    def test_ntfs_si_earlier_than_fn_flags_silent_timestomping(self):
        df = pd.DataFrame(
            [
                {
                    "event_id": "NTFS-SI",
                    "source_type": "File",
                    "event_description": "implant.exe created",
                    "timestamp_original": "2020-01-01 00:00:00",
                    "timezone": "+00:00",
                    "entity_key": "C:/Windows/Temp/implant.exe",
                    "notes": "$STANDARD_INFORMATION creation timestamp",
                },
                {
                    "event_id": "NTFS-FN",
                    "source_type": "File",
                    "event_description": "implant.exe created",
                    "timestamp_original": "2026-10-25 14:22:10",
                    "timezone": "+00:00",
                    "entity_key": "C:/Windows/Temp/implant.exe",
                    "notes": "$FILE_NAME creation timestamp",
                },
            ]
        )

        analyzed = detect_temporal_conflicts(validate_timestamps(df))
        self.assertEqual(
            analyzed.loc[0, "temporal_flag"],
            "Timestamp manipulation indicator",
        )
        self.assertEqual(analyzed.loc[0, "rule_id"], "RULE_NTFS_SI_FN_MISMATCH")
        self.assertEqual(analyzed.loc[0, "confidence"], "High")
        self.assertEqual(analyzed.loc[1, "temporal_flag"], "No conflict detected")

    def test_clock_change_anchor_detection(self):
        df = pd.DataFrame(
            [
                {
                    "event_id": "CLK-1",
                    "source_type": "EventLog",
                    "event_description": "The system time was changed",
                    "timestamp_original": "2026-10-25 11:00:00",
                    "timezone": "+00:00",
                    "entity_key": "HOST-01",
                    "notes": "Security Event ID 4616",
                }
            ]
        )
        analyzed = detect_temporal_conflicts(validate_timestamps(df))
        self.assertEqual(analyzed.loc[0, "temporal_flag"], "Clock-change anchor")
        self.assertEqual(analyzed.loc[0, "rule_id"], "RULE_CLOCK_CHANGE_ANCHOR")

    def test_epoch_zero_and_future_timestamp_detection(self):
        df = pd.DataFrame(
            [
                {
                    "event_id": "EP-0",
                    "source_type": "File",
                    "event_description": "legacy.bin accessed",
                    "timestamp_original": "1970-01-01 00:00:00",
                    "timezone": "+00:00",
                    "entity_key": "legacy.bin",
                },
                {
                    "event_id": "FUT-1",
                    "source_type": "Browser",
                    "event_description": "Visited future.test",
                    "timestamp_original": "2035-05-01 12:00:00",
                    "timezone": "+00:00",
                    "entity_key": "future.test",
                },
            ]
        )
        analyzed = detect_temporal_conflicts(
            validate_timestamps(df),
            reference_time="2026-12-08 00:00:00+00:00",
        )
        self.assertEqual(analyzed.loc[0, "temporal_flag"], "Epoch/future anomaly")
        self.assertEqual(analyzed.loc[0, "rule_id"], "RULE_EPOCH_ZERO_TIMESTAMP")
        self.assertEqual(analyzed.loc[1, "temporal_flag"], "Epoch/future anomaly")
        self.assertEqual(analyzed.loc[1, "rule_id"], "RULE_FUTURE_TIMESTAMP")

    def test_near_duplicate_candidate_within_tolerance(self):
        df = pd.DataFrame(
            [
                {
                    "event_id": "ND-1",
                    "source_type": "Browser",
                    "event_description": "Visited login.test",
                    "timestamp_original": "2026-10-25 09:00:00",
                    "timezone": "+00:00",
                    "entity_key": "login.test",
                },
                {
                    "event_id": "ND-2",
                    "source_type": "Browser",
                    "event_description": "Visited login.test",
                    "timestamp_original": "2026-10-25 09:00:03",
                    "timezone": "+00:00",
                    "entity_key": "login.test",
                },
                {
                    "event_id": "ND-3",
                    "source_type": "Browser",
                    "event_description": "Visited login.test",
                    "timestamp_original": "2026-10-25 09:05:00",
                    "timezone": "+00:00",
                    "entity_key": "login.test",
                },
            ]
        )
        analyzed = detect_temporal_conflicts(
            validate_timestamps(df),
            near_duplicate_tolerance_seconds=5.0,
        )
        self.assertEqual(analyzed.loc[0, "temporal_flag"], "Near-duplicate candidate")
        self.assertEqual(analyzed.loc[1, "temporal_flag"], "Near-duplicate candidate")
        self.assertEqual(analyzed.loc[2, "temporal_flag"], "No conflict detected")

    def test_confidence_filter_and_timezone_override_notice_in_reports(self):
        df = pd.DataFrame(
            [
                {
                    "event_id": "E_CLK",
                    "source_type": "EventLog",
                    "event_description": "The system time was changed",
                    "timestamp_original": "2026-10-25 11:00:00",
                    "timezone": "+00:00",
                    "entity_key": "HOST-1",
                },
                {
                    "event_id": "E_DUP1",
                    "source_type": "Browser",
                    "event_description": "Visited a.test",
                    "timestamp_original": "2026-10-25 11:05:00",
                    "timezone": "+00:00",
                    "entity_key": "a.test",
                },
                {
                    "event_id": "E_DUP2",
                    "source_type": "Browser",
                    "event_description": "Visited a.test",
                    "timestamp_original": "2026-10-25 11:05:00",
                    "timezone": "+00:00",
                    "entity_key": "a.test",
                },
            ]
        )
        analyzed = detect_temporal_conflicts(validate_timestamps(df))
        analyzed["requires_review"] = analyzed["temporal_flag"] != "No conflict detected"
        analyzed["review_category"] = analyzed["temporal_flag"]

        med_only = filter_events(analyzed, confidences=["High", "Medium"])
        self.assertEqual(med_only["event_id"].tolist(), ["E_CLK"])

        note = "Note: Timezone is currently unknown in all 3 record(s), and has been overridden to '+00:00'."
        md = generate_investigation_report(analyzed, timezone_override_note=note)
        self.assertIn("Timezone Override Notice", md)
        self.assertIn(note, md)

        pdf_bytes = generate_pdf_report(analyzed, timezone_override_note=note)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))

    def test_post_deletion_access_and_modify_and_recreation_clearing(self):
        df = pd.DataFrame(
            [
                {
                    "event_id": "DEL-1",
                    "source_type": "File",
                    "event_description": "secret.txt created",
                    "timestamp_original": "2026-10-25 09:00:00",
                    "timezone": "+00:00",
                    "entity_key": "C:/Case/secret.txt",
                },
                {
                    "event_id": "DEL-2",
                    "source_type": "File",
                    "event_description": "secret.txt deleted from filesystem",
                    "timestamp_original": "2026-10-25 09:30:00",
                    "timezone": "+00:00",
                    "entity_key": "C:/Case/secret.txt",
                },
                {
                    "event_id": "DEL-3",
                    "source_type": "File",
                    "event_description": "secret.txt accessed",
                    "timestamp_original": "2026-10-25 09:45:00",
                    "timezone": "+00:00",
                    "entity_key": "C:/Case/secret.txt",
                },
                {
                    "event_id": "DEL-4",
                    "source_type": "File",
                    "event_description": "secret.txt created",
                    "timestamp_original": "2026-10-25 10:00:00",
                    "timezone": "+00:00",
                    "entity_key": "C:/Case/secret.txt",
                },
                {
                    "event_id": "DEL-5",
                    "source_type": "File",
                    "event_description": "secret.txt modified",
                    "timestamp_original": "2026-10-25 10:15:00",
                    "timezone": "+00:00",
                    "entity_key": "C:/Case/secret.txt",
                },
            ]
        )
        analyzed = detect_temporal_conflicts(validate_timestamps(df)).set_index("event_id")
        self.assertEqual(analyzed.loc["DEL-3", "temporal_flag"], "Potential ordering conflict")
        self.assertEqual(analyzed.loc["DEL-3", "rule_id"], "RULE_ORDER_ACCESS_AFTER_DELETE")
        self.assertEqual(analyzed.loc["DEL-5", "temporal_flag"], "No conflict detected")

    def test_nlp_creation_participates_in_cross_source_comparison(self):
        df = pd.DataFrame(
            [
                {
                    "event_id": "NLP-CS-1",
                    "source_type": "Disk",
                    "event_description": "installer dropped binary to temp folder",
                    "timestamp_original": "2026-10-25 08:00:00",
                    "timezone": "+00:00",
                    "entity_key": "C:/Temp/tool.exe",
                },
                {
                    "event_id": "NLP-CS-2",
                    "source_type": "EventLog",
                    "event_description": "payload written to disk by process",
                    "timestamp_original": "2026-10-25 08:05:00",
                    "timezone": "+00:00",
                    "entity_key": "C:/Temp/tool.exe",
                },
            ]
        )
        analyzed = detect_temporal_conflicts(validate_timestamps(df)).set_index("event_id")
        self.assertEqual(analyzed.loc["NLP-CS-1", "temporal_flag"], "Cross-source mismatch")
        self.assertEqual(analyzed.loc["NLP-CS-2", "temporal_flag"], "Cross-source mismatch")

    def test_multi_rule_tracking_and_entity_path_normalization(self):
        df = pd.DataFrame(
            [
                {
                    "event_id": "MR-1",
                    "source_type": "Disk",
                    "event_description": "implant.exe created",
                    "timestamp_original": "1970-01-01 00:00:00",
                    "timezone": "+00:00",
                    "entity_key": r"C:\Windows\Temp\Implant.exe",
                    "notes": "$STANDARD_INFORMATION creation timestamp",
                },
                {
                    "event_id": "MR-2",
                    "source_type": "File",
                    "event_description": "implant.exe created",
                    "timestamp_original": "2026-10-25 14:00:00",
                    "timezone": "+00:00",
                    "entity_key": "c:/windows/temp/implant.exe",
                    "notes": "$FILE_NAME creation timestamp",
                },
                {
                    "event_id": "MR-3",
                    "source_type": "EventLog",
                    "event_description": "doc.txt created",
                    "timestamp_original": "2026-10-25 13:00:00",
                    "timezone": "+00:00",
                    "entity_key": r"C:\Case\Doc.txt",
                },
                {
                    "event_id": "MR-4",
                    "source_type": "Disk",
                    "event_description": "doc.txt accessed",
                    "timestamp_original": "2026-10-25 12:30:00",
                    "timezone": "+00:00",
                    "entity_key": "c:/case/doc.txt",
                },
            ]
        )
        analyzed = detect_temporal_conflicts(validate_timestamps(df)).set_index("event_id")
        mr1_rules = analyzed.loc["MR-1", "triggered_rules"]
        self.assertIn("RULE_EPOCH_ZERO_TIMESTAMP", mr1_rules)
        self.assertIn("RULE_NTFS_SI_FN_MISMATCH", mr1_rules)
        self.assertEqual(analyzed.loc["MR-4", "temporal_flag"], "Potential ordering conflict")
        self.assertEqual(analyzed.loc["MR-4", "rule_id"], "RULE_ORDER_ACCESS_BEFORE_CREATE")

    def test_drift_adjustment_aligns_event_to_baseline_source(self):
        rows = []
        for i in range(3):
            ts = pd.Timestamp("2026-10-25 08:00:00") + pd.Timedelta(minutes=i * 5)
            rows.append(
                {
                    "event_id": f"D-{i}",
                    "source_type": "Disk",
                    "event_description": f"f{i}.txt created",
                    "timestamp_original": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "timezone": "+00:00",
                    "entity_key": f"f{i}.txt",
                }
            )
            rows.append(
                {
                    "event_id": f"L-{i}",
                    "source_type": "EventLog",
                    "event_description": f"f{i}.txt created",
                    "timestamp_original": (ts + pd.Timedelta(seconds=120)).strftime("%Y-%m-%d %H:%M:%S"),
                    "timezone": "+00:00",
                    "entity_key": f"f{i}.txt",
                }
            )
        analyzed = detect_temporal_conflicts(validate_timestamps(pd.DataFrame(rows)))
        offsets = estimate_cross_source_offsets(analyzed)
        log_row = analyzed[analyzed["event_id"] == "L-0"].iloc[0]
        drift = estimate_event_drift_adjustment(log_row, offsets)

        self.assertEqual(drift["drift_reference_source"], "Disk")
        self.assertEqual(drift["estimated_source_offset_seconds"], 120.0)
        self.assertEqual(
            pd.Timestamp(drift["timestamp_utc_drift_adjusted"]),
            pd.Timestamp("2026-10-25 08:00:00+00:00"),
        )


if __name__ == "__main__":
    unittest.main()
