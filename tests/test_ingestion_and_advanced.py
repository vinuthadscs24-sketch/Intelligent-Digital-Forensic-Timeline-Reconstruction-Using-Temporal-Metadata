import unittest
from pathlib import Path
import pandas as pd

from advanced_forensics import (
    compute_behavioral_surprisal,
    detect_subsecond_anomalies,
    map_mitre_attack,
)
from ingestion import load_and_normalize_csv, load_uploaded_evidence, merge_multi_timeline_csvs
from report_pdf import generate_pdf_report
from temporal_analysis import detect_temporal_conflicts, generate_investigation_report
from timestamp_validation import validate_timestamps


SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_events.csv"


class TestIngestionAndAdvanced(unittest.TestCase):
    def test_auto_ingests_plaso_and_windows_event_csvs(self):
        plaso_bytes = (
            "date,time,timezone,source,type,filename,desc\n"
            "10/25/2026,09:05:00,UTC,FILE,Creation Time,C:/temp/a.txt,OS:C:/temp/a.txt\n"
        ).encode("utf-8")
        df_plaso, fmt_plaso = load_and_normalize_csv(plaso_bytes)
        self.assertEqual(fmt_plaso, "plaso")
        self.assertEqual(df_plaso.loc[0, "source_type"], "File")
        self.assertEqual(df_plaso.loc[0, "timezone"], "+00:00")

        win_bytes = (
            "EventId,ProviderName,TimeCreated,Message,Computer\n"
            "4616,Microsoft-Windows-Security-Auditing,2026-10-25 10:00:00,The system time was changed,HOST-1\n"
        ).encode("utf-8")
        df_win, fmt_win = load_and_normalize_csv(win_bytes)
        self.assertEqual(fmt_win, "windows_event_csv")
        self.assertEqual(df_win.loc[0, "event_id"], "4616")
        self.assertEqual(df_win.loc[0, "timezone"], "unknown")

    def test_merge_two_timeline_files_detects_cross_source_mismatch(self):
        disk_csv = (
            "event_id,source_type,event_description,timestamp_original,timezone,entity_key\n"
            "D1,Disk,doc.txt created,2022-01-01 09:00:00,+00:00,C:/Case/doc.txt\n"
        ).encode("utf-8")
        log_csv = (
            "event_id,source_type,event_description,timestamp_original,timezone,entity_key\n"
            "L1,EventLog,doc.txt created,2026-10-25 09:00:00,+00:00,C:/Case/doc.txt\n"
        ).encode("utf-8")

        merged, meta = merge_multi_timeline_csvs(disk_csv, log_csv, "disk.csv", "log.csv")
        self.assertEqual(meta["primary_rows"], 1)
        self.assertEqual(meta["secondary_rows"], 1)
        analyzed = detect_temporal_conflicts(validate_timestamps(merged))
        self.assertEqual(
            analyzed["temporal_flag"].tolist(),
            ["Cross-source mismatch", "Cross-source mismatch"],
        )

    def test_subsecond_zero_truncation_only_triggers_in_subsecond_source(self):
        rows = []
        for i in range(6):
            rows.append(
                {
                    "event_id": f"F-{i}",
                    "source_type": "NTFS",
                    "event_description": f"file{i}.txt modified",
                    "timestamp_original": f"2026-10-25 09:00:0{i}.123456",
                    "timezone": "+00:00",
                    "entity_key": f"file{i}.txt",
                }
            )
        rows.append(
            {
                "event_id": "F-STOMP",
                "source_type": "NTFS",
                "event_description": "implant.exe created",
                "timestamp_original": "2026-10-25 09:00:10.000000",
                "timezone": "+00:00",
                "entity_key": "implant.exe",
            }
        )
        df = detect_temporal_conflicts(validate_timestamps(pd.DataFrame(rows)))
        checked = detect_subsecond_anomalies(df)
        self.assertFalse(bool(checked.loc[0, "subsecond_anomaly"]))
        self.assertTrue(bool(checked.loc[6, "subsecond_anomaly"]))

        # Whole-second sample_events.csv must produce zero subsecond false positives
        sample_df = detect_subsecond_anomalies(
            detect_temporal_conflicts(validate_timestamps(pd.read_csv(SAMPLE_CSV)))
        )
        self.assertFalse(sample_df["subsecond_anomaly"].any())

    def test_behavioral_surprisal_and_mitre_mapping(self):
        df = pd.read_csv(SAMPLE_CSV)
        analyzed = detect_temporal_conflicts(validate_timestamps(df))
        analyzed["requires_review"] = (analyzed["timestamp_status"] != "OK") | (
            analyzed["temporal_flag"] != "No conflict detected"
        )
        analyzed, behav_df = compute_behavioral_surprisal(analyzed)
        self.assertIn("behavioral_surprisal_bits", analyzed.columns)
        self.assertFalse(behav_df.empty)

        analyzed, mitre_df = map_mitre_attack(analyzed)
        self.assertFalse(mitre_df.empty)
        self.assertIn("T1078", set(mitre_df["technique_id"]))

    def test_evtx_upload_loader_and_investigator_verdict_exports(self):
        from unittest.mock import patch

        mock_rows = [
            {
                "event_id": "EVTX-0001",
                "source_type": "EventLog",
                "event_description": "The system time was changed",
                "timestamp_original": "2026-10-25 10:00:00",
                "timezone": "+00:00",
                "entity_key": "HOST-1",
                "notes": "Security Event ID 4616",
            }
        ]
        with patch("ingestion.parse_evtx_records", return_value=mock_rows):
            df_evtx, fmt = load_uploaded_evidence(b"ElfFile...", filename="security.evtx")
        self.assertEqual(fmt, "evtx_binary")

        analyzed = detect_temporal_conflicts(validate_timestamps(df_evtx))
        analyzed["requires_review"] = analyzed["temporal_flag"] != "No conflict detected"
        analyzed["review_category"] = analyzed["temporal_flag"]
        analyzed["investigator_verdict"] = ["Escalated"]
        analyzed["investigator_note"] = ["Confirmed unexpected clock jump"]

        md = generate_investigation_report(analyzed)
        self.assertIn("Analyst Verdict: Escalated", md)
        self.assertIn("Confirmed unexpected clock jump", md)

        pdf_bytes = generate_pdf_report(analyzed)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
