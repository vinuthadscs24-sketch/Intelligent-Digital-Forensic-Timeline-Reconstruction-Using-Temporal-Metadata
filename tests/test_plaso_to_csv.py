import tempfile
import unittest
from pathlib import Path
import pandas as pd

from temporal_analysis import detect_temporal_conflicts
from timestamp_validation import validate_timestamps
from tools.plaso_to_csv import convert_plaso_csv


class TestPlasoToCsv(unittest.TestCase):
    def test_converts_l2tcsv_and_psort_columns_and_feeds_pipeline(self):
        plaso_content = (
            "date,time,timezone,MACB,source,sourcetype,type,user,host,short,desc,version,filename,inode,notes,format,extra,datetime\n"
            "10/25/2026,09:05:00,UTC,M..B,FILE,File stat,Creation Time,-,-,report.docx,OS:C:/Users/alice/report.docx,2,C:/Users/alice/report.docx,101,-,filestat,$STANDARD_INFORMATION,\n"
            "10/25/2026,09:02:00,+00:00,..A.,FILE,File stat,Last Access Time,-,-,report.docx,OS:C:/Users/alice/report.docx,2,C:/Users/alice/report.docx,101,-,filestat,-,\n"
            "10/25/2026,09:10:00,-,....,WEBHIST,Chrome,Visit Time,-,-,example.test,Visited example.test,2,example.test,-,-,sqlite,-,\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src = tmp / "plaso_export.csv"
            out = tmp / "normalized.csv"
            src.write_text(plaso_content, encoding="utf-8")

            count = convert_plaso_csv(src, out)
            self.assertEqual(count, 3)

            df = pd.read_csv(out)
            self.assertEqual(
                list(df.columns),
                [
                    "event_id",
                    "source_type",
                    "event_description",
                    "timestamp_original",
                    "timezone",
                    "entity_key",
                    "notes",
                ],
            )
            self.assertEqual(df.loc[0, "source_type"], "File")
            self.assertEqual(df.loc[0, "timezone"], "+00:00")
            self.assertEqual(df.loc[0, "timestamp_original"], "2026-10-25 09:05:00")
            self.assertEqual(df.loc[2, "source_type"], "Browser")
            self.assertEqual(df.loc[2, "timezone"], "unknown")

            analyzed = detect_temporal_conflicts(validate_timestamps(df))
            self.assertEqual(analyzed.loc[1, "temporal_flag"], "Potential ordering conflict")
            self.assertEqual(analyzed.loc[0, "temporal_flag"], "Related ordering conflict")
            self.assertEqual(analyzed.loc[2, "timestamp_status"], "Timezone unknown")


if __name__ == "__main__":
    unittest.main()
