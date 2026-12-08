import unittest
from pathlib import Path
import pandas as pd

from report_pdf import generate_pdf_report
from temporal_analysis import detect_temporal_conflicts, estimate_cross_source_offsets
from timestamp_validation import validate_timestamps


SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_events.csv"


class TestPdfReport(unittest.TestCase):
    def test_generates_valid_pdf_bytes_with_unicode_text(self):
        df = pd.read_csv(SAMPLE_CSV)
        analyzed = detect_temporal_conflicts(validate_timestamps(df))
        analyzed["review_category"] = "Normal — parsed, not verified"
        analyzed.loc[analyzed["timestamp_status"] != "OK", "review_category"] = "Timestamp issue"
        analyzed.loc[
            analyzed["temporal_flag"] == "Potential ordering conflict",
            "review_category",
        ] = "Ordering conflict"
        analyzed["requires_review"] = (analyzed["timestamp_status"] != "OK") | (
            analyzed["temporal_flag"] != "No conflict detected"
        )
        offsets = estimate_cross_source_offsets(analyzed)

        pdf_bytes = generate_pdf_report(
            analyzed,
            offsets_df=offsets,
            source_name="sample_events.csv",
            sha256_hex="abc123",
            brief_summary="Verified brief — E016 requires review.",
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        self.assertGreater(len(pdf_bytes), 500)


if __name__ == "__main__":
    unittest.main()
