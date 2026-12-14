"""PDF investigation report generation using fpdf2."""

from __future__ import annotations

import pandas as pd


def _latin1_safe(text: object) -> str:
    """Normalize Unicode punctuation to ASCII/latin-1 safe text for standard PDF fonts."""
    s = "" if text is None else str(text)
    replacements = {
        "—": "-",
        "–": "-",
        "•": "*",
        "·": "|",
        "→": "->",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    return s.encode("latin-1", errors="replace").decode("latin-1")


def generate_pdf_report(
    df: pd.DataFrame,
    offsets_df: pd.DataFrame | None = None,
    source_name: str = "uploaded.csv",
    sha256_hex: str = "",
    brief_summary: str = "",
    timezone_override_note: str = "",
) -> bytes:
    """Render a clean PDF investigation summary report and return PDF bytes."""
    try:
        from fpdf import FPDF
    except ImportError as exc:
        raise RuntimeError(
            "fpdf2 is required to export PDF reports. Install with: pip install fpdf2"
        ) from exc

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(
        0,
        10,
        _latin1_safe("Digital Forensic Timeline Investigation Report"),
        new_x="LMARGIN",
        new_y="NEXT",
    )

    pdf.set_font("Helvetica", "", 10)
    total = len(df)
    valid_utc = int(df["timestamp_utc"].notna().sum()) if "timestamp_utc" in df.columns else 0
    ts_issues = int((df["timestamp_status"] != "OK").sum()) if "timestamp_status" in df.columns else 0
    flagged = (
        df[df["requires_review"]]
        if "requires_review" in df.columns
        else df[df.get("temporal_flag", pd.Series("", index=df.index)) != "No conflict detected"]
    )

    meta_lines = [
        f"Source file: {source_name}",
        f"Input SHA-256: {sha256_hex or 'N/A'}",
        f"Total events: {total} | Valid UTC: {valid_utc} | Timestamp issues: {ts_issues} | Flagged for review: {len(flagged)}",
    ]
    for line in meta_lines:
        pdf.multi_cell(0, 6, _latin1_safe(line), new_x="LMARGIN", new_y="NEXT")

    if timezone_override_note:
        pdf.ln(1)
        pdf.set_font("Helvetica", "B", 9)
        pdf.multi_cell(
            0,
            5,
            _latin1_safe(f"Timezone Override Notice: {timezone_override_note}"),
            new_x="LMARGIN",
            new_y="NEXT",
        )

    pdf.ln(2)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(
        0,
        5,
        _latin1_safe(
            "Disclaimer: Flags indicate rule-based temporal anomalies or metadata issues for investigator review. They do not prove tampering or malicious intent."
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )

    if offsets_df is not None and not offsets_df.empty:
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(
            0,
            8,
            _latin1_safe("Estimated Cross-Source Clock Offsets"),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.set_font("Helvetica", "", 9)
        for _, r in offsets_df.iterrows():
            pdf.multi_cell(
                0,
                5,
                _latin1_safe(
                    f"- {r['source_a']} vs {r['source_b']}: shared={r['shared_entities']}, "
                    f"median={r['median_offset_seconds']}s, expected={r['expected_offset_seconds']}s, "
                    f"outliers={r['outlier_entities']}"
                ),
                new_x="LMARGIN",
                new_y="NEXT",
            )

    if brief_summary.strip():
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(
            0,
            8,
            _latin1_safe("Constrained Investigator Brief"),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.set_font("Helvetica", "", 9)
        pdf.multi_cell(0, 5, _latin1_safe(brief_summary), new_x="LMARGIN", new_y="NEXT")

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(
        0,
        8,
        _latin1_safe("Events Requiring Review"),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_font("Helvetica", "", 9)
    if flagged.empty:
        pdf.multi_cell(0, 5, "No events were flagged by the current rules.", new_x="LMARGIN", new_y="NEXT")
    else:
        for _, row in flagged.head(150).iterrows():
            eid = row.get("event_id", "")
            cat = row.get("review_category", row.get("temporal_flag", ""))
            conf = row.get("confidence", "")
            orig = row.get("timestamp_original", "")
            tz = row.get("timezone", "")
            reason = row.get("temporal_reason") or row.get("timestamp_status", "")
            verdict = str(row.get("investigator_verdict", "") or "").strip()
            note = str(row.get("investigator_note", "") or "").strip()
            verdict_suffix = (
                f" | Analyst: {verdict}" + (f" ({note})" if note else "")
                if verdict and verdict != "Unreviewed"
                else ""
            )
            pdf.multi_cell(
                0,
                5,
                _latin1_safe(f"- {eid} [{cat} | Confidence: {conf}{verdict_suffix}] ({orig} {tz}): {reason}"),
                new_x="LMARGIN",
                new_y="NEXT",
            )

    return bytes(pdf.output())
