"""Convert Plaso (log2timeline / psort) CSV exports to the project's timeline CSV format."""

import argparse
import csv
from pathlib import Path


TARGET_FIELDNAMES = [
    "event_id",
    "source_type",
    "event_description",
    "timestamp_original",
    "timezone",
    "entity_key",
    "notes",
]

_SOURCE_MAP = {
    "FILE": "File",
    "FILESTAT": "File",
    "NTFS": "File",
    "EVTX": "EventLog",
    "EVT": "EventLog",
    "WEVT": "EventLog",
    "WEBHIST": "Browser",
    "CHROME": "Browser",
    "FIREFOX": "Browser",
    "EDGE": "Browser",
    "REG": "Registry",
    "WINREG": "Registry",
    "LNK": "System",
    "PREFETCH": "System",
    "PE": "System",
}


def _normalize_source(raw_source: str) -> str:
    cleaned = (raw_source or "").strip()
    if not cleaned:
        return "System"
    upper = cleaned.upper()
    for prefix, mapped in _SOURCE_MAP.items():
        if upper == prefix or upper.startswith(prefix + ":") or prefix in upper:
            return mapped
    return cleaned


def _normalize_timezone(raw_tz: str) -> str:
    cleaned = (raw_tz or "").strip()
    if not cleaned or cleaned in {"-", "N/A", "na"}:
        return "unknown"
    if cleaned.upper() == "UTC":
        return "+00:00"
    return cleaned


def _extract_timestamp(row: dict) -> str:
    if row.get("datetime"):
        return str(row["datetime"]).strip()
    date_part = str(row.get("date", "")).strip()
    time_part = str(row.get("time", "")).strip()
    if date_part and time_part:
        # Handle MM/DD/YYYY or YYYY-MM-DD cleanly
        if "/" in date_part and len(date_part.split("/")) == 3:
            mm, dd, yyyy = date_part.split("/")
            if len(yyyy) == 4:
                date_part = f"{yyyy}-{mm.zfill(2)}-{dd.zfill(2)}"
        return f"{date_part} {time_part}"
    return date_part or str(row.get("timestamp_original", "")).strip()


def _extract_description(row: dict) -> str:
    ts_desc = str(row.get("timestamp_desc") or row.get("type") or "").strip()
    filename = str(row.get("filename", "") or row.get("display_name", "")).strip()
    message = str(row.get("message", "") or row.get("desc", "") or row.get("extra", "")).strip()
    source_long = str(row.get("source_long", "")).strip()

    ts_lower = ts_desc.lower()
    if filename:
        base_name = Path(filename.replace("\\", "/")).name or filename
        if "creation" in ts_lower:
            action = f"{base_name} created"
        elif "modification" in ts_lower or "content modification" in ts_lower:
            action = f"{base_name} modified"
        elif "access" in ts_lower:
            action = f"{base_name} accessed"
        else:
            action = f"{base_name} ({ts_desc})" if ts_desc else base_name
    else:
        action = message or source_long or ts_desc or "Plaso event"

    if message and filename and message not in action:
        return f"{action} — {message[:180]}"
    return action


def convert_plaso_csv(plaso_csv: Path, output_csv: Path) -> int:
    """Read a Plaso/psort CSV export and write normalized rows to output_csv."""
    rows_out = []
    with plaso_csv.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader, start=1):
            source_raw = (
                row.get("source")
                or row.get("sourcetype")
                or row.get("source_short")
                or ""
            )
            source_long = str(row.get("source_long") or row.get("sourcetype") or "").strip()
            ts_desc = str(row.get("timestamp_desc") or row.get("type") or "").strip()
            entity_key = str(
                row.get("filename")
                or row.get("display_name")
                or row.get("entity_key")
                or ""
            ).strip()
            inode = str(row.get("inode", "")).strip()
            extra = str(row.get("extra", "")).strip()

            note_parts = []
            if source_long:
                note_parts.append(f"source_long={source_long}")
            if ts_desc:
                note_parts.append(f"timestamp_desc={ts_desc}")
            if inode and inode != "-":
                note_parts.append(f"inode={inode}")
            if extra and extra != "-":
                note_parts.append(extra[:180])

            rows_out.append(
                {
                    "event_id": f"PLASO-{idx:05d}",
                    "source_type": _normalize_source(str(source_raw)),
                    "event_description": _extract_description(row),
                    "timestamp_original": _extract_timestamp(row),
                    "timezone": _normalize_timezone(str(row.get("timezone", ""))),
                    "entity_key": entity_key,
                    "notes": "; ".join(note_parts),
                }
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=TARGET_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows_out)

    return len(rows_out)


def main():
    parser = argparse.ArgumentParser(
        description="Convert Plaso (psort/l2tcsv) CSV output into project CSV format."
    )
    parser.add_argument("plaso_csv", type=Path, help="Input Plaso/psort CSV path.")
    parser.add_argument("output_csv", type=Path, help="Output normalized CSV path.")
    args = parser.parse_args()

    count = convert_plaso_csv(args.plaso_csv, args.output_csv)
    print(f"Converted {count} Plaso event(s) to {args.output_csv}")


if __name__ == "__main__":
    main()
