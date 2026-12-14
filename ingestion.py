"""Auto-schema CSV ingestion for standard, Plaso/psort, and Windows Event CSV exports."""

from __future__ import annotations

import io
from pathlib import Path
import tempfile
import pandas as pd

from tools.evtx_to_csv import parse_evtx_records
from tools.plaso_to_csv import (
    _extract_description as _plaso_extract_description,
    _extract_timestamp as _plaso_extract_timestamp,
    _normalize_source as _plaso_normalize_source,
    _normalize_timezone as _plaso_normalize_timezone,
)


REQUIRED_COLUMNS = {
    "event_id",
    "source_type",
    "event_description",
    "timestamp_original",
    "timezone",
}


def _find_col(cols_lower_map: dict[str, str], candidates: tuple[str, ...]) -> str | None:
    for cand in candidates:
        if cand in cols_lower_map:
            return cols_lower_map[cand]
    return None


def _convert_plaso_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for idx, (_, row) in enumerate(raw_df.iterrows(), start=1):
        row_dict = {str(k).strip().lower(): ("" if pd.isna(v) else str(v)) for k, v in row.items()}
        source_raw = (
            row_dict.get("source")
            or row_dict.get("sourcetype")
            or row_dict.get("source_short")
            or ""
        )
        source_long = row_dict.get("source_long") or row_dict.get("sourcetype") or ""
        ts_desc = row_dict.get("timestamp_desc") or row_dict.get("type") or ""
        entity_key = (
            row_dict.get("filename")
            or row_dict.get("display_name")
            or row_dict.get("entity_key")
            or ""
        ).strip()
        inode = row_dict.get("inode", "").strip()
        extra = row_dict.get("extra", "").strip()

        note_parts = []
        if source_long.strip():
            note_parts.append(f"source_long={source_long.strip()}")
        if ts_desc.strip():
            note_parts.append(f"timestamp_desc={ts_desc.strip()}")
        if inode and inode != "-":
            note_parts.append(f"inode={inode}")
        if extra and extra != "-":
            note_parts.append(extra[:180])

        rows.append(
            {
                "event_id": f"PLASO-{idx:05d}",
                "source_type": _plaso_normalize_source(source_raw),
                "event_description": _plaso_extract_description(row_dict),
                "timestamp_original": _plaso_extract_timestamp(row_dict),
                "timezone": _plaso_normalize_timezone(row_dict.get("timezone", "")),
                "entity_key": entity_key,
                "notes": "; ".join(note_parts),
            }
        )
    return pd.DataFrame(rows)


def _convert_windows_event_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    cols_map = {str(c).strip().lower(): c for c in raw_df.columns}
    id_col = _find_col(cols_map, ("eventid", "event_id", "id", "event id", "recordid"))
    time_col = _find_col(
        cols_map,
        ("timecreated", "date and time", "timestamp", "time_created", "datetime", "utc_time"),
    )
    src_col = _find_col(
        cols_map, ("providername", "source", "channel", "logname", "source_type")
    )
    msg_col = _find_col(
        cols_map,
        ("message", "event_description", "description", "taskdisplayname", "task category"),
    )
    tz_col = _find_col(cols_map, ("timezone", "tz"))
    ent_col = _find_col(
        cols_map, ("entity_key", "targetfilename", "computer", "machinename", "userid")
    )
    level_col = _find_col(cols_map, ("leveldisplayname", "level", "keywords", "notes"))

    if not time_col or not (msg_col or id_col):
        missing = REQUIRED_COLUMNS - set(raw_df.columns)
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))

    out = pd.DataFrame()
    out["event_id"] = (
        raw_df[id_col].fillna("").astype(str).str.strip()
        if id_col
        else [f"WIN-{i:05d}" for i in range(1, len(raw_df) + 1)]
    )
    out["source_type"] = (
        raw_df[src_col].fillna("EventLog").astype(str).str.strip()
        if src_col
        else "EventLog"
    )
    out["event_description"] = (
        raw_df[msg_col].fillna("").astype(str).str.strip()
        if msg_col
        else ("Windows Event ID " + out["event_id"])
    )
    out["timestamp_original"] = raw_df[time_col].fillna("").astype(str).str.strip()
    out["timezone"] = (
        raw_df[tz_col].fillna("unknown").astype(str).str.strip()
        if tz_col
        else "unknown"
    )
    out["entity_key"] = (
        raw_df[ent_col].fillna("").astype(str).str.strip() if ent_col else ""
    )
    out["notes"] = (
        raw_df[level_col].fillna("").astype(str).str.strip() if level_col else ""
    )
    return out


def load_and_normalize_csv(
    raw_bytes: bytes,
    source_tag: str = "",
) -> tuple[pd.DataFrame, str]:
    """
    Load a CSV payload and automatically normalize Plaso or Windows Event Viewer
    exports into the project's forensic timeline schema.

    Returns (dataframe, detected_format).
    """
    raw_df = pd.read_csv(io.BytesIO(raw_bytes))
    cols_lower = {str(c).strip().lower() for c in raw_df.columns}

    if REQUIRED_COLUMNS.issubset(set(raw_df.columns)):
        df = raw_df.copy()
        fmt = "standard"
    elif (
        ("datetime" in cols_lower or ("date" in cols_lower and "time" in cols_lower))
        and ("source" in cols_lower or "sourcetype" in cols_lower)
        and ("timestamp_desc" in cols_lower or "type" in cols_lower or "filename" in cols_lower)
    ):
        df = _convert_plaso_dataframe(raw_df)
        fmt = "plaso"
    elif (
        any(c in cols_lower for c in ("timecreated", "date and time", "time_created"))
        and any(c in cols_lower for c in ("eventid", "id", "event id", "message"))
    ):
        df = _convert_windows_event_dataframe(raw_df)
        fmt = "windows_event_csv"
    else:
        missing = REQUIRED_COLUMNS - set(raw_df.columns)
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))

    if source_tag:
        if "notes" not in df.columns:
            df["notes"] = ""
        existing_notes = df["notes"].fillna("").astype(str).str.strip()
        df["notes"] = existing_notes.where(
            existing_notes == "", existing_notes + " | "
        ) + f"source_file={source_tag}"

    return df, fmt


def load_uploaded_evidence(
    raw_bytes: bytes,
    filename: str = "uploaded.csv",
    source_tag: str = "",
) -> tuple[pd.DataFrame, str]:
    """
    Load either a binary Windows .evtx file or a CSV (Standard, Plaso, Windows Event CSV)
    into the project's forensic timeline schema.
    """
    if filename.lower().endswith(".evtx"):
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".evtx", delete=False) as tmp:
                tmp.write(raw_bytes)
                tmp_path = Path(tmp.name)
            rows = parse_evtx_records(tmp_path)
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        df = pd.DataFrame(rows)
        if source_tag and not df.empty:
            existing_notes = df["notes"].fillna("").astype(str).str.strip()
            df["notes"] = existing_notes.where(
                existing_notes == "", existing_notes + " | "
            ) + f"source_file={source_tag}"
        return df, "evtx_binary"

    return load_and_normalize_csv(raw_bytes, source_tag=source_tag)


def merge_multi_timeline_csvs(
    primary_bytes: bytes,
    secondary_bytes: bytes,
    primary_name: str = "primary.csv",
    secondary_name: str = "secondary.csv",
) -> tuple[pd.DataFrame, dict]:
    """
    Normalize and merge two timeline files (.csv or .evtx) for cross-source comparison.
    """
    df1, fmt1 = load_uploaded_evidence(
        primary_bytes, filename=primary_name, source_tag=Path(primary_name).name
    )
    df2, fmt2 = load_uploaded_evidence(
        secondary_bytes, filename=secondary_name, source_tag=Path(secondary_name).name
    )
    merged = pd.concat([df1, df2], ignore_index=True)
    return merged, {
        "primary_rows": int(len(df1)),
        "secondary_rows": int(len(df2)),
        "primary_format": fmt1,
        "secondary_format": fmt2,
    }
