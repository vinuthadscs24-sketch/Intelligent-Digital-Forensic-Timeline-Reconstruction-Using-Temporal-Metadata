
import pandas as pd


_CREATION_PATTERN = r"\bcreat(?:e|ed|ion)\b"
_ACCESS_PATTERN = r"\baccess(?:ed)?\b"
_EMPTY_ENTITY_TOKENS = {"", "nan", "none", "nat"}


def _clean_entity_series(series: pd.Series) -> pd.Series:
    """Normalize optional entity keys so blank values are treated as missing."""
    cleaned = series.fillna("").astype(str).str.strip()
    return cleaned.where(~cleaned.str.lower().isin(_EMPTY_ENTITY_TOKENS), other=pd.NA)


def detect_temporal_conflicts(df):
    """
    Detect rule-based temporal inconsistencies on records with valid UTC timestamps.

    Flags:
    - Potential ordering conflict: access event occurs before earliest creation for same entity.
    - Related ordering conflict: creation event occurring after a flagged access event for same entity.
    - Duplicate candidate: matching source, description, timestamp (and entity_key if present).
    """
    out = df.copy()
    out["temporal_flag"] = "No conflict detected"
    out["temporal_reason"] = ""

    if out.empty or "timestamp_utc" not in out.columns:
        return out

    valid = out[out["timestamp_utc"].notna()].copy()
    if valid.empty:
        return out

    # --------------------------------------------------
    # 1. Detect potential ordering conflicts & related creation events
    # Only compare events with valid UTC timestamps and non-empty entity_key.
    # --------------------------------------------------
    if "entity_key" in valid.columns:
        valid["_clean_entity"] = _clean_entity_series(valid["entity_key"])

        for entity, group in valid.dropna(subset=["_clean_entity"]).groupby("_clean_entity"):
            descriptions = group["event_description"].fillna("").astype(str)

            creations = group[
                descriptions.str.contains(_CREATION_PATTERN, case=False, regex=True)
            ]
            accesses = group[
                descriptions.str.contains(_ACCESS_PATTERN, case=False, regex=True)
            ]

            if creations.empty or accesses.empty:
                continue

            earliest_creation = creations["timestamp_utc"].min()
            flagged_access_times = []

            for idx, row in accesses.iterrows():
                if row["timestamp_utc"] < earliest_creation:
                    out.at[idx, "temporal_flag"] = "Potential ordering conflict"
                    out.at[idx, "temporal_reason"] = (
                        f"Access precedes the earliest recorded creation "
                        f"for entity '{entity}'. Verify source semantics."
                    )
                    flagged_access_times.append(row["timestamp_utc"])

            if flagged_access_times:
                earliest_flagged_access = min(flagged_access_times)
                for creation_idx, creation_row in creations.iterrows():
                    if (
                        creation_row["timestamp_utc"] > earliest_flagged_access
                        and out.at[creation_idx, "temporal_flag"] == "No conflict detected"
                    ):
                        out.at[creation_idx, "temporal_flag"] = "Related ordering conflict"
                        out.at[creation_idx, "temporal_reason"] = (
                            "This creation event occurs after an access event "
                            "for the same entity that was flagged for review. "
                            "Review both source records."
                        )

    # --------------------------------------------------
    # 2. Detect duplicate candidates
    # Ignore rows with missing UTC timestamps.
    # --------------------------------------------------
    base_duplicate_columns = [
        "source_type",
        "event_description",
        "timestamp_utc",
    ]
    if all(col in valid.columns for col in base_duplicate_columns):
        comparable = valid.copy()
        duplicate_columns = list(base_duplicate_columns)

        if "entity_key" in comparable.columns:
            comparable["_dup_entity"] = _clean_entity_series(comparable["entity_key"]).fillna("")
            duplicate_columns.append("_dup_entity")

        duplicate_mask = comparable.duplicated(
            subset=duplicate_columns,
            keep=False,
        )

        for idx in comparable.index[duplicate_mask]:
            if out.at[idx, "temporal_flag"] == "No conflict detected":
                out.at[idx, "temporal_flag"] = "Duplicate candidate"
                out.at[idx, "temporal_reason"] = (
                    "Matching source, description, timestamp and entity. "
                    "Check original records before concluding duplication."
                )

    return out


def filter_events(
    df,
    event_id_query="",
    description_query="",
    source_types=None,
    review_categories=None,
    entity_keys=None,
    start_date=None,
    end_date=None,
):
    """
    Filter processed forensic event records by text queries, categories, and UTC date range.

    Date filtering applies only when start_date or end_date is provided and excludes
    records without a valid UTC timestamp.
    """
    if df.empty:
        return df.copy()

    mask = pd.Series(True, index=df.index)

    id_term = (event_id_query or "").strip()
    if id_term and "event_id" in df.columns:
        mask &= (
            df["event_id"]
            .fillna("")
            .astype(str)
            .str.contains(id_term, case=False, regex=False)
        )

    desc_term = (description_query or "").strip()
    if desc_term and "event_description" in df.columns:
        mask &= (
            df["event_description"]
            .fillna("")
            .astype(str)
            .str.contains(desc_term, case=False, regex=False)
        )

    if source_types and "source_type" in df.columns:
        mask &= df["source_type"].fillna("").astype(str).isin(source_types)

    if review_categories and "review_category" in df.columns:
        mask &= df["review_category"].fillna("").astype(str).isin(review_categories)

    if entity_keys and "entity_key" in df.columns:
        cleaned_entities = _clean_entity_series(df["entity_key"])
        mask &= cleaned_entities.isin(entity_keys)

    if (start_date is not None or end_date is not None) and "timestamp_utc" in df.columns:
        utc_series = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
        utc_dates = utc_series.dt.date
        date_mask = utc_series.notna()
        if start_date is not None:
            start_val = pd.Timestamp(start_date).date()
            date_mask &= utc_dates >= start_val
        if end_date is not None:
            end_val = pd.Timestamp(end_date).date()
            date_mask &= utc_dates <= end_val
        mask &= date_mask

    return df[mask].copy()

