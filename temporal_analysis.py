import re
import pandas as pd


_CREATION_PATTERN = r"\bcreat(?:e|ed|ion)\b"
_ACCESS_PATTERN = r"\baccess(?:ed)?\b"
_TIMESTOMP_PATTERN = (
    r"creation time (?:was )?changed|\btimestomp\b|"
    r"previouscreationutctime|newcreationutctime"
)
_EMPTY_ENTITY_TOKENS = {"", "nan", "none", "nat"}
_TIMESTAMP_SNIPPET_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?"
)


def _clean_entity_series(series: pd.Series) -> pd.Series:
    """Normalize optional entity keys so blank values are treated as missing."""
    cleaned = series.fillna("").astype(str).str.strip()
    return cleaned.where(~cleaned.str.lower().isin(_EMPTY_ENTITY_TOKENS), other=pd.NA)


def _extract_timestomp_delta_note(text: str) -> str:
    """Extract a neutral shift summary when two timestamps appear in a timestomp record."""
    matches = _TIMESTAMP_SNIPPET_RE.findall(text)
    if len(matches) < 2:
        return ""
    try:
        prev_ts = pd.Timestamp(matches[0])
        new_ts = pd.Timestamp(matches[1])
    except (ValueError, TypeError):
        return ""
    if pd.isna(prev_ts) or pd.isna(new_ts):
        return ""

    if prev_ts.tzinfo is None and new_ts.tzinfo is not None:
        prev_ts = prev_ts.tz_localize(new_ts.tzinfo)
    elif prev_ts.tzinfo is not None and new_ts.tzinfo is None:
        new_ts = new_ts.tz_localize(prev_ts.tzinfo)

    delta_seconds = (prev_ts - new_ts).total_seconds()
    days = abs(delta_seconds) / 86400.0
    if delta_seconds > 0:
        return (
            f" Reported creation time shifted backward by {days:.1f} day(s) "
            f"({matches[0]} -> {matches[1]})."
        )
    if delta_seconds < 0:
        return (
            f" Reported creation time shifted forward by {days:.1f} day(s) "
            f"({matches[0]} -> {matches[1]})."
        )
    return ""


def _creation_mask(df: pd.DataFrame) -> pd.Series:
    """Return boolean mask of creation events, excluding creation-time-changed audit logs."""
    descriptions = df["event_description"].fillna("").astype(str)
    is_creation = descriptions.str.contains(_CREATION_PATTERN, case=False, regex=True)
    is_timestomp_log = descriptions.str.contains(_TIMESTOMP_PATTERN, case=False, regex=True)
    return is_creation & ~is_timestomp_log


def estimate_cross_source_offsets(
    df: pd.DataFrame,
    min_shared_entities: int = 3,
    tolerance_seconds: float = 2.0,
) -> pd.DataFrame:
    """
    Estimate pairwise clock offsets between sources that record creation of the same entities.

    Uses the median difference across shared entities when at least `min_shared_entities`
    are available so constant clock drift is separated from isolated per-file outliers.
    """
    columns = [
        "source_a",
        "source_b",
        "shared_entities",
        "median_offset_seconds",
        "expected_offset_seconds",
        "offset_assumed_zero",
        "outlier_entities",
    ]
    if (
        df.empty
        or "timestamp_utc" not in df.columns
        or "entity_key" not in df.columns
        or "source_type" not in df.columns
    ):
        return pd.DataFrame(columns=columns)

    valid = df[df["timestamp_utc"].notna()].copy()
    if valid.empty:
        return pd.DataFrame(columns=columns)

    valid["_clean_entity"] = _clean_entity_series(valid["entity_key"])
    valid["_clean_source"] = valid["source_type"].fillna("").astype(str).str.strip()
    creations = valid[
        _creation_mask(valid)
        & valid["_clean_entity"].notna()
        & (valid["_clean_source"] != "")
    ]
    if creations.empty:
        return pd.DataFrame(columns=columns)

    # Earliest creation timestamp per (entity, source)
    per_entity_source = (
        creations.groupby(["_clean_entity", "_clean_source"], as_index=False)["timestamp_utc"]
        .min()
    )

    pair_diffs = {}
    for entity, group in per_entity_source.groupby("_clean_entity"):
        if len(group) < 2:
            continue
        rows = group.sort_values("_clean_source").to_dict("records")
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                src_a = rows[i]["_clean_source"]
                src_b = rows[j]["_clean_source"]
                diff_sec = (rows[j]["timestamp_utc"] - rows[i]["timestamp_utc"]).total_seconds()
                pair_diffs.setdefault((src_a, src_b), []).append((entity, diff_sec))

    summary_rows = []
    for (src_a, src_b), entries in sorted(pair_diffs.items()):
        diffs = pd.Series([d for _, d in entries], dtype="float64")
        median_offset = float(diffs.median())
        assumed_zero = len(entries) < min_shared_entities
        expected_offset = 0.0 if assumed_zero else median_offset
        outliers = sum(
            1 for _, diff_sec in entries if abs(diff_sec - expected_offset) > tolerance_seconds
        )
        summary_rows.append(
            {
                "source_a": src_a,
                "source_b": src_b,
                "shared_entities": len(entries),
                "median_offset_seconds": round(median_offset, 3),
                "expected_offset_seconds": round(expected_offset, 3),
                "offset_assumed_zero": assumed_zero,
                "outlier_entities": outliers,
            }
        )

    return pd.DataFrame(summary_rows, columns=columns)


def detect_temporal_conflicts(
    df,
    min_shared_entities: int = 3,
    cross_source_tolerance_seconds: float = 2.0,
):
    """
    Detect rule-based temporal inconsistencies on records with valid UTC timestamps.

    Flags:
    - Timestamp manipulation indicator: logged creation-time modification (e.g., Sysmon Event ID 2).
    - Potential ordering conflict: access event occurs before earliest creation for same entity.
    - Related ordering conflict: creation event occurring after a flagged access event for same entity.
    - Cross-source mismatch: creation timestamp deviates from pairwise cross-source clock offset.
    - Duplicate candidate: matching source, description, timestamp (and entity_key if present).
    """
    out = df.copy()
    out["temporal_flag"] = "No conflict detected"
    out["temporal_reason"] = ""

    if out.empty:
        return out

    # --------------------------------------------------
    # 1. Detect logged timestamp manipulation indicators (e.g., Sysmon Event ID 2)
    # --------------------------------------------------
    desc_series = (
        out["event_description"].fillna("").astype(str)
        if "event_description" in out.columns
        else pd.Series("", index=out.index)
    )
    notes_series = (
        out["notes"].fillna("").astype(str)
        if "notes" in out.columns
        else pd.Series("", index=out.index)
    )
    combined_text = desc_series + " " + notes_series
    timestomp_mask = combined_text.str.contains(_TIMESTOMP_PATTERN, case=False, regex=True)

    for idx in out.index[timestomp_mask]:
        delta_note = _extract_timestomp_delta_note(combined_text.at[idx])
        out.at[idx, "temporal_flag"] = "Timestamp manipulation indicator"
        out.at[idx, "temporal_reason"] = (
            "Logged creation-time modification indicator detected."
            f"{delta_note} Verify source event log and filesystem metadata."
        )

    if "timestamp_utc" not in out.columns:
        return out

    valid = out[out["timestamp_utc"].notna()].copy()
    if valid.empty:
        return out

    # --------------------------------------------------
    # 2. Detect potential ordering conflicts & related creation events
    # Only compare events with valid UTC timestamps and non-empty entity_key.
    # --------------------------------------------------
    if "entity_key" in valid.columns:
        valid["_clean_entity"] = _clean_entity_series(valid["entity_key"])
        valid_creation_mask = _creation_mask(valid)
        valid_access_mask = (
            valid["event_description"]
            .fillna("")
            .astype(str)
            .str.contains(_ACCESS_PATTERN, case=False, regex=True)
        )

        for entity, group in valid.dropna(subset=["_clean_entity"]).groupby("_clean_entity"):
            creations = group[valid_creation_mask.loc[group.index]]
            accesses = group[valid_access_mask.loc[group.index]]

            if creations.empty or accesses.empty:
                continue

            earliest_creation = creations["timestamp_utc"].min()
            flagged_access_times = []

            for idx, row in accesses.iterrows():
                if row["timestamp_utc"] < earliest_creation:
                    if out.at[idx, "temporal_flag"] == "No conflict detected":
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
        # 3. Detect cross-source creation-time mismatches
        # Separate constant clock drift (median across >=3 shared files)
        # from isolated per-entity anomalies.
        # --------------------------------------------------
        offsets_df = estimate_cross_source_offsets(
            valid,
            min_shared_entities=min_shared_entities,
            tolerance_seconds=cross_source_tolerance_seconds,
        )
        if not offsets_df.empty and "source_type" in valid.columns:
            expected_by_pair = {
                (r["source_a"], r["source_b"]): (
                    r["expected_offset_seconds"],
                    r["offset_assumed_zero"],
                    r["shared_entities"],
                )
                for _, r in offsets_df.iterrows()
            }

            creations_valid = valid[
                valid_creation_mask & valid["_clean_entity"].notna()
            ].copy()
            creations_valid["_clean_source"] = (
                creations_valid["source_type"].fillna("").astype(str).str.strip()
            )
            creations_valid = creations_valid[creations_valid["_clean_source"] != ""]

            for entity, group in creations_valid.groupby("_clean_entity"):
                distinct_sources = sorted(group["_clean_source"].unique())
                if len(distinct_sources) < 2:
                    continue

                by_src = {
                    src: group[group["_clean_source"] == src]
                    for src in distinct_sources
                }
                for i in range(len(distinct_sources)):
                    for j in range(i + 1, len(distinct_sources)):
                        src_a = distinct_sources[i]
                        src_b = distinct_sources[j]
                        expected_offset, assumed_zero, shared_n = expected_by_pair[(src_a, src_b)]
                        ts_a = by_src[src_a]["timestamp_utc"].min()
                        ts_b = by_src[src_b]["timestamp_utc"].min()
                        diff_sec = (ts_b - ts_a).total_seconds()
                        residual = abs(diff_sec - expected_offset)

                        if residual > cross_source_tolerance_seconds:
                            offset_note = (
                                "expected 0.0s (<3 shared entities)"
                                if assumed_zero
                                else f"expected ~{expected_offset:+.1f}s median offset across {shared_n} shared entities"
                            )
                            reason = (
                                f"Cross-source creation time difference between {src_a} and {src_b} "
                                f"for '{entity}' is {diff_sec:+.1f}s ({offset_note}). "
                                "Compare both original sources."
                            )
                            for idx in list(by_src[src_a].index) + list(by_src[src_b].index):
                                if out.at[idx, "temporal_flag"] == "No conflict detected":
                                    out.at[idx, "temporal_flag"] = "Cross-source mismatch"
                                    out.at[idx, "temporal_reason"] = reason

    # --------------------------------------------------
    # 4. Detect duplicate candidates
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
