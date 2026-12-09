import re
import pandas as pd


_CREATION_PATTERN = r"\bcreat(?:e|ed|ion)\b"
_ACCESS_PATTERN = r"\baccess(?:ed)?\b"
_MODIFY_PATTERN = r"\bmodif(?:y|ied|ication)\b"
_TIMESTOMP_PATTERN = (
    r"creation time (?:was )?changed|\btimestomp\b|"
    r"previouscreationutctime|newcreationutctime"
)
_CLOCK_CHANGE_PATTERN = (
    r"system time was changed|clock(?: time)? (?:was )?changed|"
    r"event id 4616|\b4616\b|ntp time jump|system clock adjusted"
)
_NTFS_SI_PATTERN = r"\$STANDARD_INFORMATION|\$SI\b|\bSI_CREATION\b"
_NTFS_FN_PATTERN = r"\$FILE_NAME|\$FN\b|\bFN_CREATION\b"
_EMPTY_ENTITY_TOKENS = {"", "nan", "none", "nat"}
_EPOCH_CUTOFF_UTC = pd.Timestamp("1970-01-02 00:00:00", tz="UTC")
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
    """Return boolean mask of creation events, excluding audit/clock-change logs."""
    descriptions = df["event_description"].fillna("").astype(str)
    is_creation = descriptions.str.contains(_CREATION_PATTERN, case=False, regex=True)
    is_timestomp_log = descriptions.str.contains(_TIMESTOMP_PATTERN, case=False, regex=True)
    is_clock_log = descriptions.str.contains(_CLOCK_CHANGE_PATTERN, case=False, regex=True)
    return is_creation & ~is_timestomp_log & ~is_clock_log


def _build_creation_source_pairs(valid: pd.DataFrame) -> pd.DataFrame:
    """Build vectorized (entity, source_a, source_b, diff_sec) pairs for shared creation events."""
    if (
        valid.empty
        or "entity_key" not in valid.columns
        or "source_type" not in valid.columns
        or "timestamp_utc" not in valid.columns
    ):
        return pd.DataFrame()

    clean_entity = _clean_entity_series(valid["entity_key"])
    clean_source = valid["source_type"].fillna("").astype(str).str.strip()
    creations = valid[
        _creation_mask(valid) & clean_entity.notna() & (clean_source != "")
    ].copy()
    if creations.empty:
        return pd.DataFrame()

    creations["_clean_entity"] = clean_entity.loc[creations.index]
    creations["_clean_source"] = clean_source.loc[creations.index]

    per_entity_source = (
        creations.groupby(["_clean_entity", "_clean_source"], as_index=False)["timestamp_utc"]
        .min()
    )
    source_counts = per_entity_source.groupby("_clean_entity")["_clean_source"].transform("count")
    multi_source = per_entity_source[source_counts >= 2]
    if multi_source.empty:
        return pd.DataFrame()

    pairs = multi_source.merge(
        multi_source,
        on="_clean_entity",
        suffixes=("_a", "_b"),
    )
    pairs = pairs[pairs["_clean_source_a"] < pairs["_clean_source_b"]].copy()
    if pairs.empty:
        return pd.DataFrame()

    pairs["diff_sec"] = (
        pairs["timestamp_utc_b"] - pairs["timestamp_utc_a"]
    ).dt.total_seconds()
    return pairs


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
    if df.empty or "timestamp_utc" not in df.columns:
        return pd.DataFrame(columns=columns)

    valid = df[df["timestamp_utc"].notna()]
    pairs = _build_creation_source_pairs(valid)
    if pairs.empty:
        return pd.DataFrame(columns=columns)

    stats = (
        pairs.groupby(["_clean_source_a", "_clean_source_b"], as_index=False)["diff_sec"]
        .agg(shared_entities="count", median_offset_seconds="median")
    )
    stats["offset_assumed_zero"] = stats["shared_entities"] < min_shared_entities
    stats["expected_offset_seconds"] = stats["median_offset_seconds"].where(
        ~stats["offset_assumed_zero"], 0.0
    )

    pairs_with_expected = pairs.merge(
        stats[["_clean_source_a", "_clean_source_b", "expected_offset_seconds"]],
        on=["_clean_source_a", "_clean_source_b"],
        how="left",
    )
    pairs_with_expected["is_outlier"] = (
        (pairs_with_expected["diff_sec"] - pairs_with_expected["expected_offset_seconds"]).abs()
        > tolerance_seconds
    )
    outlier_counts = (
        pairs_with_expected.groupby(["_clean_source_a", "_clean_source_b"], as_index=False)[
            "is_outlier"
        ]
        .sum()
        .rename(columns={"is_outlier": "outlier_entities"})
    )

    summary = stats.merge(
        outlier_counts,
        on=["_clean_source_a", "_clean_source_b"],
        how="left",
    ).rename(columns={"_clean_source_a": "source_a", "_clean_source_b": "source_b"})
    summary["median_offset_seconds"] = summary["median_offset_seconds"].round(3)
    summary["expected_offset_seconds"] = summary["expected_offset_seconds"].round(3)
    summary["outlier_entities"] = summary["outlier_entities"].astype(int)
    return summary.sort_values(["source_a", "source_b"])[columns].reset_index(drop=True)


def detect_temporal_conflicts(
    df,
    min_shared_entities: int = 3,
    cross_source_tolerance_seconds: float = 2.0,
    near_duplicate_tolerance_seconds: float = 5.0,
    reference_time=None,
    future_tolerance_hours: float = 24.0,
):
    """
    Detect rule-based temporal inconsistencies on records with valid UTC timestamps.

    Flags:
    - Timestamp manipulation indicator: logged creation-time modification or NTFS $SI < $FN creation.
    - Clock-change anchor: logged system clock change event (e.g., Windows Event ID 4616).
    - Epoch/future anomaly: Unix epoch-zero timestamp or timestamp past reference acquisition time.
    - Potential ordering conflict: access or modification occurs before earliest creation for same entity.
    - Related ordering conflict: creation event occurring after a flagged access/modification for same entity.
    - Cross-source mismatch: creation timestamp deviates from pairwise cross-source clock offset.
    - Duplicate candidate: matching source, description, timestamp (and entity_key if present).
    - Near-duplicate candidate: matching source, description, entity within `near_duplicate_tolerance_seconds`.
    """
    out = df.copy()
    out["temporal_flag"] = "No conflict detected"
    out["temporal_reason"] = ""
    out["confidence"] = "None"
    out["rule_id"] = ""

    if out.empty:
        return out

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
    source_series = (
        out["source_type"].fillna("").astype(str)
        if "source_type" in out.columns
        else pd.Series("", index=out.index)
    )
    combined_text = desc_series + " " + notes_series
    combined_with_source = combined_text + " " + source_series

    # --------------------------------------------------
    # 1. Logged timestamp manipulation indicators (e.g., Sysmon Event ID 2)
    # --------------------------------------------------
    timestomp_mask = combined_text.str.contains(_TIMESTOMP_PATTERN, case=False, regex=True)
    if timestomp_mask.any():
        for idx in out.index[timestomp_mask]:
            delta_note = _extract_timestomp_delta_note(combined_text.at[idx])
            out.at[idx, "temporal_flag"] = "Timestamp manipulation indicator"
            out.at[idx, "temporal_reason"] = (
                "Logged creation-time modification indicator detected."
                f"{delta_note} Verify source event log and filesystem metadata."
            )
            out.at[idx, "confidence"] = "High"
            out.at[idx, "rule_id"] = "RULE_TIMESTOMP_LOG"

    # --------------------------------------------------
    # 2. System clock-change anchors (e.g., Event ID 4616)
    # --------------------------------------------------
    clock_change_mask = combined_text.str.contains(
        _CLOCK_CHANGE_PATTERN, case=False, regex=True
    ) & (out["temporal_flag"] == "No conflict detected")
    if clock_change_mask.any():
        clock_idx = out.index[clock_change_mask]
        out.loc[clock_idx, "temporal_flag"] = "Clock-change anchor"
        out.loc[clock_idx, "temporal_reason"] = (
            "Logged system clock change anchor detected. Compare nearby events "
            "before and after this time for clock-jump effects."
        )
        out.loc[clock_idx, "confidence"] = "Medium"
        out.loc[clock_idx, "rule_id"] = "RULE_CLOCK_CHANGE_ANCHOR"

    if "timestamp_utc" not in out.columns:
        return out

    valid_mask = out["timestamp_utc"].notna()
    if not valid_mask.any():
        return out

    valid = out[valid_mask].copy()

    # --------------------------------------------------
    # 3. Epoch-zero and future-dated timestamps
    # --------------------------------------------------
    unflagged_valid = out.loc[valid.index, "temporal_flag"] == "No conflict detected"
    epoch_mask = (valid["timestamp_utc"] <= _EPOCH_CUTOFF_UTC) & unflagged_valid
    if epoch_mask.any():
        epoch_idx = valid.index[epoch_mask]
        out.loc[epoch_idx, "temporal_flag"] = "Epoch/future anomaly"
        out.loc[epoch_idx, "temporal_reason"] = (
            "Timestamp is at or near the Unix epoch (1970-01-01), which commonly "
            "indicates an uninitialized or zeroed metadata field."
        )
        out.loc[epoch_idx, "confidence"] = "Medium"
        out.loc[epoch_idx, "rule_id"] = "RULE_EPOCH_ZERO_TIMESTAMP"

    ref_ts = (
        pd.Timestamp(reference_time)
        if reference_time is not None
        else pd.Timestamp.now("UTC")
    )
    if ref_ts.tzinfo is None:
        ref_ts = ref_ts.tz_localize("UTC")
    else:
        ref_ts = ref_ts.tz_convert("UTC")
    future_cutoff = ref_ts + pd.Timedelta(hours=future_tolerance_hours)

    unflagged_valid = out.loc[valid.index, "temporal_flag"] == "No conflict detected"
    future_mask = (valid["timestamp_utc"] > future_cutoff) & unflagged_valid
    if future_mask.any():
        future_idx = valid.index[future_mask]
        out.loc[future_idx, "temporal_flag"] = "Epoch/future anomaly"
        out.loc[future_idx, "temporal_reason"] = (
            f"Timestamp occurs after reference time ({ref_ts.strftime('%Y-%m-%d %H:%M:%S UTC')}). "
            "Verify system clock or timezone offset."
        )
        out.loc[future_idx, "confidence"] = "Medium"
        out.loc[future_idx, "rule_id"] = "RULE_FUTURE_TIMESTAMP"

    # --------------------------------------------------
    # 4. NTFS $STANDARD_INFORMATION vs $FILE_NAME creation check
    # --------------------------------------------------
    ntfs_flagged_entities = set()
    if "entity_key" in valid.columns:
        valid["_clean_entity"] = _clean_entity_series(valid["entity_key"])
        valid_creation_mask = _creation_mask(valid)
        has_entity = valid["_clean_entity"].notna()

        valid_text_src = combined_with_source.loc[valid.index]
        is_si = valid_text_src.str.contains(_NTFS_SI_PATTERN, case=False, regex=True)
        is_fn = valid_text_src.str.contains(_NTFS_FN_PATTERN, case=False, regex=True)

        si_creations = valid[valid_creation_mask & has_entity & is_si & ~is_fn]
        fn_creations = valid[valid_creation_mask & has_entity & is_fn & ~is_si]

        if not si_creations.empty and not fn_creations.empty:
            fn_min_map = fn_creations.groupby("_clean_entity")["timestamp_utc"].min()
            si_fn_time = si_creations["_clean_entity"].map(fn_min_map)
            si_mismatch_mask = si_fn_time.notna() & (si_creations["timestamp_utc"] < si_fn_time)

            for idx in si_creations.index[si_mismatch_mask]:
                ent = valid.at[idx, "_clean_entity"]
                ntfs_flagged_entities.add(ent)
                if out.at[idx, "temporal_flag"] == "No conflict detected":
                    out.at[idx, "temporal_flag"] = "Timestamp manipulation indicator"
                    out.at[idx, "temporal_reason"] = (
                        f"NTFS $STANDARD_INFORMATION creation time precedes $FILE_NAME creation time "
                        f"for entity '{ent}'; potential silent timestomping indicator."
                    )
                    out.at[idx, "confidence"] = "High"
                    out.at[idx, "rule_id"] = "RULE_NTFS_SI_FN_MISMATCH"

        # --------------------------------------------------
        # 5. Vectorized ordering conflicts (access or modification before earliest creation)
        # --------------------------------------------------
        valid_desc = valid["event_description"].fillna("").astype(str)
        is_clock_valid = valid_desc.str.contains(_CLOCK_CHANGE_PATTERN, case=False, regex=True)
        is_ts_valid = valid_desc.str.contains(_TIMESTOMP_PATTERN, case=False, regex=True)
        valid_access_mask = (
            valid_desc.str.contains(_ACCESS_PATTERN, case=False, regex=True)
            & ~is_clock_valid
            & ~is_ts_valid
        )
        valid_modify_mask = (
            valid_desc.str.contains(_MODIFY_PATTERN, case=False, regex=True)
            & ~is_clock_valid
            & ~is_ts_valid
        )

        creations = valid[valid_creation_mask & has_entity]
        if not creations.empty:
            earliest_creation_map = creations.groupby("_clean_entity")["timestamp_utc"].min()
            earliest_creation_per_row = valid["_clean_entity"].map(earliest_creation_map)
            unflagged_in_valid = out.loc[valid.index, "temporal_flag"] == "No conflict detected"

            access_conflict = (
                valid_access_mask
                & has_entity
                & earliest_creation_per_row.notna()
                & (valid["timestamp_utc"] < earliest_creation_per_row)
            )
            modify_conflict = (
                valid_modify_mask
                & ~valid_access_mask
                & has_entity
                & earliest_creation_per_row.notna()
                & (valid["timestamp_utc"] < earliest_creation_per_row)
            )

            access_assign_idx = valid.index[access_conflict & unflagged_in_valid]
            if len(access_assign_idx) > 0:
                out.loc[access_assign_idx, "temporal_flag"] = "Potential ordering conflict"
                out.loc[access_assign_idx, "temporal_reason"] = (
                    "Access precedes the earliest recorded creation for entity '"
                    + valid.loc[access_assign_idx, "_clean_entity"].astype(str)
                    + "'. Verify source semantics."
                )
                out.loc[access_assign_idx, "confidence"] = "Medium"
                out.loc[access_assign_idx, "rule_id"] = "RULE_ORDER_ACCESS_BEFORE_CREATE"

            modify_assign_idx = valid.index[modify_conflict & unflagged_in_valid]
            if len(modify_assign_idx) > 0:
                out.loc[modify_assign_idx, "temporal_flag"] = "Potential ordering conflict"
                out.loc[modify_assign_idx, "temporal_reason"] = (
                    "Modification precedes the earliest recorded creation for entity '"
                    + valid.loc[modify_assign_idx, "_clean_entity"].astype(str)
                    + "'. Verify source semantics."
                )
                out.loc[modify_assign_idx, "confidence"] = "Medium"
                out.loc[modify_assign_idx, "rule_id"] = "RULE_ORDER_MODIFY_BEFORE_CREATE"

            any_prior_conflict = access_conflict | modify_conflict
            if any_prior_conflict.any():
                earliest_flagged_map = (
                    valid[any_prior_conflict]
                    .groupby("_clean_entity")["timestamp_utc"]
                    .min()
                )
                earliest_flagged_per_row = valid["_clean_entity"].map(earliest_flagged_map)
                related_mask = (
                    valid_creation_mask
                    & has_entity
                    & earliest_flagged_per_row.notna()
                    & (valid["timestamp_utc"] > earliest_flagged_per_row)
                    & (out.loc[valid.index, "temporal_flag"] == "No conflict detected")
                )
                related_idx = valid.index[related_mask]
                if len(related_idx) > 0:
                    out.loc[related_idx, "temporal_flag"] = "Related ordering conflict"
                    out.loc[related_idx, "temporal_reason"] = (
                        "This creation event occurs after an access or modification event "
                        "for the same entity that was flagged for review. "
                        "Review both source records."
                    )
                    out.loc[related_idx, "confidence"] = "Low"
                    out.loc[related_idx, "rule_id"] = "RULE_ORDER_RELATED_CREATION"

        # --------------------------------------------------
        # 6. Vectorized cross-source creation-time mismatches
        # --------------------------------------------------
        pairs = _build_creation_source_pairs(valid)
        if not pairs.empty:
            offsets_df = estimate_cross_source_offsets(
                valid,
                min_shared_entities=min_shared_entities,
                tolerance_seconds=cross_source_tolerance_seconds,
            )
            pairs_eval = pairs.merge(
                offsets_df,
                left_on=["_clean_source_a", "_clean_source_b"],
                right_on=["source_a", "source_b"],
                how="left",
            )
            pairs_eval["residual"] = (
                pairs_eval["diff_sec"] - pairs_eval["expected_offset_seconds"]
            ).abs()
            anomalous = pairs_eval[
                (pairs_eval["residual"] > cross_source_tolerance_seconds)
                & (~pairs_eval["_clean_entity"].isin(ntfs_flagged_entities))
            ]

            if not anomalous.empty:
                creations_valid = valid[valid_creation_mask & has_entity].copy()
                creations_valid["_clean_source"] = (
                    creations_valid["source_type"].fillna("").astype(str).str.strip()
                )
                entity_source_index = {}
                for (ent, src), grp in creations_valid.groupby(["_clean_entity", "_clean_source"]):
                    entity_source_index[(ent, src)] = list(grp.index)

                for _, row in anomalous.iterrows():
                    ent = row["_clean_entity"]
                    src_a = row["source_a"]
                    src_b = row["source_b"]
                    assumed_zero = bool(row["offset_assumed_zero"])
                    shared_n = int(row["shared_entities"])
                    expected_offset = float(row["expected_offset_seconds"])
                    diff_sec = float(row["diff_sec"])

                    offset_note = (
                        "expected 0.0s (<3 shared entities)"
                        if assumed_zero
                        else f"expected ~{expected_offset:+.1f}s median offset across {shared_n} shared entities"
                    )
                    reason = (
                        f"Cross-source creation time difference between {src_a} and {src_b} "
                        f"for '{ent}' is {diff_sec:+.1f}s ({offset_note}). "
                        "Compare both original sources."
                    )
                    conf = "Medium" if assumed_zero else "High"
                    target_indices = entity_source_index.get((ent, src_a), []) + entity_source_index.get(
                        (ent, src_b), []
                    )
                    for idx in target_indices:
                        if out.at[idx, "temporal_flag"] == "No conflict detected":
                            out.at[idx, "temporal_flag"] = "Cross-source mismatch"
                            out.at[idx, "temporal_reason"] = reason
                            out.at[idx, "confidence"] = conf
                            out.at[idx, "rule_id"] = "RULE_CROSS_SOURCE_OFFSET"

    # --------------------------------------------------
    # 7. Vectorized duplicate & near-duplicate candidate detection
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
        dup_assign_idx = comparable.index[
            duplicate_mask & (out.loc[comparable.index, "temporal_flag"] == "No conflict detected")
        ]
        if len(dup_assign_idx) > 0:
            out.loc[dup_assign_idx, "temporal_flag"] = "Duplicate candidate"
            out.loc[dup_assign_idx, "temporal_reason"] = (
                "Matching source, description, timestamp and entity. "
                "Check original records before concluding duplication."
            )
            out.loc[dup_assign_idx, "confidence"] = "Low"
            out.loc[dup_assign_idx, "rule_id"] = "RULE_DUPLICATE_CANDIDATE"

        # Near-duplicate detection on remaining unflagged records
        if near_duplicate_tolerance_seconds > 0:
            still_unflagged = comparable[
                out.loc[comparable.index, "temporal_flag"] == "No conflict detected"
            ].copy()
            if len(still_unflagged) >= 2:
                group_cols = ["source_type", "event_description"]
                if "_dup_entity" in still_unflagged.columns:
                    group_cols.append("_dup_entity")
                sorted_near = still_unflagged.sort_values(group_cols + ["timestamp_utc"])
                diff_prev = sorted_near.groupby(group_cols)["timestamp_utc"].diff().dt.total_seconds()
                diff_next = (
                    -sorted_near.groupby(group_cols)["timestamp_utc"].diff(-1).dt.total_seconds()
                )
                near_mask = (
                    ((diff_prev > 0) & (diff_prev <= near_duplicate_tolerance_seconds))
                    | ((diff_next > 0) & (diff_next <= near_duplicate_tolerance_seconds))
                )
                near_idx = sorted_near.index[near_mask]
                if len(near_idx) > 0:
                    out.loc[near_idx, "temporal_flag"] = "Near-duplicate candidate"
                    out.loc[near_idx, "temporal_reason"] = (
                        f"Near-duplicate event within {near_duplicate_tolerance_seconds:.1f}s of a "
                        "matching source, description, and entity. Review both records."
                    )
                    out.loc[near_idx, "confidence"] = "Low"
                    out.loc[near_idx, "rule_id"] = "RULE_NEAR_DUPLICATE_CANDIDATE"

    return out


def generate_investigation_report(
    df: pd.DataFrame,
    offsets_df: pd.DataFrame | None = None,
    source_name: str = "uploaded.csv",
    sha256_hex: str = "",
    timezone_override_note: str = "",
) -> str:
    """Generate a structured Markdown investigation summary report without claiming tampering proof."""
    total = len(df)
    valid_utc = int(df["timestamp_utc"].notna().sum()) if "timestamp_utc" in df.columns else 0
    ts_issues = (
        int((df["timestamp_status"] != "OK").sum()) if "timestamp_status" in df.columns else 0
    )
    flagged = (
        df[df["requires_review"]]
        if "requires_review" in df.columns
        else df[df.get("temporal_flag", pd.Series("", index=df.index)) != "No conflict detected"]
    )

    lines = [
        "# Digital Forensic Timeline Investigation Report (Prototype)",
        "",
        f"- **Source file:** `{source_name}`",
    ]
    if sha256_hex:
        lines.append(f"- **Input SHA-256:** `{sha256_hex}`")
    lines.extend(
        [
            f"- **Total events processed:** {total}",
            f"- **Events with valid UTC timestamps:** {valid_utc}",
            f"- **Timestamp validation issues:** {ts_issues}",
            f"- **Total events requiring review:** {len(flagged)}",
            "",
        ]
    )
    if timezone_override_note:
        lines.append(f"> **Timezone Override Notice:** {timezone_override_note}")
        lines.append("")
    lines.extend(
        [
            "> **Note:** Flags indicate rule-based temporal anomalies or metadata issues for investigator review. They do not establish tampering or malicious intent on their own.",
            "",
        ]
    )

    if offsets_df is not None and not offsets_df.empty:
        lines.append("## Estimated Cross-Source Clock Offsets")
        lines.append("")
        for _, r in offsets_df.iterrows():
            lines.append(
                f"- `{r['source_a']}` vs `{r['source_b']}`: "
                f"shared={r['shared_entities']}, median={r['median_offset_seconds']}s, "
                f"expected={r['expected_offset_seconds']}s, outliers={r['outlier_entities']}"
            )
        lines.append("")

    lines.append("## Events Requiring Review")
    lines.append("")
    if flagged.empty:
        lines.append("No events were flagged by the current rules.")
    else:
        for _, row in flagged.head(200).iterrows():
            eid = row.get("event_id", "")
            cat = row.get("review_category", row.get("temporal_flag", ""))
            conf = row.get("confidence", "")
            reason = row.get("temporal_reason") or row.get("timestamp_status", "")
            orig = row.get("timestamp_original", "")
            tz = row.get("timezone", "")
            lines.append(
                f"- **{eid}** [{cat} | Confidence: {conf}] (`{orig}` {tz}): {reason}"
            )

    return "\n".join(lines) + "\n"


def filter_events(
    df,
    event_id_query="",
    description_query="",
    source_types=None,
    review_categories=None,
    entity_keys=None,
    confidences=None,
    start_date=None,
    end_date=None,
):
    """
    Filter processed forensic event records by text queries, categories, confidence, and UTC date range.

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

    if confidences and "confidence" in df.columns:
        mask &= df["confidence"].fillna("None").astype(str).isin(confidences)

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
