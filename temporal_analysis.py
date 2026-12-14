from bisect import bisect_left, bisect_right
import re
import pandas as pd

from nlp_analysis import (
    classify_event_descriptions,
    find_semantic_near_duplicate_pairs,
)


_CREATION_RE = re.compile(r"\bcreat(?:e|ed|ion)\b", re.IGNORECASE)
_ACCESS_RE = re.compile(r"\baccess(?:ed)?\b", re.IGNORECASE)
_MODIFY_RE = re.compile(r"\bmodif(?:y|ied|ication)\b", re.IGNORECASE)
_DELETE_RE = re.compile(
    r"\bdelet(?:e|ed|ion)\b|\bremoved?\b|\bunlinked?\b|\bwiped?\b",
    re.IGNORECASE,
)
_TIMESTOMP_RE = re.compile(
    r"creation time (?:was )?changed|\btimestomp\b|"
    r"previouscreationutctime|newcreationutctime",
    re.IGNORECASE,
)
_CLOCK_CHANGE_RE = re.compile(
    r"system time was changed|clock(?: time)? (?:was )?changed|"
    r"event id 4616|\b4616\b|ntp time jump|system clock adjusted",
    re.IGNORECASE,
)
_NTFS_SI_RE = re.compile(r"\$STANDARD_INFORMATION|\$SI\b|\bSI_CREATION\b", re.IGNORECASE)
_NTFS_FN_RE = re.compile(r"\$FILE_NAME|\$FN\b|\bFN_CREATION\b", re.IGNORECASE)

_EMPTY_ENTITY_TOKENS = {"", "nan", "none", "nat"}
_EPOCH_CUTOFF_UTC = pd.Timestamp("1970-01-02 00:00:00", tz="UTC")
_TIMESTAMP_SNIPPET_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?"
)


def _match_regex_series(series: pd.Series, pattern: re.Pattern) -> pd.Series:
    """Evaluate a compiled regex over unique string values and map back to the full series."""
    cleaned = series.fillna("").astype(str)
    uniques = cleaned.unique()
    matched_map = {val: bool(pattern.search(val)) for val in uniques}
    return cleaned.map(matched_map).astype(bool)


def _clean_entity_series(series: pd.Series) -> pd.Series:
    """Normalize optional entity keys so blank values are treated as missing."""
    cleaned = series.fillna("").astype(str).str.strip()
    return cleaned.where(~cleaned.str.lower().isin(_EMPTY_ENTITY_TOKENS), other=pd.NA)


def _normalize_entity_series(series: pd.Series) -> pd.Series:
    """Canonicalize entity keys (slashes, casing) for cross-source correlation while preserving pd.NA."""
    cleaned = _clean_entity_series(series)
    normed = (
        cleaned.fillna("")
        .astype(str)
        .str.replace("\\", "/", regex=False)
        .str.replace(r"/+", "/", regex=True)
        .str.lower()
    )
    normed = normed.apply(lambda v: v[:-1] if len(v) > 1 and v.endswith("/") else v)
    return normed.where(cleaned.notna(), other=pd.NA)


def _append_triggered_rule(out: pd.DataFrame, indices, rule_id: str) -> None:
    """Record a triggered rule ID in `triggered_rules` without duplicating existing entries."""
    if not rule_id:
        return
    for idx in indices:
        existing = str(out.at[idx, "triggered_rules"]) if "triggered_rules" in out.columns else ""
        parts = [p.strip() for p in existing.split(",") if p.strip()]
        if rule_id not in parts:
            parts.append(rule_id)
            out.at[idx, "triggered_rules"] = ", ".join(parts)


def _apply_rule_hit(
    out: pd.DataFrame,
    indices,
    flag: str,
    reason,
    confidence: str,
    rule_id: str,
) -> None:
    """Record `rule_id` for all matched rows and set primary flag fields where still unflagged."""
    idx_list = list(indices)
    if not idx_list:
        return
    _append_triggered_rule(out, idx_list, rule_id)
    unflagged = [idx for idx in idx_list if out.at[idx, "temporal_flag"] == "No conflict detected"]
    if not unflagged:
        return
    if isinstance(reason, pd.Series):
        for idx in unflagged:
            out.at[idx, "temporal_flag"] = flag
            out.at[idx, "temporal_reason"] = str(reason.loc[idx])
            out.at[idx, "confidence"] = confidence
            out.at[idx, "rule_id"] = rule_id
    else:
        out.loc[unflagged, "temporal_flag"] = flag
        out.loc[unflagged, "temporal_reason"] = str(reason)
        out.loc[unflagged, "confidence"] = confidence
        out.loc[unflagged, "rule_id"] = rule_id


def _extract_clock_anchor_times(valid: pd.DataFrame) -> list[pd.Timestamp]:
    """Return sorted unique UTC timestamps of logged system clock-change anchors."""
    if valid.empty or "timestamp_utc" not in valid.columns:
        return []
    desc = (
        valid["event_description"].fillna("").astype(str)
        if "event_description" in valid.columns
        else pd.Series("", index=valid.index)
    )
    notes = (
        valid["notes"].fillna("").astype(str)
        if "notes" in valid.columns
        else pd.Series("", index=valid.index)
    )
    mask = (
        (_match_regex_series(desc, _CLOCK_CHANGE_RE) | _match_regex_series(notes, _CLOCK_CHANGE_RE))
        & ~(_match_regex_series(desc, _TIMESTOMP_RE) | _match_regex_series(notes, _TIMESTOMP_RE))
        & valid["timestamp_utc"].notna()
    )
    if not mask.any():
        return []
    return sorted(valid.loc[mask, "timestamp_utc"].drop_duplicates().tolist())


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
    descriptions = df["event_description"]
    is_creation = _match_regex_series(descriptions, _CREATION_RE)
    is_timestomp_log = _match_regex_series(descriptions, _TIMESTOMP_RE)
    is_clock_log = _match_regex_series(descriptions, _CLOCK_CHANGE_RE)
    return is_creation & ~is_timestomp_log & ~is_clock_log


def _effective_creation_mask(
    df: pd.DataFrame,
    enable_nlp: bool = True,
    nlp_confidence_threshold: float = 0.70,
) -> pd.Series:
    """Return regex-based or high-confidence NLP creation mask, excluding audit logs."""
    base_mask = _creation_mask(df)
    if not enable_nlp or df.empty:
        return base_mask

    descriptions = df["event_description"].fillna("").astype(str)
    non_audit = (
        ~_match_regex_series(descriptions, _TIMESTOMP_RE)
        & ~_match_regex_series(descriptions, _CLOCK_CHANGE_RE)
    )
    if "nlp_predicted_action" in df.columns and "nlp_action_confidence" in df.columns:
        actions = df["nlp_predicted_action"].fillna("other").astype(str)
        confs = pd.to_numeric(df["nlp_action_confidence"], errors="coerce").fillna(0.0)
    else:
        unique_descs = descriptions.unique().tolist()
        u_preds, u_confs = classify_event_descriptions(unique_descs)
        pred_map = dict(zip(unique_descs, u_preds))
        conf_map = dict(zip(unique_descs, u_confs))
        actions = descriptions.map(pred_map)
        confs = descriptions.map(conf_map).astype(float)

    nlp_create = non_audit & (actions == "create") & (confs >= nlp_confidence_threshold)
    return base_mask | nlp_create


def _build_creation_source_pairs(
    valid: pd.DataFrame,
    enable_nlp: bool = True,
    nlp_confidence_threshold: float = 0.70,
    anchor_times: list[pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Build vectorized (entity, source_a, source_b, diff_sec, clock_regime) pairs for shared creation events."""
    if (
        valid.empty
        or "entity_key" not in valid.columns
        or "source_type" not in valid.columns
        or "timestamp_utc" not in valid.columns
    ):
        return pd.DataFrame()

    clean_entity = _clean_entity_series(valid["entity_key"])
    norm_entity = _normalize_entity_series(valid["entity_key"])
    clean_source = valid["source_type"].fillna("").astype(str).str.strip()
    creation_mask = _effective_creation_mask(
        valid,
        enable_nlp=enable_nlp,
        nlp_confidence_threshold=nlp_confidence_threshold,
    )
    creations = valid[
        creation_mask & norm_entity.notna() & (clean_source != "")
    ].copy()
    if creations.empty:
        return pd.DataFrame()

    creations["_norm_entity"] = norm_entity.loc[creations.index]
    creations["_clean_entity"] = clean_entity.loc[creations.index]
    creations["_clean_source"] = clean_source.loc[creations.index]

    per_entity_source = (
        creations.groupby(["_norm_entity", "_clean_source"], as_index=False)
        .agg(timestamp_utc=("timestamp_utc", "min"), _clean_entity=("_clean_entity", "first"))
    )
    source_counts = per_entity_source.groupby("_norm_entity")["_clean_source"].transform("count")
    multi_source = per_entity_source[source_counts >= 2]
    if multi_source.empty:
        return pd.DataFrame()

    pairs = multi_source.merge(
        multi_source,
        on="_norm_entity",
        suffixes=("_a", "_b"),
    )
    pairs = pairs[pairs["_clean_source_a"] < pairs["_clean_source_b"]].copy()
    if pairs.empty:
        return pd.DataFrame()

    pairs["_clean_entity"] = pairs["_clean_entity_a"]
    pairs = pairs.drop(columns=["_clean_entity_a", "_clean_entity_b"])
    pairs["diff_sec"] = (
        pairs["timestamp_utc_b"] - pairs["timestamp_utc_a"]
    ).dt.total_seconds()
    if anchor_times:
        earliest_ts = pairs[["timestamp_utc_a", "timestamp_utc_b"]].min(axis=1)
        pairs["clock_regime"] = earliest_ts.map(lambda ts: bisect_right(anchor_times, ts))
    else:
        pairs["clock_regime"] = 0
    return pairs


def estimate_cross_source_offsets(
    df: pd.DataFrame,
    min_shared_entities: int = 3,
    tolerance_seconds: float = 2.0,
    enable_nlp: bool = True,
    nlp_confidence_threshold: float = 0.70,
    segment_by_clock_anchors: bool = True,
) -> pd.DataFrame:
    """
    Estimate pairwise clock offsets between sources that record creation of the same entities.

    Uses the median difference across shared entities when at least `min_shared_entities`
    are available so constant clock drift is separated from isolated per-file outliers.
    When clock-change anchors are present and `segment_by_clock_anchors` is True, offsets
    are segmented per clock regime (before/after each anchor timestamp).
    """
    base_columns = [
        "source_a",
        "source_b",
        "shared_entities",
        "median_offset_seconds",
        "expected_offset_seconds",
        "offset_assumed_zero",
        "outlier_entities",
    ]
    if df.empty or "timestamp_utc" not in df.columns:
        return pd.DataFrame(columns=base_columns)

    valid = df[df["timestamp_utc"].notna()]
    anchor_times = _extract_clock_anchor_times(valid) if segment_by_clock_anchors else []
    pairs = _build_creation_source_pairs(
        valid,
        enable_nlp=enable_nlp,
        nlp_confidence_threshold=nlp_confidence_threshold,
        anchor_times=anchor_times,
    )
    if pairs.empty:
        return pd.DataFrame(columns=base_columns)

    group_cols = ["clock_regime", "_clean_source_a", "_clean_source_b"]
    stats = (
        pairs.groupby(group_cols, as_index=False)["diff_sec"]
        .agg(shared_entities="count", median_offset_seconds="median")
    )
    stats["offset_assumed_zero"] = stats["shared_entities"] < min_shared_entities
    stats["expected_offset_seconds"] = stats["median_offset_seconds"].where(
        ~stats["offset_assumed_zero"], 0.0
    )

    pairs_with_expected = pairs.merge(
        stats[group_cols + ["expected_offset_seconds"]],
        on=group_cols,
        how="left",
    )
    pairs_with_expected["is_outlier"] = (
        (pairs_with_expected["diff_sec"] - pairs_with_expected["expected_offset_seconds"]).abs()
        > tolerance_seconds
    )
    outlier_counts = (
        pairs_with_expected.groupby(group_cols, as_index=False)[
            "is_outlier"
        ]
        .sum()
        .rename(columns={"is_outlier": "outlier_entities"})
    )

    summary = stats.merge(
        outlier_counts,
        on=group_cols,
        how="left",
    ).rename(columns={"_clean_source_a": "source_a", "_clean_source_b": "source_b"})
    summary["median_offset_seconds"] = summary["median_offset_seconds"].round(3)
    summary["expected_offset_seconds"] = summary["expected_offset_seconds"].round(3)
    summary["outlier_entities"] = summary["outlier_entities"].astype(int)

    if anchor_times:
        columns = ["clock_regime"] + base_columns
        return summary.sort_values(["clock_regime", "source_a", "source_b"])[columns].reset_index(drop=True)
    return summary.sort_values(["source_a", "source_b"])[base_columns].reset_index(drop=True)


def estimate_event_drift_adjustment(
    event_row,
    offsets_df: pd.DataFrame,
    anchor_times: list[pd.Timestamp] | None = None,
) -> dict:
    """
    Compute a drift-adjusted UTC timestamp for a single event relative to a paired baseline source.

    Returns empty values when no reliable (>=min_shared_entities) baseline offset applies.
    """
    empty_res = {
        "drift_reference_source": "",
        "estimated_source_offset_seconds": None,
        "timestamp_utc_drift_adjusted": "",
    }
    if offsets_df is None or offsets_df.empty:
        return empty_res

    ts_val = pd.to_datetime(event_row.get("timestamp_utc"), utc=True, errors="coerce")
    src = str(event_row.get("source_type", "") or "").strip()
    if pd.isna(ts_val) or not src:
        return empty_res

    candidates = offsets_df[~offsets_df["offset_assumed_zero"].astype(bool)].copy()
    if candidates.empty:
        return empty_res

    if "clock_regime" in candidates.columns and anchor_times:
        regime = bisect_right(anchor_times, ts_val)
        regime_cands = candidates[candidates["clock_regime"] == regime]
        if not regime_cands.empty:
            candidates = regime_cands

    as_b = candidates[candidates["source_b"] == src].sort_values(
        ["shared_entities", "source_a"], ascending=[False, True]
    )
    if not as_b.empty:
        best = as_b.iloc[0]
        offset_sec = float(best["expected_offset_seconds"])
        adjusted = ts_val - pd.Timedelta(seconds=offset_sec)
        return {
            "drift_reference_source": str(best["source_a"]),
            "estimated_source_offset_seconds": round(offset_sec, 3),
            "timestamp_utc_drift_adjusted": str(adjusted),
        }

    as_a = candidates[candidates["source_a"] == src].sort_values(
        ["shared_entities", "source_b"], ascending=[False, True]
    )
    if not as_a.empty:
        best = as_a.iloc[0]
        offset_sec = -float(best["expected_offset_seconds"])
        adjusted = ts_val - pd.Timedelta(seconds=offset_sec)
        return {
            "drift_reference_source": str(best["source_b"]),
            "estimated_source_offset_seconds": round(offset_sec, 3),
            "timestamp_utc_drift_adjusted": str(adjusted),
        }

    return empty_res


def detect_temporal_conflicts(
    df,
    min_shared_entities: int = 3,
    cross_source_tolerance_seconds: float = 2.0,
    near_duplicate_tolerance_seconds: float = 5.0,
    reference_time=None,
    future_tolerance_hours: float = 24.0,
    enable_nlp: bool = True,
    nlp_confidence_threshold: float = 0.70,
    semantic_similarity_threshold: float = 0.78,
):
    """
    Detect rule-based and NLP-assisted temporal inconsistencies on records with valid UTC timestamps.

    Flags:
    - Timestamp manipulation indicator: logged creation-time modification or NTFS $SI < $FN creation.
    - Clock-change anchor: logged system clock change event (e.g., Windows Event ID 4616).
    - Epoch/future anomaly: Unix epoch-zero timestamp or timestamp past reference acquisition time.
    - Potential ordering conflict: access or modification occurs before earliest creation (or after deletion) for same entity.
    - Related ordering conflict: creation event occurring after a flagged access/modification for same entity.
    - Cross-source mismatch: creation timestamp deviates from pairwise cross-source clock offset.
    - Duplicate candidate: matching source, description, timestamp (and entity_key if present).
    - Near-duplicate candidate: matching or semantically similar description within `near_duplicate_tolerance_seconds`.
    """
    out = df.copy()
    out["temporal_flag"] = "No conflict detected"
    out["temporal_reason"] = ""
    out["confidence"] = "None"
    out["rule_id"] = ""
    out["triggered_rules"] = ""
    out["nlp_predicted_action"] = "other"
    out["nlp_action_confidence"] = 0.0

    if out.empty:
        return out

    desc_series = (
        out["event_description"].fillna("").astype(str)
        if "event_description" in out.columns
        else pd.Series("", index=out.index)
    )
    if enable_nlp:
        unique_descs = desc_series.unique().tolist()
        u_preds, u_confs = classify_event_descriptions(unique_descs)
        pred_map = dict(zip(unique_descs, u_preds))
        conf_map = dict(zip(unique_descs, u_confs))
        out["nlp_predicted_action"] = desc_series.map(pred_map)
        out["nlp_action_confidence"] = desc_series.map(conf_map).astype(float)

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

    desc_timestomp = _match_regex_series(desc_series, _TIMESTOMP_RE)
    notes_timestomp = _match_regex_series(notes_series, _TIMESTOMP_RE)
    timestomp_mask = desc_timestomp | notes_timestomp

    desc_clock = _match_regex_series(desc_series, _CLOCK_CHANGE_RE)
    notes_clock = _match_regex_series(notes_series, _CLOCK_CHANGE_RE)
    clock_change_mask = (desc_clock | notes_clock) & ~timestomp_mask

    # --------------------------------------------------
    # 1. Logged timestamp manipulation indicators (e.g., Sysmon Event ID 2)
    # --------------------------------------------------
    if timestomp_mask.any():
        for idx in out.index[timestomp_mask]:
            combined_one = f"{desc_series.at[idx]} {notes_series.at[idx]}"
            delta_note = _extract_timestomp_delta_note(combined_one)
            _apply_rule_hit(
                out,
                [idx],
                "Timestamp manipulation indicator",
                (
                    "Logged creation-time modification indicator detected."
                    f"{delta_note} Verify source event log and filesystem metadata."
                ),
                "High",
                "RULE_TIMESTOMP_LOG",
            )

    # --------------------------------------------------
    # 2. System clock-change anchors (e.g., Event ID 4616)
    # --------------------------------------------------
    if clock_change_mask.any():
        _apply_rule_hit(
            out,
            out.index[clock_change_mask],
            "Clock-change anchor",
            (
                "Logged system clock change anchor detected. Compare nearby events "
                "before and after this time for clock-jump effects."
            ),
            "Medium",
            "RULE_CLOCK_CHANGE_ANCHOR",
        )

    if "timestamp_utc" not in out.columns:
        return out

    valid_mask = out["timestamp_utc"].notna()
    if not valid_mask.any():
        return out

    valid = out[valid_mask].copy()

    # --------------------------------------------------
    # 3. Epoch-zero and future-dated timestamps
    # --------------------------------------------------
    epoch_mask = valid["timestamp_utc"] <= _EPOCH_CUTOFF_UTC
    if epoch_mask.any():
        _apply_rule_hit(
            out,
            valid.index[epoch_mask],
            "Epoch/future anomaly",
            (
                "Timestamp is at or near the Unix epoch (1970-01-01), which commonly "
                "indicates an uninitialized or zeroed metadata field."
            ),
            "Medium",
            "RULE_EPOCH_ZERO_TIMESTAMP",
        )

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

    future_mask = valid["timestamp_utc"] > future_cutoff
    if future_mask.any():
        _apply_rule_hit(
            out,
            valid.index[future_mask],
            "Epoch/future anomaly",
            (
                f"Timestamp occurs after reference time ({ref_ts.strftime('%Y-%m-%d %H:%M:%S UTC')}). "
                "Verify system clock or timezone offset."
            ),
            "Medium",
            "RULE_FUTURE_TIMESTAMP",
        )

    # --------------------------------------------------
    # 4. NTFS $STANDARD_INFORMATION vs $FILE_NAME creation check
    # --------------------------------------------------
    ntfs_flagged_entities = set()
    if "entity_key" in valid.columns:
        valid["_clean_entity"] = _clean_entity_series(valid["entity_key"])
        valid["_norm_entity"] = _normalize_entity_series(valid["entity_key"])
        valid_desc = desc_series.loc[valid.index]
        valid_notes = notes_series.loc[valid.index]
        valid_src = source_series.loc[valid.index]

        is_creation_raw = _match_regex_series(valid_desc, _CREATION_RE)
        non_audit = ~desc_timestomp.loc[valid.index] & ~desc_clock.loc[valid.index]
        valid_creation_mask = is_creation_raw & non_audit
        has_entity = valid["_norm_entity"].notna()

        is_si = (
            _match_regex_series(valid_desc, _NTFS_SI_RE)
            | _match_regex_series(valid_notes, _NTFS_SI_RE)
            | _match_regex_series(valid_src, _NTFS_SI_RE)
        )
        is_fn = (
            _match_regex_series(valid_desc, _NTFS_FN_RE)
            | _match_regex_series(valid_notes, _NTFS_FN_RE)
            | _match_regex_series(valid_src, _NTFS_FN_RE)
        )

        si_creations = valid[valid_creation_mask & has_entity & is_si & ~is_fn]
        fn_creations = valid[valid_creation_mask & has_entity & is_fn & ~is_si]

        if not si_creations.empty and not fn_creations.empty:
            fn_min_map = fn_creations.groupby("_norm_entity")["timestamp_utc"].min()
            si_fn_time = si_creations["_norm_entity"].map(fn_min_map)
            si_mismatch_mask = si_fn_time.notna() & (si_creations["timestamp_utc"] < si_fn_time)

            for idx in si_creations.index[si_mismatch_mask]:
                norm_ent = valid.at[idx, "_norm_entity"]
                disp_ent = valid.at[idx, "_clean_entity"]
                ntfs_flagged_entities.add(norm_ent)
                _apply_rule_hit(
                    out,
                    [idx],
                    "Timestamp manipulation indicator",
                    (
                        f"NTFS $STANDARD_INFORMATION creation time precedes $FILE_NAME creation time "
                        f"for entity '{disp_ent}'; potential silent timestomping indicator."
                    ),
                    "High",
                    "RULE_NTFS_SI_FN_MISMATCH",
                )

        # --------------------------------------------------
        # 5. Vectorized ordering conflicts (access/modify before creation, or after deletion)
        # --------------------------------------------------
        nlp_actions = out.loc[valid.index, "nlp_predicted_action"]
        nlp_confs = out.loc[valid.index, "nlp_action_confidence"]
        nlp_high = enable_nlp & (nlp_confs >= nlp_confidence_threshold) & non_audit

        regex_access = _match_regex_series(valid_desc, _ACCESS_RE) & non_audit
        regex_modify = _match_regex_series(valid_desc, _MODIFY_RE) & non_audit
        regex_delete = _match_regex_series(valid_desc, _DELETE_RE) & non_audit

        nlp_create = nlp_high & (nlp_actions == "create")
        nlp_access = nlp_high & (nlp_actions == "access") & ~regex_access & ~regex_modify & ~regex_delete
        nlp_modify = nlp_high & (nlp_actions == "modify") & ~regex_access & ~regex_modify & ~regex_delete
        nlp_delete = nlp_high & (nlp_actions == "delete") & ~regex_access & ~regex_modify & ~regex_delete

        valid_creation_or_nlp = valid_creation_mask | nlp_create
        valid_access_mask = regex_access | nlp_access
        valid_modify_mask = regex_modify | nlp_modify
        valid_delete_mask = regex_delete | nlp_delete

        creations = valid[valid_creation_or_nlp & has_entity]
        if not creations.empty:
            earliest_creation_map = creations.groupby("_norm_entity")["timestamp_utc"].min()
            earliest_creation_per_row = valid["_norm_entity"].map(earliest_creation_map)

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

            access_assign_idx = valid.index[access_conflict]
            if len(access_assign_idx) > 0:
                is_nlp_acc = nlp_access.loc[access_assign_idx]
                regex_acc_idx = access_assign_idx[~is_nlp_acc]
                nlp_acc_idx = access_assign_idx[is_nlp_acc]
                if len(regex_acc_idx) > 0:
                    _apply_rule_hit(
                        out,
                        regex_acc_idx,
                        "Potential ordering conflict",
                        (
                            "Access precedes the earliest recorded creation for entity '"
                            + valid.loc[regex_acc_idx, "_clean_entity"].astype(str)
                            + "'. Verify source semantics."
                        ),
                        "Medium",
                        "RULE_ORDER_ACCESS_BEFORE_CREATE",
                    )
                if len(nlp_acc_idx) > 0:
                    _apply_rule_hit(
                        out,
                        nlp_acc_idx,
                        "Potential ordering conflict",
                        (
                            "Access (NLP-classified action, confidence="
                            + out.loc[nlp_acc_idx, "nlp_action_confidence"].astype(str)
                            + ") precedes the earliest recorded creation for entity '"
                            + valid.loc[nlp_acc_idx, "_clean_entity"].astype(str)
                            + "'. Verify source semantics."
                        ),
                        "Medium",
                        "RULE_ORDER_ACCESS_BEFORE_CREATE_NLP",
                    )

            modify_assign_idx = valid.index[modify_conflict]
            if len(modify_assign_idx) > 0:
                is_nlp_mod = nlp_modify.loc[modify_assign_idx]
                regex_mod_idx = modify_assign_idx[~is_nlp_mod]
                nlp_mod_idx = modify_assign_idx[is_nlp_mod]
                if len(regex_mod_idx) > 0:
                    _apply_rule_hit(
                        out,
                        regex_mod_idx,
                        "Potential ordering conflict",
                        (
                            "Modification precedes the earliest recorded creation for entity '"
                            + valid.loc[regex_mod_idx, "_clean_entity"].astype(str)
                            + "'. Verify source semantics."
                        ),
                        "Medium",
                        "RULE_ORDER_MODIFY_BEFORE_CREATE",
                    )
                if len(nlp_mod_idx) > 0:
                    _apply_rule_hit(
                        out,
                        nlp_mod_idx,
                        "Potential ordering conflict",
                        (
                            "Modification (NLP-classified action, confidence="
                            + out.loc[nlp_mod_idx, "nlp_action_confidence"].astype(str)
                            + ") precedes the earliest recorded creation for entity '"
                            + valid.loc[nlp_mod_idx, "_clean_entity"].astype(str)
                            + "'. Verify source semantics."
                        ),
                        "Medium",
                        "RULE_ORDER_MODIFY_BEFORE_CREATE_NLP",
                    )

            any_prior_conflict = access_conflict | modify_conflict
            if any_prior_conflict.any():
                earliest_flagged_map = (
                    valid[any_prior_conflict]
                    .groupby("_norm_entity")["timestamp_utc"]
                    .min()
                )
                earliest_flagged_per_row = valid["_norm_entity"].map(earliest_flagged_map)
                related_mask = (
                    valid_creation_or_nlp
                    & has_entity
                    & earliest_flagged_per_row.notna()
                    & (valid["timestamp_utc"] > earliest_flagged_per_row)
                )
                related_idx = valid.index[related_mask]
                if len(related_idx) > 0:
                    _apply_rule_hit(
                        out,
                        related_idx,
                        "Related ordering conflict",
                        (
                            "This creation event occurs after an access or modification event "
                            "for the same entity that was flagged for review. "
                            "Review both source records."
                        ),
                        "Low",
                        "RULE_ORDER_RELATED_CREATION",
                    )

        # 5b. Post-deletion ordering conflicts (access/modify after deletion without re-creation)
        deletions = valid[valid_delete_mask & has_entity]
        if not deletions.empty:
            del_times_by_ent: dict[str, list[pd.Timestamp]] = {
                ent: sorted(grp["timestamp_utc"].tolist())
                for ent, grp in deletions.groupby("_norm_entity")
            }
            create_times_by_ent: dict[str, list[pd.Timestamp]] = (
                {
                    ent: sorted(grp["timestamp_utc"].tolist())
                    for ent, grp in creations.groupby("_norm_entity")
                }
                if not creations.empty
                else {}
            )
            post_del_candidates = valid[
                (valid_access_mask | valid_modify_mask)
                & ~valid_delete_mask
                & has_entity
                & valid["_norm_entity"].isin(del_times_by_ent)
            ]
            for idx, row in post_del_candidates.iterrows():
                norm_ent = row["_norm_entity"]
                disp_ent = row["_clean_entity"]
                ev_ts = row["timestamp_utc"]
                del_list = del_times_by_ent[norm_ent]
                del_pos = bisect_left(del_list, ev_ts)
                if del_pos == 0:
                    continue
                latest_del_ts = del_list[del_pos - 1]
                cr_list = create_times_by_ent.get(norm_ent, [])
                cr_pos = bisect_right(cr_list, ev_ts)
                if cr_pos > 0 and cr_list[cr_pos - 1] > latest_del_ts:
                    continue

                is_access_ev = bool(valid_access_mask.loc[idx])
                is_nlp_ev = bool(nlp_access.loc[idx]) if is_access_ev else bool(nlp_modify.loc[idx])
                action_word = "Access" if is_access_ev else "Modification"
                nlp_note = (
                    f" (NLP-classified action, confidence={out.at[idx, 'nlp_action_confidence']})"
                    if is_nlp_ev
                    else ""
                )
                if is_access_ev:
                    rule_name = (
                        "RULE_ORDER_ACCESS_AFTER_DELETE_NLP"
                        if is_nlp_ev
                        else "RULE_ORDER_ACCESS_AFTER_DELETE"
                    )
                else:
                    rule_name = (
                        "RULE_ORDER_MODIFY_AFTER_DELETE_NLP"
                        if is_nlp_ev
                        else "RULE_ORDER_MODIFY_AFTER_DELETE"
                    )
                _apply_rule_hit(
                    out,
                    [idx],
                    "Potential ordering conflict",
                    (
                        f"{action_word}{nlp_note} occurs after a recorded deletion for entity '{disp_ent}' "
                        "without an intervening creation event. Verify deletion/re-creation semantics."
                    ),
                    "Medium",
                    rule_name,
                )

        # --------------------------------------------------
        # 6. Vectorized cross-source creation-time mismatches
        # --------------------------------------------------
        anchor_times = _extract_clock_anchor_times(valid)
        pairs = _build_creation_source_pairs(
            valid,
            enable_nlp=enable_nlp,
            nlp_confidence_threshold=nlp_confidence_threshold,
            anchor_times=anchor_times,
        )
        if not pairs.empty:
            offsets_df = estimate_cross_source_offsets(
                valid,
                min_shared_entities=min_shared_entities,
                tolerance_seconds=cross_source_tolerance_seconds,
                enable_nlp=enable_nlp,
                nlp_confidence_threshold=nlp_confidence_threshold,
                segment_by_clock_anchors=True,
            )
            has_regimes = "clock_regime" in offsets_df.columns
            if has_regimes:
                pairs_eval = pairs.merge(
                    offsets_df,
                    left_on=["clock_regime", "_clean_source_a", "_clean_source_b"],
                    right_on=["clock_regime", "source_a", "source_b"],
                    how="left",
                )
            else:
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
                & (~pairs_eval["_norm_entity"].isin(ntfs_flagged_entities))
            ]

            if not anomalous.empty:
                creations_valid = valid[valid_creation_or_nlp & has_entity].copy()
                creations_valid["_clean_source"] = (
                    creations_valid["source_type"].fillna("").astype(str).str.strip()
                )
                entity_source_index = {}
                for (ent, src), grp in creations_valid.groupby(["_norm_entity", "_clean_source"]):
                    entity_source_index[(ent, src)] = list(grp.index)

                for _, row in anomalous.iterrows():
                    norm_ent = row["_norm_entity"]
                    src_a = row["source_a"]
                    src_b = row["source_b"]
                    assumed_zero = bool(row["offset_assumed_zero"])
                    shared_n = int(row["shared_entities"])
                    expected_offset = float(row["expected_offset_seconds"])
                    diff_sec = float(row["diff_sec"])
                    regime_note = (
                        f" in clock regime {int(row['clock_regime'])}"
                        if has_regimes
                        else ""
                    )

                    target_indices = entity_source_index.get((norm_ent, src_a), []) + entity_source_index.get(
                        (norm_ent, src_b), []
                    )
                    disp_ent = (
                        str(valid.at[target_indices[0], "_clean_entity"])
                        if target_indices
                        else norm_ent
                    )
                    offset_note = (
                        f"expected 0.0s (<{min_shared_entities} shared entities{regime_note})"
                        if assumed_zero
                        else f"expected ~{expected_offset:+.1f}s median offset across {shared_n} shared entities{regime_note}"
                    )
                    reason = (
                        f"Cross-source creation time difference between {src_a} and {src_b} "
                        f"for '{disp_ent}' is {diff_sec:+.1f}s ({offset_note}). "
                        "Compare both original sources."
                    )
                    conf = "Medium" if assumed_zero else "High"
                    _apply_rule_hit(
                        out,
                        target_indices,
                        "Cross-source mismatch",
                        reason,
                        conf,
                        "RULE_CROSS_SOURCE_OFFSET",
                    )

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
            comparable["_dup_entity"] = _normalize_entity_series(comparable["entity_key"]).fillna("")
            duplicate_columns.append("_dup_entity")

        duplicate_mask = comparable.duplicated(
            subset=duplicate_columns,
            keep=False,
        )
        dup_idx = comparable.index[duplicate_mask]
        if len(dup_idx) > 0:
            _apply_rule_hit(
                out,
                dup_idx,
                "Duplicate candidate",
                (
                    "Matching source, description, timestamp and entity. "
                    "Check original records before concluding duplication."
                ),
                "Low",
                "RULE_DUPLICATE_CANDIDATE",
            )

        # Fast integer-keyed near-duplicate detection on remaining unflagged records
        if near_duplicate_tolerance_seconds > 0:
            still_unflagged = comparable[
                out.loc[comparable.index, "temporal_flag"] == "No conflict detected"
            ]
            if len(still_unflagged) >= 2:
                group_cols = ["source_type", "event_description"]
                if "_dup_entity" in still_unflagged.columns:
                    group_cols.append("_dup_entity")
                repeated_mask = still_unflagged.duplicated(subset=group_cols, keep=False)
                candidates = still_unflagged[repeated_mask]
                if len(candidates) >= 2:
                    work_near = pd.DataFrame(
                        {
                            "_grp": candidates.groupby(group_cols, sort=False).ngroup(),
                            "_ts": candidates["timestamp_utc"],
                        },
                        index=candidates.index,
                    ).sort_values(["_grp", "_ts"])
                    diff_prev = work_near.groupby("_grp")["_ts"].diff().dt.total_seconds()
                    diff_next = -work_near.groupby("_grp")["_ts"].diff(-1).dt.total_seconds()
                    near_mask = (
                        ((diff_prev > 0) & (diff_prev <= near_duplicate_tolerance_seconds))
                        | ((diff_next > 0) & (diff_next <= near_duplicate_tolerance_seconds))
                    )
                    near_idx = work_near.index[near_mask]
                    if len(near_idx) > 0:
                        _apply_rule_hit(
                            out,
                            near_idx,
                            "Near-duplicate candidate",
                            (
                                f"Near-duplicate event within {near_duplicate_tolerance_seconds:.1f}s of a "
                                "matching source, description, and entity. Review both records."
                            ),
                            "Low",
                            "RULE_NEAR_DUPLICATE_CANDIDATE",
                        )

            # Semantic NLP near-duplicate grouping on remaining unflagged records
            if enable_nlp:
                still_semantic = comparable[
                    out.loc[comparable.index, "temporal_flag"] == "No conflict detected"
                ].copy()
                semantic_pairs = find_semantic_near_duplicate_pairs(
                    still_semantic,
                    time_tolerance_seconds=near_duplicate_tolerance_seconds,
                    similarity_threshold=semantic_similarity_threshold,
                )
                for idx_a, idx_b, sim in semantic_pairs:
                    for target_idx, partner_idx in ((idx_a, idx_b), (idx_b, idx_a)):
                        if out.at[target_idx, "temporal_flag"] == "No conflict detected":
                            partner_id = (
                                str(out.at[partner_idx, "event_id"])
                                if "event_id" in out.columns
                                else str(partner_idx)
                            )
                            _apply_rule_hit(
                                out,
                                [target_idx],
                                "Near-duplicate candidate",
                                (
                                    f"Semantically similar event to {partner_id} "
                                    f"(TF-IDF cosine similarity={sim:.3f}) within "
                                    f"{near_duplicate_tolerance_seconds:.1f}s. Review both records."
                                ),
                                "Low",
                                "RULE_NLP_SEMANTIC_NEAR_DUPLICATE",
                            )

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
            regime_prefix = (
                f"[Regime {int(r['clock_regime'])}] "
                if "clock_regime" in offsets_df.columns
                else ""
            )
            lines.append(
                f"- {regime_prefix}`{r['source_a']}` vs `{r['source_b']}`: "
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
            verdict = str(row.get("investigator_verdict", "") or "").strip()
            note = str(row.get("investigator_note", "") or "").strip()
            verdict_suffix = (
                f" | Analyst Verdict: {verdict}" + (f" ({note})" if note else "")
                if verdict and verdict != "Unreviewed"
                else ""
            )
            lines.append(
                f"- **{eid}** [{cat} | Confidence: {conf}{verdict_suffix}] (`{orig}` {tz}): {reason}"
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
