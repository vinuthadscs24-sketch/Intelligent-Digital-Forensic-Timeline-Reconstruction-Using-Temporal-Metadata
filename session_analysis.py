"""Temporal sessionization (1D time-gap clustering), burst detection, MAD scoring, and sequence correlation."""

from __future__ import annotations

import pandas as pd

from temporal_analysis import _build_creation_source_pairs, _clean_entity_series


_FLAG_WEIGHTS = {
    "Timestamp manipulation indicator": 70,
    "Cross-source mismatch": 55,
    "Potential ordering conflict": 50,
    "Clock-change anchor": 45,
    "Epoch/future anomaly": 40,
    "Related ordering conflict": 25,
    "Duplicate candidate": 15,
    "Near-duplicate candidate": 15,
}


def cluster_temporal_sessions(
    df: pd.DataFrame,
    gap_seconds: float = 60.0,
    burst_min_events: int = 10,
    burst_rate_threshold: float = 2.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Group valid UTC events into temporal activity sessions via 1D time-gap clustering
    (equivalent to 1D DBSCAN with eps = gap_seconds).

    Returns (annotated_df, sessions_summary_df).
    """
    out = df.copy()
    out["session_id"] = "Unassigned"
    out["is_burst_session"] = False

    session_cols = [
        "session_id",
        "start_utc",
        "end_utc",
        "duration_seconds",
        "event_count",
        "events_per_second",
        "unique_sources",
        "unique_entities",
        "flagged_events",
        "is_burst",
        "burst_reason",
    ]
    if out.empty or "timestamp_utc" not in out.columns:
        return out, pd.DataFrame(columns=session_cols)

    valid_mask = out["timestamp_utc"].notna()
    if not valid_mask.any():
        return out, pd.DataFrame(columns=session_cols)

    valid = out.loc[valid_mask].sort_values("timestamp_utc").copy()
    deltas = valid["timestamp_utc"].diff().dt.total_seconds().fillna(0.0)
    session_nums = (deltas > gap_seconds).cumsum() + 1
    valid["_session_num"] = session_nums
    valid["session_id"] = valid["_session_num"].map(lambda n: f"S{int(n):03d}")

    if "entity_key" in valid.columns:
        valid["_clean_ent"] = _clean_entity_series(valid["entity_key"])
    else:
        valid["_clean_ent"] = pd.NA

    if "requires_review" in valid.columns:
        valid["_is_flagged"] = valid["requires_review"].astype(bool)
    elif "temporal_flag" in valid.columns:
        valid["_is_flagged"] = valid["temporal_flag"] != "No conflict detected"
    else:
        valid["_is_flagged"] = False

    grouped = valid.groupby(["_session_num", "session_id"], as_index=False)
    sessions_df = grouped.agg(
        start_utc=("timestamp_utc", "min"),
        end_utc=("timestamp_utc", "max"),
        event_count=("timestamp_utc", "count"),
        unique_sources=("source_type", "nunique"),
        unique_entities=("_clean_ent", "nunique"),
        flagged_events=("_is_flagged", "sum"),
    )
    sessions_df["duration_seconds"] = (
        (sessions_df["end_utc"] - sessions_df["start_utc"])
        .dt.total_seconds()
        .clip(lower=0.0)
        .round(3)
    )
    effective_dur = sessions_df["duration_seconds"].clip(lower=1.0)
    sessions_df["events_per_second"] = (sessions_df["event_count"] / effective_dur).round(3)
    sessions_df["is_burst"] = (
        (sessions_df["event_count"] >= burst_min_events)
        & (sessions_df["events_per_second"] >= burst_rate_threshold)
    )
    sessions_df["burst_reason"] = ""
    burst_mask = sessions_df["is_burst"]
    if burst_mask.any():
        sessions_df.loc[burst_mask, "burst_reason"] = (
            "High-density burst ("
            + sessions_df.loc[burst_mask, "event_count"].astype(str)
            + " events in "
            + sessions_df.loc[burst_mask, "duration_seconds"].astype(str)
            + "s; "
            + sessions_df.loc[burst_mask, "events_per_second"].astype(str)
            + " ev/s)"
        )

    burst_sessions = set(sessions_df.loc[burst_mask, "session_id"])
    out.loc[valid.index, "session_id"] = valid["session_id"]
    out.loc[valid.index, "is_burst_session"] = valid["session_id"].isin(burst_sessions)

    sessions_df = sessions_df.sort_values("_session_num").drop(columns=["_session_num"])
    return out, sessions_df[session_cols].reset_index(drop=True)


def compute_cross_source_mad_scores(
    df: pd.DataFrame,
    min_shared_entities: int = 3,
    z_threshold: float = 3.5,
) -> pd.DataFrame:
    """
    Compute robust Modified Z-scores using Median Absolute Deviation (MAD)
    on cross-source creation time differences:
      M_i = 0.6745 * (diff_i - median) / max(MAD, 1.0)
    """
    cols = [
        "entity_key",
        "source_a",
        "source_b",
        "diff_seconds",
        "pair_median_seconds",
        "pair_mad_seconds",
        "modified_z_score",
        "mad_outlier",
    ]
    if df.empty or "timestamp_utc" not in df.columns:
        return pd.DataFrame(columns=cols)

    valid = df[df["timestamp_utc"].notna()]
    pairs = _build_creation_source_pairs(valid)
    if pairs.empty:
        return pd.DataFrame(columns=cols)

    pair_stats = (
        pairs.groupby(["_clean_source_a", "_clean_source_b"], as_index=False)["diff_sec"]
        .agg(shared_n="count", pair_median="median")
    )
    merged = pairs.merge(pair_stats, on=["_clean_source_a", "_clean_source_b"], how="left")
    merged["abs_dev"] = (merged["diff_sec"] - merged["pair_median"]).abs()
    mad_df = (
        merged.groupby(["_clean_source_a", "_clean_source_b"], as_index=False)["abs_dev"]
        .median()
        .rename(columns={"abs_dev": "pair_mad"})
    )
    merged = merged.merge(mad_df, on=["_clean_source_a", "_clean_source_b"], how="left")

    effective_median = merged["pair_median"].where(merged["shared_n"] >= min_shared_entities, 0.0)
    scale = merged["pair_mad"].clip(lower=1.0)
    merged["modified_z_score"] = (0.6745 * (merged["diff_sec"] - effective_median) / scale).round(3)
    merged["mad_outlier"] = merged["modified_z_score"].abs() > z_threshold

    result = merged.rename(
        columns={
            "_clean_entity": "entity_key",
            "_clean_source_a": "source_a",
            "_clean_source_b": "source_b",
            "diff_sec": "diff_seconds",
            "pair_median": "pair_median_seconds",
            "pair_mad": "pair_mad_seconds",
        }
    )
    result["diff_seconds"] = result["diff_seconds"].round(3)
    result["pair_median_seconds"] = result["pair_median_seconds"].round(3)
    result["pair_mad_seconds"] = result["pair_mad_seconds"].round(3)
    return result[cols].sort_values(
        ["mad_outlier", "modified_z_score"], ascending=[False, False]
    ).reset_index(drop=True)


def detect_session_sequences(
    df: pd.DataFrame,
    window_minutes: float = 30.0,
) -> pd.DataFrame:
    """
    Detect multi-step suspicious temporal chains within a short time window:
    - Clock-change anchor followed by file creation/modification/timestomp events
      within `window_minutes` (flags potential post-clock-change activity).
    """
    cols = [
        "sequence_id",
        "anchor_event_id",
        "anchor_time_utc",
        "window_end_utc",
        "related_event_count",
        "affected_entities",
        "pattern_summary",
    ]
    if (
        df.empty
        or "timestamp_utc" not in df.columns
        or "temporal_flag" not in df.columns
    ):
        return pd.DataFrame(columns=cols)

    valid = df[df["timestamp_utc"].notna()].sort_values("timestamp_utc").copy()
    if valid.empty:
        return pd.DataFrame(columns=cols)

    anchors = valid[valid["temporal_flag"] == "Clock-change anchor"]
    if anchors.empty:
        return pd.DataFrame(columns=cols)

    window_delta = pd.Timedelta(minutes=window_minutes)
    valid_times = valid["timestamp_utc"]
    seq_rows = []

    for seq_idx, (_, anchor_row) in enumerate(anchors.iterrows(), start=1):
        t0 = anchor_row["timestamp_utc"]
        t1 = t0 + window_delta
        in_win = valid[(valid_times > t0) & (valid_times <= t1)]
        if in_win.empty:
            continue

        desc_lower = in_win["event_description"].fillna("").astype(str).str.lower()
        interesting = in_win[
            desc_lower.str.contains(r"creat|modif|timestomp|logon|4624|4688", regex=True)
            | (in_win["temporal_flag"] != "No conflict detected")
        ]
        if interesting.empty:
            continue

        entities = []
        if "entity_key" in interesting.columns:
            cleaned = _clean_entity_series(interesting["entity_key"]).dropna().unique().tolist()
            entities = cleaned[:5]

        seq_rows.append(
            {
                "sequence_id": f"SEQ-{seq_idx:03d}",
                "anchor_event_id": str(anchor_row.get("event_id", "")),
                "anchor_time_utc": t0,
                "window_end_utc": t1,
                "related_event_count": int(len(interesting)),
                "affected_entities": ", ".join(str(e) for e in entities) or "-",
                "pattern_summary": (
                    f"Clock-change anchor {anchor_row.get('event_id', '')} followed by "
                    f"{len(interesting)} file/logon/flagged event(s) within {window_minutes:.0f} min."
                ),
            }
        )

    return pd.DataFrame(seq_rows, columns=cols)


def compute_risk_scores(
    df: pd.DataFrame,
    mad_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Assign a deterministic 0-100 composite `risk_score` and `risk_level` per event,
    and build an Entity Risk Leaderboard (`entity_risk_df`).
    """
    out = df.copy()
    if out.empty:
        out["risk_score"] = pd.Series(dtype="int64")
        out["risk_level"] = pd.Series(dtype="object")
        empty_ent = pd.DataFrame(
            columns=[
                "entity_key",
                "event_count",
                "flagged_count",
                "max_risk_score",
                "mean_risk_score",
                "distinct_sources",
                "rules_triggered",
                "risk_level",
            ]
        )
        return out, empty_ent

    scores = pd.Series(0, index=out.index, dtype="int64")

    if "temporal_flag" in out.columns:
        scores += out["temporal_flag"].map(_FLAG_WEIGHTS).fillna(0).astype("int64")

    if "timestamp_status" in out.columns:
        ts_issue = out["timestamp_status"] != "OK"
        scores += ts_issue.astype("int64") * 30

    if "timezone_check" in out.columns:
        tz_note = out["timezone_check"].fillna("").astype(str).str.strip() != ""
        scores += tz_note.astype("int64") * 10

    if "is_burst_session" in out.columns:
        scores += out["is_burst_session"].fillna(False).astype("int64") * 10

    if mad_df is not None and not mad_df.empty and "entity_key" in out.columns:
        mad_entities = set(
            mad_df.loc[mad_df["mad_outlier"], "entity_key"].dropna().astype(str)
        )
        if mad_entities:
            clean_ent = _clean_entity_series(out["entity_key"]).fillna("")
            is_mad = clean_ent.isin(mad_entities) & (
                out.get("temporal_flag", pd.Series("", index=out.index)) == "Cross-source mismatch"
            )
            scores += is_mad.astype("int64") * 10

    scores = scores.clip(lower=0, upper=100)
    out["risk_score"] = scores

    def _level(score: int) -> str:
        if score >= 70:
            return "Critical"
        if score >= 50:
            return "High"
        if score >= 30:
            return "Medium"
        if score > 0:
            return "Low"
        return "Normal"

    out["risk_level"] = out["risk_score"].map(_level)

    entity_cols = [
        "entity_key",
        "event_count",
        "flagged_count",
        "max_risk_score",
        "mean_risk_score",
        "distinct_sources",
        "rules_triggered",
        "risk_level",
    ]
    if "entity_key" not in out.columns:
        return out, pd.DataFrame(columns=entity_cols)

    work = out.copy()
    work["_clean_entity"] = _clean_entity_series(work["entity_key"])
    work = work[work["_clean_entity"].notna()]
    if work.empty:
        return out, pd.DataFrame(columns=entity_cols)

    if "requires_review" in work.columns:
        work["_is_flagged"] = work["requires_review"].astype(bool)
    else:
        work["_is_flagged"] = work["risk_score"] > 0

    if "rule_id" not in work.columns:
        work["rule_id"] = ""

    def _join_rules(series: pd.Series) -> str:
        vals = sorted({str(v).strip() for v in series if str(v).strip()})
        return ", ".join(vals)

    entity_df = (
        work.groupby("_clean_entity", as_index=False)
        .agg(
            event_count=("event_id", "count"),
            flagged_count=("_is_flagged", "sum"),
            max_risk_score=("risk_score", "max"),
            mean_risk_score=("risk_score", "mean"),
            distinct_sources=("source_type", "nunique"),
            rules_triggered=("rule_id", _join_rules),
        )
        .rename(columns={"_clean_entity": "entity_key"})
    )
    entity_df["mean_risk_score"] = entity_df["mean_risk_score"].round(1)
    entity_df["flagged_count"] = entity_df["flagged_count"].astype(int)
    entity_df["risk_level"] = entity_df["max_risk_score"].map(_level)
    entity_df = entity_df.sort_values(
        ["max_risk_score", "flagged_count", "event_count"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return out, entity_df[entity_cols]
