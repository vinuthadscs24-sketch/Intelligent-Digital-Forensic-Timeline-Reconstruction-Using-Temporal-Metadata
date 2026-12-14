"""Advanced forensic analytics: subsecond truncation, behavioral surprisal, and MITRE ATT&CK mapping."""

from __future__ import annotations

import math
import re
import pandas as pd


_SUBSEC_RE = re.compile(r"\.(\d{1,9})(?:Z|[+-]\d{2}:\d{2})?$")
_ACTION_SUBSEC_RE = re.compile(r"\b(?:creat|modif|access)", re.IGNORECASE)

_MITRE_RULES = (
    (
        "T1070.006",
        "Indicator Removal: Timestomping",
        {"RULE_TIMESTOMP_LOG", "RULE_NTFS_SI_FN_MISMATCH", "RULE_EPOCH_ZERO_TIMESTAMP"},
    ),
    (
        "T1070.006 / T1562",
        "System Clock Manipulation / Impair Defenses",
        {"RULE_CLOCK_CHANGE_ANCHOR"},
    ),
    (
        "T1070.006 (Triage)",
        "Temporal Ordering / Cross-Source Inconsistency",
        {
            "RULE_CROSS_SOURCE_OFFSET",
            "RULE_ORDER_ACCESS_BEFORE_CREATE",
            "RULE_ORDER_MODIFY_BEFORE_CREATE",
        },
    ),
)


def detect_subsecond_anomalies(
    df: pd.DataFrame,
    min_subsecond_samples: int = 5,
) -> pd.DataFrame:
    """
    Detect exact zero-subsecond creation/modification timestamps ONLY within sources
    that otherwise emit subsecond-precision timestamps (>= min_subsecond_samples).

    This prevents false positives on whole-second datasets.
    """
    out = df.copy()
    out["subsecond_anomaly"] = False
    out["subsecond_note"] = ""

    if (
        out.empty
        or "timestamp_original" not in out.columns
        or "source_type" not in out.columns
    ):
        return out

    raw_ts = out["timestamp_original"].fillna("").astype(str).str.strip()
    fracs = raw_ts.str.extract(_SUBSEC_RE)[0].fillna("")
    has_nonzero_subsec = fracs.str.contains(r"[1-9]", regex=True)

    subsec_counts = has_nonzero_subsec.groupby(
        out["source_type"].fillna("").astype(str)
    ).transform("sum")

    is_action = (
        out["event_description"]
        .fillna("")
        .astype(str)
        .str.contains(_ACTION_SUBSEC_RE)
        if "event_description" in out.columns
        else pd.Series(False, index=out.index)
    )
    valid_ts = (
        out["timestamp_status"] == "OK"
        if "timestamp_status" in out.columns
        else pd.Series(True, index=out.index)
    )

    suspect = (
        (subsec_counts >= min_subsecond_samples)
        & ~has_nonzero_subsec
        & is_action
        & valid_ts
    )
    if suspect.any():
        out.loc[suspect, "subsecond_anomaly"] = True
        out.loc[suspect, "subsecond_note"] = (
            "Zero/missing subsecond digits inside a subsecond-precision log source "
            "(potential SetFileTime/timestomping tell)."
        )
    return out


def compute_behavioral_surprisal(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute empirical hourly surprisal S(h) = -log2 P(h) over valid UTC events
    using Laplace-smoothed hourly probabilities.
    """
    out = df.copy()
    summary_cols = [
        "utc_hour",
        "event_count",
        "share_pct",
        "surprisal_bits",
        "is_rare_hour",
    ]
    if out.empty or "timestamp_utc" not in out.columns:
        out["behavioral_surprisal_bits"] = pd.Series(dtype="float64")
        return out, pd.DataFrame(columns=summary_cols)

    valid_mask = out["timestamp_utc"].notna()
    if not valid_mask.any():
        out["behavioral_surprisal_bits"] = 0.0
        return out, pd.DataFrame(columns=summary_cols)

    hours = out.loc[valid_mask, "timestamp_utc"].dt.hour
    counts = hours.value_counts().reindex(range(24), fill_value=0)
    total = int(counts.sum())

    # Laplace smoothing over 24 hours
    probs = (counts + 1.0) / (total + 24.0)
    surprisal_by_hour = probs.map(lambda p: round(-math.log2(p), 3))

    mean_s = float(surprisal_by_hour.mean())
    std_s = float(surprisal_by_hour.std()) if len(surprisal_by_hour) > 1 else 0.0
    threshold = mean_s + 1.5 * std_s

    summary_rows = []
    for hr in range(24):
        cnt = int(counts.loc[hr])
        if cnt == 0:
            continue
        share = round((cnt / total) * 100.0, 2)
        s_val = float(surprisal_by_hour.loc[hr])
        summary_rows.append(
            {
                "utc_hour": f"{hr:02d}:00",
                "event_count": cnt,
                "share_pct": share,
                "surprisal_bits": s_val,
                "is_rare_hour": (s_val >= threshold and share < 5.0),
            }
        )

    out["behavioral_surprisal_bits"] = 0.0
    out.loc[valid_mask, "behavioral_surprisal_bits"] = hours.map(surprisal_by_hour).astype(
        float
    )
    summary_df = pd.DataFrame(summary_rows, columns=summary_cols).sort_values(
        "surprisal_bits", ascending=False
    )
    return out, summary_df.reset_index(drop=True)


def map_mitre_attack(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Map deterministic rules and Windows Security / Sysmon Event IDs to MITRE ATT&CK techniques.
    """
    out = df.copy()
    summary_cols = [
        "technique_id",
        "technique_name",
        "event_count",
        "flagged_count",
        "sample_event_ids",
    ]
    if out.empty:
        out["mitre_technique"] = pd.Series(dtype="object")
        return out, pd.DataFrame(columns=summary_cols)

    tech_col = pd.Series("", index=out.index, dtype="object")
    tech_name_col = pd.Series("", index=out.index, dtype="object")

    rule_series = (
        out["rule_id"].fillna("").astype(str)
        if "rule_id" in out.columns
        else pd.Series("", index=out.index)
    )
    for tech_id, tech_name, rules in _MITRE_RULES:
        mask = rule_series.isin(rules) & (tech_col == "")
        if mask.any():
            tech_col.loc[mask] = tech_id
            tech_name_col.loc[mask] = tech_name

    if "subsecond_anomaly" in out.columns:
        sub_mask = out["subsecond_anomaly"].fillna(False).astype(bool) & (tech_col == "")
        if sub_mask.any():
            tech_col.loc[sub_mask] = "T1070.006"
            tech_name_col.loc[sub_mask] = "Indicator Removal: Timestomping"

    # Secondary Event ID / behavioral technique mapping (for unflagged or log events)
    eid_str = (
        out["event_id"].fillna("").astype(str).str.strip()
        if "event_id" in out.columns
        else pd.Series("", index=out.index)
    )
    desc_lower = (
        out["event_description"].fillna("").astype(str).str.lower()
        if "event_description" in out.columns
        else pd.Series("", index=out.index)
    )

    audit_clear = (eid_str.isin({"1102", "104"}) | desc_lower.str.contains("audit log was cleared")) & (
        tech_col == ""
    )
    if audit_clear.any():
        tech_col.loc[audit_clear] = "T1070.001"
        tech_name_col.loc[audit_clear] = "Indicator Removal: Clear Windows Event Logs"

    proc_create = (eid_str.isin({"4688"}) | desc_lower.str.contains("process created")) & (
        tech_col == ""
    )
    if proc_create.any():
        tech_col.loc[proc_create] = "T1059"
        tech_name_col.loc[proc_create] = "Command and Scripting Interpreter"

    logon_mask = (
        eid_str.isin({"4624", "4625", "4672"}) | desc_lower.str.contains("user login")
    ) & (tech_col == "")
    if logon_mask.any():
        tech_col.loc[logon_mask] = "T1078"
        tech_name_col.loc[logon_mask] = "Valid Accounts"

    out["mitre_technique"] = tech_col

    mapped = out[tech_col != ""].copy()
    if mapped.empty:
        return out, pd.DataFrame(columns=summary_cols)

    mapped["_tech_id"] = tech_col.loc[mapped.index]
    mapped["_tech_name"] = tech_name_col.loc[mapped.index]
    mapped["_is_flagged"] = (
        mapped["requires_review"].astype(bool)
        if "requires_review" in mapped.columns
        else False
    )

    rows = []
    for (tid, tname), grp in mapped.groupby(["_tech_id", "_tech_name"], sort=False):
        sample_ids = list(dict.fromkeys(grp["event_id"].astype(str).tolist()))[:6]
        rows.append(
            {
                "technique_id": tid,
                "technique_name": tname,
                "event_count": int(len(grp)),
                "flagged_count": int(grp["_is_flagged"].sum()),
                "sample_event_ids": ", ".join(sample_ids),
            }
        )

    summary_df = pd.DataFrame(rows, columns=summary_cols).sort_values(
        ["flagged_count", "event_count"], ascending=[False, False]
    )
    return out, summary_df.reset_index(drop=True)
