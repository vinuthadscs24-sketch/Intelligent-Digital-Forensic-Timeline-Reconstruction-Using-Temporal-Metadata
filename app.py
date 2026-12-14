
import hashlib
import io
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

from evaluate import evaluate_predictions
from ingestion import load_uploaded_evidence, merge_multi_timeline_csvs
from timestamp_validation import validate_timestamps
from temporal_analysis import (
    _extract_clock_anchor_times,
    _normalize_entity_series,
    detect_temporal_conflicts,
    estimate_cross_source_offsets,
    estimate_event_drift_adjustment,
    filter_events,
    generate_investigation_report,
)
from session_analysis import (
    cluster_temporal_sessions,
    compute_cross_source_mad_scores,
    compute_risk_scores,
    detect_session_sequences,
)
from advanced_forensics import (
    compute_behavioral_surprisal,
    detect_subsecond_anomalies,
    map_mitre_attack,
)
from visualizations import (
    build_activity_heatmap,
    build_before_after_comparison,
    build_provenance_graph,
)
from llm_summary import generate_verified_brief
from report_pdf import generate_pdf_report


# -----------------------------------------
# 1. Application setup
# -----------------------------------------

st.set_page_config(
    page_title="Digital Forensic Timeline",
    layout="wide",
)

st.title("Digital Forensic Timeline Analyzer")

st.caption(
    "Timestamp validation • Temporal analysis • "
    "Evidence review • Chronological reconstruction"
)

# -----------------------------------------
# 1B. Sidebar analysis threshold controls
# -----------------------------------------

with st.sidebar:
    st.header("Analysis Thresholds")
    st.caption("Tune rule and clustering parameters live.")
    session_gap_sec = float(
        st.slider(
            "Session gap (seconds)",
            min_value=10,
            max_value=300,
            value=60,
            step=10,
            key="cfg_session_gap",
        )
    )
    burst_min_events = int(
        st.slider(
            "Burst min events",
            min_value=3,
            max_value=50,
            value=10,
            step=1,
            key="cfg_burst_min_events",
        )
    )
    burst_rate_thresh = float(
        st.slider(
            "Burst rate threshold (events/sec)",
            min_value=0.5,
            max_value=10.0,
            value=2.0,
            step=0.5,
            key="cfg_burst_rate",
        )
    )
    cross_source_tol_sec = float(
        st.slider(
            "Cross-source tolerance (seconds)",
            min_value=0.5,
            max_value=30.0,
            value=2.0,
            step=0.5,
            key="cfg_cross_tol",
        )
    )
    near_dup_tol_sec = float(
        st.slider(
            "Near-duplicate window (seconds)",
            min_value=0.0,
            max_value=30.0,
            value=5.0,
            step=0.5,
            key="cfg_near_dup_tol",
        )
    )
    mad_z_thresh = float(
        st.slider(
            "MAD Z-score threshold",
            min_value=2.0,
            max_value=6.0,
            value=3.5,
            step=0.5,
            key="cfg_mad_z",
        )
    )
    seq_window_min = float(
        st.slider(
            "Clock-change sequence window (min)",
            min_value=5,
            max_value=120,
            value=30,
            step=5,
            key="cfg_seq_win",
        )
    )


# -----------------------------------------
# 2. Upload dataset
# -----------------------------------------

_DEMO_DATASETS = {
    "None (upload CSV above)": (None, None),
    "Sample Events (20 synthetic events)": (
        Path("data/sample_events.csv"),
        Path("data/ground_truth.csv"),
    ),
    "Sysmon Timestomp Demo (EVTX ID 2)": (
        Path("data/evtx_timestomp.csv"),
        Path("data/evtx_timestomp_truth.csv"),
    ),
    "Cross-Source Drift vs Outlier Demo": (
        Path("data/cross_source_demo.csv"),
        Path("data/cross_source_demo_truth.csv"),
    ),
}

u1, u2 = st.columns(2)
uploaded = u1.file_uploader(
    "Upload forensic events (CSV or raw Windows .evtx)",
    type=["csv", "evtx"],
)
uploaded_secondary = u2.file_uploader(
    "Optional: Upload 2nd timeline (CSV or .evtx) to merge & cross-compare",
    type=["csv", "evtx"],
    disabled=(uploaded is None),
)

demo_choice = st.selectbox(
    "Or load a built-in demo dataset",
    options=list(_DEMO_DATASETS.keys()),
    index=0,
    disabled=(uploaded is not None),
)

matched_truth_path = None
detected_formats = []
merge_meta = None

if uploaded is not None:
    try:
        raw_bytes = uploaded.getvalue()
        source_name = uploaded.name
    except Exception as e:
        st.error(f"Could not read uploaded file: {e}")
        st.stop()
else:
    demo_csv_path, demo_truth_path = _DEMO_DATASETS[demo_choice]
    if demo_csv_path is None:
        st.info(
            "Please upload a file (`.evtx`, Standard CSV, Plaso `psort`/`l2tcsv`, or Windows Event CSV) "
            "or pick a built-in demo dataset above to begin timeline reconstruction.\n\n"
            "**Required columns (standard CSV):** `event_id`, `source_type`, `event_description`, "
            "`timestamp_original`, `timezone`  \n"
            "**Optional columns:** `entity_key`, `notes`"
        )
        st.stop()
    raw_bytes = demo_csv_path.read_bytes()
    source_name = demo_csv_path.name
    matched_truth_path = demo_truth_path

try:
    if uploaded is not None and uploaded_secondary is not None:
        sec_bytes = uploaded_secondary.getvalue()
        file_sha256 = hashlib.sha256(raw_bytes + sec_bytes).hexdigest()
        raw_df, merge_meta = merge_multi_timeline_csvs(
            raw_bytes,
            sec_bytes,
            primary_name=uploaded.name,
            secondary_name=uploaded_secondary.name,
        )
        source_name = f"{uploaded.name} + {uploaded_secondary.name}"
        detected_formats = [merge_meta["primary_format"], merge_meta["secondary_format"]]
    else:
        file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        raw_df, fmt = load_uploaded_evidence(raw_bytes, filename=source_name)
        detected_formats = [fmt]

except Exception as e:
    st.error(f"Could not ingest evidence file: {e}")
    st.stop()


# -----------------------------------------
# 3. Validate required columns & display ingestion provenance
# -----------------------------------------

required = {
    "event_id",
    "source_type",
    "event_description",
    "timestamp_original",
    "timezone",
}

missing = required - set(raw_df.columns)

if missing:
    st.error(
        "Missing required columns: "
        + ", ".join(sorted(missing))
    )
    st.stop()

st.caption(f"Evidence file: `{source_name}` · SHA-256: `{file_sha256}`")
if any(f != "standard" for f in detected_formats):
    st.info(
        f"Auto-schema ingestion converted format(s) `{', '.join(detected_formats)}` "
        f"into the forensic timeline schema ({len(raw_df):,} rows)."
    )
if merge_meta is not None:
    st.info(
        f"Merged two timelines for cross-source comparison: "
        f"`{merge_meta['primary_rows']:,}` rows + `{merge_meta['secondary_rows']:,}` rows."
    )

# -----------------------------------------
# 3B. Optional investigator timezone override for UNKNOWN rows
# -----------------------------------------

_UNKNOWN_TZ_INPUT_TOKENS = {"", "nan", "none", "unknown"}
raw_tz_clean = raw_df["timezone"].fillna("").astype(str).str.strip()
unknown_tz_mask = raw_tz_clean.str.lower().isin(_UNKNOWN_TZ_INPUT_TOKENS)
unknown_tz_count = int(unknown_tz_mask.sum())

override_tz = ""
override_reason = ""
timezone_override_note = ""

if unknown_tz_count > 0:
    tz_label = (
        f"all {len(raw_df):,}"
        if unknown_tz_count == len(raw_df)
        else f"{unknown_tz_count:,} of {len(raw_df):,}"
    )
    with st.expander(
        f"Timezone settings ({tz_label} row(s) have unknown/blank timezone)",
        expanded=(unknown_tz_count == len(raw_df)),
    ):
        tz_c1, tz_c2, tz_c3 = st.columns([2, 2, 3])
        tz_choice = tz_c1.selectbox(
            "Handling for unknown/blank timezones",
            options=[
                "Strict (do not guess — keep UNKNOWN)",
                "+00:00",
                "+01:00",
                "+05:30",
                "-04:00",
                "-05:00",
                "-08:00",
                "Custom offset / IANA zone",
            ],
            key="tz_override_choice",
        )
        if tz_choice == "Custom offset / IANA zone":
            override_tz = tz_c2.text_input(
                "Custom timezone",
                placeholder="e.g. +02:00 or Europe/London",
                key="tz_override_custom",
            ).strip()
        elif tz_choice != "Strict (do not guess — keep UNKNOWN)":
            override_tz = tz_choice

        override_reason = tz_c3.text_input(
            "Reason for override (documented in audit trail & reports)",
            value="Host timezone supplied by investigator for triage",
            disabled=(override_tz == ""),
            key="tz_override_reason",
        ).strip() or "Host timezone supplied by investigator for triage"

if override_tz and unknown_tz_count > 0:
    if unknown_tz_count == len(raw_df):
        timezone_override_note = (
            f"Note: Timezone is currently unknown in all {len(raw_df):,} record(s), "
            f"and has been overridden to '{override_tz}' for triage "
            f"(Reason: {override_reason}). Normalized UTC timestamps depend on this assumed timezone."
        )
    else:
        timezone_override_note = (
            f"Note: Timezone was unknown/blank in {unknown_tz_count:,} of {len(raw_df):,} record(s), "
            f"and has been overridden to '{override_tz}' for triage "
            f"(Reason: {override_reason}). Normalized UTC timestamps for those rows depend on this assumed timezone."
        )
    st.warning(timezone_override_note)


# -----------------------------------------
# 4 & 5. Validate timestamps & detect conflicts (cached per file hash + tz override)
# -----------------------------------------

def _assign_review_metadata(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "temporal_flag" not in out.columns:
        out["temporal_flag"] = "No conflict detected"
    if "temporal_reason" not in out.columns:
        out["temporal_reason"] = ""
    if "timezone_check" not in out.columns:
        out["timezone_check"] = ""

    out["review_category"] = "Normal — parsed, not verified"
    timestamp_issues_mask = out["timestamp_status"] != "OK"
    out.loc[timestamp_issues_mask, "review_category"] = "Timestamp issue"

    flag_to_cat = {
        "Potential ordering conflict": "Ordering conflict",
        "Related ordering conflict": "Related event — review",
        "Duplicate candidate": "Duplicate candidate",
        "Near-duplicate candidate": "Near-duplicate candidate",
        "Cross-source mismatch": "Cross-source mismatch",
        "Clock-change anchor": "Clock-change anchor",
        "Epoch/future anomaly": "Epoch/future anomaly",
        "Timestamp manipulation indicator": "Timestamp manipulation indicator",
    }
    for flag_val, cat_val in flag_to_cat.items():
        out.loc[out["temporal_flag"] == flag_val, "review_category"] = cat_val

    out["requires_review"] = timestamp_issues_mask | out["temporal_flag"].isin(
        list(flag_to_cat.keys())
    )
    return out


cache_key = (
    file_sha256,
    override_tz or "STRICT",
    override_reason if override_tz else "",
    session_gap_sec,
    burst_min_events,
    burst_rate_thresh,
    cross_source_tol_sec,
    near_dup_tol_sec,
    mad_z_thresh,
    seq_window_min,
)
if (
    st.session_state.get("_cached_pipeline_key") == cache_key
    and "_cached_processed_df" in st.session_state
):
    df = st.session_state["_cached_processed_df"]
    sessions_df = st.session_state["_cached_sessions_df"]
    mad_df = st.session_state["_cached_mad_df"]
    entity_risk_df = st.session_state["_cached_entity_risk_df"]
    sequences_df = st.session_state["_cached_sequences_df"]
    behavioral_df = st.session_state["_cached_behavioral_df"]
    mitre_df = st.session_state["_cached_mitre_df"]
else:
    work_df = raw_df.copy()
    work_df["timestamp_original"] = (
        work_df["timestamp_original"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    work_df["timezone"] = raw_tz_clean
    if override_tz and unknown_tz_count > 0:
        work_df["timezone_original"] = raw_tz_clean
        work_df.loc[unknown_tz_mask, "timezone"] = override_tz

    try:
        work_df = validate_timestamps(work_df)
    except Exception as e:
        st.error(f"Timestamp validation failed: {e}")
        st.stop()

    if override_tz and unknown_tz_count > 0:
        overridden_note = (
            f"Investigator override applied to '{override_tz}' "
            f"(was unknown/blank; reason: {override_reason})"
        )
        existing_chk = work_df.loc[unknown_tz_mask, "timezone_check"].fillna("").astype(str)
        work_df.loc[unknown_tz_mask, "timezone_check"] = existing_chk.where(
            existing_chk == "", existing_chk + "; "
        ) + overridden_note

    try:
        work_df = detect_temporal_conflicts(
            work_df,
            cross_source_tolerance_seconds=cross_source_tol_sec,
            near_duplicate_tolerance_seconds=near_dup_tol_sec,
        )
    except Exception as e:
        st.error(f"Temporal analysis failed: {e}")
        st.stop()

    work_df = _assign_review_metadata(work_df)
    work_df = detect_subsecond_anomalies(work_df)
    work_df, behavioral_df = compute_behavioral_surprisal(work_df)
    work_df, mitre_df = map_mitre_attack(work_df)
    work_df, sessions_df = cluster_temporal_sessions(
        work_df,
        gap_seconds=session_gap_sec,
        burst_min_events=burst_min_events,
        burst_rate_threshold=burst_rate_thresh,
    )
    mad_df = compute_cross_source_mad_scores(work_df, z_threshold=mad_z_thresh)
    work_df, entity_risk_df = compute_risk_scores(work_df, mad_df=mad_df)
    sequences_df = detect_session_sequences(work_df, window_minutes=seq_window_min)

    st.session_state["_cached_pipeline_key"] = cache_key
    st.session_state["_cached_processed_df"] = work_df
    st.session_state["_cached_sessions_df"] = sessions_df
    st.session_state["_cached_mad_df"] = mad_df
    st.session_state["_cached_entity_risk_df"] = entity_risk_df
    st.session_state["_cached_sequences_df"] = sequences_df
    st.session_state["_cached_behavioral_df"] = behavioral_df
    st.session_state["_cached_mitre_df"] = mitre_df
    df = work_df

timestamp_issues = df["timestamp_status"] != "OK"


# -----------------------------------------
# 8. Summary metrics
# -----------------------------------------

review_count = int(df["requires_review"].sum())

valid_count = int(
    df["timestamp_utc"].notna().sum()
)

local_count = (
    int(df["timestamp_local"].notna().sum())
    if "timestamp_local" in df.columns
    else 0
)

ordering_count = int(
    (
        df["temporal_flag"]
        == "Potential ordering conflict"
    ).sum()
)

related_count = int(
    (
        df["temporal_flag"]
        == "Related ordering conflict"
    ).sum()
)

duplicate_count = int(
    (
        df["temporal_flag"]
        == "Duplicate candidate"
    ).sum()
)

timestomp_count = int(
    (
        df["temporal_flag"]
        == "Timestamp manipulation indicator"
    ).sum()
)

cross_source_count = int(
    (
        df["temporal_flag"]
        == "Cross-source mismatch"
    ).sum()
)

clock_anchor_count = int(
    (
        df["temporal_flag"]
        == "Clock-change anchor"
    ).sum()
)

epoch_future_count = int(
    (
        df["temporal_flag"]
        == "Epoch/future anomaly"
    ).sum()
)

near_duplicate_count = int(
    (
        df["temporal_flag"]
        == "Near-duplicate candidate"
    ).sum()
)


c1, c2, c3, c4 = st.columns(4)

c1.metric("Total events", len(df))
c2.metric("UTC timestamps", valid_count)
c3.metric("Events requiring review", review_count)
c4.metric(
    "Ordering conflicts",
    ordering_count + related_count,
)

st.caption(
    f"Parsed local timestamps: {local_count} · "
    f"Timestamp issues: {int(timestamp_issues.sum())} · "
    f"Timestomp indicators: {timestomp_count} · "
    f"Clock-change anchors: {clock_anchor_count} · "
    f"Epoch/future anomalies: {epoch_future_count} · "
    f"Cross-source mismatches: {cross_source_count} · "
    f"Ordering pairs: {ordering_count} primary, "
    f"{related_count} related · "
    f"Duplicates: {duplicate_count} exact, {near_duplicate_count} near"
)


# -----------------------------------------
# 9. Search and filtering
# -----------------------------------------

st.subheader("Search & Filter Events")

utc_dates_series = df["timestamp_utc"].dropna().dt.date
has_utc_dates = not utc_dates_series.empty
min_utc_date = utc_dates_series.min() if has_utc_dates else None
max_utc_date = utc_dates_series.max() if has_utc_dates else None


def _reset_filters():
    st.session_state["filter_event_id"] = ""
    st.session_state["filter_description"] = ""
    st.session_state["filter_sources"] = []
    st.session_state["filter_categories"] = []
    st.session_state["filter_entities"] = []
    st.session_state["filter_confidences"] = []
    st.session_state["filter_high_med_only"] = False
    st.session_state["filter_date_enabled"] = False
    if has_utc_dates:
        st.session_state["filter_date_range"] = (min_utc_date, max_utc_date)


if has_utc_dates and "filter_date_range" in st.session_state:
    cur_range = st.session_state["filter_date_range"]
    if (
        not isinstance(cur_range, (list, tuple))
        or len(cur_range) != 2
        or cur_range[0] < min_utc_date
        or cur_range[1] > max_utc_date
    ):
        st.session_state["filter_date_range"] = (min_utc_date, max_utc_date)

f1, f2, f3 = st.columns([2, 3, 1])

event_id_query = f1.text_input(
    "Search Event ID",
    placeholder="e.g. E016",
    key="filter_event_id",
)

description_query = f2.text_input(
    "Search Description",
    placeholder="e.g. accessed, created, login",
    key="filter_description",
)

f3.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
f3.button("Reset filters", on_click=_reset_filters, use_container_width=True)

source_options = sorted(
    {str(v).strip() for v in df["source_type"].dropna() if str(v).strip()}
)
category_options = [
    c
    for c in [
        "Timestamp issue",
        "Timestamp manipulation indicator",
        "Clock-change anchor",
        "Epoch/future anomaly",
        "Ordering conflict",
        "Related event — review",
        "Cross-source mismatch",
        "Duplicate candidate",
        "Near-duplicate candidate",
        "Normal — parsed, not verified",
    ]
    if c in set(df["review_category"])
]
entity_options = (
    sorted(
        {
            str(v).strip()
            for v in df["entity_key"].dropna()
            if str(v).strip() and str(v).strip().lower() not in {"nan", "none", "nat"}
        }
    )
    if "entity_key" in df.columns
    else []
)

m1, m2, m3, m4 = st.columns(4)

selected_sources = m1.multiselect(
    "Source type",
    options=source_options,
    key="filter_sources",
)

selected_categories = m2.multiselect(
    "Review status",
    options=category_options,
    key="filter_categories",
)

selected_entities = m3.multiselect(
    "Entity key",
    options=entity_options,
    key="filter_entities",
    disabled=(len(entity_options) == 0),
)

confidence_options = [
    c
    for c in ["High", "Medium", "Low", "None"]
    if "confidence" in df.columns and c in set(df["confidence"].fillna("None").astype(str))
]
selected_confidences = m4.multiselect(
    "Confidence",
    options=confidence_options,
    key="filter_confidences",
    disabled=(len(confidence_options) == 0),
)

high_med_only = st.checkbox(
    "Priority triage: show only High & Medium confidence anomalies",
    key="filter_high_med_only",
)
effective_confidences = (
    [c for c in ["High", "Medium"] if c in (selected_confidences or ["High", "Medium"])]
    if high_med_only
    else selected_confidences
)

start_date_filter = None
end_date_filter = None

if has_utc_dates:
    d1, d2 = st.columns([1, 2])
    date_filter_enabled = d1.checkbox(
        "Filter by UTC date range",
        key="filter_date_enabled",
    )
    if date_filter_enabled:
        selected_dates = d2.date_input(
            "UTC date range",
            value=st.session_state.get(
                "filter_date_range", (min_utc_date, max_utc_date)
            ),
            min_value=min_utc_date,
            max_value=max_utc_date,
            key="filter_date_range",
        )
        if isinstance(selected_dates, (list, tuple)):
            if len(selected_dates) == 2:
                start_date_filter, end_date_filter = selected_dates[0], selected_dates[1]
            elif len(selected_dates) == 1:
                start_date_filter = end_date_filter = selected_dates[0]
        elif selected_dates is not None:
            start_date_filter = end_date_filter = selected_dates
        d2.caption("Note: UTC date filtering excludes records without a valid UTC timestamp.")

filtered_df = filter_events(
    df,
    event_id_query=event_id_query,
    description_query=description_query,
    source_types=selected_sources,
    review_categories=selected_categories,
    entity_keys=selected_entities,
    confidences=effective_confidences,
    start_date=start_date_filter,
    end_date=end_date_filter,
)

if len(filtered_df) != len(df):
    st.info(f"Showing {len(filtered_df):,} of {len(df):,} events matching active filters.")


# -----------------------------------------
# 10. Styling for review tables
# -----------------------------------------

def highlight_review(row):

    category = row["review_category"]

    if category == "Timestamp issue":
        style = (
            "background-color: #FCE4E4; color: #8B1E1E;"
        )

    elif category == "Ordering conflict":
        style = (
            "background-color: #FFD8B2; color: #713900;"
        )

    elif category == "Related event — review":
        style = (
            "background-color: #FFF0C2; color: #704D00;"
        )

    elif category == "Duplicate candidate":
        style = (
            "background-color: #E8DDFC; color: #492580;"
        )

    elif category == "Near-duplicate candidate":
        style = (
            "background-color: #F3E8FF; color: #5B21B6;"
        )

    elif category == "Cross-source mismatch":
        style = (
            "background-color: #D6EAF8; color: #1B4F72;"
        )

    elif category == "Clock-change anchor":
        style = (
            "background-color: #D1F2EB; color: #0E6251;"
        )

    elif category == "Epoch/future anomaly":
        style = (
            "background-color: #FDEBD0; color: #7E5109;"
        )

    elif category == "Timestamp manipulation indicator":
        style = (
            "background-color: #FADBD8; color: #78281F;"
        )

    else:
        style = ""

    return [style] * len(row)


# -----------------------------------------
# 10. All event records
# -----------------------------------------

st.subheader("Event Records")

st.markdown(
    """
    <span style="background:#FCE4E4;padding:4px 8px;border-radius:4px;">
    Timestamp issue
    </span>
    &nbsp;
    <span style="background:#FADBD8;padding:4px 8px;border-radius:4px;">
    Timestomp indicator
    </span>
    &nbsp;
    <span style="background:#D1F2EB;padding:4px 8px;border-radius:4px;">
    Clock-change anchor
    </span>
    &nbsp;
    <span style="background:#FDEBD0;padding:4px 8px;border-radius:4px;">
    Epoch/future anomaly
    </span>
    &nbsp;
    <span style="background:#FFD8B2;padding:4px 8px;border-radius:4px;">
    Ordering conflict
    </span>
    &nbsp;
    <span style="background:#FFF0C2;padding:4px 8px;border-radius:4px;">
    Related event
    </span>
    &nbsp;
    <span style="background:#D6EAF8;padding:4px 8px;border-radius:4px;">
    Cross-source mismatch
    </span>
    &nbsp;
    <span style="background:#E8DDFC;padding:4px 8px;border-radius:4px;">
    Duplicate candidate
    </span>
    &nbsp;
    <span style="background:#F3E8FF;padding:4px 8px;border-radius:4px;">
    Near-duplicate
    </span>
    """,
    unsafe_allow_html=True,
)

display_df = filtered_df.copy()

if display_df.empty:
    st.info("No events match the current search and filter criteria.")
else:
    display_df["timestamp_utc"] = (
        display_df["timestamp_utc"].astype(str)
    )

    MAX_DISPLAY_ROWS = 1000

    display_preview = display_df.head(MAX_DISPLAY_ROWS)

    st.dataframe(
        display_preview.style.apply(highlight_review, axis=1),
        use_container_width=True,
        hide_index=True,
    )

    if len(display_df) > MAX_DISPLAY_ROWS:
        st.info(
            f"Showing {MAX_DISPLAY_ROWS:,} of "
            f"{len(display_df):,} events. "
            "All events are still processed by the analysis."
        )


# -----------------------------------------
# 11. Chronological event timeline
# -----------------------------------------

st.subheader("Chronological Event Timeline")

MAX_TIMELINE_DISPLAY = 300


def show_timeline(
    data,
    time_column,
    title,
    axis_label,
    time_note,
):

    timeline_data = (
        data.sort_values(time_column)
        .copy()
    )

    total_events = len(timeline_data)

    # Limit visualization size for large datasets
    timeline_preview = timeline_data.head(
        MAX_TIMELINE_DISPLAY
    ).copy()

    timeline_preview["timeline_label"] = [
    f"Record {i + 1}"
    for i in range(len(timeline_preview))
]


    ordered_labels = (
        timeline_preview["timeline_label"].tolist()
    )

    fig = px.scatter(
        timeline_preview,
        x=time_column,
        y="timeline_label",
        color="review_category",
        category_orders={
            "timeline_label": ordered_labels
        },
        hover_data=[
            col for col in [
                "event_id",
                "event_description",
                "source_type",
                "timestamp_original",
                "timezone",
                "timestamp_status",
                "temporal_reason",
            ]
            if col in timeline_preview.columns
        ],
        title=title,
        labels={
            time_column: axis_label,
            "timeline_label": "Event",
            "review_category": "Review status",
        },
    )

    fig.update_traces(
        marker=dict(
            size=10,
            line=dict(width=1, color="white"),
        )
    )

    fig.update_layout(
        height=max(
            450,
            min(1000, len(timeline_preview) * 25),
        ),
        yaxis_title="Events (earliest to latest)",
        xaxis_title=axis_label,
        legend_title="Review status",
        hovermode="closest",
        margin=dict(
            l=20,
            r=20,
            t=60,
            b=30,
        ),
    )

    fig.update_yaxes(autorange="reversed")

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.caption(
        f"{time_note} "
        f"Showing {len(timeline_preview):,} "
        f"of {total_events:,} events in chronological order."
    )

    # Display chronological event records
    columns = [
        col for col in [
            time_column,
            "event_id",
            "source_type",
            "event_description",
            "review_category",
            "temporal_reason",
        ]
        if col in timeline_preview.columns
    ]

    st.dataframe(
        timeline_preview[columns],
        use_container_width=True,
        hide_index=True,
    )


# A. Timeline using verified timezone information

utc_valid = filtered_df[
    filtered_df["timestamp_utc"].notna()
].copy()

if not utc_valid.empty:

    show_timeline(
        utc_valid,
        "timestamp_utc",
        "Investigation Timeline — UTC",
        "Normalized time (UTC)",
        "Timestamps with known and successfully converted timezone.",
    )


# B. Separate timeline for parsed timestamps with unknown timezone

local_valid = pd.DataFrame()
if "timestamp_local" in filtered_df.columns:

    local_valid = filtered_df[
        filtered_df["timestamp_local"].notna()
        & filtered_df["timestamp_utc"].isna()
    ].copy()

    if not local_valid.empty:

        st.markdown("### Local-Time Timeline")

        st.info(
            "These timestamps were successfully parsed, but their "
            "timezone is unknown. This timeline shows recorded local "
            "times only. It must not be interpreted as UTC."
        )

        show_timeline(
            local_valid,
            "timestamp_local",
            "Investigation Timeline — Unverified Local Time",
            "Recorded local time (timezone unknown)",
            "Unverified local-time ordering.",
        )


# C. Handle datasets without usable timestamps

if utc_valid.empty and local_valid.empty:

    st.warning(
        "No parseable timestamps are available for the timeline under the current filters."
    )

# D. Before vs. After Validation Order comparison

if not utc_valid.empty:
    with st.expander("Before vs. After Validation Order (Raw Local Clock vs. UTC)"):
        cmp_fig = build_before_after_comparison(utc_valid)
        if cmp_fig is not None:
            st.plotly_chart(cmp_fig, use_container_width=True)
            st.caption(
                "Highlighted orange lines show events whose chronological order shifted "
                "after timezone normalization to UTC."
            )


# -----------------------------------------
# 12. Dedicated review queue
# -----------------------------------------

st.subheader("⚠️ Events Requiring Review")

flagged = filtered_df[
    filtered_df["requires_review"]
].copy()

if flagged.empty:

    st.success(
        "No events were flagged by the current rules."
    )

else:
    _conf_order = {"High": 0, "Medium": 1, "Low": 2, "None": 3}
    if "confidence" in flagged.columns:
        flagged["_conf_rank"] = flagged["confidence"].map(_conf_order).fillna(3)
        flagged = flagged.sort_values(["_conf_rank", "review_category"]).drop(columns=["_conf_rank"])

    breakdown_parts = []
    for cat, cnt in flagged["review_category"].value_counts().items():
        breakdown_parts.append(f"{cat}: {cnt:,}")
    st.caption("Review breakdown (sorted High → Medium → Low confidence): " + " · ".join(breakdown_parts))

    st.warning(
        f"{len(flagged):,} event(s) require examination. "
        "These findings are not proof of malicious activity."
    )

    flagged["timestamp_utc"] = (
        flagged["timestamp_utc"].astype(str)
    )

    MAX_FLAGGED_DISPLAY = 1000

    flagged_preview = flagged.head(
        MAX_FLAGGED_DISPLAY
    )

    queue_selection = st.dataframe(
        flagged_preview,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="flagged_queue_table",
    )

    if len(flagged) > MAX_FLAGGED_DISPLAY:

        st.info(
            f"Showing {MAX_FLAGGED_DISPLAY:,} of "
            f"{len(flagged):,} events requiring examination."
        )


# -----------------------------------------
# 13. Event details inspector & cross-source offsets
# -----------------------------------------

offsets_df = estimate_cross_source_offsets(df, tolerance_seconds=cross_source_tol_sec)
anchor_times = _extract_clock_anchor_times(df)

st.subheader("Event Details Inspector")

selected_from_queue = None
if not flagged.empty:
    sel_rows = queue_selection.selection.rows if hasattr(queue_selection, "selection") else []
    if sel_rows:
        row_pos = sel_rows[0]
        if 0 <= row_pos < len(flagged_preview):
            selected_from_queue = str(flagged_preview.iloc[row_pos]["event_id"])

inspector_source = filtered_df if not filtered_df.empty else df
if not inspector_source.empty:
    _insp_flagged = inspector_source[inspector_source["requires_review"]].copy()
    if not _insp_flagged.empty and "confidence" in _insp_flagged.columns:
        _insp_flagged["_rank"] = _insp_flagged["confidence"].map(
            {"High": 0, "Medium": 1, "Low": 2, "None": 3}
        ).fillna(3)
        _insp_flagged = _insp_flagged.sort_values("_rank")

    ctrl_left, ctrl_right = st.columns([1, 3])
    flagged_only_insp = ctrl_left.checkbox(
        "Flagged events only",
        value=False,
        key="inspector_flagged_only",
    )
    selectable_insp = _insp_flagged if (flagged_only_insp and not _insp_flagged.empty) else inspector_source

    flagged_ids_list = list(
        dict.fromkeys(_insp_flagged["event_id"].astype(str).tolist())
    )
    all_ids_list = list(
        dict.fromkeys(selectable_insp["event_id"].astype(str).tolist())
    )[:2000]
    if flagged_ids_list and flagged_ids_list[0] not in all_ids_list and not flagged_only_insp:
        all_ids_list = [flagged_ids_list[0]] + all_ids_list
    if selected_from_queue and selected_from_queue in all_ids_list:
        st.session_state["inspector_event_select"] = selected_from_queue

    default_idx = (
        all_ids_list.index(flagged_ids_list[0])
        if flagged_ids_list and flagged_ids_list[0] in all_ids_list
        else 0
    )
    selected_eid = ctrl_right.selectbox(
        "Select an event ID to inspect recorded facts vs. rule analysis (or click a row in the review queue above)",
        options=all_ids_list,
        index=default_idx,
        key="inspector_event_select",
    )
    selected_matches = inspector_source[
        inspector_source["event_id"].astype(str) == selected_eid
    ]
    if not _insp_flagged.empty and selected_eid in set(_insp_flagged["event_id"].astype(str)):
        selected_row = _insp_flagged[
            _insp_flagged["event_id"].astype(str) == selected_eid
        ].iloc[0]
    else:
        selected_row = selected_matches.iloc[0]

    drift_info = estimate_event_drift_adjustment(
        selected_row, offsets_df, anchor_times=anchor_times
    )

    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown("**Recorded Facts (Original Evidence)**")
        facts_payload = {
            "event_id": str(selected_row.get("event_id", "")),
            "source_type": str(selected_row.get("source_type", "")),
            "event_description": str(selected_row.get("event_description", "")),
            "timestamp_original": str(selected_row.get("timestamp_original", "")),
            "timezone": str(
                selected_row.get("timezone_original", selected_row.get("timezone", ""))
            ),
            "entity_key": ""
            if pd.isna(selected_row.get("entity_key", ""))
            else str(selected_row.get("entity_key", "")),
            "notes": ""
            if pd.isna(selected_row.get("notes", ""))
            else str(selected_row.get("notes", "")),
        }
        if "timezone_original" in selected_row.index:
            facts_payload["timezone_override_applied"] = str(selected_row.get("timezone", ""))
        st.json(facts_payload)
    with right_col:
        st.markdown("**System Analysis (Derived Interpretation)**")
        nlp_conf_val = selected_row.get("nlp_action_confidence", 0.0)
        analysis_payload = {
            "timestamp_local": str(selected_row.get("timestamp_local", "")),
            "timestamp_utc": str(selected_row.get("timestamp_utc", "")),
            "timestamp_status": str(selected_row.get("timestamp_status", "")),
            "timezone_check": str(selected_row.get("timezone_check", "")),
            "review_category": str(selected_row.get("review_category", "")),
            "temporal_flag": str(selected_row.get("temporal_flag", "")),
            "confidence": str(selected_row.get("confidence", "None")),
            "risk_score": int(selected_row.get("risk_score", 0))
            if "risk_score" in selected_row.index and pd.notna(selected_row.get("risk_score"))
            else 0,
            "mitre_technique": str(selected_row.get("mitre_technique", "")),
            "rule_id": str(selected_row.get("rule_id", "")),
            "triggered_rules": str(selected_row.get("triggered_rules", "")),
            "nlp_predicted_action": str(selected_row.get("nlp_predicted_action", "")),
            "nlp_action_confidence": 0.0
            if pd.isna(nlp_conf_val)
            else float(nlp_conf_val),
            "temporal_reason": str(selected_row.get("temporal_reason", "")),
        }
        if drift_info["timestamp_utc_drift_adjusted"]:
            analysis_payload["drift_reference_source"] = drift_info["drift_reference_source"]
            analysis_payload["estimated_source_offset_seconds"] = drift_info[
                "estimated_source_offset_seconds"
            ]
            analysis_payload["timestamp_utc_drift_adjusted"] = drift_info[
                "timestamp_utc_drift_adjusted"
            ]
        st.json(analysis_payload)

    # Human-in-the-Loop Analyst Verdict & Case Notes
    verdicts_store = st.session_state.setdefault("_analyst_verdicts", {})
    file_verdicts = verdicts_store.setdefault(file_sha256, {})
    cur_verdict_info = file_verdicts.get(
        selected_eid, {"verdict": "Unreviewed", "note": ""}
    )
    verdict_options = [
        "Unreviewed",
        "Escalated",
        "Needs Deeper Review",
        "Confirmed Benign",
    ]
    with st.expander("Analyst Verdict & Case Notes (Human-in-the-Loop)", expanded=True):
        vc1, vc2, vc3 = st.columns([2, 3, 1])
        chosen_verdict = vc1.selectbox(
            f"Verdict for `{selected_eid}`",
            options=verdict_options,
            index=verdict_options.index(cur_verdict_info["verdict"])
            if cur_verdict_info["verdict"] in verdict_options
            else 0,
            key=f"verdict_sel_{file_sha256[:8]}_{selected_eid}",
        )
        chosen_note = vc2.text_input(
            "Analyst note",
            value=cur_verdict_info["note"],
            placeholder="e.g. Verified against Sysmon log / expected maintenance",
            key=f"verdict_note_{file_sha256[:8]}_{selected_eid}",
        )
        vc3.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if vc3.button("Save verdict", use_container_width=True, key=f"save_verdict_{file_sha256[:8]}_{selected_eid}"):
            file_verdicts[selected_eid] = {
                "verdict": chosen_verdict,
                "note": chosen_note.strip(),
            }
            st.success(f"Saved analyst verdict for `{selected_eid}`: {chosen_verdict}.")

    sel_entity = (
        ""
        if pd.isna(selected_row.get("entity_key", ""))
        else str(selected_row.get("entity_key", "")).strip()
    )
    if sel_entity and "entity_key" in df.columns:
        norm_target = _normalize_entity_series(pd.Series([sel_entity])).iloc[0]
        norm_df_entities = _normalize_entity_series(df["entity_key"])
        related_rows = df[
            (norm_df_entities == norm_target)
            & (df["event_id"].astype(str) != selected_eid)
        ]
        if not related_rows.empty:
            st.caption(f"Other event(s) sharing entity `{sel_entity}`:")
            st.dataframe(
                related_rows[
                    [
                        c
                        for c in [
                            "event_id",
                            "source_type",
                            "event_description",
                            "timestamp_original",
                            "timezone",
                            "review_category",
                            "temporal_reason",
                        ]
                        if c in related_rows.columns
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

if not offsets_df.empty:
    with st.expander("Estimated Cross-Source Clock Offsets & MAD Anomaly Scores"):
        st.caption(
            f"Constant offsets across >=3 shared entities are treated as baseline "
            f"source clock drift (tolerance: {cross_source_tol_sec:.1f}s); "
            f"Modified Z-score (MAD) flags statistical outliers (|M| > {mad_z_thresh:.1f})."
        )
        st.dataframe(offsets_df, use_container_width=True, hide_index=True)
        if not mad_df.empty:
            st.markdown("**Per-Entity MAD Modified Z-Scores**")
            st.dataframe(mad_df, use_container_width=True, hide_index=True)

# -----------------------------------------
# 13B. Temporal Sessions, Entity Risk & Provenance Graph
# -----------------------------------------

st.subheader("Sessions, Risk Scoring, Heatmap, MITRE & Provenance Graph")

tab_sess, tab_risk, tab_heat, tab_graph, tab_seq, tab_mitre, tab_behav = st.tabs(
    [
        "Activity Sessions & Bursts",
        "Entity Risk Leaderboard",
        "Activity Heatmap",
        "Provenance Graph",
        "Post-Clock-Change Sequences",
        "MITRE ATT&CK® Mapping",
        "Behavioral & Subsecond Signals",
    ]
)

with tab_sess:
    if sessions_df.empty:
        st.info("No valid UTC events available for session clustering.")
    else:
        burst_count = int(sessions_df["is_burst"].sum())
        st.caption(
            f"Grouped valid UTC events using 1D time-gap clustering ({session_gap_sec:.0f}s gap threshold): "
            f"{len(sessions_df):,} session(s), {burst_count:,} high-density burst session(s) "
            f"(>={burst_min_events} events at >={burst_rate_thresh:.1f} ev/s)."
        )
        st.dataframe(sessions_df.head(500), use_container_width=True, hide_index=True)

with tab_risk:
    if entity_risk_df.empty:
        st.info("No entity_key values present in this dataset.")
    else:
        st.caption(
            "Composite 0-100 risk score per entity combining validation issues, ordering conflicts, "
            "timestomp indicators, clock anchors, MAD outliers, and burst membership."
        )
        st.dataframe(entity_risk_df.head(500), use_container_width=True, hide_index=True)

with tab_heat:
    heat_fig = build_activity_heatmap(filtered_df if not filtered_df.empty else df)
    if heat_fig is None:
        st.info("Activity heatmap requires at least one valid UTC timestamp.")
    else:
        st.plotly_chart(heat_fig, use_container_width=True)

with tab_graph:
    prov_fig = build_provenance_graph(filtered_df if not filtered_df.empty else df)
    if prov_fig is None:
        st.info("Provenance graph requires at least one non-empty entity_key.")
    else:
        st.plotly_chart(prov_fig, use_container_width=True)

with tab_seq:
    if sequences_df.empty:
        st.info(f"No post-clock-change suspicious sequences detected in a {seq_window_min:.0f}-minute window.")
    else:
        st.caption(
            f"Multi-step chains where a logged system clock-change anchor is followed by file, "
            f"logon, or flagged activity within {seq_window_min:.0f} minutes."
        )
        st.dataframe(sequences_df, use_container_width=True, hide_index=True)

with tab_mitre:
    if mitre_df.empty:
        st.info("No MITRE ATT&CK® techniques matched in the current dataset.")
    else:
        st.caption(
            "Maps rule detections and Windows Security/Sysmon indicators to MITRE ATT&CK® techniques."
        )
        mitre_fig = px.bar(
            mitre_df,
            x="technique_id",
            y="event_count",
            color="flagged_count",
            hover_data=["technique_name", "sample_event_ids"],
            title="Detected & Observed MITRE ATT&CK® Techniques",
        )
        st.plotly_chart(mitre_fig, use_container_width=True)
        st.dataframe(mitre_df, use_container_width=True, hide_index=True)

with tab_behav:
    subsec_hits = df[df["subsecond_anomaly"]] if "subsecond_anomaly" in df.columns else pd.DataFrame()
    st.markdown("**Subsecond Zero-Truncation Forensics**")
    if subsec_hits.empty:
        st.caption("No zero-subsecond truncation anomalies detected (only evaluated within sources that emit subsecond precision).")
    else:
        st.warning(f"Detected {len(subsec_hits)} creation/modification record(s) with zero subsecond digits inside a subsecond-precision source.")
        st.dataframe(
            subsec_hits[
                [
                    c
                    for c in [
                        "event_id",
                        "source_type",
                        "event_description",
                        "timestamp_original",
                        "entity_key",
                        "subsecond_note",
                    ]
                    if c in subsec_hits.columns
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("**Information-Theoretic Hourly Surprisal (`S(h) = -log2 P(h)`)**")
    if behavioral_df.empty:
        st.info("No valid UTC timestamps available for hourly surprisal scoring.")
    else:
        st.caption(
            "Measures how unusual each UTC hour is relative to this dataset's own empirical baseline. "
            "Rare hours are surfaced for context without automatically flagging wrongdoing."
        )
        st.dataframe(behavioral_df, use_container_width=True, hide_index=True)

if matched_truth_path is not None and matched_truth_path.exists():
    with st.expander("Live Ground-Truth Evaluation (Demo Dataset)"):
        truth_df = pd.read_csv(matched_truth_path)
        eval_summary = evaluate_predictions(raw_df, truth_df)
        ev1, ev2, ev3, ev4 = st.columns(4)
        ev1.metric("Evaluated", eval_summary["total_evaluated"])
        ev2.metric("Precision", f"{eval_summary['precision']:.2%}")
        ev3.metric("Recall", f"{eval_summary['recall']:.2%}")
        ev4.metric("F1 Score", f"{eval_summary['f1']:.2%}")
        st.caption(
            f"Confusion matrix: TP={eval_summary['tp']}, FP={eval_summary['fp']}, "
            f"TN={eval_summary['tn']}, FN={eval_summary['fn']} · "
            f"Exact-label accuracy: {eval_summary['exact_accuracy']:.2%}"
        )

# -----------------------------------------
# 14. Constrained & verifiable LLM investigator brief
# -----------------------------------------

st.subheader("Constrained Investigator Brief (LLM + Verifier)")
st.caption(
    "The LLM only summarizes deterministic rule outputs and cannot set flags or modify timestamps. "
    "Every cited event ID and claim is automatically checked against the dataset."
)

l1, l2, l3 = st.columns([2, 2, 2])
provider_label = l1.selectbox(
    "Summary provider",
    options=[
        "Offline Template (No API key)",
        "Google Gemini API",
        "OpenAI / Local Ollama",
    ],
    key="llm_provider_select",
)
provider_key_map = {
    "Offline Template (No API key)": "deterministic",
    "Google Gemini API": "gemini",
    "OpenAI / Local Ollama": "openai",
}
selected_provider = provider_key_map[provider_label]

api_key_input = l2.text_input(
    "API key (optional; uses env var if blank)",
    type="password",
    disabled=(selected_provider == "deterministic"),
    key="llm_api_key_input",
)
default_model = (
    "gemini-2.5-flash"
    if selected_provider == "gemini"
    else ("gpt-4o-mini" if selected_provider == "openai" else "")
)
model_input = l3.text_input(
    "Model name (optional)",
    value=default_model,
    disabled=(selected_provider == "deterministic"),
    key="llm_model_input",
)

base_url_input = ""
if selected_provider == "openai":
    base_url_input = st.text_input(
        "Chat completions endpoint",
        value="https://api.openai.com/v1/chat/completions",
        key="llm_base_url_input",
    )

brief_state_key = "_cached_llm_brief"
brief_hash_key = "_cached_llm_brief_sha256"

if st.button("Generate Investigator Brief", key="generate_brief_btn"):
    st.session_state[brief_state_key] = generate_verified_brief(
        df,
        offsets_df=offsets_df,
        sessions_df=sessions_df,
        entity_risk_df=entity_risk_df,
        sequences_df=sequences_df,
        provider=selected_provider,
        api_key=api_key_input,
        model=model_input,
        base_url=base_url_input,
    )
    st.session_state[brief_hash_key] = file_sha256

active_brief = (
    st.session_state.get(brief_state_key)
    if st.session_state.get(brief_hash_key) == file_sha256
    else None
)

if active_brief is not None:
    if active_brief["fallback_note"]:
        st.info(active_brief["fallback_note"])

    verification = active_brief["verification"]
    if verification["passed"]:
        st.success(
            f"Verification PASSED (provider: `{active_brief['provider_used']}`) · "
            f"Verified flagged IDs cited: {', '.join(verification['verified_flagged_ids']) or 'none'}"
        )
    else:
        st.warning(
            f"Verification WARNING (provider: `{active_brief['provider_used']}`): "
            + " ".join(verification["warnings"])
        )

    if verification["cited_normal_ids"] and verification["passed"]:
        st.info(
            "Note: Summary also referenced unflagged event ID(s): "
            + ", ".join(verification["cited_normal_ids"])
        )

    st.markdown(active_brief["summary_text"])

    with st.expander("Inspect constrained prompt & JSON sent to LLM"):
        st.code(active_brief["prompt"], language="text")


# -----------------------------------------
# 15. Export analysis results & report
# -----------------------------------------

st.subheader("Export Results & Report")

export_all_df = df.copy()
saved_verdicts = st.session_state.get("_analyst_verdicts", {}).get(file_sha256, {})
export_all_df["investigator_verdict"] = (
    export_all_df["event_id"]
    .astype(str)
    .map(lambda eid: saved_verdicts.get(eid, {}).get("verdict", "Unreviewed"))
)
export_all_df["investigator_note"] = (
    export_all_df["event_id"]
    .astype(str)
    .map(lambda eid: saved_verdicts.get(eid, {}).get("note", ""))
)
if "timestamp_utc" in export_all_df.columns:
    export_all_df["timestamp_utc"] = export_all_df["timestamp_utc"].astype(str)
export_flagged_df = export_all_df[export_all_df["requires_review"]].copy()
report_md = generate_investigation_report(
    export_all_df,
    offsets_df=offsets_df,
    source_name=source_name,
    sha256_hex=file_sha256,
    timezone_override_note=timezone_override_note,
)
if active_brief is not None:
    ver = active_brief["verification"]
    report_md += (
        "\n## Constrained Investigator Brief\n\n"
        f"- **Provider:** `{active_brief['provider_used']}`\n"
        f"- **Verification passed:** `{ver['passed']}`\n\n"
        f"{active_brief['summary_text']}\n"
    )

pdf_bytes = None
pdf_error = ""
try:
    pdf_bytes = generate_pdf_report(
        export_all_df,
        offsets_df=offsets_df,
        source_name=source_name,
        sha256_hex=file_sha256,
        brief_summary=active_brief["summary_text"] if active_brief is not None else "",
        timezone_override_note=timezone_override_note,
    )
except Exception as exc:
    pdf_error = str(exc)

e1, e2, e3, e4 = st.columns(4)
e1.download_button(
    "Download all events (CSV)",
    data=export_all_df.to_csv(index=False).encode("utf-8"),
    file_name="forensic_timeline_results.csv",
    mime="text/csv",
    use_container_width=True,
)
e2.download_button(
    "Download flagged events (CSV)",
    data=export_flagged_df.to_csv(index=False).encode("utf-8"),
    file_name="forensic_flagged_events.csv",
    mime="text/csv",
    use_container_width=True,
)
e3.download_button(
    "Download report (Markdown)",
    data=report_md.encode("utf-8"),
    file_name="forensic_investigation_report.md",
    mime="text/markdown",
    use_container_width=True,
)
if pdf_bytes is not None:
    e4.download_button(
        "Download report (PDF)",
        data=pdf_bytes,
        file_name="forensic_investigation_report.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
else:
    e4.warning(f"PDF export unavailable: {pdf_error}")

with st.expander("How to interpret the findings"):

    st.markdown(
        """
        - **Timestamp issue:** Missing, invalid, unknown, or
          inconsistent timestamp information requires examination.

        - **Timestamp manipulation indicator:** A log record explicitly reports
          a creation-time modification (e.g., Sysmon Event ID 2).

        - **Ordering conflict:** An access or modification event precedes the earliest
          recorded creation event for the same entity.

        - **Related event:** The corresponding creation event is also
          highlighted to help examine the full event pair.

        - **Cross-source mismatch:** Creation timestamps across two sources for
          the same entity deviate from the source pair's baseline clock offset.

        - **Duplicate candidate:** Matching fields suggest that records
          should be compared against their original sources.

        - **Normal — parsed, not verified:** Parsing succeeded, but
          authenticity and clock accuracy have not been established.

        - **Unverified local-time timeline:** Events are arranged using
          their recorded local timestamps without assuming a timezone.
        """
    )


st.warning(
    "This is a rule-based prototype. It does not prove timestamp "
    "tampering or independently verify system clocks. Clock drift, "
    "copying, synchronization, timezone assumptions, and source "
    "metadata conventions can affect event order. Preserve and examine "
    "the original evidence before drawing conclusions."
)

