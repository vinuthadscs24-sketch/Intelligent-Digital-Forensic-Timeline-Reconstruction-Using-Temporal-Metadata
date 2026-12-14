"""FastAPI REST wrapper around timestamp validation, temporal analysis, and verified LLM brief."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
import pandas as pd
from pydantic import BaseModel, Field

from advanced_forensics import (
    compute_behavioral_surprisal,
    detect_subsecond_anomalies,
    map_mitre_attack,
)
from llm_summary import generate_verified_brief
from session_analysis import (
    cluster_temporal_sessions,
    compute_cross_source_mad_scores,
    compute_risk_scores,
    detect_session_sequences,
)
from temporal_analysis import detect_temporal_conflicts, estimate_cross_source_offsets
from timestamp_validation import validate_timestamps


app = FastAPI(
    title="Digital Forensic Timeline Analysis API",
    version="1.0.0",
    description="Deterministic timestamp validation, temporal conflict detection, and constrained brief API.",
)


class EventRecord(BaseModel):
    event_id: str
    source_type: str
    event_description: str
    timestamp_original: str = ""
    timezone: str = ""
    entity_key: str = ""
    notes: str = ""


class AnalyzeRequest(BaseModel):
    events: list[EventRecord] = Field(default_factory=list)
    reference_time: str | None = None


class BriefRequest(BaseModel):
    events: list[EventRecord] = Field(default_factory=list)
    provider: str = "deterministic"
    api_key: str = ""
    model: str = ""
    base_url: str = ""
    reference_time: str | None = None


def _run_pipeline(
    events: list[EventRecord],
    reference_time: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not events:
        empty = pd.DataFrame(
            columns=[
                "event_id",
                "source_type",
                "event_description",
                "timestamp_original",
                "timezone",
                "entity_key",
                "notes",
            ]
        )
        validated = validate_timestamps(empty)
        analyzed = detect_temporal_conflicts(validated)
        analyzed["requires_review"] = pd.Series(dtype=bool)
        return analyzed, estimate_cross_source_offsets(analyzed)

    df = pd.DataFrame([ev.model_dump() for ev in events])
    validated = validate_timestamps(df)
    analyzed = detect_temporal_conflicts(validated, reference_time=reference_time)
    analyzed["requires_review"] = (analyzed["timestamp_status"] != "OK") | (
        analyzed["temporal_flag"] != "No conflict detected"
    )
    offsets = estimate_cross_source_offsets(analyzed)
    return analyzed, offsets


def _serialize_events(df: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        item: dict[str, Any] = {}
        for col, val in row.items():
            if pd.isna(val):
                item[col] = None
            elif hasattr(val, "isoformat"):
                item[col] = val.isoformat()
            else:
                item[col] = val
        records.append(item)
    return records


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze")
def analyze_events(payload: AnalyzeRequest) -> dict[str, Any]:
    try:
        analyzed, offsets = _run_pipeline(
            payload.events,
            reference_time=payload.reference_time,
        )
        analyzed = detect_subsecond_anomalies(analyzed)
        analyzed, _ = compute_behavioral_surprisal(analyzed)
        analyzed, mitre_df = map_mitre_attack(analyzed)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Analysis failed: {exc}") from exc

    return {
        "summary": {
            "total_events": int(len(analyzed)),
            "valid_utc_events": int(analyzed["timestamp_utc"].notna().sum())
            if not analyzed.empty
            else 0,
            "timestamp_issues": int((analyzed["timestamp_status"] != "OK").sum())
            if not analyzed.empty
            else 0,
            "events_requiring_review": int(analyzed["requires_review"].sum())
            if not analyzed.empty
            else 0,
        },
        "cross_source_offsets": offsets.to_dict(orient="records"),
        "mitre_techniques": mitre_df.to_dict(orient="records"),
        "events": _serialize_events(analyzed),
    }


@app.post("/brief")
def generate_brief(payload: BriefRequest) -> dict[str, Any]:
    try:
        analyzed, offsets = _run_pipeline(
            payload.events,
            reference_time=payload.reference_time,
        )
        analyzed, sessions_df = cluster_temporal_sessions(analyzed)
        mad_df = compute_cross_source_mad_scores(analyzed)
        analyzed, entity_risk_df = compute_risk_scores(analyzed, mad_df=mad_df)
        sequences_df = detect_session_sequences(analyzed)
        brief = generate_verified_brief(
            analyzed,
            offsets_df=offsets,
            sessions_df=sessions_df,
            entity_risk_df=entity_risk_df,
            sequences_df=sequences_df,
            provider=payload.provider,
            api_key=payload.api_key,
            model=payload.model,
            base_url=payload.base_url,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Brief generation failed: {exc}") from exc

    return {
        "provider_used": brief["provider_used"],
        "fallback_note": brief["fallback_note"],
        "verification": brief["verification"],
        "summary_text": brief["summary_text"],
        "summary": brief["context"]["summary"],
    }
