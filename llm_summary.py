"""Constrained, verifiable LLM summary generation over deterministic timeline outputs."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

import pandas as pd


_CONFIDENCE_RANK = {"High": 0, "Medium": 1, "Low": 2, "None": 3}
_OVERCONFIDENT_PHRASES = (
    "proves tampering",
    "proven tampering",
    "confirmed tampering",
    "definitively tampered",
    "confirmed malicious",
    "proves malicious",
    "proof of wrongdoing",
    "attacker definitely",
)


def build_llm_context(
    df: pd.DataFrame,
    offsets_df: pd.DataFrame | None = None,
    sessions_df: pd.DataFrame | None = None,
    entity_risk_df: pd.DataFrame | None = None,
    sequences_df: pd.DataFrame | None = None,
    max_flagged: int = 50,
) -> dict[str, Any]:
    """
    Build a strictly constrained, deterministic fact payload for narrative summarization.

    Only verified summary statistics, cross-source offsets, session bursts, top-risk
    entities, sequences, and flagged event metadata are included.
    """
    total_events = int(len(df))
    valid_utc_events = int(df["timestamp_utc"].notna().sum()) if "timestamp_utc" in df.columns else 0
    timestamp_issues = (
        int((df["timestamp_status"] != "OK").sum()) if "timestamp_status" in df.columns else 0
    )

    if "requires_review" in df.columns:
        flagged = df[df["requires_review"]].copy()
    elif "temporal_flag" in df.columns:
        flagged = df[df["temporal_flag"] != "No conflict detected"].copy()
    else:
        flagged = df.iloc[0:0].copy()

    if not flagged.empty:
        if "confidence" in flagged.columns:
            flagged["_rank"] = flagged["confidence"].map(_CONFIDENCE_RANK).fillna(3)
            flagged = flagged.sort_values(["_rank", "event_id"])
        flagged_preview = flagged.head(max_flagged)
    else:
        flagged_preview = flagged

    flagged_items = []
    for _, row in flagged_preview.iterrows():
        reason = str(row.get("temporal_reason") or "").strip()
        if not reason:
            reason = str(row.get("timestamp_status") or "").strip()
        flagged_items.append(
            {
                "event_id": str(row.get("event_id", "")),
                "source_type": str(row.get("source_type", "")),
                "entity_key": ""
                if pd.isna(row.get("entity_key", ""))
                else str(row.get("entity_key", "")),
                "review_category": str(row.get("review_category", "")),
                "temporal_flag": str(row.get("temporal_flag", "")),
                "timestamp_status": str(row.get("timestamp_status", "")),
                "confidence": str(row.get("confidence", "None")),
                "rule_id": str(row.get("rule_id", "")),
                "timestamp_original": str(row.get("timestamp_original", "")),
                "timezone": str(row.get("timezone", "")),
                "reason": reason,
            }
        )

    offset_items = []
    if offsets_df is not None and not offsets_df.empty:
        for _, row in offsets_df.iterrows():
            offset_items.append(
                {
                    "source_a": str(row.get("source_a", "")),
                    "source_b": str(row.get("source_b", "")),
                    "shared_entities": int(row.get("shared_entities", 0)),
                    "median_offset_seconds": float(row.get("median_offset_seconds", 0.0)),
                    "expected_offset_seconds": float(row.get("expected_offset_seconds", 0.0)),
                    "outlier_entities": int(row.get("outlier_entities", 0)),
                }
            )

    session_summary: dict[str, Any] = {}
    if sessions_df is not None and not sessions_df.empty:
        bursts = sessions_df[sessions_df["is_burst"]]
        session_summary = {
            "total_sessions": int(len(sessions_df)),
            "burst_sessions": int(len(bursts)),
            "top_bursts": [
                {
                    "session_id": str(r["session_id"]),
                    "event_count": int(r["event_count"]),
                    "duration_seconds": float(r["duration_seconds"]),
                    "events_per_second": float(r["events_per_second"]),
                }
                for _, r in bursts.sort_values("events_per_second", ascending=False)
                .head(5)
                .iterrows()
            ],
        }

    top_risk_entities = []
    if entity_risk_df is not None and not entity_risk_df.empty:
        risky = entity_risk_df[entity_risk_df["max_risk_score"] > 0].head(10)
        for _, r in risky.iterrows():
            top_risk_entities.append(
                {
                    "entity_key": str(r["entity_key"]),
                    "max_risk_score": int(r["max_risk_score"]),
                    "risk_level": str(r["risk_level"]),
                    "flagged_count": int(r["flagged_count"]),
                    "rules_triggered": str(r["rules_triggered"]),
                }
            )

    sequence_items = []
    if sequences_df is not None and not sequences_df.empty:
        for _, r in sequences_df.head(10).iterrows():
            sequence_items.append(
                {
                    "sequence_id": str(r["sequence_id"]),
                    "anchor_event_id": str(r["anchor_event_id"]),
                    "related_event_count": int(r["related_event_count"]),
                    "pattern_summary": str(r["pattern_summary"]),
                }
            )

    return {
        "summary": {
            "total_events": total_events,
            "valid_utc_events": valid_utc_events,
            "timestamp_issues": timestamp_issues,
            "events_requiring_review": int(len(flagged)),
            "flagged_included_in_context": len(flagged_items),
        },
        "cross_source_offsets": offset_items,
        "session_summary": session_summary,
        "top_risk_entities": top_risk_entities,
        "post_clock_change_sequences": sequence_items,
        "flagged_events": flagged_items,
    }


def build_constrained_prompt(context: dict[str, Any]) -> str:
    """Create the constrained system+user prompt from the verified rule payload."""
    payload_json = json.dumps(context, indent=2)
    return (
        "You are assisting a digital forensics investigator by summarizing ONLY the "
        "deterministic rule outputs provided below.\n"
        "Strict rules:\n"
        "1. Only cite event_id values that appear verbatim in the JSON below.\n"
        "2. Do NOT claim tampering, malice, or wrongdoing is proven—use neutral terms "
        "such as 'potential inconsistency', 'indicator', or 'requires review'.\n"
        "3. Do NOT invent timestamps, entities, or counts not present in the JSON.\n"
        "4. Produce a concise bulleted summary grouped by priority/confidence, followed "
        "by recommended next verification steps.\n\n"
        f"VERIFIED_FINDINGS_JSON:\n{payload_json}"
    )


def generate_deterministic_brief(context: dict[str, Any]) -> str:
    """Generate a fallback structured summary without calling an external LLM."""
    s = context["summary"]
    lines = [
        f"Processed **{s['total_events']}** event(s) (**{s['valid_utc_events']}** with valid UTC timestamps, "
        f"**{s['timestamp_issues']}** timestamp validation issue(s)). "
        f"**{s['events_requiring_review']}** event(s) require investigator review.",
    ]

    offsets = context.get("cross_source_offsets", [])
    if offsets:
        lines.append("")
        lines.append("**Cross-source clock offsets:**")
        for off in offsets:
            lines.append(
                f"- `{off['source_a']}` vs `{off['source_b']}`: {off['shared_entities']} shared entity/entities, "
                f"median offset {off['median_offset_seconds']:+.1f}s, {off['outlier_entities']} outlier(s)."
            )

    flagged = context.get("flagged_events", [])
    if not flagged:
        lines.append("")
        lines.append("No rule-based anomalies or timestamp issues were detected.")
    else:
        lines.append("")
        lines.append("**Flagged items for review:**")
        for item in flagged:
            cat = item["review_category"] or item["temporal_flag"] or item["timestamp_status"]
            lines.append(
                f"- **{item['event_id']}** ({cat}, confidence: {item['confidence']}): {item['reason']}"
            )

    sess_sum = context.get("session_summary") or {}
    if sess_sum:
        lines.append("")
        lines.append(
            f"**Session clustering:** {sess_sum.get('total_sessions', 0)} session(s), "
            f"{sess_sum.get('burst_sessions', 0)} high-density burst(s)."
        )

    top_ents = context.get("top_risk_entities") or []
    if top_ents:
        lines.append("")
        lines.append("**Top high-risk entities:**")
        for ent in top_ents[:5]:
            lines.append(
                f"- `{ent['entity_key']}` (score: {ent['max_risk_score']}/100 {ent['risk_level']}, "
                f"flagged: {ent['flagged_count']})"
            )

    seqs = context.get("post_clock_change_sequences") or []
    if seqs:
        lines.append("")
        lines.append("**Post-clock-change sequences:**")
        for seq in seqs[:5]:
            lines.append(f"- **{seq['sequence_id']}**: {seq['pattern_summary']}")

    lines.append("")
    lines.append(
        "*Note: Findings reflect deterministic rule checks and require correlation with original source artifacts before drawing conclusions.*"
    )
    return "\n".join(lines)


def _call_gemini_api(prompt: str, api_key: str, model: str = "gemini-2.5-flash", timeout: int = 30) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    body = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError("Gemini API returned no candidates.")
    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(part.get("text", "") for part in parts).strip()
    if not text:
        raise ValueError("Gemini API returned empty text.")
    return text


def _call_openai_compatible_api(
    prompt: str,
    api_key: str,
    model: str = "gpt-4o-mini",
    base_url: str = "https://api.openai.com/v1/chat/completions",
    timeout: int = 30,
) -> str:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = json.dumps(
        {
            "model": model,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "system",
                    "content": "You summarize verified forensic timeline rule outputs strictly without fabricating IDs or claiming proof of tampering.",
                },
                {"role": "user", "content": prompt},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(base_url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choices = data.get("choices") or []
    if not choices:
        raise ValueError("Chat completions API returned no choices.")
    text = (choices[0].get("message", {}).get("content") or "").strip()
    if not text:
        raise ValueError("Chat completions API returned empty text.")
    return text


def verify_llm_summary(summary_text: str, df: pd.DataFrame) -> dict[str, Any]:
    """
    Verify an LLM-generated summary against the deterministic DataFrame.

    Checks:
    1. Cited event IDs exist in `df` (no fabricated IDs matching dataset ID formats).
    2. Known normal/unflagged IDs are flagged in warnings if cited as issues.
    3. No overconfident phrasing claiming tampering is proven.
    """
    all_ids = (
        {str(v).strip() for v in df["event_id"].dropna() if str(v).strip()}
        if "event_id" in df.columns
        else set()
    )
    if "requires_review" in df.columns:
        flagged_ids = {
            str(v).strip()
            for v in df.loc[df["requires_review"], "event_id"].dropna()
            if str(v).strip()
        }
    elif "temporal_flag" in df.columns:
        flagged_ids = {
            str(v).strip()
            for v in df.loc[df["temporal_flag"] != "No conflict detected", "event_id"].dropna()
            if str(v).strip()
        }
    else:
        flagged_ids = set()

    known_entities = (
        {str(v).strip() for v in df["entity_key"].dropna() if str(v).strip()}
        if "entity_key" in df.columns
        else set()
    )

    # Match exact dataset IDs plus common ID-like patterns (excluding SEQ-NNN and known entity_keys)
    id_like_tokens = {
        tok
        for tok in re.findall(r"\b(?:[A-Z]{1,6}-\d{1,6}|E\d{2,6})\b", summary_text)
        if not re.match(r"^SEQ-\d+$", tok) and (tok in all_ids or tok not in known_entities)
    }
    exact_matches_in_text = {
        eid for eid in all_ids if re.search(rf"(?<!\w){re.escape(eid)}(?!\w)", summary_text)
    }
    cited_tokens = id_like_tokens | exact_matches_in_text

    verified_flagged_ids = sorted(cited_tokens & flagged_ids)
    cited_normal_ids = sorted((cited_tokens & all_ids) - flagged_ids)
    unknown_ids = sorted(cited_tokens - all_ids)

    lowered = summary_text.lower()
    unsupported_claims = [p for p in _OVERCONFIDENT_PHRASES if p in lowered]

    warnings = []
    if unknown_ids:
        warnings.append(
            f"Summary referenced unknown event ID(s) not present in dataset: {', '.join(unknown_ids)}."
        )
    if cited_normal_ids:
        warnings.append(
            f"Summary referenced unflagged/normal event ID(s): {', '.join(cited_normal_ids)}."
        )
    if unsupported_claims:
        warnings.append(
            f"Overconfident phrasing detected ({', '.join(unsupported_claims)}); findings are triage indicators, not proof."
        )

    return {
        "passed": len(unknown_ids) == 0 and len(unsupported_claims) == 0,
        "verified_flagged_ids": verified_flagged_ids,
        "cited_normal_ids": cited_normal_ids,
        "unknown_ids": unknown_ids,
        "unsupported_claims": unsupported_claims,
        "warnings": warnings,
    }


def generate_verified_brief(
    df: pd.DataFrame,
    offsets_df: pd.DataFrame | None = None,
    sessions_df: pd.DataFrame | None = None,
    entity_risk_df: pd.DataFrame | None = None,
    sequences_df: pd.DataFrame | None = None,
    provider: str = "deterministic",
    api_key: str = "",
    model: str = "",
    base_url: str = "",
) -> dict[str, Any]:
    """
    Generate a constrained investigator brief and run automated citation verification.

    Providers:
    - "deterministic": offline template brief over verified rule outputs
    - "gemini": Google Gemini REST API (falls back to deterministic if unavailable)
    - "openai": OpenAI-compatible chat completions API (falls back if unavailable)
    """
    context = build_llm_context(
        df,
        offsets_df=offsets_df,
        sessions_df=sessions_df,
        entity_risk_df=entity_risk_df,
        sequences_df=sequences_df,
    )
    prompt = build_constrained_prompt(context)
    provider_norm = (provider or "deterministic").strip().lower()

    used_provider = "deterministic"
    fallback_error = ""
    text = ""

    if provider_norm == "gemini":
        key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not key:
            fallback_error = "No Gemini API key provided; used offline deterministic brief."
        else:
            try:
                text = _call_gemini_api(
                    prompt,
                    api_key=key,
                    model=(model or "gemini-2.5-flash").strip(),
                )
                used_provider = "gemini"
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
                fallback_error = f"Gemini API unavailable ({exc}); used offline deterministic brief."
    elif provider_norm == "openai":
        key = (api_key or os.environ.get("OPENAI_API_KEY", "")).strip()
        endpoint = (base_url or "https://api.openai.com/v1/chat/completions").strip()
        if not key and "localhost" not in endpoint and "127.0.0.1" not in endpoint:
            fallback_error = "No OpenAI API key provided; used offline deterministic brief."
        else:
            try:
                text = _call_openai_compatible_api(
                    prompt,
                    api_key=key,
                    model=(model or "gpt-4o-mini").strip(),
                    base_url=endpoint,
                )
                used_provider = "openai"
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
                fallback_error = f"OpenAI-compatible API unavailable ({exc}); used offline deterministic brief."

    if not text:
        text = generate_deterministic_brief(context)
        used_provider = "deterministic"

    verification = verify_llm_summary(text, df)
    return {
        "summary_text": text,
        "provider_used": used_provider,
        "fallback_note": fallback_error,
        "verification": verification,
        "context": context,
        "prompt": prompt,
    }
