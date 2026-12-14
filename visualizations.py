"""Interactive Plotly visualizations for provenance graphs and before/after timeline comparison."""

from __future__ import annotations

import math
import pandas as pd
import plotly.graph_objects as go

from temporal_analysis import _clean_entity_series


def build_provenance_graph(
    df: pd.DataFrame,
    max_entities: int = 25,
) -> go.Figure | None:
    """
    Build an interactive Source <-> Entity <-> Flagged-Event bipartite provenance graph
    using Plotly (no external graph-layout package required).
    """
    if df.empty or "entity_key" not in df.columns:
        return None

    work = df.copy()
    work["_clean_entity"] = _clean_entity_series(work["entity_key"])
    work = work[work["_clean_entity"].notna()]
    if work.empty:
        return None

    # Prioritize entities with highest risk / flagged counts so large datasets stay readable
    if "risk_score" in work.columns:
        top_entities = (
            work.groupby("_clean_entity")["risk_score"]
            .max()
            .sort_values(ascending=False)
            .head(max_entities)
            .index.tolist()
        )
    else:
        top_entities = work["_clean_entity"].value_counts().head(max_entities).index.tolist()

    sub = work[work["_clean_entity"].isin(top_entities)].copy()
    sources = sorted(sub["source_type"].fillna("Unknown").astype(str).unique().tolist())
    entities = sorted(sub["_clean_entity"].astype(str).unique().tolist())

    if not sources or not entities:
        return None

    # Layout: Sources on left (x=0), Entities in middle (x=1), Flagged events on right (x=2)
    pos = {}
    for i, src in enumerate(sources):
        y = 1.0 - (i / max(1, len(sources) - 1)) if len(sources) > 1 else 0.5
        pos[("source", src)] = (0.0, y)

    for i, ent in enumerate(entities):
        y = 1.0 - (i / max(1, len(entities) - 1)) if len(entities) > 1 else 0.5
        pos[("entity", ent)] = (1.0, y)

    flagged_rows = sub[
        sub.get("requires_review", pd.Series(False, index=sub.index)).astype(bool)
    ].head(30)
    flagged_nodes = []
    for i, (_, r) in enumerate(flagged_rows.iterrows()):
        eid = str(r.get("event_id", f"row-{i}"))
        node_key = ("event", f"{eid}#{i}")
        y = 1.0 - (i / max(1, len(flagged_rows) - 1)) if len(flagged_rows) > 1 else 0.5
        pos[node_key] = (2.0, y)
        flagged_nodes.append((node_key, eid, r))

    edge_x, edge_y = [], []
    # Source -> Entity edges
    se_pairs = sub[["source_type", "_clean_entity"]].drop_duplicates()
    for _, r in se_pairs.iterrows():
        x0, y0 = pos[("source", str(r["source_type"]))]
        x1, y1 = pos[("entity", str(r["_clean_entity"]))]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    # Entity -> Flagged Event edges
    alert_edge_x, alert_edge_y = [], []
    for node_key, _, r in flagged_nodes:
        x0, y0 = pos[("entity", str(r["_clean_entity"]))]
        x1, y1 = pos[node_key]
        alert_edge_x.extend([x0, x1, None])
        alert_edge_y.extend([y0, y1, None])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=1.2, color="rgba(150, 160, 175, 0.5)"),
            hoverinfo="none",
            name="Source-Entity link",
        )
    )
    if alert_edge_x:
        fig.add_trace(
            go.Scatter(
                x=alert_edge_x,
                y=alert_edge_y,
                mode="lines",
                line=dict(width=1.5, color="rgba(230, 85, 65, 0.65)", dash="dot"),
                hoverinfo="none",
                name="Anomaly link",
            )
        )

    # Source nodes
    fig.add_trace(
        go.Scatter(
            x=[pos[("source", s)][0] for s in sources],
            y=[pos[("source", s)][1] for s in sources],
            mode="markers+text",
            text=sources,
            textposition="middle left",
            marker=dict(size=16, color="#3B82F6", symbol="square"),
            name="Log Sources",
            hovertext=[f"Source: {s}" for s in sources],
            hoverinfo="text",
        )
    )

    # Entity nodes (sized/colored by max risk_score if present)
    ent_colors = []
    ent_hovers = []
    for ent in entities:
        ent_rows = sub[sub["_clean_entity"] == ent]
        max_risk = int(ent_rows["risk_score"].max()) if "risk_score" in ent_rows.columns else 0
        flagged_n = (
            int(ent_rows["requires_review"].sum()) if "requires_review" in ent_rows.columns else 0
        )
        color = "#EF4444" if max_risk >= 50 else ("#F59E0B" if max_risk > 0 else "#10B981")
        ent_colors.append(color)
        ent_hovers.append(
            f"Entity: {ent}<br>Events: {len(ent_rows)} | Flagged: {flagged_n} | Max risk: {max_risk}"
        )

    short_labels = [e if len(e) <= 32 else "..." + e[-29:] for e in entities]
    fig.add_trace(
        go.Scatter(
            x=[pos[("entity", e)][0] for e in entities],
            y=[pos[("entity", e)][1] for e in entities],
            mode="markers+text",
            text=short_labels,
            textposition="top center",
            marker=dict(size=14, color=ent_colors, line=dict(width=1, color="white")),
            name="Entities",
            hovertext=ent_hovers,
            hoverinfo="text",
        )
    )

    # Flagged Event nodes
    if flagged_nodes:
        fig.add_trace(
            go.Scatter(
                x=[pos[nk][0] for nk, _, _ in flagged_nodes],
                y=[pos[nk][1] for nk, _, _ in flagged_nodes],
                mode="markers+text",
                text=[eid for _, eid, _ in flagged_nodes],
                textposition="middle right",
                marker=dict(size=12, color="#DC2626", symbol="diamond"),
                name="Flagged Events",
                hovertext=[
                    f"{eid}: {r.get('review_category', '')}<br>{r.get('temporal_reason', '')}"
                    for _, eid, r in flagged_nodes
                ],
                hoverinfo="text",
            )
        )

    fig.update_layout(
        title="Entity–Source–Anomaly Provenance Graph",
        showlegend=True,
        height=max(420, min(850, max(len(entities), len(flagged_nodes)) * 28 + 120)),
        xaxis=dict(
            tickvals=[0.0, 1.0, 2.0],
            ticktext=["Log Sources", "Entities", "Flagged Events"],
            range=[-0.55, 2.55],
            showgrid=False,
            zeroline=False,
        ),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        margin=dict(l=30, r=30, t=55, b=30),
    )
    return fig


def build_before_after_comparison(df: pd.DataFrame, max_points: int = 200) -> go.Figure | None:
    """
    Compare naive recorded local clock order (Before normalization) vs.
    timezone-validated UTC order (After normalization).
    """
    if (
        df.empty
        or "timestamp_local" not in df.columns
        or "timestamp_utc" not in df.columns
    ):
        return None

    both = df[df["timestamp_local"].notna() & df["timestamp_utc"].notna()].copy()
    if both.empty:
        return None

    both = both.sort_values("timestamp_utc").head(max_points).copy()
    both["_local_naive"] = pd.to_datetime(both["timestamp_local"], errors="coerce")
    both = both[both["_local_naive"].notna()].copy()
    if both.empty:
        return None

    both["utc_rank"] = range(1, len(both) + 1)
    both["local_rank"] = both["_local_naive"].rank(method="first").astype(int)
    both["rank_shifted"] = both["utc_rank"] != both["local_rank"]

    fig = go.Figure()
    for _, row in both.iterrows():
        color = "#F59E0B" if row["rank_shifted"] else "rgba(100, 116, 139, 0.35)"
        width = 2.0 if row["rank_shifted"] else 1.0
        fig.add_trace(
            go.Scatter(
                x=["Before (Raw Local Clock)", "After (Normalized UTC)"],
                y=[row["local_rank"], row["utc_rank"]],
                mode="lines+markers",
                line=dict(color=color, width=width),
                marker=dict(size=7),
                showlegend=False,
                hovertext=(
                    f"{row.get('event_id', '')} ({row.get('timezone', '')})<br>"
                    f"Raw: {row.get('timestamp_original', '')} (rank {row['local_rank']})<br>"
                    f"UTC: {row['timestamp_utc']} (rank {row['utc_rank']})"
                ),
                hoverinfo="text",
            )
        )

    shifted_n = int(both["rank_shifted"].sum())
    fig.update_layout(
        title=f"Before vs. After Validation Order ({shifted_n} event(s) shifted position after UTC normalization)",
        yaxis_title="Chronological Rank (1 = earliest)",
        yaxis=dict(autorange="reversed"),
        height=max(380, min(750, len(both) * 18 + 120)),
        margin=dict(l=40, r=40, t=55, b=35),
    )
    return fig


def build_activity_heatmap(df: pd.DataFrame) -> go.Figure | None:
    """
    Build an Hour-of-Day (UTC 00-23) x Source Type heatmap showing event volume
    and flagged-event density per time bucket.
    """
    if df.empty or "timestamp_utc" not in df.columns or "source_type" not in df.columns:
        return None

    valid = df[df["timestamp_utc"].notna()].copy()
    if valid.empty:
        return None

    valid["_hour"] = valid["timestamp_utc"].dt.hour
    valid["_src"] = valid["source_type"].fillna("Unknown").astype(str)
    if "requires_review" in valid.columns:
        valid["_flagged"] = valid["requires_review"].astype(bool)
    elif "temporal_flag" in valid.columns:
        valid["_flagged"] = valid["temporal_flag"] != "No conflict detected"
    else:
        valid["_flagged"] = False

    sources = sorted(valid["_src"].unique().tolist())
    hours = list(range(24))

    total_pivot = (
        valid.pivot_table(
            index="_src",
            columns="_hour",
            values="event_id",
            aggfunc="count",
            fill_value=0,
        )
        .reindex(index=sources, columns=hours, fill_value=0)
    )
    flagged_pivot = (
        valid.pivot_table(
            index="_src",
            columns="_hour",
            values="_flagged",
            aggfunc="sum",
            fill_value=0,
        )
        .reindex(index=sources, columns=hours, fill_value=0)
    )

    hover_text = []
    for src in sources:
        row_hover = []
        for hr in hours:
            tot = int(total_pivot.loc[src, hr])
            flg = int(flagged_pivot.loc[src, hr])
            row_hover.append(f"Source: {src}<br>UTC Hour: {hr:02d}:00<br>Events: {tot}<br>Flagged: {flg}")
        hover_text.append(row_hover)

    fig = go.Figure(
        data=go.Heatmap(
            z=total_pivot.values,
            x=[f"{h:02d}:00" for h in hours],
            y=sources,
            colorscale="YlOrRd",
            text=hover_text,
            hoverinfo="text",
            colorbar=dict(title="Events"),
        )
    )
    fig.update_layout(
        title="Hourly Activity Heatmap (UTC Hour × Source Type)",
        xaxis_title="UTC Hour of Day",
        yaxis_title="Source Type",
        height=max(320, min(650, len(sources) * 55 + 160)),
        margin=dict(l=40, r=30, t=55, b=40),
    )
    return fig
