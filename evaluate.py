"""Offline evaluation of timeline validation and temporal conflict detection against ground truth."""

import argparse
from pathlib import Path
import pandas as pd

from timestamp_validation import validate_timestamps
from temporal_analysis import detect_temporal_conflicts


NON_FLAGGED_GROUND_TRUTH_LABELS = {"normal", "unusual_time_test"}


def map_prediction_to_label(row: pd.Series) -> str:
    """Map validation status and temporal flag to an evaluation label."""
    status = str(row.get("timestamp_status", "")).strip()
    if status == "Missing timestamp":
        return "missing_timestamp"
    if status == "Invalid timestamp":
        return "invalid_timestamp"
    if status in {"Timezone unknown", "Invalid/unsupported timezone"}:
        return "unknown_timezone"

    flag = str(row.get("temporal_flag", "")).strip()
    if flag in {"Potential ordering conflict", "Related ordering conflict"}:
        return "ordering_test"
    if flag == "Duplicate candidate":
        return "duplicate_candidate"
    if flag == "Timestamp manipulation indicator":
        return "timestomp"
    if flag == "Cross-source mismatch":
        return "cross_source_mismatch"

    return "normal"


def evaluate_predictions(events_df: pd.DataFrame, truth_df: pd.DataFrame) -> dict:
    """
    Run the production detection pipeline on events_df and compare against truth_df.

    Ground-truth labels are only used here for evaluation, never during detection.
    """
    validated = validate_timestamps(events_df)
    analyzed = detect_temporal_conflicts(validated)
    analyzed["predicted_label"] = analyzed.apply(map_prediction_to_label, axis=1)

    merged = analyzed.merge(truth_df, on="event_id", how="inner")

    expected_flag = ~merged["ground_truth_label"].isin(NON_FLAGGED_GROUND_TRUTH_LABELS)
    predicted_flag = merged["predicted_label"] != "normal"

    tp = int((expected_flag & predicted_flag).sum())
    fp = int((~expected_flag & predicted_flag).sum())
    tn = int((~expected_flag & ~predicted_flag).sum())
    fn = int((expected_flag & ~predicted_flag).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Exact label match (treating unusual_time_test as expecting "normal" from rule-based detector)
    expected_rule_label = merged["ground_truth_label"].replace({"unusual_time_test": "normal"})
    merged["expected_rule_label"] = expected_rule_label
    merged["exact_match"] = merged["predicted_label"] == expected_rule_label

    mismatches = merged[~merged["exact_match"]][
        ["event_id", "ground_truth_label", "expected_rule_label", "predicted_label", "timestamp_status", "temporal_flag"]
    ].copy()

    return {
        "total_evaluated": int(len(merged)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_accuracy": float(merged["exact_match"].mean()) if len(merged) else 0.0,
        "mismatches": mismatches,
        "results": merged,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate forensic timeline detection against ground truth.")
    parser.add_argument(
        "--events",
        type=Path,
        default=Path("data/sample_events.csv"),
        help="Path to input events CSV.",
    )
    parser.add_argument(
        "--truth",
        type=Path,
        default=Path("data/ground_truth.csv"),
        help="Path to ground truth CSV.",
    )
    args = parser.parse_args()

    events_df = pd.read_csv(args.events)
    truth_df = pd.read_csv(args.truth)

    summary = evaluate_predictions(events_df, truth_df)

    print(f"Evaluated events: {summary['total_evaluated']}")
    print(
        f"Binary review confusion matrix -> "
        f"TP={summary['tp']}, FP={summary['fp']}, TN={summary['tn']}, FN={summary['fn']}"
    )
    print(
        f"Precision={summary['precision']:.4f}  "
        f"Recall={summary['recall']:.4f}  "
        f"F1={summary['f1']:.4f}  "
        f"Exact-label accuracy={summary['exact_accuracy']:.4f}"
    )

    if not summary["mismatches"].empty:
        print("\nMismatches:")
        print(summary["mismatches"].to_string(index=False))
    else:
        print("\nNo mismatches found.")


if __name__ == "__main__":
    main()
