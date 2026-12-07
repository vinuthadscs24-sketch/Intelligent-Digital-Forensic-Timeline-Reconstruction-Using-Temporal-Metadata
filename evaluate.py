"""Offline evaluation of timeline validation and temporal conflict detection against ground truth."""

import argparse
from pathlib import Path
import time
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
    if flag == "Near-duplicate candidate":
        return "near_duplicate_candidate"
    if flag == "Timestamp manipulation indicator":
        return "timestomp"
    if flag == "Cross-source mismatch":
        return "cross_source_mismatch"
    if flag == "Clock-change anchor":
        return "clock_change_anchor"
    if flag == "Epoch/future anomaly":
        return "epoch_future_anomaly"

    return "normal"


def evaluate_predictions(events_df: pd.DataFrame, truth_df: pd.DataFrame) -> dict:
    """
    Run the production detection pipeline on events_df and compare against truth_df.

    Ground-truth labels are only used here for evaluation, never during detection.
    """
    t0 = time.perf_counter()
    validated = validate_timestamps(events_df)
    analyzed = detect_temporal_conflicts(validated)
    elapsed_sec = time.perf_counter() - t0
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
        [
            "event_id",
            "ground_truth_label",
            "expected_rule_label",
            "predicted_label",
            "timestamp_status",
            "temporal_flag",
        ]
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
        "elapsed_seconds": elapsed_sec,
        "mismatches": mismatches,
        "results": merged,
    }


def build_error_injection_dataset(num_baseline_entities: int = 25) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate a clean multi-source baseline timeline and inject documented synthetic faults
    to evaluate precision, recall, and false-positive control.
    """
    events = []
    truth = []
    base_time = pd.Timestamp("2026-10-25 08:00:00")

    # Baseline: Disk + EventLog creation events with consistent 90-second clock drift
    for i in range(num_baseline_entities):
        ts_disk = base_time + pd.Timedelta(minutes=i * 5)
        ts_log = ts_disk + pd.Timedelta(seconds=90)
        entity = f"C:/Case/doc_{i:03d}.txt"

        eid_disk = f"BASE-D-{i:03d}"
        eid_log = f"BASE-L-{i:03d}"
        events.append(
            {
                "event_id": eid_disk,
                "source_type": "Disk",
                "event_description": f"doc_{i:03d}.txt created",
                "timestamp_original": ts_disk.strftime("%Y-%m-%d %H:%M:%S"),
                "timezone": "+00:00",
                "entity_key": entity,
                "notes": "Baseline Disk creation",
            }
        )
        truth.append(
            {
                "event_id": eid_disk,
                "ground_truth_label": "normal",
                "reason": "Clean baseline with constant 90s source offset",
            }
        )
        events.append(
            {
                "event_id": eid_log,
                "source_type": "EventLog",
                "event_description": f"doc_{i:03d}.txt created",
                "timestamp_original": ts_log.strftime("%Y-%m-%d %H:%M:%S"),
                "timezone": "+00:00",
                "entity_key": entity,
                "notes": "Baseline EventLog creation (+90s clock drift)",
            }
        )
        truth.append(
            {
                "event_id": eid_log,
                "ground_truth_label": "normal",
                "reason": "Clean baseline with constant 90s source offset",
            }
        )

    # Injected faults (explicitly documented)
    injected = [
        (
            {
                "event_id": "INJ-MISS",
                "source_type": "System",
                "event_description": "USB mounted",
                "timestamp_original": "",
                "timezone": "+05:30",
                "entity_key": "USB-9",
                "notes": "Injected missing timestamp",
            },
            "missing_timestamp",
            "Injected blank timestamp",
        ),
        (
            {
                "event_id": "INJ-INV",
                "source_type": "File",
                "event_description": "bad.log modified",
                "timestamp_original": "not-a-timestamp",
                "timezone": "+00:00",
                "entity_key": "C:/Case/bad.log",
                "notes": "Injected invalid timestamp",
            },
            "invalid_timestamp",
            "Injected unparseable timestamp",
        ),
        (
            {
                "event_id": "INJ-UNK-TZ",
                "source_type": "Browser",
                "event_description": "Visited portal.example",
                "timestamp_original": "2026-10-25 11:00:00",
                "timezone": "UNKNOWN",
                "entity_key": "portal.example",
                "notes": "Injected unknown timezone",
            },
            "unknown_timezone",
            "Injected unknown timezone",
        ),
        (
            {
                "event_id": "INJ-ORD-CREATE",
                "source_type": "File",
                "event_description": "secret.pdf created",
                "timestamp_original": "2026-10-25 12:00:00",
                "timezone": "+00:00",
                "entity_key": "C:/Case/secret.pdf",
                "notes": "Injected ordering conflict creation",
            },
            "ordering_test",
            "Creation later than modified event",
        ),
        (
            {
                "event_id": "INJ-ORD-MOD",
                "source_type": "File",
                "event_description": "secret.pdf modified",
                "timestamp_original": "2026-10-25 11:45:00",
                "timezone": "+00:00",
                "entity_key": "C:/Case/secret.pdf",
                "notes": "Injected modification before creation",
            },
            "ordering_test",
            "Modified before earliest recorded creation",
        ),
        (
            {
                "event_id": "INJ-TIMESTOMP",
                "source_type": "EventLog",
                "event_description": "C:/Case/payload.ps1 creation time changed",
                "timestamp_original": "2026-10-25 12:15:00",
                "timezone": "+00:00",
                "entity_key": "C:/Case/payload.ps1",
                "notes": "PreviousCreationUtcTime=2026-10-25 12:10:00 NewCreationUtcTime=2024-01-01 00:00:00",
            },
            "timestomp",
            "Injected Sysmon-style creation-time modification",
        ),
        (
            {
                "event_id": "INJ-CS-DISK",
                "source_type": "Disk",
                "event_description": "anomaly.bin created",
                "timestamp_original": "2024-05-01 10:00:00",
                "timezone": "+00:00",
                "entity_key": "C:/Case/anomaly.bin",
                "notes": "Injected backdated Disk timestamp",
            },
            "cross_source_mismatch",
            "Deviates from Disk-EventLog median offset",
        ),
        (
            {
                "event_id": "INJ-CS-LOG",
                "source_type": "EventLog",
                "event_description": "anomaly.bin created",
                "timestamp_original": "2026-10-25 12:20:00",
                "timezone": "+00:00",
                "entity_key": "C:/Case/anomaly.bin",
                "notes": "Matching EventLog creation for anomaly.bin",
            },
            "cross_source_mismatch",
            "Deviates from Disk-EventLog median offset",
        ),
        (
            {
                "event_id": "INJ-DUP-1",
                "source_type": "Browser",
                "event_description": "Downloaded report.zip",
                "timestamp_original": "2026-10-25 12:30:00",
                "timezone": "+00:00",
                "entity_key": "report.zip",
                "notes": "First copy of duplicate candidate",
            },
            "duplicate_candidate",
            "Exact match with INJ-DUP-2",
        ),
        (
            {
                "event_id": "INJ-DUP-2",
                "source_type": "Browser",
                "event_description": "Downloaded report.zip",
                "timestamp_original": "2026-10-25 12:30:00",
                "timezone": "+00:00",
                "entity_key": "report.zip",
                "notes": "Second copy of duplicate candidate",
            },
            "duplicate_candidate",
            "Exact match with INJ-DUP-1",
        ),
    ]

    for ev, label, reason in injected:
        events.append(ev)
        truth.append(
            {
                "event_id": ev["event_id"],
                "ground_truth_label": label,
                "reason": reason,
            }
        )

    return pd.DataFrame(events), pd.DataFrame(truth)


def run_error_injection_benchmark(num_baseline_entities: int = 25) -> dict:
    """Run controlled error-injection evaluation on synthetic multi-source timelines."""
    events_df, truth_df = build_error_injection_dataset(
        num_baseline_entities=num_baseline_entities
    )
    return evaluate_predictions(events_df, truth_df)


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
    parser.add_argument(
        "--inject-errors",
        action="store_true",
        help="Run controlled error-injection evaluation instead of reading CSV paths.",
    )
    args = parser.parse_args()

    if args.inject_errors:
        summary = run_error_injection_benchmark()
        print("Mode: Controlled Error-Injection Benchmark")
    else:
        events_df = pd.read_csv(args.events)
        truth_df = pd.read_csv(args.truth)
        summary = evaluate_predictions(events_df, truth_df)

    print(
        f"Evaluated events: {summary['total_evaluated']} "
        f"in {summary['elapsed_seconds']:.3f}s"
    )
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
