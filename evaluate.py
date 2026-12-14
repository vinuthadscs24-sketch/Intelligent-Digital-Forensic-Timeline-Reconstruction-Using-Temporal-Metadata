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


def _compute_per_class_metrics(
    expected_labels: pd.Series,
    predicted_labels: pd.Series,
) -> dict[str, dict[str, float | int]]:
    """Compute per-class support, TP/FP/FN, precision, recall, and F1."""
    labels = sorted(set(expected_labels.astype(str)) | set(predicted_labels.astype(str)))
    metrics: dict[str, dict[str, float | int]] = {}
    for lbl in labels:
        exp_mask = expected_labels == lbl
        pred_mask = predicted_labels == lbl
        tp_c = int((exp_mask & pred_mask).sum())
        fp_c = int((~exp_mask & pred_mask).sum())
        fn_c = int((exp_mask & ~pred_mask).sum())
        prec_c = tp_c / (tp_c + fp_c) if (tp_c + fp_c) > 0 else 0.0
        rec_c = tp_c / (tp_c + fn_c) if (tp_c + fn_c) > 0 else 0.0
        f1_c = (2 * prec_c * rec_c / (prec_c + rec_c)) if (prec_c + rec_c) > 0 else 0.0
        metrics[lbl] = {
            "support": int(exp_mask.sum()),
            "tp": tp_c,
            "fp": fp_c,
            "fn": fn_c,
            "precision": prec_c,
            "recall": rec_c,
            "f1": f1_c,
        }
    return metrics


def evaluate_predictions(
    events_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    enable_nlp: bool = True,
) -> dict:
    """
    Run the production detection pipeline on events_df and compare against truth_df.

    Ground-truth labels are only used here for evaluation, never during detection.
    """
    t0 = time.perf_counter()
    validated = validate_timestamps(events_df)
    analyzed = detect_temporal_conflicts(validated, enable_nlp=enable_nlp)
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
    per_class = _compute_per_class_metrics(expected_rule_label, merged["predicted_label"])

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
        "per_class_metrics": per_class,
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


def build_nlp_paraphrase_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build a benchmark dataset with non-regex forensic log phrasings and volatile IDs
    to measure the incremental value of the NLP lifecycle & near-duplicate layer.
    """
    records = [
        (
            {
                "event_id": "NLP-NORM-1",
                "source_type": "System",
                "event_description": "user login succeeded",
                "timestamp_original": "2026-11-05 08:00:00",
                "timezone": "+00:00",
                "entity_key": "HOST-01",
            },
            "normal",
            "Baseline authentication event",
        ),
        (
            {
                "event_id": "NLP-NORM-2",
                "source_type": "File",
                "event_description": "installer dropped binary to temp folder",
                "timestamp_original": "2026-11-05 08:10:00",
                "timezone": "+00:00",
                "entity_key": "C:/Temp/helper.exe",
            },
            "normal",
            "Valid NLP creation followed by later execution",
        ),
        (
            {
                "event_id": "NLP-NORM-3",
                "source_type": "File",
                "event_description": "process executed binary image",
                "timestamp_original": "2026-11-05 08:15:00",
                "timezone": "+00:00",
                "entity_key": "C:/Temp/helper.exe",
            },
            "normal",
            "Execution after creation",
        ),
        (
            {
                "event_id": "NLP-ORD-ACC",
                "source_type": "File",
                "event_description": "Report.docx opened for reading",
                "timestamp_original": "2026-11-05 09:50:00",
                "timezone": "+00:00",
                "entity_key": "C:/Case/Report.docx",
            },
            "ordering_test",
            "Access phrased without 'accessed' before creation",
        ),
        (
            {
                "event_id": "NLP-ORD-CR1",
                "source_type": "File",
                "event_description": "Report.docx generated and stored on volume",
                "timestamp_original": "2026-11-05 10:00:00",
                "timezone": "+00:00",
                "entity_key": "C:/Case/Report.docx",
            },
            "ordering_test",
            "Related creation after paraphrased access",
        ),
        (
            {
                "event_id": "NLP-ORD-CR2",
                "source_type": "File",
                "event_description": "payload written to disk by process",
                "timestamp_original": "2026-11-05 11:00:00",
                "timezone": "+00:00",
                "entity_key": "C:/Case/Config.ini",
            },
            "ordering_test",
            "Related creation after paraphrased overwrite",
        ),
        (
            {
                "event_id": "NLP-ORD-MOD",
                "source_type": "File",
                "event_description": "Config.ini overwritten and saved",
                "timestamp_original": "2026-11-05 10:55:00",
                "timezone": "+00:00",
                "entity_key": "C:/Case/Config.ini",
            },
            "ordering_test",
            "Modification phrased without 'modified' before creation",
        ),
        (
            {
                "event_id": "NLP-ND-1",
                "source_type": "Browser",
                "event_description": "Chrome visited portal.test pid=412 tab=1",
                "timestamp_original": "2026-11-05 12:00:00",
                "timezone": "+00:00",
                "entity_key": "portal.test",
            },
            "near_duplicate_candidate",
            "Semantic near-duplicate pair with volatile IDs",
        ),
        (
            {
                "event_id": "NLP-ND-2",
                "source_type": "Browser",
                "event_description": "Chrome visited portal.test pid=988 tab=2",
                "timestamp_original": "2026-11-05 12:00:02",
                "timezone": "+00:00",
                "entity_key": "portal.test",
            },
            "near_duplicate_candidate",
            "Semantic near-duplicate pair with volatile IDs",
        ),
    ]
    events = [ev for ev, _, _ in records]
    truth = [
        {"event_id": ev["event_id"], "ground_truth_label": lbl, "reason": rsn}
        for ev, lbl, rsn in records
    ]
    return pd.DataFrame(events), pd.DataFrame(truth)


def evaluate_nlp_ablation(events_df: pd.DataFrame, truth_df: pd.DataFrame) -> dict:
    """Compare detection metrics with `enable_nlp=True` vs `enable_nlp=False`."""
    with_nlp = evaluate_predictions(events_df, truth_df, enable_nlp=True)
    without_nlp = evaluate_predictions(events_df, truth_df, enable_nlp=False)
    return {
        "with_nlp": with_nlp,
        "without_nlp": without_nlp,
        "precision_delta": with_nlp["precision"] - without_nlp["precision"],
        "recall_delta": with_nlp["recall"] - without_nlp["recall"],
        "f1_delta": with_nlp["f1"] - without_nlp["f1"],
        "exact_accuracy_delta": with_nlp["exact_accuracy"] - without_nlp["exact_accuracy"],
    }


def run_nlp_ablation_benchmark() -> dict:
    """Run NLP ablation on the non-regex paraphrase dataset."""
    events_df, truth_df = build_nlp_paraphrase_dataset()
    return evaluate_nlp_ablation(events_df, truth_df)


def _print_summary(summary: dict, label: str = "") -> None:
    if label:
        print(f"=== {label} ===")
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
    per_class = summary.get("per_class_metrics", {})
    if per_class:
        print("\nPer-class metrics:")
        for cls_name, m in per_class.items():
            print(
                f"  {cls_name:26s} support={m['support']:3d} "
                f"P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}"
            )
    if not summary["mismatches"].empty:
        print("\nMismatches:")
        print(summary["mismatches"].to_string(index=False))
    else:
        print("\nNo mismatches found.")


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
    parser.add_argument(
        "--nlp-ablation",
        action="store_true",
        help="Compare detection quality with NLP enabled vs. disabled.",
    )
    args = parser.parse_args()

    if args.nlp_ablation:
        if args.inject_errors:
            events_df, truth_df = build_error_injection_dataset()
            ablation = evaluate_nlp_ablation(events_df, truth_df)
        elif args.events != Path("data/sample_events.csv") or args.truth != Path("data/ground_truth.csv"):
            ablation = evaluate_nlp_ablation(pd.read_csv(args.events), pd.read_csv(args.truth))
        else:
            ablation = run_nlp_ablation_benchmark()
        _print_summary(ablation["without_nlp"], "NLP Disabled (Regex Only)")
        print()
        _print_summary(ablation["with_nlp"], "NLP Enabled (TF-IDF + NB + Cosine)")
        print(
            f"\nNLP Delta -> Recall: {ablation['recall_delta']:+.4f}, "
            f"F1: {ablation['f1_delta']:+.4f}, "
            f"Exact-label accuracy: {ablation['exact_accuracy_delta']:+.4f}"
        )
        return

    if args.inject_errors:
        summary = run_error_injection_benchmark()
        _print_summary(summary, "Controlled Error-Injection Benchmark")
    else:
        events_df = pd.read_csv(args.events)
        truth_df = pd.read_csv(args.truth)
        summary = evaluate_predictions(events_df, truth_df)
        _print_summary(summary)


if __name__ == "__main__":
    main()
