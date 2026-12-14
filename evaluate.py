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
        "events_per_second": (len(merged) / elapsed_sec) if elapsed_sec > 0 else 0.0,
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


def build_realistic_noisy_benchmark(
    num_events: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate a larger (~2,000+ event) noisy multi-source forensic benchmark with:
    - Two clock regimes separated by a logged Event ID 4616 clock change
    - Clean sub-tolerance I/O jitter (±1.2s) and legitimate lifecycles / re-creations
    - Unusual-hour normal events (02:00-04:00 UTC) for false-positive control
    - Explicit + paraphrased anomalies across all rule categories
    - Realistic hard boundary cases (benign latency spikes and covert sub-threshold
      or unseen-slang anomalies) so metrics reflect real-world FP/FN trade-offs.
    """
    import random

    rng = random.Random(seed)
    events: list[dict] = []
    truth: list[dict] = []
    idx_counter = 0

    def _add(
        source_type: str,
        desc: str,
        ts_str: str,
        tz: str,
        entity: str,
        label: str,
        reason: str,
        notes: str = "",
        prefix: str = "REAL",
    ) -> None:
        nonlocal idx_counter
        idx_counter += 1
        eid = f"{prefix}-{idx_counter:05d}"
        events.append(
            {
                "event_id": eid,
                "source_type": source_type,
                "event_description": desc,
                "timestamp_original": ts_str,
                "timezone": tz,
                "entity_key": entity,
                "notes": notes,
            }
        )
        truth.append(
            {
                "event_id": eid,
                "ground_truth_label": label,
                "reason": reason,
            }
        )

    base_t0 = pd.Timestamp("2026-11-10 06:00:00")
    regime_switch = base_t0 + pd.Timedelta(hours=6)

    # 1. Clock-change anchor separating Regime 0 (+45s drift) and Regime 1 (-120s drift)
    _add(
        "EventLog",
        "The system time was changed",
        regime_switch.strftime("%Y-%m-%d %H:%M:%S"),
        "+00:00",
        "WORKSTATION-01",
        "clock_change_anchor",
        "Logged Event ID 4616 system clock change separating drift regimes",
        notes="Security Event ID 4616",
    )

    # 2. Realistic injected anomalies + hard FP/FN boundary cases (~120 events)
    # Timestamp validation faults
    for k in range(6):
        _add("System", "USB storage state polled", "", "+05:30", f"USB-{k}", "missing_timestamp", "Blank timestamp")
        _add(
            "File",
            f"cache_{k}.tmp modified",
            "yesterday" if k % 2 == 0 else "2026-13-45 99:00:00",
            "+00:00",
            f"C:/Temp/cache_{k}.tmp",
            "invalid_timestamp",
            "Non-parseable or relative-word timestamp",
        )
        _add(
            "Browser",
            f"Visited intranet page {k}",
            (base_t0 + pd.Timedelta(minutes=15 + k)).strftime("%Y-%m-%d %H:%M:%S"),
            "UNKNOWN",
            f"intranet.local/p/{k}",
            "unknown_timezone",
            "Explicit UNKNOWN timezone",
        )

    # Ordering conflicts (regex + paraphrased NLP + post-deletion)
    for k in range(8):
        ent = f"C:/Case/order_{k:02d}.docx"
        t_cr = base_t0 + pd.Timedelta(minutes=40 + k * 7)
        t_acc = t_cr - pd.Timedelta(minutes=4)
        if k < 4:
            _add("File", f"order_{k:02d}.docx accessed", t_acc.strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "ordering_test", "Explicit access before creation")
            _add("File", f"order_{k:02d}.docx created", t_cr.strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "ordering_test", "Creation after earlier access")
        else:
            _add("File", f"order_{k:02d}.docx opened for reading", t_acc.strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "ordering_test", "Paraphrased access before creation")
            _add("File", f"order_{k:02d}.docx generated and stored on volume", t_cr.strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "ordering_test", "Paraphrased creation after access")

    for k in range(4):
        ent = f"C:/Case/deleted_{k:02d}.log"
        t_del = base_t0 + pd.Timedelta(minutes=120 + k * 5)
        _add("File", f"deleted_{k:02d}.log created", (t_del - pd.Timedelta(minutes=10)).strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "normal", "Creation prior to deletion")
        _add("File", f"deleted_{k:02d}.log deleted", t_del.strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "normal", "Recorded deletion")
        _add("File", f"deleted_{k:02d}.log accessed", (t_del + pd.Timedelta(minutes=2)).strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "ordering_test", "Post-deletion access without re-creation")

    # Timestomp indicators (Sysmon Event ID 2 + NTFS SI vs FN)
    for k in range(6):
        ent = f"C:/Windows/Temp/stage_{k:02d}.exe"
        ts = base_t0 + pd.Timedelta(minutes=160 + k * 4)
        if k < 3:
            _add(
                "EventLog",
                f"{ent} creation time changed",
                ts.strftime("%Y-%m-%d %H:%M:%S"),
                "+00:00",
                ent,
                "timestomp",
                "Logged Sysmon Event ID 2 creation time change",
                notes="PreviousCreationUtcTime=2026-11-10 08:40:00 NewCreationUtcTime=2023-02-01 00:00:00",
            )
        else:
            _add(
                "NTFS",
                f"{ent} $STANDARD_INFORMATION creation timestamp",
                "2022-01-15 03:00:00",
                "+00:00",
                ent,
                "timestomp",
                "NTFS $SI creation precedes $FN creation",
            )
            _add(
                "NTFS",
                f"{ent} $FILE_NAME creation timestamp",
                ts.strftime("%Y-%m-%d %H:%M:%S"),
                "+00:00",
                ent,
                "timestomp",
                "Paired $FN creation timestamp",
            )

    # Cross-source mismatches (large anomalies across both clock regimes)
    for k in range(6):
        ent = f"C:/Evidence/cs_anom_{k:02d}.bin"
        t_disk = (base_t0 if k < 3 else regime_switch) + pd.Timedelta(minutes=25 + k * 8)
        t_log = t_disk + pd.Timedelta(hours=12 if k % 2 == 0 else -18)
        _add("Disk", f"cs_anom_{k:02d}.bin created", t_disk.strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "cross_source_mismatch", "Backdated/forward-shifted Disk record")
        _add("EventLog", f"cs_anom_{k:02d}.bin created", t_log.strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "cross_source_mismatch", "Paired EventLog record deviating from regime median")

    # Exact duplicates & semantic near-duplicates
    for k in range(4):
        ent = f"portal_{k:02d}.example"
        t_dup = base_t0 + pd.Timedelta(minutes=210 + k * 3)
        _add("Browser", f"Visited https://{ent}/login", t_dup.strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "duplicate_candidate", "Exact duplicate pair")
        _add("Browser", f"Visited https://{ent}/login", t_dup.strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "duplicate_candidate", "Exact duplicate pair")

        t_nd = t_dup + pd.Timedelta(seconds=30)
        _add("Browser", f"Chrome visited {ent} pid={100 + k} tab=1", t_nd.strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "near_duplicate_candidate", "Semantic near-duplicate with volatile PID")
        _add("Browser", f"Chrome visited {ent} pid={900 + k} tab=2", (t_nd + pd.Timedelta(seconds=1.5)).strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "near_duplicate_candidate", "Semantic near-duplicate within 2s")

    # Hard False-Positive boundary cases: benign I/O jitter (>2s) & rapid benign user clicks
    for k in range(3):
        ent = f"C:/Case/heavy_io_{k:02d}.dat"
        t_disk = base_t0 + pd.Timedelta(minutes=260 + k * 6)
        # Baseline regime 0 drift is +45s; +48.5s is a 3.5s benign flush delay (> 2.0s tolerance)
        t_log = t_disk + pd.Timedelta(seconds=48.5)
        _add("Disk", f"heavy_io_{k:02d}.dat created", t_disk.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], "+00:00", ent, "normal", "Benign 3.5s flush jitter exceeding 2s rule tolerance (hard FP)")
        _add("EventLog", f"heavy_io_{k:02d}.dat created", t_log.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], "+00:00", ent, "normal", "Benign 3.5s flush jitter exceeding 2s rule tolerance (hard FP)")

    for k in range(2):
        ent = f"rapid_click_{k:02d}.example"
        t_click = base_t0 + pd.Timedelta(minutes=285 + k * 2)
        _add("Browser", f"Opened dashboard {ent}", t_click.strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "normal", "Benign rapid double-click within 1.2s (hard FP)")
        _add("Browser", f"Opened dashboard {ent}", (t_click + pd.Timedelta(seconds=1.2)).strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "normal", "Benign rapid double-click within 1.2s (hard FP)")

    # Hard False-Negative boundary cases: subtle 1.1s covert shift & oblique slang ordering
    for k in range(3):
        ent = f"C:/Case/covert_{k:02d}.dll"
        t_disk = base_t0 + pd.Timedelta(minutes=300 + k * 4)
        t_log = t_disk + pd.Timedelta(seconds=46.1)  # only +1.1s residual (<2.0s rule tolerance)
        _add("Disk", f"covert_{k:02d}.dll created", t_disk.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], "+00:00", ent, "cross_source_mismatch", "Covert 1.1s sub-tolerance shift (hard FN)")
        _add("EventLog", f"covert_{k:02d}.dll created", t_log.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], "+00:00", ent, "cross_source_mismatch", "Covert 1.1s sub-tolerance shift (hard FN)")

    for k in range(2):
        ent = f"C:/Case/slang_{k:02d}.bin"
        t_base = base_t0 + pd.Timedelta(minutes=320 + k * 4)
        _add("File", f"slang_{k:02d}.bin inspected in memory", t_base.strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "ordering_test", "Oblique phrasing outside regex/NB corpus (hard FN)")
        _add("File", f"slang_{k:02d}.bin materialized on volume", (t_base + pd.Timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "ordering_test", "Oblique creation phrasing outside regex/NB corpus (hard FN)")

    # 3. Fill remaining budget up to `num_events` with realistic clean multi-source activity
    remaining = max(0, num_events - len(events))
    # Build groups of 4 events (Disk create, EventLog create with regime drift + jitter, File access, File modify)
    # plus occasional unusual-hour cron/login events and safe delete -> recreate cycles.
    pair_idx = 0
    while len(events) < num_events:
        pair_idx += 1
        in_regime_1 = (pair_idx % 2 == 0)
        anchor_base = regime_switch if in_regime_1 else base_t0
        regime_drift = -120.0 if in_regime_1 else 45.0
        jitter = rng.uniform(-1.1, 1.1)

        t_disk = anchor_base + pd.Timedelta(minutes=30 + (pair_idx % 240), seconds=rng.randint(0, 50))
        t_log = t_disk + pd.Timedelta(seconds=regime_drift + jitter)
        ent = f"C:/Users/analyst/docs/item_{pair_idx:04d}.txt"

        if pair_idx % 15 == 0:
            # Legitimate unusual-hour (02:00-04:00 UTC) scheduled backup/login event with unique second-level timestamps
            night_ts = pd.Timestamp("2026-11-10 02:00:00") + pd.Timedelta(seconds=pair_idx * 17)
            _add(
                "System",
                "Scheduled backup service heartbeat",
                night_ts.strftime("%Y-%m-%d %H:%M:%S"),
                "+00:00",
                f"HOST-{(pair_idx % 4) + 1:02d}",
                "unusual_time_test",
                "Legitimate off-hours automated service activity",
            )
            continue

        _add("Disk", f"item_{pair_idx:04d}.txt created", t_disk.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], "+00:00", ent, "normal", "Clean Disk creation")
        if len(events) >= num_events:
            break
        _add("EventLog", f"item_{pair_idx:04d}.txt created", t_log.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], "+00:00", ent, "normal", "Clean EventLog creation within regime drift + jitter")
        if len(events) >= num_events:
            break
        _add("File", f"item_{pair_idx:04d}.txt accessed", (t_disk + pd.Timedelta(seconds=12)).strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "normal", "Valid access after creation")
        if len(events) >= num_events:
            break
        _add("File", f"item_{pair_idx:04d}.txt modified", (t_disk + pd.Timedelta(seconds=25)).strftime("%Y-%m-%d %H:%M:%S"), "+00:00", ent, "normal", "Valid modification after creation")

    # Shuffle deterministically to verify order-independent reconstruction
    combined = list(zip(events, truth))
    rng.shuffle(combined)
    shuffled_events = [ev for ev, _ in combined]
    shuffled_truth = [tr for _, tr in combined]
    return pd.DataFrame(shuffled_events), pd.DataFrame(shuffled_truth)


def run_realistic_noisy_benchmark(
    num_events: int = 2000,
    seed: int = 42,
    enable_nlp: bool = True,
) -> dict:
    """Run evaluation on the large noisy multi-source forensic benchmark."""
    events_df, truth_df = build_realistic_noisy_benchmark(
        num_events=num_events,
        seed=seed,
    )
    return evaluate_predictions(events_df, truth_df, enable_nlp=enable_nlp)


def _print_summary(summary: dict, label: str = "") -> None:
    if label:
        print(f"=== {label} ===")
    print(
        f"Evaluated events: {summary['total_evaluated']} "
        f"in {summary['elapsed_seconds']:.3f}s "
        f"({summary.get('events_per_second', 0.0):.0f} events/s)"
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
    parser.add_argument(
        "--realistic-benchmark",
        action="store_true",
        help="Run the large (~2,000+ event) noisy multi-source benchmark with realistic FP/FN edge cases.",
    )
    parser.add_argument(
        "--num-events",
        type=int,
        default=2000,
        help="Target event count for --realistic-benchmark (default: 2000).",
    )
    args = parser.parse_args()

    if args.nlp_ablation:
        if args.realistic_benchmark:
            events_df, truth_df = build_realistic_noisy_benchmark(num_events=args.num_events)
            ablation = evaluate_nlp_ablation(events_df, truth_df)
        elif args.inject_errors:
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

    if args.realistic_benchmark:
        summary = run_realistic_noisy_benchmark(num_events=args.num_events)
        _print_summary(summary, f"Realistic Noisy Benchmark ({args.num_events} events)")
    elif args.inject_errors:
        summary = run_error_injection_benchmark()
        _print_summary(summary, "Controlled Error-Injection Benchmark")
    else:
        events_df = pd.read_csv(args.events)
        truth_df = pd.read_csv(args.truth)
        summary = evaluate_predictions(events_df, truth_df)
        _print_summary(summary)


if __name__ == "__main__":
    main()
