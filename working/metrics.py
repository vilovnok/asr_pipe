
"""Metrics for Node 05 special-tag predictions against Golden."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


# ============================================================
# PATHS AND SETTINGS
# ============================================================

WORKING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WORKING_DIR.parent

INPUT_PATH = PROJECT_ROOT / "data" / "pool1_gt.json"

PREDICTIONS_DIR = (
    WORKING_DIR / "results" / "node_05"
)

OUTPUT_PATH = (
    WORKING_DIR / "results" / "metrics_node_05.json"
)

REMOVE_PUNCTUATION = True

SPECIAL_TAGS = (
    "fio",
    "name",
    "repeat",
    "filler",
    "miss",
)


# ============================================================
# JSON
# ============================================================

def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text: str) -> str:
    """
    Minimal normalization:
    - lowercase;
    - remove punctuation;
    - replace underscores with spaces;
    - collapse multiple spaces.

    Words, repetitions and fillers are preserved.
    """

    text = text.lower()

    if REMOVE_PUNCTUATION:
        text = re.sub(r"[^\w\s]", " ", text)

    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# TAG NORMALIZATION
# ============================================================

def normalize_tag(tag: str) -> str:
    """
    Normalize all language-specific tags to one common tag.

    Examples:
        time_lang_en -> lang_time
        lang_time_en -> lang_time
        lang_time_de -> lang_time
        lang_time_und -> lang_time
    """

    if tag.startswith("time_lang_"):
        return "lang_time"

    if tag.startswith("lang_time_"):
        return "lang_time"

    return tag

# ============================================================
# ANNOTATION EXTRACTION
# ============================================================

def extract_annotations(
    result: dict[str, Any],
) -> dict[str, Counter]:
    """
    Extract annotations grouped by tag.

    Each tag contains a Counter of normalized text occurrences.
    Positions are intentionally ignored.
    """

    annotations: dict[str, Counter] = {}

    for raw_tag, values in result.items():

        if raw_tag in {"text", "metadata", "filename"}:
            continue

        if not isinstance(raw_tag, str):
            continue

        tag = normalize_tag(raw_tag)

        if not isinstance(values, list):
            continue

        counter = annotations.setdefault(tag, Counter())

        for item in values:

            if not isinstance(item, dict):
                continue

            text = item.get("text")

            if not isinstance(text, str) or not text.strip():
                continue

            normalized = normalize_text(text)

            if normalized:
                counter[normalized] += 1

    return annotations


# ============================================================
# METRICS
# ============================================================

def calculate_tag_metrics(
    reference: Counter,
    hypothesis: Counter,
) -> dict[str, Any]:
    """
    Compare Golden and Prediction using normalized text.

    Matching is based on tag type + text.
    Positions are ignored.

    Counters preserve duplicate occurrences.
    """

    true_positive = sum((reference & hypothesis).values())

    false_positive = sum(hypothesis.values()) - true_positive

    false_negative = sum(reference.values()) - true_positive

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative

    precision = (
        true_positive / precision_denominator
        if precision_denominator > 0
        else None
    )

    recall = (
        true_positive / recall_denominator
        if recall_denominator > 0
        else None
    )

    if precision is not None and recall is not None:
        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0
    else:
        f1 = None

    return {
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "golden_count": sum(reference.values()),
        "prediction_count": sum(hypothesis.values()),
    }


def calculate_overall_metrics(
    tag_metrics: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Micro-averaged metrics across all tag types.
    """

    tp = sum(item["tp"] for item in tag_metrics.values())
    fp = sum(item["fp"] for item in tag_metrics.values())
    fn = sum(item["fn"] for item in tag_metrics.values())

    precision = tp / (tp + fp) if tp + fp > 0 else None
    recall = tp / (tp + fn) if tp + fn > 0 else None

    if precision is not None and recall is not None:
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )
    else:
        f1 = None

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# ============================================================
# FILE MATCHING
# ============================================================

def load_prediction(
    file_name: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """
    Find Node 05 prediction by filename.

    Golden:
        major_hall_session_2_part_5.json

    Prediction:
        major_hall_session_2_part_5.json
    """

    prediction_path = (
        PREDICTIONS_DIR / f"{Path(file_name).stem}.json"
    )

    if not prediction_path.exists():
        return None, f"Prediction not found: {prediction_path.name}"

    try:
        prediction = load_json(prediction_path)

    except (OSError, json.JSONDecodeError) as e:
        return None, f"Cannot read prediction: {e}"

    if not isinstance(prediction, dict):
        return None, "Prediction JSON must contain an object"

    return prediction, None


# ============================================================
# PROCESSING
# ============================================================

def process_data(data: list[dict[str, Any]]) -> dict[str, Any]:

    files = []
    skipped = []

    # Global counters
    global_reference: dict[str, Counter] = {}
    global_prediction: dict[str, Counter] = {}

    evaluated_files = 0
    missing_predictions = 0

    # Files present in Golden
    golden_filenames = set()

    for item in data:

        file_name = item.get("file_name")

        if not isinstance(file_name, str) or not file_name:
            skipped.append({
                "file_name": file_name,
                "reason": "Missing or invalid file_name",
            })
            continue

        filename_key = Path(file_name).stem
        golden_filenames.add(filename_key)

        gt_result = item.get("result")

        if not isinstance(gt_result, dict):
            skipped.append({
                "file_name": file_name,
                "reason": "Missing or invalid result",
            })
            continue

        # ----------------------------------------------------
        # 1. Golden annotations
        # ----------------------------------------------------

        reference = extract_annotations(gt_result)

        # ----------------------------------------------------
        # 2. Node 05 prediction
        # ----------------------------------------------------

        prediction_data, error = load_prediction(file_name)

        if prediction_data is None:
            missing_predictions += 1
            prediction = {}
            prediction_status = "missing"
            prediction_error = error

        else:
            prediction = extract_annotations(prediction_data)
            prediction_status = "found"
            prediction_error = None

        # ----------------------------------------------------
        # 3. Collect all tag types
        # ----------------------------------------------------

        all_tags = (
            set(SPECIAL_TAGS)
            | set(reference)
            | set(prediction)
        )

        file_tag_metrics = {}

        for tag in sorted(all_tags):

            ref_counter = reference.get(tag, Counter())
            hyp_counter = prediction.get(tag, Counter())

            metrics = calculate_tag_metrics(
                ref_counter,
                hyp_counter,
            )

            file_tag_metrics[tag] = metrics

            global_reference.setdefault(tag, Counter()).update(
                ref_counter
            )

            global_prediction.setdefault(tag, Counter()).update(
                hyp_counter
            )

        files.append({
            "file_name": file_name,
            "prediction_status": prediction_status,
            "prediction_error": prediction_error,
            "tags": file_tag_metrics,
            "overall": calculate_overall_metrics(file_tag_metrics),
        })

        evaluated_files += 1

    # --------------------------------------------------------
    # 4. Global metrics
    # --------------------------------------------------------

    all_tags = (
        set(SPECIAL_TAGS)
        | set(global_reference)
        | set(global_prediction)
    )

    global_tag_metrics = {}

    for tag in sorted(all_tags):

        global_tag_metrics[tag] = calculate_tag_metrics(
            global_reference.get(tag, Counter()),
            global_prediction.get(tag, Counter()),
        )

    overall = calculate_overall_metrics(global_tag_metrics)

    # --------------------------------------------------------
    # 5. Extra prediction files
    # --------------------------------------------------------

    prediction_filenames = {
        path.stem
        for path in PREDICTIONS_DIR.glob("*.json")
    }

    extra_predictions = sorted(
        prediction_filenames - golden_filenames
    )

    return {
        "settings": {
            "matching": "tag_type_and_normalized_text",
            "positions_used": False,
            "remove_punctuation": REMOVE_PUNCTUATION,
            "duplicate_occurrences": "counted",
        },
        "summary": {
            "golden_records": len(data),
            "evaluated_files": evaluated_files,
            "missing_predictions": missing_predictions,
            "skipped_records": len(skipped),
            "extra_prediction_files": len(extra_predictions),
        },
        "overall": overall,
        "tags": global_tag_metrics,
        "files": files,
        "skipped": skipped,
        "extra_predictions": extra_predictions,
    }


# ============================================================
# REPORT
# ============================================================

def format_metric(value: float | None) -> str:
    if value is None:
        return "N/A"

    return f"{value:.4f} ({value * 100:.2f}%)"


def print_report(report: dict[str, Any]) -> None:

    summary = report["summary"]

    print("\n" + "=" * 85)
    print("NODE 05 — SPECIAL TAGS EVALUATION")
    print("=" * 85)

    print(f"Golden records:       {summary['golden_records']}")
    print(f"Evaluated files:      {summary['evaluated_files']}")
    print(f"Missing predictions:  {summary['missing_predictions']}")
    print(f"Skipped records:      {summary['skipped_records']}")
    print(f"Extra predictions:    {summary['extra_prediction_files']}")

    print("\n--- Overall metrics (micro-average) ---")

    overall = report["overall"]

    print(
        f"TP: {overall['tp']} | "
        f"FP: {overall['fp']} | "
        f"FN: {overall['fn']}"
    )

    print(f"Precision: {format_metric(overall['precision'])}")
    print(f"Recall:    {format_metric(overall['recall'])}")
    print(f"F1:        {format_metric(overall['f1'])}")

    print("\n--- Metrics by tag ---")

    header = (
        f"{'Tag':<18}"
        f"{'TP':>8}"
        f"{'FP':>8}"
        f"{'FN':>8}"
        f"{'Precision':>13}"
        f"{'Recall':>13}"
        f"{'F1':>13}"
    )

    print(header)
    print("-" * len(header))

    for tag, metrics in report["tags"].items():

        print(
            f"{tag:<18}"
            f"{metrics['tp']:>8}"
            f"{metrics['fp']:>8}"
            f"{metrics['fn']:>8}"
            f"{format_metric(metrics['precision']):>13}"
            f"{format_metric(metrics['recall']):>13}"
            f"{format_metric(metrics['f1']):>13}"
        )

    if report["skipped"]:
        print("\n--- Skipped records ---")

        for item in report["skipped"]:
            print(f"{item['file_name']}: {item['reason']}")

    if report["extra_predictions"]:
        print("\n--- Predictions without Golden ---")

        for filename in report["extra_predictions"]:
            print(filename)

    print("=" * 85)


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Golden file not found: {INPUT_PATH}"
        )

    if not PREDICTIONS_DIR.exists():
        raise FileNotFoundError(
            f"Predictions directory not found: {PREDICTIONS_DIR}"
        )

    data = load_json(INPUT_PATH)

    if not isinstance(data, list):
        raise ValueError("Golden JSON must contain a list")

    print(f"Golden:      {INPUT_PATH}")
    print(f"Predictions: {PREDICTIONS_DIR}")
    print(f"Records:     {len(data)}")

    report = process_data(data)

    save_json(report, OUTPUT_PATH)

    print_report(report)

    print(f"\nResults saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
