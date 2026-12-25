
"""Metrics for Node 05 special-tag predictions against Golden."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Any


# ============================================================
# PATHS AND SETTINGS
# ============================================================

WORKING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WORKING_DIR.parent

INPUT_PATH = PROJECT_ROOT / "data" / "pool1_gt.json"

PREDICTIONS_DIR = WORKING_DIR / "results" / "node_05"

OUTPUT_PATH = WORKING_DIR / "results" / "metrics_node_05.json"

REMOVE_PUNCTUATION = True

SPECIAL_TAGS = (
    "fio",
    "name",
    "repeat",
    "filler",
    "miss",
)

LANG_TIME_IOU_THRESHOLD = 0.8

AUDIO_OFFSET_PRECISION = 6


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
# AUDIO VALIDATION
# ============================================================

def extract_audio_interval(
    item: dict[str, Any],
) -> tuple[dict[str, float] | None, str | None]:
    """
    Extract and validate audio.start and audio.finish.

    Audio positions are measured in seconds.

    Returns:
        (audio_interval, None) when valid;
        (None, reason) when invalid or missing.
    """

    audio = item.get("audio")

    if not isinstance(audio, dict):
        return None, "missing_audio_object"

    start = audio.get("start")
    finish = audio.get("finish")

    for field_name, value in (
        ("start", start),
        ("finish", finish),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            return None, f"invalid_audio_{field_name}"

    if start < 0:
        return None, "negative_audio_start"

    if finish <= start:
        return None, "invalid_audio_interval"

    return {
        "start": start,
        "finish": finish,
    }, None


# ============================================================
# ANNOTATION EXTRACTION
# ============================================================

def extract_annotations(
    result: dict[str, Any],
) -> tuple[dict[str, Counter], list[dict[str, Any]], int]:
    """
    Extract annotations.

    Special tags:
        Compare by normalized text.

    Language segments:
        Compare by character-position IoU.
        Language codes are ignored.

    Audio positions:
        Extracted separately for matched lang_time segments.

    Invalid language character positions are excluded from evaluation.
    Invalid audio positions do not exclude a segment from IoU evaluation.
    """

    annotations: dict[str, Counter] = {}
    lang_time_segments: list[dict[str, Any]] = []

    invalid_lang_time_positions = 0

    for raw_tag, values in result.items():

        if raw_tag in {"text", "metadata", "filename"}:
            continue

        if not isinstance(raw_tag, str):
            continue

        tag = normalize_tag(raw_tag)

        if not isinstance(values, list):
            continue

        # ----------------------------------------------------
        # Foreign-language segments
        # ----------------------------------------------------

        if tag == "lang_time":

            for item in values:

                if not isinstance(item, dict):
                    invalid_lang_time_positions += 1
                    continue

                position = item.get("position")

                if not isinstance(position, dict):
                    invalid_lang_time_positions += 1
                    continue

                start = position.get("start")
                finish = position.get("finish")

                valid_number_types = (int, float)

                valid_position = (
                    isinstance(start, valid_number_types)
                    and not isinstance(start, bool)
                    and isinstance(finish, valid_number_types)
                    and not isinstance(finish, bool)
                    and math.isfinite(start)
                    and math.isfinite(finish)
                    and start >= 0
                    and finish > start
                )

                if not valid_position:
                    invalid_lang_time_positions += 1
                    continue

                audio, audio_error = extract_audio_interval(item)

                lang_time_segments.append({
                    "start": start,
                    "finish": finish,
                    "text": item.get("text"),
                    "audio": audio,
                    "audio_error": audio_error,
                })

            continue

        # ----------------------------------------------------
        # Ordinary special tags
        # ----------------------------------------------------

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

    return (
        annotations,
        lang_time_segments,
        invalid_lang_time_positions,
    )


# ============================================================
# LANG_TIME CHARACTER POSITION METRICS
# ============================================================

def calculate_iou(
    reference: dict[str, Any],
    hypothesis: dict[str, Any],
) -> float:
    """
    Calculate Intersection over Union for two character intervals.
    """

    intersection = max(
        0,
        min(reference["finish"], hypothesis["finish"])
        - max(reference["start"], hypothesis["start"])
    )

    union = (
        max(reference["finish"], hypothesis["finish"])
        - min(reference["start"], hypothesis["start"])
    )

    if union <= 0:
        return 0.0

    return intersection / union


def calculate_lang_time_metrics(
    reference: list[dict[str, Any]],
    hypothesis: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Match foreign-language segments using character-position IoU.

    Language codes and segment text are ignored.

    Matching is one-to-one:
    one Golden segment can match only one Prediction segment.
    """

    candidates = []

    for ref_index, ref in enumerate(reference):

        for hyp_index, hyp in enumerate(hypothesis):

            iou = calculate_iou(ref, hyp)

            if iou >= LANG_TIME_IOU_THRESHOLD:
                candidates.append({
                    "ref_index": ref_index,
                    "hyp_index": hyp_index,
                    "iou": iou,
                })

    # Prefer matches with the highest IoU.
    candidates.sort(
        key=lambda item: item["iou"],
        reverse=True,
    )

    matched_reference = set()
    matched_hypothesis = set()
    matches = []

    for candidate in candidates:

        ref_index = candidate["ref_index"]
        hyp_index = candidate["hyp_index"]

        if ref_index in matched_reference:
            continue

        if hyp_index in matched_hypothesis:
            continue

        matched_reference.add(ref_index)
        matched_hypothesis.add(hyp_index)

        matches.append({
            "reference_index": ref_index,
            "prediction_index": hyp_index,
            "iou": candidate["iou"],
        })

    tp = len(matches)
    fp = len(hypothesis) - tp
    fn = len(reference) - tp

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
        "golden_count": len(reference),
        "prediction_count": len(hypothesis),
        "iou_threshold": LANG_TIME_IOU_THRESHOLD,
        "matches": matches,
    }


# ============================================================
# AUDIO OFFSET METRICS
# ============================================================

def calculate_offset_statistics(
    values: list[float],
) -> dict[str, Any]:
    """
    Calculate statistics for signed audio offsets.

    MAE and RMSE use absolute error and squared error respectively.
    """

    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "mae": None,
            "rmse": None,
        }

    result = {
        "count": len(values),
        "mean": mean(values),
        "median": median(values),
        "min": min(values),
        "max": max(values),
        "mae": mean(abs(value) for value in values),
        "rmse": math.sqrt(
            mean(value ** 2 for value in values)
        ),
    }

    return {
        key: (
            round(value, AUDIO_OFFSET_PRECISION)
            if isinstance(value, float)
            else value
        )
        for key, value in result.items()
    }


def calculate_audio_offset_metrics(
    reference: list[dict[str, Any]],
    hypothesis: list[dict[str, Any]],
    matches: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Calculate audio start/finish offsets for already matched lang_time
    segments.

    Matching is inherited from character-position IoU.

    Signed offsets:
        prediction - golden

    Positive value:
        Prediction boundary is later than Golden.

    Negative value:
        Prediction boundary is earlier than Golden.

    Segments with invalid or missing audio positions are excluded
    only from audio-offset calculations.
    """

    start_offsets = []
    finish_offsets = []
    duration_offsets = []

    matched_segments = []

    invalid_golden_audio = 0
    invalid_prediction_audio = 0
    invalid_pair_audio = 0

    for match in matches:

        ref_index = match["reference_index"]
        hyp_index = match["prediction_index"]

        ref = reference[ref_index]
        hyp = hypothesis[hyp_index]

        golden_audio = ref.get("audio")
        prediction_audio = hyp.get("audio")

        golden_audio_valid = isinstance(golden_audio, dict)
        prediction_audio_valid = isinstance(prediction_audio, dict)

        if not golden_audio_valid:
            invalid_golden_audio += 1

        if not prediction_audio_valid:
            invalid_prediction_audio += 1

        if not golden_audio_valid or not prediction_audio_valid:
            invalid_pair_audio += 1

            matched_segments.append({
                "reference_index": ref_index,
                "prediction_index": hyp_index,
                "iou": match["iou"],
                "audio_status": "invalid_or_missing",
                "golden_audio_error": ref.get("audio_error"),
                "prediction_audio_error": hyp.get("audio_error"),
                "golden_text": ref.get("text"),
                "prediction_text": hyp.get("text"),
            })

            continue

        golden_start = golden_audio["start"]
        golden_finish = golden_audio["finish"]

        prediction_start = prediction_audio["start"]
        prediction_finish = prediction_audio["finish"]

        start_offset = prediction_start - golden_start
        finish_offset = prediction_finish - golden_finish

        golden_duration = golden_finish - golden_start
        prediction_duration = prediction_finish - prediction_start

        duration_offset = prediction_duration - golden_duration

        start_offsets.append(start_offset)
        finish_offsets.append(finish_offset)
        duration_offsets.append(duration_offset)

        matched_segments.append({
            "reference_index": ref_index,
            "prediction_index": hyp_index,
            "iou": round(match["iou"], 6),
            "audio_status": "matched",

            "golden": {
                "text": ref.get("text"),
                "start": golden_start,
                "finish": golden_finish,
                "duration": round(golden_duration, AUDIO_OFFSET_PRECISION),
            },

            "prediction": {
                "text": hyp.get("text"),
                "start": prediction_start,
                "finish": prediction_finish,
                "duration": round(
                    prediction_duration,
                    AUDIO_OFFSET_PRECISION,
                ),
            },

            "offsets": {
                "start_seconds": round(
                    start_offset,
                    AUDIO_OFFSET_PRECISION,
                ),
                "finish_seconds": round(
                    finish_offset,
                    AUDIO_OFFSET_PRECISION,
                ),
                "duration_seconds": round(
                    duration_offset,
                    AUDIO_OFFSET_PRECISION,
                ),
                "absolute_start_seconds": round(
                    abs(start_offset),
                    AUDIO_OFFSET_PRECISION,
                ),
                "absolute_finish_seconds": round(
                    abs(finish_offset),
                    AUDIO_OFFSET_PRECISION,
                ),
            },
        })

    return {
        "matched_segments_count": len(start_offsets),
        "invalid_golden_audio_positions": invalid_golden_audio,
        "invalid_prediction_audio_positions": invalid_prediction_audio,
        "invalid_audio_pairs": invalid_pair_audio,

        "start_offset_seconds": calculate_offset_statistics(
            start_offsets
        ),

        "finish_offset_seconds": calculate_offset_statistics(
            finish_offsets
        ),

        "duration_offset_seconds": calculate_offset_statistics(
            duration_offsets
        ),

        "matched_segments": matched_segments,
    }


# ============================================================
# ORDINARY TAG METRICS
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

    # Global TP/FP/FN counters for ordinary special tags.
    global_tag_counts: dict[str, dict[str, int]] = {}

    # Global lang_time counts.
    global_lang_time_tp = 0
    global_lang_time_fp = 0
    global_lang_time_fn = 0

    global_golden_lang_time_count = 0
    global_prediction_lang_time_count = 0

    invalid_golden_lang_time_positions = 0
    invalid_prediction_lang_time_positions = 0

    # Global audio offsets.
    global_audio_start_offsets = []
    global_audio_finish_offsets = []
    global_audio_duration_offsets = []

    global_invalid_golden_audio = 0
    global_invalid_prediction_audio = 0
    global_invalid_audio_pairs = 0

    audio_offset_files = []

    evaluated_files = 0
    missing_predictions = 0

    golden_filenames = set()

    # --------------------------------------------------------
    # Process Golden records
    # --------------------------------------------------------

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

        (
            reference,
            reference_lang_time,
            invalid_reference_lang_time,
        ) = extract_annotations(gt_result)

        invalid_golden_lang_time_positions += (
            invalid_reference_lang_time
        )

        # ----------------------------------------------------
        # 2. Node 05 prediction
        # ----------------------------------------------------

        prediction_data, error = load_prediction(file_name)

        if prediction_data is None:

            missing_predictions += 1

            prediction = {}
            prediction_lang_time = []
            invalid_prediction_lang_time = 0

            prediction_status = "missing"
            prediction_error = error

        else:

            (
                prediction,
                prediction_lang_time,
                invalid_prediction_lang_time,
            ) = extract_annotations(prediction_data)

            prediction_status = "found"
            prediction_error = None

        invalid_prediction_lang_time_positions += (
            invalid_prediction_lang_time
        )

        # ----------------------------------------------------
        # 3. Ordinary special-tag metrics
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

            counts = global_tag_counts.setdefault(
                tag,
                {"tp": 0, "fp": 0, "fn": 0},
            )

            counts["tp"] += metrics["tp"]
            counts["fp"] += metrics["fp"]
            counts["fn"] += metrics["fn"]

        # ----------------------------------------------------
        # 4. lang_time character-position metrics
        # ----------------------------------------------------

        lang_time_metrics = calculate_lang_time_metrics(
            reference_lang_time,
            prediction_lang_time,
        )

        # ----------------------------------------------------
        # 5. Audio offset metrics for matched lang_time segments
        # ----------------------------------------------------

        audio_metrics = calculate_audio_offset_metrics(
            reference=reference_lang_time,
            hypothesis=prediction_lang_time,
            matches=lang_time_metrics["matches"],
        )

        # Store audio metrics separately from IoU metrics.
        lang_time_metrics["audio_offsets"] = {
            key: value
            for key, value in audio_metrics.items()
            if key != "matched_segments"
        }

        file_tag_metrics["lang_time"] = lang_time_metrics

        # Aggregate file-level IoU counts.
        global_lang_time_tp += lang_time_metrics["tp"]
        global_lang_time_fp += lang_time_metrics["fp"]
        global_lang_time_fn += lang_time_metrics["fn"]

        global_golden_lang_time_count += len(reference_lang_time)
        global_prediction_lang_time_count += len(prediction_lang_time)

        # Aggregate audio offsets.
        for segment in audio_metrics["matched_segments"]:

            if segment["audio_status"] != "matched":
                continue

            offsets = segment["offsets"]

            global_audio_start_offsets.append(
                offsets["start_seconds"]
            )

            global_audio_finish_offsets.append(
                offsets["finish_seconds"]
            )

            global_audio_duration_offsets.append(
                offsets["duration_seconds"]
            )

        global_invalid_golden_audio += (
            audio_metrics["invalid_golden_audio_positions"]
        )

        global_invalid_prediction_audio += (
            audio_metrics["invalid_prediction_audio_positions"]
        )

        global_invalid_audio_pairs += (
            audio_metrics["invalid_audio_pairs"]
        )

        audio_offset_files.append({
            "file_name": file_name,
            "prediction_status": prediction_status,
            "matched_segments_count": audio_metrics[
                "matched_segments_count"
            ],
            "invalid_golden_audio_positions": audio_metrics[
                "invalid_golden_audio_positions"
            ],
            "invalid_prediction_audio_positions": audio_metrics[
                "invalid_prediction_audio_positions"
            ],
            "invalid_audio_pairs": audio_metrics[
                "invalid_audio_pairs"
            ],
            "start_offset_seconds": audio_metrics[
                "start_offset_seconds"
            ],
            "finish_offset_seconds": audio_metrics[
                "finish_offset_seconds"
            ],
            "duration_offset_seconds": audio_metrics[
                "duration_offset_seconds"
            ],
            "matched_segments": audio_metrics["matched_segments"],
        })

        # ----------------------------------------------------
        # 6. File-level overall metrics
        # ----------------------------------------------------

        files.append({
            "file_name": file_name,
            "prediction_status": prediction_status,
            "prediction_error": prediction_error,
            "tags": file_tag_metrics,
            "overall": calculate_overall_metrics(file_tag_metrics),
        })

        evaluated_files += 1

    # ========================================================
    # GLOBAL METRICS
    # ========================================================

    global_tag_metrics = {}

    # --------------------------------------------------------
    # 7. Ordinary special tags
    # --------------------------------------------------------

    all_tags = set(SPECIAL_TAGS) | set(global_tag_counts)

    for tag in sorted(all_tags):

        counts = global_tag_counts.get(
            tag,
            {"tp": 0, "fp": 0, "fn": 0},
        )

        tp = counts["tp"]
        fp = counts["fp"]
        fn = counts["fn"]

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

        global_tag_metrics[tag] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "golden_count": tp + fn,
            "prediction_count": tp + fp,
        }

    # --------------------------------------------------------
    # 8. lang_time global IoU metrics
    # --------------------------------------------------------

    tp = global_lang_time_tp
    fp = global_lang_time_fp
    fn = global_lang_time_fn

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

    global_tag_metrics["lang_time"] = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "golden_count": global_golden_lang_time_count,
        "prediction_count": global_prediction_lang_time_count,
        "iou_threshold": LANG_TIME_IOU_THRESHOLD,
    }

    # --------------------------------------------------------
    # 9. Overall micro-average
    # --------------------------------------------------------

    overall = calculate_overall_metrics(global_tag_metrics)

    # --------------------------------------------------------
    # 10. Global audio offset statistics
    # --------------------------------------------------------

    global_audio_offsets = {
        "matched_segments_count": len(global_audio_start_offsets),

        "invalid_golden_audio_positions": global_invalid_golden_audio,
        "invalid_prediction_audio_positions": global_invalid_prediction_audio,
        "invalid_audio_pairs": global_invalid_audio_pairs,

        "start_offset_seconds": calculate_offset_statistics(
            global_audio_start_offsets
        ),

        "finish_offset_seconds": calculate_offset_statistics(
            global_audio_finish_offsets
        ),

        "duration_offset_seconds": calculate_offset_statistics(
            global_audio_duration_offsets
        ),
    }

    # --------------------------------------------------------
    # 11. Extra prediction files
    # --------------------------------------------------------

    prediction_filenames = {
        path.stem
        for path in PREDICTIONS_DIR.glob("*.json")
    }

    extra_predictions = sorted(
        prediction_filenames - golden_filenames
    )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    return {
        "settings": {
            "matching": {
                "special_tags": "tag_type_and_normalized_text",
                "lang_time": "character_position_iou",
                "audio_offsets": (
                    "audio_start_and_finish_of_iou_matched_segments"
                ),
            },

            "positions_used": {
                "special_tags": False,
                "lang_time": True,
                "audio_offsets": True,
            },

            "lang_time_iou_threshold": LANG_TIME_IOU_THRESHOLD,
            "lang_time_language_codes_ignored": True,

            "audio_offset_sign": (
                "prediction_audio_position_minus_golden_audio_position"
            ),

            "audio_offset_unit": "seconds",

            "audio_offset_precision": AUDIO_OFFSET_PRECISION,

            "audio_offset_statistics": [
                "mean",
                "median",
                "min",
                "max",
                "mae",
                "rmse",
            ],

            "remove_punctuation": REMOVE_PUNCTUATION,
            "duplicate_occurrences": "counted",
            "global_aggregation": "sum_file_level_tp_fp_fn",

            "invalid_lang_time_positions": "excluded_from_metrics",
            "invalid_audio_positions": (
                "excluded_only_from_audio_offset_metrics"
            ),
        },

        "summary": {
            "golden_records": len(data),
            "evaluated_files": evaluated_files,
            "missing_predictions": missing_predictions,
            "skipped_records": len(skipped),
            "extra_prediction_files": len(extra_predictions),

            "golden_lang_time_segments": global_golden_lang_time_count,
            "prediction_lang_time_segments": global_prediction_lang_time_count,

            "invalid_golden_lang_time_positions": (
                invalid_golden_lang_time_positions
            ),

            "invalid_prediction_lang_time_positions": (
                invalid_prediction_lang_time_positions
            ),

            "audio_matched_segments": len(global_audio_start_offsets),

            "invalid_golden_audio_positions": global_invalid_golden_audio,
            "invalid_prediction_audio_positions": global_invalid_prediction_audio,
            "invalid_audio_pairs": global_invalid_audio_pairs,
        },

        "overall": overall,

        "tags": global_tag_metrics,

        "audio_offsets": {
            "global": global_audio_offsets,
            "files": audio_offset_files,
        },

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

    return f"{value:.4f}"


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

    # --------------------------------------------------------
    # Audio offsets
    # --------------------------------------------------------

    audio = report["audio_offsets"]["global"]

    print("\n--- Audio position offsets ---")

    print(
        f"Matched audio segments: "
        f"{audio['matched_segments_count']}"
    )

    print(
        f"Invalid Golden audio positions: "
        f"{audio['invalid_golden_audio_positions']}"
    )

    print(
        f"Invalid Prediction audio positions: "
        f"{audio['invalid_prediction_audio_positions']}"
    )

    print(
        f"Invalid audio pairs: "
        f"{audio['invalid_audio_pairs']}"
    )

    audio_metrics = (
        ("Start offset", audio["start_offset_seconds"]),
        ("Finish offset", audio["finish_offset_seconds"]),
        ("Duration offset", audio["duration_offset_seconds"]),
    )

    for label, metrics in audio_metrics:

        print(f"\n{label} (seconds):")

        print(f"  Count:  {metrics['count']}")
        print(f"  Mean:   {format_metric(metrics['mean'])}")
        print(f"  Median: {format_metric(metrics['median'])}")
        print(f"  Min:    {format_metric(metrics['min'])}")
        print(f"  Max:    {format_metric(metrics['max'])}")
        print(f"  MAE:    {format_metric(metrics['mae'])}")
        print(f"  RMSE:   {format_metric(metrics['rmse'])}")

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
