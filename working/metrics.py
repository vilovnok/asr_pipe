
"""Metrics for Node 05 special-tag predictions against Golden."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any


# ============================================================
# PATHS AND SETTINGS
# ============================================================

WORKING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WORKING_DIR.parent

INPUT_PATH = PROJECT_ROOT / "data" / "pool1_gt.json"

PREDICTIONS_DIR = WORKING_DIR / "results" / "node_05"

NODE_04_DIR = WORKING_DIR / "results" / "node_04"

OUTPUT_PATH = WORKING_DIR / "results" / "metrics_node_05.json"

COMPARISON_OUTPUT_PATH = WORKING_DIR / "results" / "compaired.json"

REMOVE_PUNCTUATION = True

SPECIAL_TAGS = (
    "fio",
    "name",
    "repeat",
    "filler",
    "miss",
)

LANG_TIME_IOU_THRESHOLD = 0.8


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
) -> tuple[dict[str, Counter], list[dict[str, Any]], int]:
    """
    Extract annotations for metric calculation.

    Special tags:
        Compare by normalized text.

    Language segments:
        Compare by character-position IoU.
        Language codes are ignored.

    Invalid language-segment positions are excluded from evaluation.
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

        # Foreign-language segments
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

                lang_time_segments.append({
                    "start": start,
                    "finish": finish,
                })

            continue

        # Ordinary special tags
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

    return annotations, lang_time_segments, invalid_lang_time_positions


def extract_annotation_texts(
    result: dict[str, Any],
) -> dict[str, list[str]]:
    """
    Extract original annotation texts grouped by normalized tag.

    Used only for detailed Golden / Prediction comparison.
    """

    annotations: dict[str, list[str]] = {}

    for raw_tag, values in result.items():

        if raw_tag in {"text", "metadata", "filename"}:
            continue

        if not isinstance(raw_tag, str):
            continue

        if not isinstance(values, list):
            continue

        tag = normalize_tag(raw_tag)

        for item in values:

            if not isinstance(item, dict):
                continue

            text = item.get("text")

            if not isinstance(text, str) or not text.strip():
                continue

            if not normalize_text(text):
                continue

            annotations.setdefault(tag, []).append(text)

    return annotations


# ============================================================
# GOLDEN / PREDICTION COMPARISON
# ============================================================

def counter_to_list(counter: Counter) -> list[dict[str, Any]]:
    """Convert Counter to a JSON-friendly list."""

    return [
        {
            "word": word,
            "count": count,
        }
        for word, count in sorted(counter.items())
    ]


def compare_annotation_texts(
    golden_annotations: list[str],
    prediction_annotations: list[str],
) -> dict[str, Any]:
    """
    Compare Golden and Prediction annotations.

    Annotation-level:
        Exact normalized annotation text.

    Word-level:
        Normalized words across all annotations of the same tag.

    Duplicate occurrences are counted.
    Word order and annotation boundaries are ignored for word matching.
    """

    golden_normalized = [
        normalize_text(text)
        for text in golden_annotations
    ]

    prediction_normalized = [
        normalize_text(text)
        for text in prediction_annotations
    ]

    # --------------------------------------------------------
    # 1. Annotation-level comparison
    # --------------------------------------------------------

    prediction_remaining = Counter(prediction_normalized)

    golden_records = []

    for index, (original, normalized) in enumerate(
        zip(golden_annotations, golden_normalized)
    ):

        if prediction_remaining[normalized] > 0:
            status = "matched"
            prediction_remaining[normalized] -= 1
        else:
            status = "missed"

        golden_records.append({
            "index": index,
            "text": original,
            "normalized_text": normalized,
            "status": status,
        })

    golden_remaining = Counter(golden_normalized)

    prediction_records = []

    for index, (original, normalized) in enumerate(
        zip(prediction_annotations, prediction_normalized)
    ):

        if golden_remaining[normalized] > 0:
            status = "matched"
            golden_remaining[normalized] -= 1
        else:
            status = "extra"

        prediction_records.append({
            "index": index,
            "text": original,
            "normalized_text": normalized,
            "status": status,
        })

    # --------------------------------------------------------
    # 2. Word-level comparison
    # --------------------------------------------------------

    golden_words = Counter(
        word
        for text in golden_normalized
        for word in text.split()
    )

    prediction_words = Counter(
        word
        for text in prediction_normalized
        for word in text.split()
    )

    matched_words = golden_words & prediction_words
    missed_words = golden_words - prediction_words
    extra_words = prediction_words - golden_words

    return {
        "annotation_comparison": {
            "golden": golden_records,
            "prediction": prediction_records,
            "matched_count": sum(
                1 for item in golden_records
                if item["status"] == "matched"
            ),
            "missed_count": sum(
                1 for item in golden_records
                if item["status"] == "missed"
            ),
            "extra_count": sum(
                1 for item in prediction_records
                if item["status"] == "extra"
            ),
        },
        "word_comparison": {
            "golden_word_count": sum(golden_words.values()),
            "prediction_word_count": sum(prediction_words.values()),
            "matched_word_count": sum(matched_words.values()),
            "missed_word_count": sum(missed_words.values()),
            "extra_word_count": sum(extra_words.values()),
            "matched_words": counter_to_list(matched_words),
            "missed_words": counter_to_list(missed_words),
            "extra_words": counter_to_list(extra_words),
        },
    }


def build_file_comparison(
    file_name: str,
    golden_result: dict[str, Any],
    prediction_result: dict[str, Any],
    prediction_status: str,
) -> dict[str, Any]:
    """Build detailed Golden / Prediction comparison for one file."""

    golden_annotations = extract_annotation_texts(golden_result)
    prediction_annotations = extract_annotation_texts(prediction_result)

    all_tags = (
        set(SPECIAL_TAGS)
        | set(golden_annotations)
        | set(prediction_annotations)
    )

    tags = {}

    for tag in sorted(all_tags):

        tags[tag] = compare_annotation_texts(
            golden_annotations.get(tag, []),
            prediction_annotations.get(tag, []),
        )

    return {
        "file_name": file_name,
        "prediction_status": prediction_status,
        "tags": tags,
    }


# ============================================================
# LANG_TIME CHARACTER-POSITION IOU
# ============================================================

def calculate_iou(
    reference: dict[str, Any],
    hypothesis: dict[str, Any],
) -> float:
    """Calculate Intersection over Union for character intervals."""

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
    Matching is one-to-one.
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
# AUDIO POSITION EXTRACTION
# ============================================================

def is_valid_audio_interval(
    start: Any,
    finish: Any,
) -> bool:
    """Validate an audio interval."""

    return (
        isinstance(start, (int, float))
        and not isinstance(start, bool)
        and isinstance(finish, (int, float))
        and not isinstance(finish, bool)
        and math.isfinite(start)
        and math.isfinite(finish)
        and start >= 0
        and finish > start
    )


def extract_lang_time_audio(
    result: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    """
    Extract Golden lang_time segments with audio timestamps.

    Golden structure:
        {
            "time_lang_en": [
                {
                    "text": "...",
                    "audio": {
                        "start": 377.102,
                        "finish": 589.824
                    },
                    "position": {
                        "start": 5869,
                        "finish": 8181
                    }
                }
            ]
        }
    """

    segments = []
    invalid_count = 0

    for raw_tag, values in result.items():

        if not isinstance(raw_tag, str):
            continue

        if normalize_tag(raw_tag) != "lang_time":
            continue

        if not isinstance(values, list):
            continue

        for item in values:

            if not isinstance(item, dict):
                invalid_count += 1
                continue

            text = item.get("text")
            audio = item.get("audio")

            if not isinstance(text, str) or not text.strip():
                invalid_count += 1
                continue

            if not isinstance(audio, dict):
                invalid_count += 1
                continue

            start = audio.get("start")
            finish = audio.get("finish")

            if not is_valid_audio_interval(start, finish):
                invalid_count += 1
                continue

            segments.append({
                "text": text,
                "normalized_text": normalize_text(text),
                "audio": {
                    "start": float(start),
                    "finish": float(finish),
                },
            })

    return segments, invalid_count


# ============================================================
# NODE 04 AUDIO POSITION LOADING
# ============================================================

def load_node_04_segments(
    file_name: str,
) -> tuple[list[dict[str, Any]], str | None, int]:
    """
    Load foreign_segments from Node 04.

    Expected structure:
        {
            "foreign_segments": [
                {
                    "id": 1,
                    "text": "...",
                    "alignment": {...},
                    "audio": {
                        "start": 377.102,
                        "finish": 589.824
                    }
                }
            ]
        }
    """

    path = NODE_04_DIR / f"{Path(file_name).stem}.json"

    if not path.exists():
        return [], f"Node 04 file not found: {path.name}", 0

    try:
        data = load_json(path)

    except (OSError, json.JSONDecodeError) as e:
        return [], f"Cannot read Node 04 file: {e}", 0

    if not isinstance(data, dict):
        return [], "Node 04 JSON must contain an object", 0

    raw_segments = data.get("foreign_segments")

    if not isinstance(raw_segments, list):
        return [], "Missing or invalid foreign_segments", 0

    segments = []
    invalid_count = 0

    for index, item in enumerate(raw_segments):

        if not isinstance(item, dict):
            invalid_count += 1
            continue

        text = item.get("text")
        audio = item.get("audio")

        if not isinstance(text, str) or not text.strip():
            invalid_count += 1
            continue

        if not isinstance(audio, dict):
            invalid_count += 1
            continue

        start = audio.get("start")
        finish = audio.get("finish")

        if not is_valid_audio_interval(start, finish):
            invalid_count += 1
            continue

        segments.append({
            "index": index,
            "id": item.get("id"),
            "text": text,
            "normalized_text": normalize_text(text),
            "audio": {
                "start": float(start),
                "finish": float(finish),
            },
        })

    return segments, None, invalid_count


# ============================================================
# AUDIO OFFSET CALCULATION
# ============================================================

def calculate_offset_statistics(
    values: list[float],
) -> dict[str, float | None]:
    """
    Calculate offset statistics in seconds.

    mean:
        Signed average offset.

    median:
        Median signed offset.

    mean_absolute:
        Mean absolute error.

    max_absolute:
        Maximum absolute error.
    """

    if not values:
        return {
            "mean": None,
            "median": None,
            "mean_absolute": None,
            "max_absolute": None,
        }

    return {
        "mean": sum(values) / len(values),
        "median": median(values),
        "mean_absolute": sum(abs(value) for value in values) / len(values),
        "max_absolute": max(abs(value) for value in values),
    }


def calculate_audio_offset_metrics(
    golden: list[dict[str, Any]],
    node_04: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Match Golden and Node 04 foreign segments by normalized text.

    Matching is one-to-one.
    Duplicate occurrences are preserved.

    Offset definition:
        Node 04 timestamp - Golden timestamp.

    Positive offset:
        Node 04 boundary is later.

    Negative offset:
        Node 04 boundary is earlier.
    """

    golden_by_text: dict[str, list[int]] = {}
    node_04_by_text: dict[str, list[int]] = {}

    for index, item in enumerate(golden):

        key = item["normalized_text"]

        if key:
            golden_by_text.setdefault(key, []).append(index)

    for index, item in enumerate(node_04):

        key = item["normalized_text"]

        if key:
            node_04_by_text.setdefault(key, []).append(index)

    matches = []

    matched_golden = set()
    matched_node_04 = set()

    # --------------------------------------------------------
    # Match identical normalized text
    # --------------------------------------------------------

    for normalized_text, golden_indices in golden_by_text.items():

        node_indices = node_04_by_text.get(normalized_text, [])

        match_count = min(
            len(golden_indices),
            len(node_indices),
        )

        for offset in range(match_count):

            golden_index = golden_indices[offset]
            node_index = node_indices[offset]

            gt = golden[golden_index]
            pred = node_04[node_index]

            gt_start = gt["audio"]["start"]
            gt_finish = gt["audio"]["finish"]

            pred_start = pred["audio"]["start"]
            pred_finish = pred["audio"]["finish"]

            start_offset = pred_start - gt_start
            finish_offset = pred_finish - gt_finish

            gt_midpoint = (gt_start + gt_finish) / 2
            pred_midpoint = (pred_start + pred_finish) / 2

            gt_duration = gt_finish - gt_start
            pred_duration = pred_finish - pred_start

            matches.append({
                "golden_index": golden_index,
                "node_04_index": pred["index"],
                "node_04_id": pred.get("id"),
                "text": gt["text"],
                "normalized_text": normalized_text,

                "golden_audio": {
                    "start": gt_start,
                    "finish": gt_finish,
                    "duration": gt_duration,
                },

                "node_04_audio": {
                    "start": pred_start,
                    "finish": pred_finish,
                    "duration": pred_duration,
                },

                "offset": {
                    "start": start_offset,
                    "finish": finish_offset,
                    "midpoint": pred_midpoint - gt_midpoint,
                    "duration": pred_duration - gt_duration,
                    "start_abs_error": abs(start_offset),
                    "finish_abs_error": abs(finish_offset),
                },
            })

            matched_golden.add(golden_index)
            matched_node_04.add(node_index)

    # --------------------------------------------------------
    # Unmatched segments
    # --------------------------------------------------------

    unmatched_golden = []

    for index, item in enumerate(golden):

        if index not in matched_golden:
            unmatched_golden.append({
                "index": index,
                "text": item["text"],
                "audio": item["audio"],
            })

    unmatched_node_04 = []

    for index, item in enumerate(node_04):

        if index not in matched_node_04:
            unmatched_node_04.append({
                "index": item["index"],
                "id": item.get("id"),
                "text": item["text"],
                "audio": item["audio"],
            })

    # --------------------------------------------------------
    # Offset statistics
    # --------------------------------------------------------

    start_offsets = [
        item["offset"]["start"]
        for item in matches
    ]

    finish_offsets = [
        item["offset"]["finish"]
        for item in matches
    ]

    midpoint_offsets = [
        item["offset"]["midpoint"]
        for item in matches
    ]

    duration_offsets = [
        item["offset"]["duration"]
        for item in matches
    ]

    return {
        "golden_count": len(golden),
        "node_04_count": len(node_04),
        "matched_count": len(matches),
        "unmatched_golden_count": len(unmatched_golden),
        "unmatched_node_04_count": len(unmatched_node_04),

        "offset_definition": "node_04_minus_golden",
        "unit": "seconds",

        "offset_statistics": {
            "start": calculate_offset_statistics(start_offsets),
            "finish": calculate_offset_statistics(finish_offsets),
            "midpoint": calculate_offset_statistics(midpoint_offsets),
            "duration": calculate_offset_statistics(duration_offsets),
        },

        "matches": matches,
        "unmatched_golden": unmatched_golden,
        "unmatched_node_04": unmatched_node_04,
    }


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
    Duplicate occurrences are counted.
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
    """Micro-averaged metrics across all tag types."""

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
    """Find Node 05 prediction by filename."""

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

    comparison_files = []
    audio_comparison_files = []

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

    # Audio timestamp counters.
    invalid_golden_audio_positions = 0
    invalid_node_04_audio_positions = 0
    node_04_missing_files = 0

    # Global audio offsets. Only matched segments are included.
    global_audio_offsets: dict[str, list[float]] = {
        "start": [],
        "finish": [],
        "midpoint": [],
        "duration": [],
    }

    global_audio_matched_count = 0
    global_audio_unmatched_golden_count = 0
    global_audio_unmatched_node_04_count = 0

    evaluated_files = 0
    missing_predictions = 0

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
        # 1. Golden annotations for metrics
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
        # 2. Golden audio timestamps
        # ----------------------------------------------------

        (
            golden_audio_segments,
            invalid_audio_count,
        ) = extract_lang_time_audio(gt_result)

        invalid_golden_audio_positions += invalid_audio_count

        # ----------------------------------------------------
        # 3. Node 04 audio timestamps
        # ----------------------------------------------------

        (
            node_04_segments,
            node_04_error,
            invalid_node_04_count,
        ) = load_node_04_segments(file_name)

        invalid_node_04_audio_positions += invalid_node_04_count

        if node_04_error is not None:
            node_04_missing_files += 1

        # ----------------------------------------------------
        # 4. Audio position comparison: Golden vs Node 04
        # ----------------------------------------------------

        audio_metrics = calculate_audio_offset_metrics(
            golden_audio_segments,
            node_04_segments,
        )

        audio_comparison_files.append({
            "file_name": file_name,
            "node_04_status": (
                "found" if node_04_error is None else "missing_or_invalid"
            ),
            "node_04_error": node_04_error,
            "invalid_node_04_audio_positions": invalid_node_04_count,
            **audio_metrics,
        })

        global_audio_matched_count += audio_metrics["matched_count"]

        global_audio_unmatched_golden_count += (
            audio_metrics["unmatched_golden_count"]
        )

        global_audio_unmatched_node_04_count += (
            audio_metrics["unmatched_node_04_count"]
        )

        for match in audio_metrics["matches"]:

            for field in global_audio_offsets:

                global_audio_offsets[field].append(
                    match["offset"][field]
                )

        # ----------------------------------------------------
        # 5. Node 05 prediction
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
        # 6. Detailed Golden / Prediction comparison
        # ----------------------------------------------------

        comparison_files.append(
            build_file_comparison(
                file_name=file_name,
                golden_result=gt_result,
                prediction_result=(
                    prediction_data
                    if prediction_data is not None
                    else {}
                ),
                prediction_status=prediction_status,
            )
        )

        # ----------------------------------------------------
        # 7. Ordinary special-tag metrics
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
        # 8. lang_time metrics using character-position IoU
        # ----------------------------------------------------

        lang_time_metrics = calculate_lang_time_metrics(
            reference_lang_time,
            prediction_lang_time,
        )

        file_tag_metrics["lang_time"] = lang_time_metrics

        global_lang_time_tp += lang_time_metrics["tp"]
        global_lang_time_fp += lang_time_metrics["fp"]
        global_lang_time_fn += lang_time_metrics["fn"]

        global_golden_lang_time_count += len(reference_lang_time)
        global_prediction_lang_time_count += len(prediction_lang_time)

        # ----------------------------------------------------
        # 9. File-level overall metrics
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
    # 10. GLOBAL METRICS
    # ========================================================

    global_tag_metrics = {}

    # Ordinary special tags.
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

    # lang_time.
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

    overall = calculate_overall_metrics(global_tag_metrics)

    # ========================================================
    # 11. GLOBAL AUDIO POSITION STATISTICS
    # ========================================================

    global_audio_statistics = {
        field: calculate_offset_statistics(values)
        for field, values in global_audio_offsets.items()
    }

    # ========================================================
    # 12. EXTRA PREDICTION FILES
    # ========================================================

    prediction_filenames = {
        path.stem
        for path in PREDICTIONS_DIR.glob("*.json")
    }

    extra_predictions = sorted(
        prediction_filenames - golden_filenames
    )

    # ========================================================
    # 13. FINAL METRICS REPORT
    # ========================================================

    return {
        "settings": {
            "matching": {
                "special_tags": "tag_type_and_normalized_text",
                "lang_time": "character_position_iou",
            },
            "positions_used": {
                "special_tags": False,
                "lang_time": True,
            },
            "lang_time_iou_threshold": LANG_TIME_IOU_THRESHOLD,
            "lang_time_language_codes_ignored": True,
            "remove_punctuation": REMOVE_PUNCTUATION,
            "duplicate_occurrences": "counted",
            "global_aggregation": "sum_file_level_tp_fp_fn",
            "invalid_lang_time_positions": "excluded_from_metrics",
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

            "invalid_golden_audio_positions": (
                invalid_golden_audio_positions
            ),
            "invalid_node_04_audio_positions": (
                invalid_node_04_audio_positions
            ),
            "node_04_missing_files": node_04_missing_files,
        },

        "overall": overall,
        "tags": global_tag_metrics,
        "files": files,

        "audio_position_summary": {
            "source": "golden_audio_vs_node_04_audio",
            "matching": "normalized_text_one_to_one",
            "offset_definition": "node_04_timestamp_minus_golden_timestamp",
            "unit": "seconds",
            "golden_count": (
                global_audio_matched_count
                + global_audio_unmatched_golden_count
            ),
            "node_04_count": (
                global_audio_matched_count
                + global_audio_unmatched_node_04_count
            ),
            "matched_count": global_audio_matched_count,
            "unmatched_golden_count": global_audio_unmatched_golden_count,
            "unmatched_node_04_count": global_audio_unmatched_node_04_count,
            "offset_statistics": global_audio_statistics,
        },

        "skipped": skipped,
        "extra_predictions": extra_predictions,
    }


# ============================================================
# COMPARISON REPORT
# ============================================================

def build_comparison_report(
    report: dict[str, Any],
    golden_records_count: int,
    comparison_files: list[dict[str, Any]],
    audio_comparison_files: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Build separate detailed Golden / Prediction comparison report.

    Includes:
        1. Special-tag annotation comparison.
        2. Word-level comparison.
        3. Golden vs Node 04 audio-position comparison.
    """

    missing_predictions = sum(
        1
        for item in comparison_files
        if item["prediction_status"] == "missing"
    )

    missing_node_04 = sum(
        1
        for item in audio_comparison_files
        if item["node_04_status"] != "found"
    )

    return {
        "settings": {
            "annotation_matching": "tag_type_and_normalized_text",
            "word_matching": "tag_type_and_normalized_word",
            "remove_punctuation": REMOVE_PUNCTUATION,
            "duplicate_occurrences": "counted",
            "word_order_used": False,
            "annotation_boundaries_used_for_word_matching": False,
            "positions_used_for_special_tags": False,

            "lang_time": {
                "metric_matching": "character_position_iou",
                "iou_threshold": LANG_TIME_IOU_THRESHOLD,
                "language_codes_ignored": True,
            },

            "audio_position_matching": {
                "source": "golden_audio_vs_node_04_audio",
                "matching": "normalized_text_one_to_one",
                "offset_definition": "node_04_timestamp_minus_golden_timestamp",
                "unit": "seconds",
                "positive_offset": "node_04_boundary_is_later",
                "negative_offset": "node_04_boundary_is_earlier",
            },
        },

        "summary": {
            "golden_records": golden_records_count,
            "compared_files": len(comparison_files),
            "missing_predictions": missing_predictions,
            "node_04_missing_files": missing_node_04,
        },

        "files": comparison_files,

        "audio_position_comparison": {
            **report["audio_position_summary"],
            "files": audio_comparison_files,
        },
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

    print("\n" + "=" * 95)
    print("NODE 05 — SPECIAL TAGS EVALUATION")
    print("=" * 95)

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

    # Audio position summary
    audio_summary = report["audio_position_summary"]

    print("\n--- Audio position comparison: Golden vs Node 04 ---")

    print(
        f"Golden segments: {audio_summary['golden_count']} | "
        f"Node 04 segments: {audio_summary['node_04_count']}"
    )

    print(
        f"Matched: {audio_summary['matched_count']} | "
        f"Unmatched Golden: {audio_summary['unmatched_golden_count']} | "
        f"Unmatched Node 04: {audio_summary['unmatched_node_04_count']}"
    )

    print("\nOffset statistics (seconds):")

    audio_header = (
        f"{'Boundary':<14}"
        f"{'Mean':>12}"
        f"{'Median':>12}"
        f"{'Mean Abs':>12}"
        f"{'Max Abs':>12}"
    )

    print(audio_header)
    print("-" * len(audio_header))

    for field, stats in audio_summary["offset_statistics"].items():

        print(
            f"{field:<14}"
            f"{format_metric(stats['mean']):>12}"
            f"{format_metric(stats['median']):>12}"
            f"{format_metric(stats['mean_absolute']):>12}"
            f"{format_metric(stats['max_absolute']):>12}"
        )

    print("\n--- Data quality ---")

    print(
        "Invalid Golden audio positions: "
        f"{summary['invalid_golden_audio_positions']}"
    )

    print(
        "Invalid Node 04 audio positions: "
        f"{summary['invalid_node_04_audio_positions']}"
    )

    print(
        f"Node 04 missing/invalid files: "
        f"{summary['node_04_missing_files']}"
    )

    if report["skipped"]:
        print("\n--- Skipped records ---")

        for item in report["skipped"]:
            print(f"{item['file_name']}: {item['reason']}")

    if report["extra_predictions"]:
        print("\n--- Predictions without Golden ---")

        for filename in report["extra_predictions"]:
            print(filename)

    print("=" * 95)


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

    if not NODE_04_DIR.exists():
        raise FileNotFoundError(
            f"Node 04 directory not found: {NODE_04_DIR}"
        )

    data = load_json(INPUT_PATH)

    if not isinstance(data, list):
        raise ValueError("Golden JSON must contain a list")

    print(f"Golden:      {INPUT_PATH}")
    print(f"Predictions: {PREDICTIONS_DIR}")
    print(f"Node 04:     {NODE_04_DIR}")
    print(f"Records:     {len(data)}")

    report = process_data(data)

    # Build detailed comparison report.
    # Rebuild the per-file comparisons using the same inputs.
    comparison_files = []
    audio_comparison_files = []

    for item in data:

        file_name = item.get("file_name")

        if not isinstance(file_name, str) or not file_name:
            continue

        gt_result = item.get("result")

        if not isinstance(gt_result, dict):
            continue

        prediction_data, _ = load_prediction(file_name)

        prediction_status = (
            "found" if prediction_data is not None else "missing"
        )

        comparison_files.append(
            build_file_comparison(
                file_name=file_name,
                golden_result=gt_result,
                prediction_result=(
                    prediction_data
                    if prediction_data is not None
                    else {}
                ),
                prediction_status=prediction_status,
            )
        )

        golden_audio_segments, _ = extract_lang_time_audio(gt_result)

        node_04_segments, node_04_error, invalid_node_04_count = (
            load_node_04_segments(file_name)
        )

        audio_metrics = calculate_audio_offset_metrics(
            golden_audio_segments,
            node_04_segments,
        )

        audio_comparison_files.append({
            "file_name": file_name,
            "node_04_status": (
                "found" if node_04_error is None else "missing_or_invalid"
            ),
            "node_04_error": node_04_error,
            "invalid_node_04_audio_positions": invalid_node_04_count,
            **audio_metrics,
        })

    comparison_report = build_comparison_report(
        report=report,
        golden_records_count=len(data),
        comparison_files=comparison_files,
        audio_comparison_files=audio_comparison_files,
    )

    # Save metrics report.
    save_json(report, OUTPUT_PATH)

    # Save detailed comparison report.
    save_json(comparison_report, COMPARISON_OUTPUT_PATH)

    print_report(report)

    print(f"\nMetrics saved:    {OUTPUT_PATH}")
    print(f"Comparison saved: {COMPARISON_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
