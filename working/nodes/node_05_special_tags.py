
"""Node 05: remove foreign-language segments and apply special tags."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from collections import defaultdict, deque
import math

from lingua import LanguageDetectorBuilder

# ============================================================
# PATHS AND IMPORTS
# ============================================================

WORKING_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = WORKING_DIR.parent

for directory in (WORKING_DIR, PROJECT_ROOT):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from llm import GigaChatClient
from prompt.special_tags_markup import system_prompt


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_INPUT_DIR = "./results/node_04"
DEFAULT_OUTPUT_DIR = "./results/node_05"

DEFAULT_PROVIDER = "direct"
DEFAULT_MODEL = "GigaChat-4-708B-A41B"
DEFAULT_TEMPERATURE = 0.05

DEFAULT_MAX_RETRIES = 7

SPECIAL_TAGS = ("fio", "name", "repeat", "filler", "miss")

LANG_TIME_PREFIX = "lang_time"

# Minimum requirements for language detection.
MIN_LANGUAGE_WORDS = 2
MIN_LANGUAGE_CHARACTERS = 8

# Confidence thresholds.
MIN_LANGUAGE_CONFIDENCE = 0.20
MIN_LANGUAGE_CONFIDENCE_GAP = 0.08

LANG_TIME_OPEN = "<lang_time>"
LANG_TIME_CLOSE = "</lang_time>"


# ============================================================
# LANGUAGE DETECTOR
# ============================================================

language_detector = (
    LanguageDetectorBuilder
    .from_all_languages()
    .with_preloaded_language_models()
    .build()
)


def detect_language(text: str) -> str:
    """
    Detect the language of a complete foreign-language segment.

    Short or ambiguous segments receive the 'und' language code.
    """

    if not isinstance(text, str):
        return "und"

    normalized_text = re.sub(r"\s+", " ", text).strip()

    if not normalized_text:
        return "und"

    words = re.findall(
        r"[^\W_]+(?:['’][^\W_]+)*",
        normalized_text,
        flags=re.UNICODE,
    )

    # A single word is not sufficient to reliably determine language.
    if len(words) < MIN_LANGUAGE_WORDS:
        return "und"

    if len(normalized_text) < MIN_LANGUAGE_CHARACTERS:
        return "und"

    confidence_values = (
        language_detector.compute_language_confidence_values(
            normalized_text
        )
    )

    if not confidence_values:
        return "und"

    confidence_values = sorted(
        confidence_values,
        key=lambda item: item.value,
        reverse=True,
    )

    best = confidence_values[0]

    second_value = (
        confidence_values[1].value
        if len(confidence_values) > 1
        else 0.0
    )

    confidence_gap = best.value - second_value

    if best.value < MIN_LANGUAGE_CONFIDENCE:
        return "und"

    if confidence_gap < MIN_LANGUAGE_CONFIDENCE_GAP:
        return "und"

    language_code = best.language.iso_code_639_1

    if language_code is None:
        return "und"

    return language_code.name.lower()


# ============================================================
# MARKUP PATTERNS
# ============================================================

# Exact special-tag syntax.
SPECIAL_TAG_PATTERN = re.compile(
    r"<(/?)(fio|name|repeat|filler|miss)>"
)

# Universal Node 04 lang_time syntax.
LANG_TIME_PATTERN = re.compile(
    r"<(/?)(lang_time)>"
)

# Language-specific Node 05 syntax.
LANG_TIME_LANGUAGE_PATTERN = re.compile(
    r"<(/?)(lang_time_([a-z]{2,3}))>"
)

# All supported markup tokens.
ALL_MARKUP_PATTERN = re.compile(
    r"<(/?)(fio|name|repeat|filler|miss|lang_time(?:_[a-z]{2,3})?)>"
)

# Detect malformed special tags.
SPECIAL_TAG_LIKE_PATTERN = re.compile(
    r"</?\s*(fio|name|repeat|filler|miss)\b[^>]*>",
    re.IGNORECASE,
)

# Detect malformed universal and language-specific lang_time tags.
LANG_TIME_LIKE_PATTERN = re.compile(
    r"</?\s*lang_time(?:_[a-z0-9_-]+)?\b[^>]*>",
    re.IGNORECASE,
)

# ============================================================
# JSON HELPERS
# ============================================================

def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4,
        )

    temporary_path.replace(path)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(
            "Корневой элемент Node 04 JSON должен быть объектом."
        )

    return data


def extract_model_json(response: str) -> dict[str, Any]:
    """
    Decode a strict JSON response from the LLM.

    Expected format:
        {"text": "..."}
    """

    if not isinstance(response, str) or not response.strip():
        raise ValueError("LLM вернула пустой ответ.")

    cleaned = response.strip()

    # Do not accept Markdown code fences as part of the final format.
    if cleaned.startswith("```"):
        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned,
            count=1,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"LLM вернула некорректный JSON: {error}"
        ) from error

    if not isinstance(data, dict):
        raise ValueError("Ответ LLM должен быть JSON-объектом.")

    if set(data.keys()) != {"text"}:
        raise ValueError(
            "JSON-ответ должен содержать строго одно поле 'text'."
        )

    if not isinstance(data["text"], str):
        raise ValueError("Поле 'text' должно быть строкой.")

    if not data["text"]:
        raise ValueError("Поле 'text' пустое.")

    return data


# ============================================================
# FOREIGN CONTENT REMOVAL
# ============================================================

def get_boundary_anchors(
    text: str,
    position: int,
    context_size: int = 80,
) -> dict[str, Any]:
    """
    Get the nearest words and context around an insertion position.
    """

    left_text = text[:position]
    right_text = text[position:]

    left_words = list(re.finditer(r"\S+", left_text))
    right_words = list(re.finditer(r"\S+", right_text))

    left_anchor = (
        left_words[-1].group(0)
        if left_words
        else None
    )

    right_anchor = (
        right_words[0].group(0)
        if right_words
        else None
    )

    return {
        "left_anchor": left_anchor,
        "right_anchor": right_anchor,
        "left_context": left_text[-context_size:],
        "right_context": right_text[:context_size],
    }


def remove_foreign_content(
    annotated_text: str,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Remove all <lang_time>...</lang_time> segments.

    Before removal, save:
    - foreign text;
    - exact insertion position in cleaned text;
    - nearest left and right words;
    - surrounding context.
    """

    if not isinstance(annotated_text, str):
        raise ValueError(
            "extraction.annotated_text должно быть строкой."
        )

    matches = list(LANG_TIME_LIKE_PATTERN.finditer(annotated_text))

    if not matches:
        return annotated_text, []

    result_parts = []
    foreign_segments = []

    cursor = 0
    inside_foreign_segment = False
    foreign_start = None
    foreign_id = 0

    for match in matches:
        marker = match.group(0)

        if marker not in {LANG_TIME_OPEN, LANG_TIME_CLOSE}:
            raise ValueError(
                f"Некорректный тег иностранного сегмента: {marker}"
            )

        is_closing = marker == LANG_TIME_CLOSE

        if not is_closing:
            if inside_foreign_segment:
                raise ValueError(
                    "Обнаружен вложенный тег <lang_time>."
                )

            # Text before the foreign segment.
            prefix = annotated_text[cursor:match.start()]
            result_parts.append(prefix)

            # Exact insertion position in the cleaned text.
            foreign_start = sum(
                len(part) for part in result_parts
            )

            inside_foreign_segment = True
            cursor = match.end()

        else:
            if not inside_foreign_segment:
                raise ValueError(
                    "Закрывающий </lang_time> без открывающего тега."
                )

            foreign_text = annotated_text[cursor:match.start()]

            if not foreign_text:
                raise ValueError(
                    "Обнаружен пустой иностранный сегмент."
                )

            foreign_segments.append({
                "id": foreign_id,
                "text": foreign_text,
                "insertion_position": foreign_start,
            })

            foreign_id += 1
            inside_foreign_segment = False
            foreign_start = None
            cursor = match.end()

    if inside_foreign_segment:
        raise ValueError(
            "Обнаружен незакрытый тег <lang_time>."
        )

    # Remaining text after the last foreign segment.
    result_parts.append(annotated_text[cursor:])

    cleaned_text = "".join(result_parts)

    # Add nearest words and surrounding context.
    for segment in foreign_segments:
        anchors = get_boundary_anchors(
            text=cleaned_text,
            position=segment["insertion_position"],
        )

        segment.update(anchors)

    return cleaned_text, foreign_segments

# ============================================================
# SPECIAL TAG PARSING AND POSITION EXTRACTION
# ============================================================

def parse_special_tags(annotated_text: str) -> dict[str, Any]:
    """
    Parse special tags and language-specific lang_time markers.

    All positions are calculated against the complete plain text,
    including foreign-language content, but excluding XML markers.

    Language-specific output arrays are created dynamically:
        lang_time_en
        lang_time_de
        lang_time_fr
        lang_time_und
    """

    if not isinstance(annotated_text, str):
        raise ValueError("Размеченный текст должен быть строкой.")

    result = {
        tag: []
        for tag in SPECIAL_TAGS
    }

    plain_parts = []
    plain_position = 0

    active_tag = None
    active_start = None
    active_parts = []

    inside_foreign_segment = False
    foreign_start = None
    foreign_tag = None

    cursor = 0

    for match in ALL_MARKUP_PATTERN.finditer(annotated_text):
        is_closing = bool(match.group(1))
        tag = match.group(2)

        text_part = annotated_text[cursor:match.start()]

        if active_tag is not None:
            if inside_foreign_segment:
                raise ValueError(
                    "Специальные теги внутри иностранного "
                    "сегмента недопустимы."
                )

            active_parts.append(text_part)

        else:
            plain_parts.append(text_part)
            plain_position += len(text_part)

        if tag == "lang_time" or tag.startswith("lang_time_"):

            if not is_closing:
                if inside_foreign_segment:
                    raise ValueError(
                        "Обнаружен вложенный иностранный сегмент."
                    )

                if active_tag is not None:
                    raise ValueError(
                        "Иностранный сегмент не может находиться "
                        "внутри специального тега."
                    )

                inside_foreign_segment = True
                foreign_start = plain_position
                foreign_tag = tag

            else:
                if not inside_foreign_segment:
                    raise ValueError(
                        f"Закрывающий тег </{tag}> "
                        "без открывающего."
                    )

                if foreign_tag != tag:
                    raise ValueError(
                        f"Несовпадающие языковые теги: "
                        f"открыт <{foreign_tag}>, закрыт </{tag}>."
                    )

                if foreign_start is None:
                    raise ValueError(
                        "Не удалось определить начало "
                        "иностранного сегмента."
                    )

                foreign_text = text_part

                if not foreign_text:
                    raise ValueError(
                        "Обнаружен пустой иностранный сегмент."
                    )

                result.setdefault(tag, [])

                result[tag].append({
                    "text": foreign_text,
                    "position": {
                        "start": foreign_start,
                        "finish": plain_position,
                    },
                })

                inside_foreign_segment = False
                foreign_start = None
                foreign_tag = None

        else:

            if inside_foreign_segment:
                raise ValueError(
                    "Специальный тег обнаружен внутри "
                    "иностранного сегмента."
                )

            if not is_closing:
                if active_tag is not None:
                    raise ValueError(
                        f"Вложенные специальные теги недопустимы: "
                        f"<{tag}> внутри <{active_tag}>."
                    )

                active_tag = tag
                active_start = plain_position
                active_parts = []

            else:
                if active_tag is None:
                    raise ValueError(
                        f"Закрывающий тег </{tag}> "
                        "без открывающего."
                    )

                if active_tag != tag:
                    raise ValueError(
                        f"Несовпадающие теги: открыт "
                        f"<{active_tag}>, закрыт </{tag}>."
                    )

                fragment_text = "".join(active_parts)

                if not fragment_text:
                    raise ValueError(
                        f"Пустой специальный тег <{tag}></{tag}>."
                    )

                fragment_finish = active_start + len(fragment_text)

                result[tag].append({
                    "text": fragment_text,
                    "position": {
                        "start": active_start,
                        "finish": fragment_finish,
                    },
                })

                plain_parts.append(fragment_text)
                plain_position = fragment_finish

                active_tag = None
                active_start = None
                active_parts = []

        cursor = match.end()

    # Check malformed special tags.
    for malformed in SPECIAL_TAG_LIKE_PATTERN.finditer(annotated_text):
        if SPECIAL_TAG_PATTERN.fullmatch(malformed.group(0)) is None:
            raise ValueError(
                f"Некорректный специальный тег: "
                f"{malformed.group(0)}"
            )

    # Check malformed lang_time markers.
    for malformed in LANG_TIME_LIKE_PATTERN.finditer(annotated_text):
        if ALL_MARKUP_PATTERN.fullmatch(malformed.group(0)) is None:
            raise ValueError(
                f"Некорректный языковой тег: "
                f"{malformed.group(0)}"
            )

    if active_tag is not None:
        raise ValueError(
            f"Не закрыт специальный тег <{active_tag}>."
        )

    if inside_foreign_segment:
        raise ValueError(
            f"Не закрыт иностранный тег <{foreign_tag}>."
        )

    remaining = annotated_text[cursor:]
    plain_parts.append(remaining)

    reconstructed_text = "".join(plain_parts)

    return {
        "plain_text": reconstructed_text,
        "tags": result,
    }


def normalize_segment_text(text: str) -> str:
    """
    Normalize foreign segment text for matching Node 04 segments
    with segments extracted from annotated_text.
    """

    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def validate_audio_interval(
    audio: Any,
    context: str,
) -> dict[str, float]:
    """
    Validate and return an audio interval.

    Audio positions are measured in seconds.
    """

    if not isinstance(audio, dict):
        raise ValueError(
            f"{context}: отсутствует объект audio."
        )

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
            raise ValueError(
                f"{context}: некорректное значение "
                f"audio.{field_name}: {value!r}"
            )

    if start < 0:
        raise ValueError(
            f"{context}: audio.start не может быть отрицательным."
        )

    if finish <= start:
        raise ValueError(
            f"{context}: audio.finish должен быть больше audio.start."
        )

    return {
        "start": start,
        "finish": finish,
    }


def attach_node_04_audio_positions(
    extracted_segments: list[dict[str, Any]],
    node_04_segments: Any,
) -> list[dict[str, Any]]:
    """
    Attach audio positions from Node 04 foreign_segments
    to segments extracted from extraction.annotated_text.

    Matching is performed by normalized text.
    Duplicate segments are matched one-to-one in source order.
    """

    if not extracted_segments:
        return []

    if not isinstance(node_04_segments, list):
        raise ValueError(
            "В Node 04 отсутствует корректный массив foreign_segments."
        )

    # Build queues to support duplicate segment texts.
    source_queues = defaultdict(deque)

    for index, source_segment in enumerate(node_04_segments):
        if not isinstance(source_segment, dict):
            raise ValueError(
                f"Node 04 foreign_segments[{index}] "
                "должен быть объектом."
            )

        source_text = source_segment.get("text")

        if not isinstance(source_text, str):
            raise ValueError(
                f"Node 04 foreign_segments[{index}].text "
                "должен быть строкой."
            )

        normalized_text = normalize_segment_text(source_text)

        if not normalized_text:
            raise ValueError(
                f"Node 04 foreign_segments[{index}].text пустой."
            )

        source_queues[normalized_text].append({
            "source_index": index,
            "source_id": source_segment.get("id"),
            "text": source_text,
            "audio": source_segment.get("audio"),
        })

    result = []

    for segment in extracted_segments:
        segment_text = segment.get("text", "")
        normalized_text = normalize_segment_text(segment_text)

        queue = source_queues.get(normalized_text)

        if not queue:
            raise ValueError(
                "Не удалось сопоставить иностранный сегмент "
                "из annotated_text с Node 04 foreign_segments.\n"
                f"Segment ID: {segment.get('id')}\n"
                f"Text: {segment_text[:200]!r}"
            )

        source_segment = queue.popleft()

        audio = validate_audio_interval(
            audio=source_segment["audio"],
            context=(
                "Node 04 foreign_segments"
                f"[{source_segment['source_index']}]"
            ),
        )

        segment["audio"] = audio
        segment["node_04_id"] = source_segment["source_id"]

        result.append(segment)

    # Detect Node 04 segments that were not found in annotated_text.
    unmatched_source_segments = [
        item
        for queue in source_queues.values()
        for item in queue
    ]

    if unmatched_source_segments:
        raise ValueError(
            "Не все сегменты Node 04 foreign_segments "
            "были сопоставлены с extraction.annotated_text. "
            f"Количество несопоставленных: "
            f"{len(unmatched_source_segments)}."
        )

    return result


def add_audio_positions_to_language_tags(
    tag_arrays: dict[str, Any],
    foreign_segments: list[dict[str, Any]],
) -> None:
    """
    Add Node 04 audio positions to Node 05 language-tag arrays.

    Text character positions remain unchanged.
    Audio positions are copied from the original Node 04 segments.
    """

    print("\n[AUDIO TRANSFER] Starting audio transfer...")

    print(
        f"[AUDIO TRANSFER] Source foreign segments: "
        f"{len(foreign_segments)}"
    )

    # Build queues by normalized text.
    audio_queues = defaultdict(deque)

    for index, segment in enumerate(foreign_segments):

        audio = segment.get("audio")

        print(
            f"[AUDIO SOURCE {index}] "
            f"id={segment.get('id')}, "
            f"audio={audio}"
        )

        if not isinstance(audio, dict):
            raise ValueError(
                f"В foreign_segments[{index}] отсутствует audio."
            )

        normalized_text = normalize_segment_text(
            segment.get("text", "")
        )

        audio_queues[normalized_text].append({
            "audio": audio,
            "node_04_id": segment.get("node_04_id"),
        })

    transferred = 0

    for tag, values in tag_arrays.items():

        if not tag.startswith("lang_time_"):
            continue

        print(
            f"[AUDIO TRANSFER] Processing {tag}: "
            f"{len(values)} segments"
        )

        for index, item in enumerate(values):

            normalized_text = normalize_segment_text(
                item.get("text", "")
            )

            queue = audio_queues.get(normalized_text)

            if not queue:
                raise ValueError(
                    "Не удалось перенести audio-позиции "
                    "в языковой тег Node 05.\n"
                    f"Tag: {tag}\n"
                    f"Index: {index}\n"
                    f"Text: {item.get('text', '')[:200]!r}"
                )

            source = queue.popleft()

            item["audio"] = source["audio"]
            item["node_04_id"] = source["node_04_id"]

            transferred += 1

            print(
                f"[AUDIO TRANSFERRED] "
                f"{tag}[{index}] "
                f"audio.start={item['audio']['start']}, "
                f"audio.finish={item['audio']['finish']}, "
                f"node_04_id={item['node_04_id']}"
            )

    remaining = sum(
        len(queue)
        for queue in audio_queues.values()
    )

    if remaining:
        raise ValueError(
            "Не все аудиопозиции Node 04 были перенесены "
            f"в языковые теги Node 05. Осталось: {remaining}."
        )

    print(
        f"[AUDIO TRANSFER] Successfully transferred: "
        f"{transferred}"
    )


def validate_model_text(
    cleaned_text: str,
    annotated_text: str,
) -> tuple[str, dict[str, Any]]:
    """
    Validate model output.

    Only missing leading/trailing whitespace is allowed.
    All internal characters must match exactly.
    """

    parsed = parse_special_tags(annotated_text)
    reconstructed_text = parsed["plain_text"]

        # Handle empty or whitespace-only text separately.
    if not cleaned_text.strip():
        if reconstructed_text != cleaned_text:
            raise ValueError(
                "LLM изменила текст, состоящий только из пробельных символов."
            )

        return annotated_text, parsed["tags"]

    # Original boundary whitespace.
    original_prefix = re.match(r"^\s*", cleaned_text).group(0)
    original_suffix = re.search(r"\s*$", cleaned_text).group(0)

    # Model boundary whitespace.
    model_prefix = re.match(r"^\s*", reconstructed_text).group(0)
    model_suffix = re.search(r"\s*$", reconstructed_text).group(0)

    original_core_end = len(cleaned_text) - len(original_suffix)
    model_core_end = len(reconstructed_text) - len(model_suffix)

    original_core = cleaned_text[
        len(original_prefix):original_core_end
    ]

    model_core = reconstructed_text[
        len(model_prefix):model_core_end
    ]

    if original_core != model_core:
        limit = min(len(original_core), len(model_core))

        difference_index = next(
            (
                i
                for i in range(limit)
                if original_core[i] != model_core[i]
            ),
            limit,
        )

        raise ValueError(
            "LLM изменила исходный очищенный текст.\n"
            f"Первое отличие на позиции: {difference_index}\n"
            f"Оригинал: "
            f"{original_core[max(0, difference_index - 40):difference_index + 80]!r}\n"
            f"Ответ: "
            f"{model_core[max(0, difference_index - 40):difference_index + 80]!r}\n"
            f"Длина оригинала: {len(original_core)}\n"
            f"Длина ответа: {len(model_core)}"
        )

    # The model must either preserve boundary whitespace exactly
    # or omit it completely. Partial modifications are rejected.
    if model_prefix not in ("", original_prefix):
        raise ValueError(
            "LLM изменила начальные пробельные символы."
        )

    if model_suffix not in ("", original_suffix):
        raise ValueError(
            "LLM изменила конечные пробельные символы."
        )

    # Restore missing boundary whitespace outside XML tags.
    restored_annotated_text = annotated_text

    if original_prefix and not model_prefix:
        restored_annotated_text = (
            original_prefix + restored_annotated_text
        )

    if original_suffix and not model_suffix:
        restored_annotated_text += original_suffix

    restored_parsed = parse_special_tags(restored_annotated_text)

    if restored_parsed["plain_text"] != cleaned_text:
        raise ValueError(
            "После восстановления граничных пробелов "
            "текст не совпадает с исходным cleaned_text."
        )

    return restored_annotated_text, restored_parsed["tags"]


def find_annotated_position(
    annotated_text: str,
    plain_position: int,
) -> int:
    """
    Convert a plain-text offset into an index inside annotated text.

    Special tags have zero width.

    Foreign content must never be inserted inside a special tag.
    """

    if plain_position < 0:
        raise ValueError("Отрицательная позиция вставки.")

    plain_cursor = 0
    cursor = 0
    active_tag = None

    while cursor < len(annotated_text):

        match = SPECIAL_TAG_PATTERN.match(
            annotated_text,
            cursor,
        )

        if match:
            is_closing = bool(match.group(1))
            tag = match.group(2)

            if not is_closing:
                if plain_cursor == plain_position:
                    return cursor

                if active_tag is not None:
                    raise ValueError(
                        f"Обнаружен вложенный тег <{tag}>."
                    )

                active_tag = tag

            else:
                if active_tag != tag:
                    raise ValueError(
                        f"Несовпадающий закрывающий тег </{tag}>."
                    )

                active_tag = None

            cursor = match.end()
            continue

        if plain_cursor == plain_position:
            if active_tag is not None:
                raise ValueError(
                    "Позиция восстановления иностранного сегмента "
                    f"попала внутрь специального тега <{active_tag}>. "
                    f"Позиция очищенного текста: {plain_position}."
                )

            return cursor

        plain_cursor += 1
        cursor += 1

    if active_tag is not None:
        raise ValueError(
            f"Не закрыт специальный тег <{active_tag}>."
        )

    if plain_cursor == plain_position:
        return len(annotated_text)

    raise ValueError(
        f"Позиция {plain_position} выходит за границы "
        f"очищенного текста длиной {plain_cursor}."
    )


def restore_foreign_content(
    cleaned_annotated_text: str,
    foreign_segments: list[dict[str, Any]],
    cleaned_text: str,
) -> str:
    """
    Restore foreign segments using saved insertion positions.

    Each segment receives a language-specific tag:
        <lang_time_en>...</lang_time_en>
        <lang_time_de>...</lang_time_de>
        <lang_time_und>...</lang_time_und>
    """

    parsed = parse_special_tags(cleaned_annotated_text)

    if parsed["plain_text"] != cleaned_text:
        raise ValueError(
            "Нельзя восстановить иностранный контент: "
            "очищенный размеченный текст не совпадает с cleaned_text."
        )

    insertions = []

    for segment in foreign_segments:
        position = segment["insertion_position"]

        if position < 0 or position > len(cleaned_text):
            raise ValueError(
                f"Некорректная позиция иностранного сегмента: {position}"
            )

        # Check saved anchors against the original cleaned text.
        anchors = get_boundary_anchors(
            cleaned_text,
            position,
        )

        if anchors["left_anchor"] != segment["left_anchor"]:
            raise ValueError(
                f"Левый ориентир иностранного сегмента "
                f"{segment['id']} не совпадает."
            )

        if anchors["right_anchor"] != segment["right_anchor"]:
            raise ValueError(
                f"Правый ориентир иностранного сегмента "
                f"{segment['id']} не совпадает."
            )

        # Detect language of the complete foreign segment.
        language_code = detect_language(segment["text"])

        language_tag = f"lang_time_{language_code}"

        segment["language"] = language_code
        segment["language_tag"] = language_tag

        print(
            f"[LANGUAGE {segment['id']}] "
            f"{language_code}: {segment['text'][:80]!r}"
        )

        insertions.append({
            "position": position,
            "id": segment["id"],
            "markup": (
                f"<{language_tag}>"
                f"{segment['text']}"
                f"</{language_tag}>"
            ),
        })

    # Group insertions at the same position, preserving source order.
    grouped = {}

    for item in insertions:
        grouped.setdefault(item["position"], []).append(item)

    indexed_insertions = []

    for position, items in grouped.items():
        annotated_position = find_annotated_position(
            cleaned_annotated_text,
            position,
        )

        markup = "".join(
            item["markup"]
            for item in sorted(items, key=lambda x: x["id"])
        )

        indexed_insertions.append((
            annotated_position,
            markup,
        ))

    # Insert from right to left to preserve all original indices.
    result = cleaned_annotated_text

    for position, markup in sorted(
        indexed_insertions,
        key=lambda item: item[0],
        reverse=True,
    ):
        result = (
            result[:position]
            + markup
            + result[position:]
        )

    return result

# ============================================================
# LLM
# ============================================================

def call_special_tags_model(
    client: GigaChatClient,
    cleaned_text: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> str:
    """
    Call the special-tags model and validate every response.

    Retry both invalid JSON and modifications of the original text.
    """

    if not cleaned_text:
        return ""

    last_error = None

    for attempt in range(1, max_retries + 1):
        try:
            print(
                f"[LLM] Request attempt {attempt}/{max_retries}"
            )

            response = client.invoke(
                system_prompt=system_prompt,
                user_prompt=cleaned_text,
            )

            parsed = extract_model_json(response)

            # Validate text preservation immediately.
            validated_text, _ = validate_model_text(
                cleaned_text=cleaned_text,
                annotated_text=parsed["text"],
            )

            print("[LLM] Response validated successfully.")

            return validated_text

        except Exception as error:
            last_error = error

            print(
                f"[LLM] Attempt {attempt}/{max_retries} failed: {error}",
                file=sys.stderr,
            )

            if attempt < max_retries:
                delay = min(2 ** attempt, 16)

                print(
                    f"[LLM] Retrying in {delay} seconds..."
                )

                time.sleep(delay)

    raise RuntimeError(
        f"Не удалось получить корректную разметку после "
        f"{max_retries} попыток. Последняя ошибка: {last_error}"
    )

# ============================================================
# FILE PROCESSING
# ============================================================

def process_file(
    input_path: Path,
    output_dir: Path,
    client: GigaChatClient,
    overwrite: bool = False,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> dict[str, Any]:

    output_path = output_dir / input_path.name

    if output_path.exists() and not overwrite:
        print(f"[SKIP] Результат уже существует: {output_path}")

        return {
            "filename": input_path.stem,
            "status": "skipped",
            "output_path": str(output_path),
        }

    print(f"[INPUT] {input_path}")

    data = load_json(input_path)

    filename = data.get("filename") or input_path.stem

    extraction = data.get("extraction")

    if not isinstance(extraction, dict):
        raise ValueError(
            "В Node 04 отсутствует объект 'extraction'."
        )

    source_annotated_text = extraction.get("annotated_text")

    if not isinstance(source_annotated_text, str):
        raise ValueError(
            "В Node 04 отсутствует строковое поле "
            "'extraction.annotated_text'."
        )

    # --------------------------------------------------------
    # 1. Get the original plain text for final validation.
    # --------------------------------------------------------

    source_parsed = parse_special_tags(source_annotated_text)
    source_plain_text = source_parsed["plain_text"]

    # --------------------------------------------------------
    # 2. Remove foreign content and save its positions/anchors.
    # --------------------------------------------------------

    cleaned_text, foreign_segments = remove_foreign_content(
        source_annotated_text
    )

    # Attach original audio positions from Node 04.
    foreign_segments = attach_node_04_audio_positions(
        extracted_segments=foreign_segments,
        node_04_segments=data.get("foreign_segments"),
    )

    foreign_segments_removed = len(foreign_segments)

    print(
        f"[PREPROCESSING] Foreign segments removed: "
        f"{foreign_segments_removed}"
    )

    print(
        f"[PREPROCESSING] Cleaned text length: "
        f"{len(cleaned_text)}"
    )

    for segment in foreign_segments:
        print(
            f"[FOREIGN {segment['id']}] "
            f"position={segment['insertion_position']}, "
            f"left={segment['left_anchor']!r}, "
            f"right={segment['right_anchor']!r}"
        )

    # --------------------------------------------------------
    # 3. Send cleaned text to the LLM.
    # --------------------------------------------------------

    if cleaned_text:
        cleaned_annotated_text = call_special_tags_model(
            client=client,
            cleaned_text=cleaned_text,
            max_retries=max_retries,
        )

    else:
        cleaned_annotated_text = ""

    # --------------------------------------------------------
    # 5. Restore foreign content.
    # --------------------------------------------------------

    annotated_text = restore_foreign_content(
        cleaned_annotated_text=cleaned_annotated_text,
        foreign_segments=foreign_segments,
        cleaned_text=cleaned_text,
    )

    # --------------------------------------------------------
    # 6. Parse the FULL transcript and recalculate positions.
    # --------------------------------------------------------

    final_parsed = parse_special_tags(annotated_text)

    tag_arrays = final_parsed["tags"]
    final_plain_text = final_parsed["plain_text"]

    add_audio_positions_to_language_tags(
        tag_arrays=tag_arrays,
        foreign_segments=foreign_segments,
    )
    for tag, values in tag_arrays.items():
        if not tag.startswith("lang_time_"):
            continue

        for index, item in enumerate(values):
            print(
                f"[FINAL CHECK] "
                f"{tag}[{index}]: "
                f"position={item.get('position')}, "
                f"audio={item.get('audio')}, "
                f"node_04_id={item.get('node_04_id')}"
            )

            if "audio" not in item:
                raise ValueError(
                    f"В итоговом сегменте {tag}[{index}] "
                    "отсутствует поле audio."
                )

    # --------------------------------------------------------
    # 7. Validate the complete transcript.
    # --------------------------------------------------------

    if final_plain_text != source_plain_text:
        raise ValueError(
            "Восстановленный полный текст не совпадает "
            "с исходным текстом Node 04.\n"
            f"Исходная длина: {len(source_plain_text)}\n"
            f"Итоговая длина: {len(final_plain_text)}"
        )

    # --------------------------------------------------------
    # 8. Validate that all foreign segments were restored.
    # --------------------------------------------------------

    restored_foreign_count = sum(
        len(values)
        for tag, values in tag_arrays.items()
        if tag.startswith("lang_time_")
    )

    if restored_foreign_count != foreign_segments_removed:
        raise ValueError(
            "Количество восстановленных иностранных сегментов "
            "не совпадает с количеством удалённых.\n"
            f"Удалено: {foreign_segments_removed}\n"
            f"Восстановлено: {restored_foreign_count}"
        )

    # --------------------------------------------------------
    # 9. Calculate tag counters from final positions.
    # --------------------------------------------------------

    special_tags_count = {
        tag: len(values)
        for tag, values in tag_arrays.items()
    }

    # --------------------------------------------------------
    # 10. Build final output.
    # --------------------------------------------------------

    result = {
        "filename": filename,
        "metadata": {
            "source_node": "node_04",
            "foreign_segments_removed": foreign_segments_removed,
            "foreign_segments_restored": restored_foreign_count,
            "status": "success",
            "special_tags_count": special_tags_count,
        },
        "text": {
            "cleaned_text": cleaned_text,
            "cleaned_annotated_text": cleaned_annotated_text,
            "annotated_text": annotated_text,
        },
        "fio": tag_arrays["fio"],
        "name": tag_arrays["name"],
        "repeat": tag_arrays["repeat"],
        "filler": tag_arrays["filler"],
        "miss": tag_arrays["miss"],
    }

    # Dynamically add language-specific arrays.
    for tag, values in tag_arrays.items():
        if tag.startswith("lang_time_"):
            result[tag] = values

    write_json(output_path, result)

    print(f"[SAVED] {output_path}")
    print(f"[TAGS] {special_tags_count}")
    print(
        f"[RESTORATION] "
        f"{restored_foreign_count}/{foreign_segments_removed}"
    )

    return {
        "filename": filename,
        "status": "success",
        "foreign_segments_removed": foreign_segments_removed,
        "foreign_segments_restored": restored_foreign_count,
        "special_tags_count": special_tags_count,
        "output_path": str(output_path),
    }

# ============================================================
# BATCH PROCESSING
# ============================================================

def run_special_tags(
    input_dir: str = DEFAULT_INPUT_DIR,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    provider: str = DEFAULT_PROVIDER,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    overwrite: bool = False,
    max_retries: int = DEFAULT_MAX_RETRIES,
    file_name: str | None = None,
) -> dict[str, Any]:

    input_path = Path(input_dir)
    output_path = Path(output_dir)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Входная директория не найдена: {input_path}"
        )

    if not input_path.is_dir():
        raise NotADirectoryError(
            f"Входной путь не является директорией: {input_path}"
        )

    if file_name:
        selected_path = Path(file_name)

        if not selected_path.is_absolute():
            selected_path = input_path / selected_path

        if not selected_path.exists():
            raise FileNotFoundError(
                f"Файл не найден: {selected_path}"
            )

        if selected_path.suffix.lower() != ".json":
            raise ValueError("--file должен указывать на JSON-файл.")

        json_files = [selected_path]

    else:
        json_files = sorted(
            path
            for path in input_path.glob("*.json")
            if path.is_file()
        )

    if not json_files:
        print(f"[WARN] JSON-файлы не найдены: {input_path}")

        return {
            "total": 0,
            "success": 0,
            "skipped": 0,
            "failed": 0,
            "results": [],
        }

    print("=" * 72)
    print("NODE 05 — SPECIAL TAGS")
    print(f"Input:       {input_path}")
    print(f"Output:      {output_path}")
    print(f"Provider:    {provider}")
    print(f"Model:       {model}")
    print(f"Files:       {len(json_files)}")
    print("=" * 72)

    # One client for the whole batch.
    client = GigaChatClient(
        provider=provider,
        model=model,
        temperature=temperature,
    )

    results = []

    for index, file_path in enumerate(json_files, start=1):
        print(f"\n[{index}/{len(json_files)}] {file_path.name}")

        try:
            item = process_file(
                input_path=file_path,
                output_dir=output_path,
                client=client,
                overwrite=overwrite,
                max_retries=max_retries,
            )

        except Exception as error:
            item = {
                "filename": file_path.stem,
                "status": "error",
                "error": str(error),
            }

            print(f"[ERROR] {error}", file=sys.stderr)

        results.append(item)

    summary = {
        "total": len(results),
        "success": sum(
            item["status"] == "success"
            for item in results
        ),
        "skipped": sum(
            item["status"] == "skipped"
            for item in results
        ),
        "failed": sum(
            item["status"] == "error"
            for item in results
        ),
        "results": results,
    }

    print("\n" + "=" * 72)
    print("NODE 05 SUMMARY")

    for key in ("total", "success", "skipped", "failed"):
        print(f"{key}: {summary[key]}")

    print("=" * 72)

    return summary


# ============================================================
# CLI
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Node 05: remove foreign content and apply special tags."
    )

    parser.add_argument(
        "--input-dir",
        default=DEFAULT_INPUT_DIR,
    )

    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--file",
        default=None,
        help="Process only one JSON file from input-dir.",
    )

    parser.add_argument(
        "--provider",
        default=DEFAULT_PROVIDER,
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
    )

    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    summary = run_special_tags(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        provider=args.provider,
        model=args.model,
        temperature=args.temperature,
        overwrite=args.overwrite,
        max_retries=args.max_retries,
        file_name=args.file,
    )

    if summary["failed"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()


# python nodes/node_05_special_tags.py \
#     --input-dir ./results/node_04 \
#     --output-dir ./results/node_05 \
#     --file major_hall_session_2_part_2.json \
#     --overwrite


# python nodes/node_05_special_tags.py \
#     --input-dir ./results/node_04 \
#     --output-dir ./results/node_05

# python nodes/node_05_special_tags.py \
#     --input-dir ./results/node_04 \
#     --output-dir ./results/node_05 \
#     --overwrite