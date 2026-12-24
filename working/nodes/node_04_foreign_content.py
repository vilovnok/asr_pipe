
"""Node 04: detect foreign-language segments and align them
to Node 03 word-level timestamps.

LLM returns the original transcript with <lang_time>...</lang_time> tags.
Python extracts tagged segments and aligns them to Node 03 words.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import json

from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1].parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm import GigaChatClient
from prompt.extract_foreign_content_prompt import system_prompt


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DEFAULT_INPUT_DIR = "./results/node_03"
DEFAULT_OUTPUT_DIR = "./results/node_04"

DEFAULT_PROVIDER = "direct"
DEFAULT_MODEL = "GigaChat-4-708B-A41B"
DEFAULT_TEMPERATURE = 0.05

LANG_TIME_OPEN = "<lang_time>"
LANG_TIME_CLOSE = "</lang_time>"

FUZZY_MATCH_THRESHOLD = 0.90
CONTEXT_WORDS = 3

MAX_RETRIES = 5
RETRY_DELAY = 1


# ---------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------

@dataclass
class MatchCandidate:
    start_index: int
    end_index: int  # exclusive
    score: float
    exact: bool


# ---------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------

def normalize_token(token: str) -> str:
    token = token.casefold().replace("’", "'").replace("`", "'")
    return "".join(
        char for char in token
        if char.isalnum() or char == "'"
    ).strip("'")


def tokenize(text: str) -> list[str]:
    raw_tokens = re.findall(
        r"[^\W_]+(?:[’'`][^\W_]+)*",
        text,
        flags=re.UNICODE,
    )

    return [
        normalized
        for token in raw_tokens
        if (normalized := normalize_token(token))
    ]


def normalize_whitespace(text: str) -> str:
    """Normalize whitespace only. Preserve words and punctuation."""
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------
# LLM response processing
# ---------------------------------------------------------------------

def clean_model_response(response: str) -> str:
    """
    Извлекает размеченную транскрипцию из JSON-ответа LLM.

    Ожидаемый формат:
    {
        "text": "Исходная транскрипция с тегами <lang_time>..."
    }
    """

    response = response.strip()

    # Удаляем Markdown fences, если модель их добавила.
    if response.startswith("```"):
        lines = response.splitlines()

        if lines[-1].strip() == "```":
            lines = lines[1:-1]
        else:
            lines = lines[1:]

        response = "\n".join(lines).strip()

    try:
        data = json.loads(response)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"LLM вернула некорректный JSON: {e}"
        )

    if not isinstance(data, dict):
        raise ValueError("Ответ LLM должен быть JSON-объектом.")

    if set(data.keys()) != {"text"}:
        raise ValueError(
            "JSON должен содержать строго одно поле 'text'."
        )

    annotated_text = data["text"]

    if not isinstance(annotated_text, str):
        raise ValueError("Поле 'text' должно содержать строку.")

    if not annotated_text.strip():
        raise ValueError("Поле 'text' пустое.")

    return annotated_text


def extract_foreign_segments(annotated_text: str) -> list[str]:
    """
    Extract all segments enclosed in exact <lang_time> tags.

    Language suffixes are not supported or inspected.
    """
    if not isinstance(annotated_text, str):
        raise ValueError("Размеченная транскрипция должна быть строкой")

    segments = []
    inside_tag = False
    segment_start = None

    tag_pattern = re.compile(r"</?lang_time>")

    for match in tag_pattern.finditer(annotated_text):
        tag = match.group()

        if tag == LANG_TIME_OPEN:
            if inside_tag:
                raise ValueError(
                    "Обнаружен вложенный тег <lang_time>"
                )

            inside_tag = True
            segment_start = match.end()

        elif tag == LANG_TIME_CLOSE:
            if not inside_tag:
                raise ValueError(
                    "Обнаружен закрывающий </lang_time> без открывающего тега"
                )

            segment = annotated_text[segment_start:match.start()].strip()

            if not segment:
                raise ValueError(
                    "Обнаружен пустой сегмент внутри <lang_time>"
                )

            segments.append(segment)

            inside_tag = False
            segment_start = None

    if inside_tag:
        raise ValueError(
            "Обнаружен незакрытый тег <lang_time>"
        )

    # Reject tag variants and malformed tag-like fragments.
    text_without_valid_tags = tag_pattern.sub("", annotated_text)

    if re.search(r"</?lang_time", text_without_valid_tags, flags=re.IGNORECASE):
        raise ValueError(
            "Обнаружен некорректный тег lang_time. "
            "Ожидается строго <lang_time>...</lang_time>"
        )

    return segments


def remove_lang_time_tags(annotated_text: str) -> str:
    """Remove all valid <lang_time> tags, preserving their content."""
    return (
        annotated_text
        .replace(LANG_TIME_OPEN, "")
        .replace(LANG_TIME_CLOSE, "")
    )


def validate_annotated_transcript(
    original_transcript: str,
    annotated_text: str,
) -> list[str]:
    """
    Validate the LLM response.

    Requirements:
    1. Tags must be correctly paired.
    2. Only exact <lang_time> tags are supported.
    3. Removing tags must preserve the original transcript.
    4. Only whitespace normalization is allowed.
    """
    segments = extract_foreign_segments(annotated_text)

    restored_transcript = remove_lang_time_tags(annotated_text)

    original_normalized = normalize_whitespace(original_transcript)
    restored_normalized = normalize_whitespace(restored_transcript)

    if original_normalized != restored_normalized:
        raise ValueError(
            "LLM изменила исходную транскрипцию. "
            "После удаления тегов <lang_time> текст не совпадает "
            "с оригиналом."
        )

    return segments


import difflib


def show_transcript_diff(original: str, annotated: str):
    restored = remove_lang_time_tags(annotated)

    original = normalize_whitespace(original)
    restored = normalize_whitespace(restored)

    if original == restored:
        print("[VALIDATION] Transcription matches.")
        return

    matcher = difflib.SequenceMatcher(
        None,
        original,
        restored,
        autojunk=False,
    )

    print("[VALIDATION] First differences:")

    count = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue

        print(f"\nType: {tag}")
        print(f"Original: {original[max(0, i1-60):i2+60]}")
        print(f"LLM:      {restored[max(0, j1-60):j2+60]}")

        count += 1
        if count >= 5:
            break


def call_foreign_extractor(
    client: GigaChatClient,
    transcript: str,
) -> tuple[str, list[str]]:
    """
    Request the annotated transcript from LLM.

    Retry the entire request and validation process up to MAX_RETRIES.
    """
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            print(
                f"[LLM] Request attempt {attempt}/{MAX_RETRIES}"
            )

            response = client.invoke(
                system_prompt=system_prompt,
                user_prompt=transcript,
            )

            annotated_text = clean_model_response(response)
            
            show_transcript_diff(
                original=transcript,
                annotated=annotated_text,
            )
            
            segments = validate_annotated_transcript(
                original_transcript=transcript,
                annotated_text=annotated_text,
            )

            print(
                f"[LLM] Request successful on attempt {attempt}"
            )
            print(
                f"[LLM] Foreign segments detected: {len(segments)}"
            )

            return annotated_text, segments

        except Exception as error:
            last_error = error

            print(
                f"[LLM] Attempt {attempt}/{MAX_RETRIES} failed: {error}",
                file=sys.stderr,
            )

            if attempt < MAX_RETRIES:
                print(
                    f"[LLM] Retrying in {RETRY_DELAY} second(s)..."
                )
                time.sleep(RETRY_DELAY)

    raise RuntimeError(
        f"LLM request failed after {MAX_RETRIES} attempts. "
        f"Last error: {last_error}"
    ) from last_error


# ---------------------------------------------------------------------
# Node 03 word preparation
# ---------------------------------------------------------------------

def prepare_words(words_data: Any) -> list[dict[str, Any]]:
    if not isinstance(words_data, list):
        raise ValueError("Поле 'words' должно быть массивом")

    prepared = []

    for position, item in enumerate(words_data):
        if not isinstance(item, dict):
            continue

        word = item.get("word")
        start = item.get("start")
        end = item.get("end")

        if not isinstance(word, str) or not word.strip():
            continue

        try:
            start = float(start)
            end = float(end)
        except (TypeError, ValueError):
            continue

        if end < start:
            continue

        normalized = tokenize(word)

        if not normalized:
            continue

        prepared.append({
            "source": item,
            "position": position,
            "tokens": normalized,
            "start": start,
            "end": end,
        })

    return prepared


def flatten_word_tokens(
    prepared_words: list[dict[str, Any]],
) -> tuple[list[str], list[int]]:
    tokens = []
    record_indices = []

    for record_index, record in enumerate(prepared_words):
        for token in record["tokens"]:
            tokens.append(token)
            record_indices.append(record_index)

    return tokens, record_indices


# ---------------------------------------------------------------------
# Text alignment
# ---------------------------------------------------------------------

def find_exact_candidates(
    transcript_tokens: list[str],
    query_tokens: list[str],
) -> list[MatchCandidate]:

    if not query_tokens or len(query_tokens) > len(transcript_tokens):
        return []

    candidates = []
    query_length = len(query_tokens)

    for index, token in enumerate(transcript_tokens):
        if (
            token == query_tokens[0]
            and transcript_tokens[index:index + query_length] == query_tokens
        ):
            candidates.append(
                MatchCandidate(
                    start_index=index,
                    end_index=index + query_length,
                    score=1.0,
                    exact=True,
                )
            )

    return candidates


def find_fuzzy_candidates(
    transcript_tokens: list[str],
    query_tokens: list[str],
) -> list[MatchCandidate]:
    """Conservative fallback for minor ASR/LLM text differences."""

    if not query_tokens or not transcript_tokens:
        return []

    query_length = len(query_tokens)

    tolerance = max(
        1,
        min(5, round(query_length * 0.05)),
    )

    min_length = max(1, query_length - tolerance)
    max_length = min(
        len(transcript_tokens),
        query_length + tolerance,
    )

    candidates = []

    for window_length in range(min_length, max_length + 1):
        for start in range(
            len(transcript_tokens) - window_length + 1
        ):
            window = transcript_tokens[
                start:start + window_length
            ]

            score = SequenceMatcher(
                None,
                query_tokens,
                window,
                autojunk=False,
            ).ratio()

            if score >= FUZZY_MATCH_THRESHOLD:
                candidates.append(
                    MatchCandidate(
                        start_index=start,
                        end_index=start + window_length,
                        score=score,
                        exact=False,
                    )
                )

    candidates.sort(
        key=lambda item: item.score,
        reverse=True,
    )

    deduplicated = []

    for candidate in candidates:
        overlaps = any(
            candidate.start_index < other.end_index
            and other.start_index < candidate.end_index
            for other in deduplicated
        )

        if not overlaps:
            deduplicated.append(candidate)

    return deduplicated


def get_context(
    tokens: list[str],
    start: int,
    end: int,
    count: int = CONTEXT_WORDS,
) -> tuple[list[str], list[str]]:

    left = tokens[max(0, start - count):start]
    right = tokens[end:end + count]

    return left, right


def candidate_to_word_range(
    candidate: MatchCandidate,
    record_indices: list[int],
) -> tuple[int, int]:

    covered = record_indices[
        candidate.start_index:candidate.end_index
    ]

    return min(covered), max(covered)


def align_segment(
    segment_text: str,
    prepared_words: list[dict[str, Any]],
    transcript_tokens: list[str],
    record_indices: list[int],
) -> dict[str, Any]:

    query_tokens = tokenize(segment_text)

    if not query_tokens:
        return {
            "status": "not_found",
            "reason": "empty_after_normalization",
            "matched_words_count": 0,
        }

    candidates = find_exact_candidates(
        transcript_tokens,
        query_tokens,
    )

    match_type = "exact"

    if not candidates:
        candidates = find_fuzzy_candidates(
            transcript_tokens,
            query_tokens,
        )
        match_type = "fuzzy"

    if not candidates:
        return {
            "status": "not_found",
            "reason": "no_text_match",
            "matched_words_count": 0,
        }

    # If the same segment occurs multiple times, do not select
    # an occurrence arbitrarily.
    if len(candidates) > 1:
        candidate_ranges = []

        for candidate in candidates:
            first, last = candidate_to_word_range(
                candidate,
                record_indices,
            )

            left, right = get_context(
                transcript_tokens,
                candidate.start_index,
                candidate.end_index,
            )

            candidate_ranges.append({
                "start_word_id": prepared_words[first]["source"].get("id"),
                "end_word_id": prepared_words[last]["source"].get("id"),
                "left_context": left,
                "right_context": right,
                "score": round(candidate.score, 4),
            })

        return {
            "status": "ambiguous",
            "reason": "multiple_occurrences",
            "match_type": match_type,
            "matched_words_count": len(query_tokens),
            "candidates": candidate_ranges,
        }

    candidate = candidates[0]

    first_index, last_index = candidate_to_word_range(
        candidate,
        record_indices,
    )

    first_word = prepared_words[first_index]["source"]
    last_word = prepared_words[last_index]["source"]

    left, right = get_context(
        transcript_tokens,
        candidate.start_index,
        candidate.end_index,
    )

    matched_records = set(
        record_indices[
            candidate.start_index:candidate.end_index
        ]
    )

    return {
        "status": "matched",
        "match_type": match_type,
        "score": round(candidate.score, 4),
        "start_word_id": first_word.get("id"),
        "end_word_id": last_word.get("id"),
        "matched_words_count": len(matched_records),
        "audio": {
            "start": prepared_words[first_index]["start"],
            "finish": prepared_words[last_index]["end"],
        },
        "left_context": left,
        "right_context": right,
    }


# ---------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------

def write_json(
    path: Path,
    data: dict[str, Any],
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4,
        )

    temporary_path.replace(path)


# ---------------------------------------------------------------------
# File processing
# ---------------------------------------------------------------------

def process_file(
    input_path: Path,
    output_dir: Path,
    client: GigaChatClient,
    overwrite: bool = False,
) -> dict[str, Any]:

    output_path = output_dir / input_path.name

    if output_path.exists() and not overwrite:
        return {
            "filename": input_path.stem,
            "status": "skipped",
            "reason": "output_exists",
            "output_path": str(output_path),
        }

    with input_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(
            "Корневой элемент Node 03 JSON должен быть объектом"
        )

    filename = data.get("filename") or input_path.stem
    metadata = data.get("metadata") or {}
    transcription = data.get("transcription") or {}

    transcript = transcription.get("node_01_e2e")

    if not isinstance(transcript, str) or not transcript.strip():
        raise ValueError(
            "В Node 03 отсутствует transcription.node_01_e2e"
        )

    # -------------------------------------------------------------
    # 1. LLM annotation and extraction of <lang_time> segments
    # -------------------------------------------------------------

    annotated_text, segments = call_foreign_extractor(
        client,
        transcript,
    )

    result = {
        "filename": filename,
        "metadata": {
            "source_path": metadata.get("source_path"),
            "model": getattr(client, "model", DEFAULT_MODEL),
            "provider": getattr(client, "provider", DEFAULT_PROVIDER),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "foreign_segments_count": len(segments),
            "matched_segments_count": 0,
            "unmatched_segments_count": 0,
            "status": (
                "no_foreign_content"
                if not segments
                else "success"
            ),
        },
        "extraction": {
            "annotated_text": annotated_text,
            "tag": "lang_time",
        },
        "foreign_segments": [],
    }

    # -------------------------------------------------------------
    # 2. No foreign content
    # -------------------------------------------------------------

    if not segments:
        write_json(output_path, result)

        return {
            "filename": filename,
            "status": "no_foreign_content",
            "foreign_segments_count": 0,
            "output_path": str(output_path),
        }

    # -------------------------------------------------------------
    # 3. Prepare Node 03 word-level timestamps
    # -------------------------------------------------------------

    prepared_words = prepare_words(
        data.get("words")
    )

    transcript_tokens, record_indices = flatten_word_tokens(
        prepared_words
    )

    if not prepared_words or not transcript_tokens:
        raise ValueError(
            "В Node 03 отсутствуют пригодные word-level timestamps"
        )

    # -------------------------------------------------------------
    # 4. Align each foreign segment to Node 03 words
    # -------------------------------------------------------------

    for segment_id, segment_text in enumerate(segments):

        alignment = align_segment(
            segment_text=segment_text,
            prepared_words=prepared_words,
            transcript_tokens=transcript_tokens,
            record_indices=record_indices,
        )

        segment_result = {
            "id": segment_id,
            "text": segment_text,
            "alignment": alignment,
        }

        if alignment.get("status") == "matched":
            segment_result["audio"] = alignment.pop("audio")

            result["metadata"]["matched_segments_count"] += 1

        else:
            result["metadata"]["unmatched_segments_count"] += 1

        result["foreign_segments"].append(segment_result)

    # -------------------------------------------------------------
    # 5. Final status
    # -------------------------------------------------------------

    if result["metadata"]["unmatched_segments_count"]:
        result["metadata"]["status"] = (
            "partial"
            if result["metadata"]["matched_segments_count"]
            else "alignment_failed"
        )

    write_json(output_path, result)

    return {
        "filename": filename,
        "status": result["metadata"]["status"],
        "foreign_segments_count": len(segments),
        "matched_segments_count": result["metadata"]["matched_segments_count"],
        "unmatched_segments_count": result["metadata"]["unmatched_segments_count"],
        "output_path": str(output_path),
    }


# ---------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------

def run_foreign_content(
    input_dir: str = DEFAULT_INPUT_DIR,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    provider: str = DEFAULT_PROVIDER,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    overwrite: bool = False,
) -> dict[str, Any]:

    input_path = Path(input_dir)
    output_path = Path(output_dir)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Входная директория не найдена: {input_path}"
        )

    json_files = sorted(
        path
        for path in input_path.glob("*.json")
        if path.is_file()
    )

    if not json_files:
        print(
            f"[WARN] JSON-файлы не найдены: {input_path}"
        )

        return {
            "total": 0,
            "success": 0,
            "no_foreign_content": 0,
            "skipped": 0,
            "failed": 0,
            "results": [],
        }

    print("=" * 72)
    print("NODE 04 — FOREIGN CONTENT EXTRACTION")
    print(f"Input: {input_path} | Output: {output_path}")
    print(
        f"Provider: {provider} | Model: {model} | "
        f"Files: {len(json_files)}"
    )
    print("=" * 72)

    client = GigaChatClient(
        provider=provider,
        model=model,
        temperature=temperature,
    )

    results = []

    for index, file_path in enumerate(
        json_files,
        start=1,
    ):
        print(
            f"\n[{index}/{len(json_files)}] {file_path.name}"
        )

        try:
            item = process_file(
                input_path=file_path,
                output_dir=output_path,
                client=client,
                overwrite=overwrite,
            )

            results.append(item)

            print(
                f"[{item['status'].upper()}] "
                f"foreign={item.get('foreign_segments_count', 0)}, "
                f"matched={item.get('matched_segments_count', 0)}, "
                f"unmatched={item.get('unmatched_segments_count', 0)}"
            )

        except Exception as error:
            results.append({
                "filename": file_path.stem,
                "status": "error",
                "error": str(error),
            })

            print(
                f"[ERROR] {error}",
                file=sys.stderr,
            )

    summary = {
        "total": len(results),
        "success": sum(
            item["status"] in {"success", "partial"}
            for item in results
        ),
        "no_foreign_content": sum(
            item["status"] == "no_foreign_content"
            for item in results
        ),
        "skipped": sum(
            item["status"] == "skipped"
            for item in results
        ),
        "failed": sum(
            item["status"] in {"error", "alignment_failed"}
            for item in results
        ),
        "results": results,
    }

    print(
        "\n" + "=" * 72 + "\nNODE 04 SUMMARY"
    )

    for key in (
        "total",
        "success",
        "no_foreign_content",
        "skipped",
        "failed",
    ):
        print(f"{key}: {summary[key]}")

    print("=" * 72)

    return summary


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Node 04: detect foreign content using <lang_time> "
            "and align it to word timestamps"
        )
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
        "--overwrite",
        action="store_true",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    summary = run_foreign_content(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        provider=args.provider,
        model=args.model,
        temperature=args.temperature,
        overwrite=args.overwrite,
    )

    if summary["failed"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
