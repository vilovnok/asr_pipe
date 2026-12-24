"""Node 04: extract foreign-language text and align it to Node 03 word timestamps."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time

from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


import sys
from pathlib import Path

# /workspaces/asr_pipe
PROJECT_ROOT = Path(__file__).resolve().parents[1].parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm import GigaChatClient
from prompt.extract_foreign_content_prompt import system_prompt

JOIN_TOKEN = "[JOIN]"
DEFAULT_INPUT_DIR = "./results/node_03"
DEFAULT_OUTPUT_DIR = "./results/node_04"
DEFAULT_PROVIDER = "direct"
DEFAULT_MODEL = "GigaChat-4-708B-A41B"
DEFAULT_TEMPERATURE = 0.05
FUZZY_MATCH_THRESHOLD = 0.90
CONTEXT_WORDS = 3
MAX_RETRIES = 5
RETRY_DELAY = 1


@dataclass
class MatchCandidate:
    start_index: int
    end_index: int  # exclusive
    score: float
    exact: bool


def normalize_token(token: str) -> str:
    token = token.casefold().replace("’", "'").replace("`", "'")
    return "".join(char for char in token if char.isalnum() or char == "'").strip("'")


def tokenize(text: str) -> list[str]:
    raw_tokens = re.findall(r"[^\W_]+(?:[’'`][^\W_]+)*", text, flags=re.UNICODE)
    return [normalized for token in raw_tokens if (normalized := normalize_token(token))]


def split_foreign_segments(text: Any) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    return [part.strip() for part in text.split(JOIN_TOKEN) if part.strip()]


def extract_json_object(response: str) -> dict[str, Any]:
    if not isinstance(response, str) or not response.strip():
        raise ValueError("LLM вернула пустой ответ")
    cleaned = response.strip()
    cleaned = re.sub(r"^\s*```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        start = cleaned.find("{")
        if start < 0:
            raise ValueError(f"В ответе LLM не найден JSON-объект: {response[:500]}")
        parsed, _ = decoder.raw_decode(cleaned[start:])
    if not isinstance(parsed, dict):
        raise ValueError("Ожидался JSON-объект с полем 'text'")
    if "text" not in parsed:
        raise ValueError("В JSON-ответе LLM отсутствует поле 'text'")
    return parsed


def prepare_words(words_data: Any) -> list[dict[str, Any]]:
    if not isinstance(words_data, list):
        raise ValueError("Поле 'words' должно быть массивом")
    prepared = []
    for position, item in enumerate(words_data):
        if not isinstance(item, dict):
            continue
        word, start, end = item.get("word"), item.get("start"), item.get("end")
        if not isinstance(word, str) or not word.strip():
            continue
        try:
            start, end = float(start), float(end)
        except (TypeError, ValueError):
            continue
        if end < start:
            continue
        normalized = tokenize(word)
        if not normalized:
            continue
        prepared.append({"source": item, "position": position, "tokens": normalized,
                         "start": start, "end": end})
    return prepared


def flatten_word_tokens(prepared_words: list[dict[str, Any]]) -> tuple[list[str], list[int]]:
    tokens, record_indices = [], []
    for record_index, record in enumerate(prepared_words):
        for token in record["tokens"]:
            tokens.append(token)
            record_indices.append(record_index)
    return tokens, record_indices


def find_exact_candidates(transcript_tokens: list[str], query_tokens: list[str]) -> list[MatchCandidate]:
    if not query_tokens or len(query_tokens) > len(transcript_tokens):
        return []
    candidates = []
    query_length = len(query_tokens)
    for index, token in enumerate(transcript_tokens):
        if token == query_tokens[0] and transcript_tokens[index:index + query_length] == query_tokens:
            candidates.append(MatchCandidate(index, index + query_length, 1.0, True))
    return candidates


def find_fuzzy_candidates(transcript_tokens: list[str], query_tokens: list[str]) -> list[MatchCandidate]:
    """Conservative fallback for minor ASR/LLM text differences."""
    if not query_tokens or not transcript_tokens:
        return []
    query_length = len(query_tokens)
    tolerance = max(1, min(5, round(query_length * 0.05)))
    min_length = max(1, query_length - tolerance)
    max_length = min(len(transcript_tokens), query_length + tolerance)
    candidates = []
    for window_length in range(min_length, max_length + 1):
        for start in range(len(transcript_tokens) - window_length + 1):
            window = transcript_tokens[start:start + window_length]
            score = SequenceMatcher(None, query_tokens, window, autojunk=False).ratio()
            if score >= FUZZY_MATCH_THRESHOLD:
                candidates.append(MatchCandidate(start, start + window_length, score, False))
    candidates.sort(key=lambda item: item.score, reverse=True)
    deduplicated = []
    for candidate in candidates:
        if not any(candidate.start_index < other.end_index and other.start_index < candidate.end_index
                   for other in deduplicated):
            deduplicated.append(candidate)
    return deduplicated


def get_context(tokens: list[str], start: int, end: int, count: int = CONTEXT_WORDS) -> tuple[list[str], list[str]]:
    return tokens[max(0, start - count):start], tokens[end:end + count]


def candidate_to_word_range(candidate: MatchCandidate, record_indices: list[int]) -> tuple[int, int]:
    covered = record_indices[candidate.start_index:candidate.end_index]
    return min(covered), max(covered)


def align_segment(segment_text: str, prepared_words: list[dict[str, Any]],
                  transcript_tokens: list[str], record_indices: list[int]) -> dict[str, Any]:
    query_tokens = tokenize(segment_text)
    if not query_tokens:
        return {"status": "not_found", "reason": "empty_after_normalization", "matched_words_count": 0}

    candidates = find_exact_candidates(transcript_tokens, query_tokens)
    match_type = "exact"
    if not candidates:
        candidates = find_fuzzy_candidates(transcript_tokens, query_tokens)
        match_type = "fuzzy"
    if not candidates:
        return {"status": "not_found", "reason": "no_text_match", "matched_words_count": 0}

    # Without context returned by the extractor, repeated identical occurrences
    # cannot safely be distinguished. Never select one arbitrarily.
    if len(candidates) > 1:
        candidate_ranges = []
        for candidate in candidates:
            first, last = candidate_to_word_range(candidate, record_indices)
            left, right = get_context(transcript_tokens, candidate.start_index, candidate.end_index)
            candidate_ranges.append({
                "start_word_id": prepared_words[first]["source"].get("id"),
                "end_word_id": prepared_words[last]["source"].get("id"),
                "left_context": left,
                "right_context": right,
                "score": round(candidate.score, 4),
            })
        return {"status": "ambiguous", "reason": "multiple_occurrences_without_external_context",
                "match_type": match_type, "matched_words_count": len(query_tokens),
                "candidates": candidate_ranges}

    candidate = candidates[0]
    first_index, last_index = candidate_to_word_range(candidate, record_indices)
    first_word = prepared_words[first_index]["source"]
    last_word = prepared_words[last_index]["source"]
    left, right = get_context(transcript_tokens, candidate.start_index, candidate.end_index)
    matched_records = set(record_indices[candidate.start_index:candidate.end_index])
    return {
        "status": "matched", "match_type": match_type, "score": round(candidate.score, 4),
        "start_word_id": first_word.get("id"), "end_word_id": last_word.get("id"),
        "matched_words_count": len(matched_records),
        "audio": {"start": prepared_words[first_index]["start"],
                  "finish": prepared_words[last_index]["end"]},
        "left_context": left, "right_context": right,
    }


def call_foreign_extractor(
    client: GigaChatClient,
    transcript: str,
) -> tuple[str, str]:

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            print(
                f"[LLM] Request attempt {attempt}/{MAX_RETRIES}"
            )

            # Send request to LLM
            response = client.invoke(
                system_prompt=system_prompt,
                user_prompt=transcript,
            )

            # Validate and parse JSON response
            parsed = extract_json_object(response)

            extracted_text = parsed.get("text")

            if extracted_text is None:
                extracted_text = ""

            elif not isinstance(extracted_text, str):
                raise ValueError(
                    "Поле 'text' должно быть строкой или null, "
                    f"получено: {type(extracted_text).__name__}"
                )

            print(f"[LLM] Request successful on attempt {attempt}")

            return extracted_text.strip(), response

        except Exception as error:

            last_error = error

            print(
                f"[LLM] Attempt {attempt}/{MAX_RETRIES} failed: {error}",
                file=sys.stderr,
            )

            # Wait before the next attempt
            if attempt < MAX_RETRIES:
                print(
                    f"[LLM] Retrying in {RETRY_DELAY} second(s)..."
                )
                time.sleep(RETRY_DELAY)

    raise RuntimeError(
        f"LLM request failed after {MAX_RETRIES} attempts. "
        f"Last error: {last_error}"
    ) from last_error


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)
    temporary_path.replace(path)


def process_file(input_path: Path, output_dir: Path, client: GigaChatClient,
                 overwrite: bool = False) -> dict[str, Any]:
    output_path = output_dir / input_path.name
    if output_path.exists() and not overwrite:
        return {"filename": input_path.stem, "status": "skipped", "reason": "output_exists",
                "output_path": str(output_path)}

    with input_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError("Корневой элемент Node 03 JSON должен быть объектом")

    filename = data.get("filename") or input_path.stem
    metadata = data.get("metadata") or {}
    transcription = data.get("transcription") or {}
    transcript = transcription.get("node_01_e2e")
    if not isinstance(transcript, str) or not transcript.strip():
        raise ValueError("В Node 03 отсутствует transcription.node_01_e2e")

    # If extraction is empty, do not prepare words or run alignment.
    extracted_text, _raw_response = call_foreign_extractor(client, transcript)
    segments = split_foreign_segments(extracted_text)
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
            "status": "no_foreign_content" if not segments else "success",
        },
        "extraction": {"text": extracted_text, "separator": JOIN_TOKEN},
        "foreign_segments": [],
    }

    if not segments:
        write_json(output_path, result)
        return {"filename": filename, "status": "no_foreign_content",
                "foreign_segments_count": 0, "output_path": str(output_path)}

    prepared_words = prepare_words(data.get("words"))
    transcript_tokens, record_indices = flatten_word_tokens(prepared_words)
    if not prepared_words or not transcript_tokens:
        raise ValueError("В Node 03 отсутствуют пригодные word-level timestamps")

    for segment_id, segment_text in enumerate(segments):
        alignment = align_segment(segment_text, prepared_words, transcript_tokens, record_indices)
        segment_result = {"id": segment_id, "text": segment_text, "alignment": alignment}
        if alignment.get("status") == "matched":
            segment_result["audio"] = alignment.pop("audio")
            result["metadata"]["matched_segments_count"] += 1
        else:
            result["metadata"]["unmatched_segments_count"] += 1
        result["foreign_segments"].append(segment_result)

    if result["metadata"]["unmatched_segments_count"]:
        result["metadata"]["status"] = (
            "partial" if result["metadata"]["matched_segments_count"] else "alignment_failed"
        )
    write_json(output_path, result)
    return {
        "filename": filename, "status": result["metadata"]["status"],
        "foreign_segments_count": len(segments),
        "matched_segments_count": result["metadata"]["matched_segments_count"],
        "unmatched_segments_count": result["metadata"]["unmatched_segments_count"],
        "output_path": str(output_path),
    }


def run_foreign_content(input_dir: str = DEFAULT_INPUT_DIR, output_dir: str = DEFAULT_OUTPUT_DIR,
                        provider: str = DEFAULT_PROVIDER, model: str = DEFAULT_MODEL,
                        temperature: float = DEFAULT_TEMPERATURE,
                        overwrite: bool = False) -> dict[str, Any]:
    input_path, output_path = Path(input_dir), Path(output_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Входная директория не найдена: {input_path}")
    json_files = sorted(path for path in input_path.glob("*.json") if path.is_file())
    if not json_files:
        print(f"[WARN] JSON-файлы не найдены: {input_path}")
        return {"total": 0, "success": 0, "no_foreign_content": 0, "skipped": 0, "failed": 0, "results": []}

    print("=" * 72)
    print("NODE 04 — FOREIGN CONTENT EXTRACTION")
    print(f"Input: {input_path} | Output: {output_path}")
    print(f"Provider: {provider} | Model: {model} | Files: {len(json_files)}")
    print("=" * 72)

    client = GigaChatClient(provider=provider, model=model, temperature=temperature)
    results = []
    for index, file_path in enumerate(json_files, start=1):
        print(f"\n[{index}/{len(json_files)}] {file_path.name}")
        try:
            item = process_file(file_path, output_path, client, overwrite)
            results.append(item)
            print(f"[{item['status'].upper()}] foreign={item.get('foreign_segments_count', 0)}, "
                  f"matched={item.get('matched_segments_count', 0)}, "
                  f"unmatched={item.get('unmatched_segments_count', 0)}")
        except Exception as error:
            results.append({"filename": file_path.stem, "status": "error", "error": str(error)})
            print(f"[ERROR] {error}", file=sys.stderr)

    summary = {
        "total": len(results),
        "success": sum(item["status"] in {"success", "partial"} for item in results),
        "no_foreign_content": sum(item["status"] == "no_foreign_content" for item in results),
        "skipped": sum(item["status"] == "skipped" for item in results),
        "failed": sum(item["status"] in {"error", "alignment_failed"} for item in results),
        "results": results,
    }
    print("\n" + "=" * 72 + "\nNODE 04 SUMMARY")
    for key in ("total", "success", "no_foreign_content", "skipped", "failed"):
        print(f"{key}: {summary[key]}")
    print("=" * 72)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Node 04: extract foreign text and align timestamps")
    parser.add_argument("--input-dir", default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--provider", default=DEFAULT_PROVIDER)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = run_foreign_content(
        input_dir=args.input_dir, output_dir=args.output_dir, provider=args.provider,
        model=args.model, temperature=args.temperature, overwrite=args.overwrite,
    )
    if summary["failed"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
