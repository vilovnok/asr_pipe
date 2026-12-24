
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
DEFAULT_TEMPERATURE = 0.1

DEFAULT_MAX_RETRIES = 5

TAGS = ("fio", "name", "repeat", "filler", "miss")

LANG_TIME_OPEN = "<lang_time>"
LANG_TIME_CLOSE = "</lang_time>"

# Exact special-tag syntax.
SPECIAL_TAG_PATTERN = re.compile(
    r"<(/?)(fio|name|repeat|filler|miss)>"
)

# Detect malformed variants such as <fio >, <FIO>, </name etc.
SPECIAL_TAG_LIKE_PATTERN = re.compile(
    r"</?\s*(fio|name|repeat|filler|miss)\b[^>]*>",
    re.IGNORECASE,
)

# Detect lang_time markers, including malformed variants.
LANG_TIME_LIKE_PATTERN = re.compile(
    r"</?\s*lang_time\b[^>]*>",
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

def remove_foreign_content(annotated_text: str) -> tuple[str, int]:
    """
    Remove all <lang_time>...</lang_time> segments.

    The function removes both the foreign text and its markers.
    It does not normalize or otherwise modify whitespace.
    """

    if not isinstance(annotated_text, str):
        raise ValueError(
            "extraction.annotated_text должно быть строкой."
        )

    matches = list(LANG_TIME_LIKE_PATTERN.finditer(annotated_text))

    if not matches:
        return annotated_text, 0

    result_parts = []
    cursor = 0
    inside_foreign_segment = False
    removed_count = 0

    for match in matches:
        marker = match.group(0)

        # Reject malformed marker variants.
        if marker not in {LANG_TIME_OPEN, LANG_TIME_CLOSE}:
            raise ValueError(
                f"Обнаружен некорректный тег иностранного сегмента: {marker}"
            )

        is_closing = marker == LANG_TIME_CLOSE

        if not is_closing:
            if inside_foreign_segment:
                raise ValueError(
                    "Обнаружен вложенный тег <lang_time>."
                )

            result_parts.append(annotated_text[cursor:match.start()])
            inside_foreign_segment = True
            cursor = match.end()

        else:
            if not inside_foreign_segment:
                raise ValueError(
                    "Обнаружен закрывающий </lang_time> без открывающего тега."
                )

            inside_foreign_segment = False
            removed_count += 1
            cursor = match.end()

    if inside_foreign_segment:
        raise ValueError(
            "Обнаружен незакрытый тег <lang_time>."
        )

    result_parts.append(annotated_text[cursor:])

    cleaned_text = "".join(result_parts)

    return cleaned_text, removed_count


# ============================================================
# SPECIAL TAG PARSING AND POSITION EXTRACTION
# ============================================================

def parse_special_tags(annotated_text: str) -> dict[str, Any]:
    """
    Parse the LLM-annotated transcript.

    While parsing, reconstruct the original plain text and calculate
    positions directly. No str.find() is used.

    Position convention:
        start  - inclusive
        finish - exclusive

    Positions are Python string indices (Unicode code points).
    """

    if not isinstance(annotated_text, str):
        raise ValueError("Размеченный текст должен быть строкой.")

    result = {tag: [] for tag in TAGS}
    plain_parts = []

    # Current position in the reconstructed plain text.
    plain_position = 0

    # Only one special tag may be open at a time.
    active_tag = None
    active_start = None
    active_parts = []

    cursor = 0

    for match in SPECIAL_TAG_PATTERN.finditer(annotated_text):
        raw_tag = match.group(0)
        is_closing = bool(match.group(1))
        tag = match.group(2)

        # Add text before the current tag.
        text_part = annotated_text[cursor:match.start()]

        if active_tag is None:
            plain_parts.append(text_part)
            plain_position += len(text_part)
        else:
            active_parts.append(text_part)

        if not is_closing:
            if active_tag is not None:
                raise ValueError(
                    f"Вложенные специальные теги недопустимы: "
                    f"<{active_tag}> внутри <{tag}>."
                )

            active_tag = tag
            active_start = plain_position
            active_parts = []

        else:
            if active_tag is None:
                raise ValueError(
                    f"Закрывающий тег </{tag}> без открывающего."
                )

            if active_tag != tag:
                raise ValueError(
                    f"Несовпадающие теги: открыт <{active_tag}>, "
                    f"закрыт </{tag}>."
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

    # Check for malformed special tags that the exact parser did not match.
    for malformed in SPECIAL_TAG_LIKE_PATTERN.finditer(annotated_text):
        exact_match = SPECIAL_TAG_PATTERN.fullmatch(malformed.group(0))

        if exact_match is None:
            raise ValueError(
                f"Некорректный формат специального тега: "
                f"{malformed.group(0)}"
            )

    if active_tag is not None:
        raise ValueError(
            f"Не закрыт специальный тег <{active_tag}>."
        )

    # Append the remaining text.
    remaining = annotated_text[cursor:]
    plain_parts.append(remaining)

    reconstructed_text = "".join(plain_parts)

    return {
        "plain_text": reconstructed_text,
        "tags": result,
    }


def restore_boundary_whitespace(
    annotated_text: str,
    original_prefix: str,
    original_suffix: str,
) -> str:
    """
    Восстанавливает исходные начальные и конечные пробелы
    в annotated-тексте, не затрагивая специальные теги.

    Внутренние пробелы и символы не изменяются.
    """

    tag_pattern = re.compile(
        r"</?(?:fio|name|repeat|filler|miss)>"
    )

    tokens = re.split(
        f"({tag_pattern.pattern})",
        annotated_text,
    )

    # Восстанавливаем начальные пробелы.
    for i, token in enumerate(tokens):
        if not token or tag_pattern.fullmatch(token):
            continue

        stripped = token.lstrip()

        if stripped:
            tokens[i] = original_prefix + stripped
            break

        tokens[i] = ""

    # Восстанавливаем конечные пробелы.
    for i in range(len(tokens) - 1, -1, -1):
        token = tokens[i]

        if not token or tag_pattern.fullmatch(token):
            continue

        stripped = token.rstrip()

        if stripped:
            tokens[i] = stripped + original_suffix
            break

        tokens[i] = ""

    return "".join(tokens)


def validate_model_text(
    cleaned_text: str,
    annotated_text: str,
) -> tuple[str, dict[str, Any]]:
    """
    Проверяет сохранность исходного текста.

    Правила:
    - Внутренние отличия запрещены.
    - Начальные и конечные пробелы могут отсутствовать
      в ответе модели.
    - Исходные граничные пробелы восстанавливаются.
    - Позиции тегов рассчитываются относительно cleaned_text.
    """

    # Сначала проверяем корректность структуры тегов.
    parsed = parse_special_tags(annotated_text)
    reconstructed_text = parsed["plain_text"]

    # Исходные граничные пробелы.
    original_prefix = cleaned_text[
        :len(cleaned_text) - len(cleaned_text.lstrip())
    ]
    original_suffix = cleaned_text[
        len(cleaned_text.rstrip()):
    ]

    # Граничные пробелы ответа модели.
    model_prefix = reconstructed_text[
        :len(reconstructed_text) - len(reconstructed_text.lstrip())
    ]
    model_suffix = reconstructed_text[
        len(reconstructed_text.rstrip()):
    ]

    # Убираем только внешние пробелы для сравнения.
    original_core = cleaned_text[
        len(original_prefix):
        len(cleaned_text) - len(original_suffix)
    ]

    model_core = reconstructed_text[
        len(model_prefix):
        len(reconstructed_text) - len(model_suffix)
    ]

    # Не допускаем неоднозначной обработки строк,
    # состоящих исключительно из пробельных символов.
    if not original_core or not model_core:
        if reconstructed_text != cleaned_text:
            raise ValueError(
                "LLM изменила исходный текст, "
                "состоящий только из пробельных символов."
            )

        return annotated_text, parsed["tags"]

    # Строгое сравнение содержимого.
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

    # Восстанавливаем исходные граничные пробелы.
    restored_annotated_text = restore_boundary_whitespace(
        annotated_text=annotated_text,
        original_prefix=original_prefix,
        original_suffix=original_suffix,
    )

    # Повторно разбираем восстановленный текст.
    restored_parsed = parse_special_tags(restored_annotated_text)

    # Финальная строгая проверка.
    if restored_parsed["plain_text"] != cleaned_text:
        raise ValueError(
            "Не удалось восстановить исходный текст. "
            "Результат не будет сохранён."
        )

    return restored_annotated_text, restored_parsed["tags"]

# ============================================================
# LLM
# ============================================================

def call_special_tags_model(
    client: GigaChatClient,
    cleaned_text: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> str:
    """
    Call the existing special-tags system prompt.

    The model must return a JSON object with exactly one field: text.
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

            return parsed["text"]

        except Exception as error:
            last_error = error

            print(
                f"[LLM] Attempt {attempt}/{max_retries} failed: {error}",
                file=sys.stderr,
            )

            if attempt < max_retries:
                delay = min(2 ** attempt, 16)
                print(f"[LLM] Retry in {delay} seconds...")
                time.sleep(delay)

    raise RuntimeError(
        f"Не удалось получить корректную разметку после "
        f"{max_retries} попыток: {last_error}"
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

    # 1. Remove foreign-language content.
    cleaned_text, foreign_segments_removed = remove_foreign_content(
        source_annotated_text
    )

    print(
        f"[PREPROCESSING] Foreign segments removed: "
        f"{foreign_segments_removed}"
    )
    print(f"[PREPROCESSING] Cleaned text length: {len(cleaned_text)}")

    # 2. Get the tagged transcript.
    if cleaned_text:
        model_annotated_text = call_special_tags_model(
            client=client,
            cleaned_text=cleaned_text,
            max_retries=max_retries,
        )
    else:
        # No text remains after foreign-content removal.
        model_annotated_text = ""

    # 3. Validate and extract tag positions.
    if model_annotated_text:
        model_annotated_text, tag_arrays = validate_model_text(
            cleaned_text=cleaned_text,
            annotated_text=model_annotated_text,
        )
    else:
        if cleaned_text:
            raise ValueError(
                "LLM вернула пустую размеченную транскрипцию."
            )

        tag_arrays = {tag: [] for tag in TAGS}

    # 4. Calculate tag counters locally.
    special_tags_count = {
        tag: len(tag_arrays[tag])
        for tag in TAGS
    }

    # 5. Build Node 05 output.
    result = {
        "filename": filename,
        "metadata": {
            "source_node": "node_04",
            "foreign_segments_removed": foreign_segments_removed,
            "status": "success",
            "special_tags_count": special_tags_count,
        },
        "text": {
            "cleaned_text": cleaned_text,
            "annotated_text": model_annotated_text,
        },
        "fio": tag_arrays["fio"],
        "name": tag_arrays["name"],
        "repeat": tag_arrays["repeat"],
        "filler": tag_arrays["filler"],
        "miss": tag_arrays["miss"],
    }

    write_json(output_path, result)

    print(f"[SAVED] {output_path}")
    print(f"[TAGS] {special_tags_count}")

    return {
        "filename": filename,
        "status": "success",
        "foreign_segments_removed": foreign_segments_removed,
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