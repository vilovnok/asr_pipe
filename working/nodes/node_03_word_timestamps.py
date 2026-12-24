# nodes/node_03_word_timestamps.py

import json
import re
import shutil
import subprocess
import tempfile
import traceback
import unicodedata

from datetime import datetime, timezone
from pathlib import Path

import soundfile as sf
import gigaam


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_MODEL = "v4_rnnt"
SAMPLE_RATE = 16000

# Node 01 stores chunk files here:
# results/node_01/_work/<filename>/audio_chunks/chunk_XXXX.wav
NODE_01_WORK_DIR = "_work"
CHUNKS_DIR_NAME = "audio_chunks"


# ============================================================
# UTILS
# ============================================================

def print_section(title: str):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def check_dependencies():
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg не найден. Установите FFmpeg и добавьте его в PATH."
        )


def format_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    total_millis = int(round(seconds * 1000))
    hours, remainder = divmod(total_millis, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def extract_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("text", "transcript", "transcription"):
            candidate = value.get(key)
            if isinstance(candidate, str):
                return candidate.strip()
    return ""


def normalize_for_comparison(text: str) -> str:
    """Сравнение транскрипций без учёта регистра, пробелов и пунктуации."""
    normalized = []
    for char in (text or "").casefold():
        category = unicodedata.category(char)
        if category[0] in {"L", "N"}:
            normalized.append(char)
    return "".join(normalized)


def get_word_value(word, key: str):
    if isinstance(word, dict):
        return word.get(key)
    return getattr(word, key, None)


def get_source_audio_path(transcription_data: dict) -> Path:
    source_path = (
        transcription_data.get("metadata", {}).get("source_path")
    )
    if not source_path:
        raise ValueError("В Node 01 JSON отсутствует metadata.source_path.")

    path = Path(source_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        raise FileNotFoundError(f"Исходное аудио не найдено: {path}")
    return path.resolve()


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Ожидался JSON-объект: {path}")
    return data


# ============================================================
# AUDIO PREPARATION
# ============================================================

def convert_audio(input_path: Path, output_path: Path):
    """Конвертирует исходную запись в WAV 16 kHz mono без изменения скорости."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        "ffmpeg",
        "-y",
        "-i", str(input_path),
        "-vn",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-c:a", "pcm_s16le",
        str(output_path),
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Ошибка конвертации {input_path.name}:\n"
            f"{result.stderr[-3000:]}"
        )
    if not output_path.exists():
        raise RuntimeError(f"FFmpeg не создал файл: {output_path}")


def get_chunk_metadata(transcription_data: dict) -> list:
    raw_chunks = transcription_data.get("chunks")
    if not isinstance(raw_chunks, list) or not raw_chunks:
        raise ValueError(
            "В Node 01 JSON отсутствует непустой массив chunks. "
            "Node 03 ожидает чанки с index, start и end."
        )

    chunks = []
    for position, item in enumerate(raw_chunks):
        if not isinstance(item, dict):
            continue

        try:
            index = int(item.get("index", position))
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError):
            raise ValueError(
                f"Некорректные временные границы чанка #{position} в Node 01."
            )

        if start < 0 or end <= start:
            raise ValueError(
                f"Некорректный интервал чанка #{index}: {start} - {end}"
            )

        chunks.append({
            "index": index,
            "start": start,
            "end": end,
            "duration": end - start,
            "e2e": extract_text(item.get("e2e")),
            "raw": extract_text(item.get("raw")),
        })

    if not chunks:
        raise ValueError("Не удалось извлечь ни одного корректного чанка.")

    chunks.sort(key=lambda item: (item["start"], item["index"]))
    return chunks


def get_node01_chunk_path(
    node01_output_dir: Path,
    transcription_json: Path,
    chunk_index: int,
) -> Path:
    """Путь к WAV-чанку, который создала Node 01."""
    return (
        node01_output_dir
        / NODE_01_WORK_DIR
        / transcription_json.stem
        / CHUNKS_DIR_NAME
        / f"chunk_{chunk_index:04d}.wav"
    )


def create_chunk_from_source(
    full_audio_path: Path,
    chunk_path: Path,
    start: float,
    end: float,
):
    """Fallback: восстанавливает WAV-чанк по временным границам Node 01."""
    audio, sample_rate = sf.read(str(full_audio_path), dtype="float32")

    if audio.ndim > 1:
        # После ffmpeg ожидается mono, но оставляем защиту.
        audio = audio.mean(axis=1)

    start_sample = max(0, int(round(start * sample_rate)))
    end_sample = min(len(audio), int(round(end * sample_rate)))

    if end_sample <= start_sample:
        raise ValueError(
            f"Пустой аудиочанк для интервала {start:.3f}-{end:.3f}."
        )

    chunk_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        str(chunk_path),
        audio[start_sample:end_sample],
        sample_rate,
        subtype="PCM_16",
    )


# ============================================================
# GIGAAM WORD TIMESTAMPS
# ============================================================

class GigaAMTimestampModel:
    def __init__(self, model_version: str = DEFAULT_MODEL):
        self.model_version = model_version
        self.model = None

    def load(self):
        print_section(f"LOADING GIGAAM MODEL: {self.model_version}")
        self.model = gigaam.load_model(self.model_version)
        print("GigaAM model loaded.")

    def transcribe_words(self, audio_path: Path) -> dict:
        if self.model is None:
            raise RuntimeError("GigaAM model is not loaded.")

        try:
            result = self.model.transcribe(
                str(audio_path),
                word_timestamps=True,
            )
        except TypeError as error:
            raise RuntimeError(
                "Установленная версия GigaAM не поддерживает "
                "transcribe(..., word_timestamps=True). "
                "Обновите GigaAM из официального репозитория "
                "salute-developers/GigaAM и повторите запуск."
            ) from error

        if not isinstance(result, dict) or "e2e" not in result:
            raise RuntimeError(
                "Неожиданный формат результата GigaAM: "
                "ожидался словарь с ключом 'e2e'."
            )

        e2e_result = result["e2e"]
        words = getattr(e2e_result, "words", None)

        if words is None and isinstance(e2e_result, dict):
            words = e2e_result.get("words")

        if words is None:
            raise RuntimeError(
                "GigaAM не вернул e2e.words. Проверьте версию модели "
                "и установленного пакета."
            )

        timestamp_words = []
        for position, item in enumerate(words):
            text = get_word_value(item, "text")
            start = get_word_value(item, "start")
            end = get_word_value(item, "end")

            if text is None or start is None or end is None:
                raise RuntimeError(
                    f"Некорректный word timestamp в элементе #{position}."
                )

            text = str(text)
            start = float(start)
            end = float(end)

            if not text.strip() or start < 0 or end <= start:
                continue

            timestamp_words.append({
                "word": text,
                "local_start": start,
                "local_end": end,
            })

        return {
            "e2e_text": extract_text(getattr(e2e_result, "text", None))
            if not isinstance(e2e_result, dict)
            else extract_text(e2e_result.get("text")),
            "words": timestamp_words,
        }

    def unload(self):
        self.model = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


# ============================================================
# SPEAKER ASSIGNMENT
# ============================================================

def load_diarization_segments(diarization_json: Path) -> list:
    if not diarization_json.exists():
        print(
            f"WARNING: Node 02 JSON not found: {diarization_json}. "
            "Words will be saved without speaker labels."
        )
        return []

    data = load_json(diarization_json)
    raw_segments = data.get("segments", [])
    if not isinstance(raw_segments, list):
        raise ValueError(
            f"Некорректное поле segments в {diarization_json}"
        )

    segments = []
    for position, segment in enumerate(raw_segments):
        try:
            start = float(segment["start"])
            end = float(segment["end"])
            speaker = segment.get("speaker")
        except (KeyError, TypeError, ValueError):
            continue

        if end <= start:
            continue

        segments.append({
            "id": segment.get("id", position),
            "start": start,
            "end": end,
            "speaker": str(speaker) if speaker is not None else None,
        })

    return segments


def assign_speaker(word_start: float, word_end: float, segments: list) -> dict:
    """Назначает спикера по максимальному временному пересечению со словом."""
    overlaps = []

    for segment in segments:
        overlap = min(word_end, segment["end"]) - max(
            word_start, segment["start"]
        )
        if overlap > 0 and segment["speaker"] is not None:
            overlaps.append({
                "speaker": segment["speaker"],
                "segment_id": segment["id"],
                "overlap": overlap,
            })

    if not overlaps:
        return {
            "speaker": None,
            "speaker_candidates": [],
            "speaker_segment_ids": [],
            "speaker_status": "no_diarization_overlap",
        }

    # Суммируем пересечения, если один спикер имеет несколько соседних turns.
    by_speaker = {}
    segment_ids = {}
    for item in overlaps:
        by_speaker[item["speaker"]] = (
            by_speaker.get(item["speaker"], 0.0) + item["overlap"]
        )
        segment_ids.setdefault(item["speaker"], []).append(item["segment_id"])

    ranked = sorted(
        by_speaker.items(),
        key=lambda item: item[1],
        reverse=True,
    )
    candidates = [speaker for speaker, _ in ranked]

    if len(ranked) == 1:
        chosen = ranked[0][0]
        return {
            "speaker": chosen,
            "speaker_candidates": candidates,
            "speaker_segment_ids": segment_ids[chosen],
            "speaker_status": "assigned",
        }

    best_speaker, best_overlap = ranked[0]
    second_overlap = ranked[1][1]
    word_duration = max(word_end - word_start, 1e-9)

    # При перекрытии нескольких спикеров назначаем только если один
    # спикер явно доминирует и покрывает не менее половины слова.
    if (
        best_overlap > second_overlap
        and best_overlap / word_duration >= 0.5
    ):
        return {
            "speaker": best_speaker,
            "speaker_candidates": candidates,
            "speaker_segment_ids": segment_ids[best_speaker],
            "speaker_status": "assigned_dominant_overlap",
        }

    return {
        "speaker": None,
        "speaker_candidates": candidates,
        "speaker_segment_ids": [
            segment_id
            for ids in segment_ids.values()
            for segment_id in ids
        ],
        "speaker_status": "ambiguous_overlap",
    }


# ============================================================
# PROCESS ONE FILE
# ============================================================

def process_audio(
    transcription_json: Path,
    node01_output_dir: Path,
    node02_output_dir: Path | None,
    output_dir: Path,
    model: GigaAMTimestampModel,
    overwrite: bool = False,
):
    filename = transcription_json.stem
    json_output = output_dir / f"{filename}.json"
    txt_output = output_dir / f"{filename}.txt"

    diarization_enabled = node02_output_dir is not None

    # Не используем готовый результат, созданный в другом режиме:
    # с диаризацией или без неё.
    if not overwrite and json_output.exists() and txt_output.exists():
        try:
            existing_result = load_json(json_output)
            existing_mode = existing_result.get("metadata", {}).get(
                "diarization_enabled"
            )
        except Exception:
            existing_mode = None

        if existing_mode is diarization_enabled:
            print(f"Skipped: {filename} (results already exist)")
            return {"status": "skipped", "filename": filename}
        else:
            print(
                f"Existing result for {filename} uses a different or "
                "unknown diarization mode. Reprocessing."
            )

    transcription_data = load_json(transcription_json)
    source_audio = get_source_audio_path(transcription_data)
    chunks = get_chunk_metadata(transcription_data)

    if diarization_enabled:
        node02_json = node02_output_dir / f"{filename}.json"
        diarization_segments = load_diarization_segments(node02_json)
    else:
        diarization_segments = []

    output_dir.mkdir(parents=True, exist_ok=True)

    all_words = []
    chunk_results = []
    total_words = 0
    matched_chunks = 0

    # Если временные WAV-чанки Node 01 уже существуют, используем их.
    # Иначе восстанавливаем чанки по start/end из JSON.
    with tempfile.TemporaryDirectory(
        prefix=f"{filename}_",
        dir=str(output_dir),
    ) as temp_dir:
        temp_dir = Path(temp_dir)
        converted_full_audio = temp_dir / "source_16k_mono.wav"
        fallback_chunks_dir = temp_dir / "chunks"

        # Конвертация нужна только если отсутствуют сохранённые чанки Node 01.
        missing_chunk_files = [
            chunk for chunk in chunks
            if not get_node01_chunk_path(
                node01_output_dir,
                transcription_json,
                chunk["index"],
            ).exists()
        ]

        fallback_audio_path = None
        if missing_chunk_files:
            print("Some Node 01 chunk WAV files are missing. Rebuilding from source...")
            convert_audio(source_audio, converted_full_audio)
            fallback_audio_path = converted_full_audio

        for chunk in chunks:
            chunk_index = chunk["index"]
            existing_chunk_path = get_node01_chunk_path(
                node01_output_dir,
                transcription_json,
                chunk_index,
            )

            if existing_chunk_path.exists():
                chunk_audio_path = existing_chunk_path
                chunk_audio_source = "node_01_saved_chunk"
            else:
                chunk_audio_path = (
                    fallback_chunks_dir / f"chunk_{chunk_index:04d}.wav"
                )
                create_chunk_from_source(
                    full_audio_path=fallback_audio_path,
                    chunk_path=chunk_audio_path,
                    start=chunk["start"],
                    end=chunk["end"],
                )
                chunk_audio_source = "reconstructed_from_source"

            print(
                f"Aligning chunk {chunk_index}: "
                f"{chunk['start']:.2f}-{chunk['end']:.2f}s"
            )

            timestamp_result = model.transcribe_words(chunk_audio_path)
            chunk_words = timestamp_result["words"]
            timestamp_text = timestamp_result["e2e_text"]

            node01_text = chunk["e2e"] or chunk["raw"]
            text_matches = (
                normalize_for_comparison(node01_text)
                == normalize_for_comparison(timestamp_text)
                if node01_text and timestamp_text
                else None
            )

            if text_matches is True:
                text_match_status = "match"
                matched_chunks += 1
            elif text_matches is False:
                text_match_status = "mismatch"
                print(
                    f"WARNING: Text mismatch in chunk {chunk_index}. "
                    "Word timestamps refer to the timestamp-enabled GigaAM output."
                )
            else:
                text_match_status = "not_comparable"

            chunk_word_ids = []

            for item in chunk_words:
                local_start = item["local_start"]
                local_end = item["local_end"]

                # Переводим локальные timestamps чанка в координаты
                # оригинальной аудиозаписи.
                absolute_start = chunk["start"] + local_start
                absolute_end = chunk["start"] + local_end

                # Отсекаем значения за пределами исходного чанка.
                absolute_start = max(chunk["start"], absolute_start)
                absolute_end = min(chunk["end"], absolute_end)

                if absolute_end <= absolute_start:
                    continue

                if diarization_enabled:
                    speaker_info = assign_speaker(
                        word_start=absolute_start,
                        word_end=absolute_end,
                        segments=diarization_segments,
                    )
                else:
                    speaker_info = {
                        "speaker": None,
                        "speaker_candidates": [],
                        "speaker_segment_ids": [],
                        "speaker_status": "diarization_disabled",
                    }

                word_record = {
                    "id": len(all_words),
                    "word": item["word"],
                    "start": round(absolute_start, 4),
                    "end": round(absolute_end, 4),
                    "chunk_id": chunk_index,
                    "local_start": round(local_start, 4),
                    "local_end": round(local_end, 4),
                    "text_source": "gigaam_e2e_word_timestamps",
                    **speaker_info,
                }

                all_words.append(word_record)
                chunk_word_ids.append(word_record["id"])

            total_words += len(chunk_word_ids)

            chunk_results.append({
                "index": chunk_index,
                "start": chunk["start"],
                "end": chunk["end"],
                "duration": round(chunk["end"] - chunk["start"], 4),
                "audio_source": chunk_audio_source,
                "node_01_e2e": chunk["e2e"] or None,
                "node_01_raw": chunk["raw"] or None,
                "timestamp_e2e": timestamp_text or None,
                "text_match": text_matches,
                "text_match_status": text_match_status,
                "word_count": len(chunk_word_ids),
                "word_ids": chunk_word_ids,
            })

    full_duration = float(
        transcription_data.get("metadata", {}).get("duration", 0.0)
    )

    result = {
        "filename": filename,
        "metadata": {
            "source_path": str(source_audio),
            "model": model.model_version,
            "timestamp_method": "gigaam_transcribe_word_timestamps",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "duration": round(full_duration, 4) if full_duration else None,
            "word_count": len(all_words),
            "chunks_count": len(chunk_results),
            "diarization_enabled": diarization_enabled,
            "node_02_available": (
                bool(diarization_segments) if diarization_enabled else False
            ),
            "node_02_segments_count": len(diarization_segments),
            "chunks_text_match_count": matched_chunks,
            "chunks_text_mismatch_count": sum(
                item["text_match_status"] == "mismatch"
                for item in chunk_results
            ),
        },
        "transcription": {
            "node_01_e2e": extract_text(
                transcription_data.get("transcription", {}).get("e2e")
            ) or None,
            "node_01_raw": extract_text(
                transcription_data.get("transcription", {}).get("raw")
            ) or None,
        },
        "chunks": chunk_results,
        "words": all_words,
    }

    json_output.parent.mkdir(parents=True, exist_ok=True)
    temporary_json = json_output.with_suffix(".json.tmp")
    with open(temporary_json, "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=4)
    temporary_json.replace(json_output)

    with open(txt_output, "w", encoding="utf-8") as file:
        for word in all_words:
            if word["speaker_status"] == "diarization_disabled":
                speaker = "diarization_disabled"
            else:
                speaker = word["speaker"] or (
                    "ambiguous:" + ",".join(word["speaker_candidates"])
                    if word["speaker_candidates"]
                    else "unknown"
                )
            file.write(
                f"{format_time(word['start'])} - "
                f"{format_time(word['end'])} "
                f"[{speaker}] {word['word']}\n"
            )

    mismatches = result["metadata"]["chunks_text_mismatch_count"]
    print(f"Words with timestamps: {len(all_words)}")
    print(f"Chunks matching Node 01 text: {matched_chunks}/{len(chunks)}")
    if mismatches:
        print(f"WARNING: {mismatches} chunk(s) have transcript mismatch.")

    return {
        "status": "success",
        "filename": filename,
        "words": len(all_words),
        "chunks": len(chunk_results),
        "text_matches": matched_chunks,
        "text_mismatches": mismatches,
        "json": str(json_output),
        "txt": str(txt_output),
    }


# ============================================================
# NODE ENTRYPOINT
# ============================================================

def run_word_timestamps(
    input_dir: str = "./results/node_01",
    diarization_dir: str | None = "./results/node_02",
    output_dir: str = "./results/node_03",
    model_version: str = DEFAULT_MODEL,
    overwrite: bool = False,
):
    """
    NODE 03: Word-level timestamps.

    Вход:
        results/node_01/*.json
        results/node_02/*.json (для speaker assignment)

    Выход:
        results/node_03/*.json
        results/node_03/*.txt
    """
    input_path = Path(input_dir)
    diarization_path = (
        Path(diarization_dir) if diarization_dir is not None else None
    )
    output_path = Path(output_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Input directory not found: {input_path}")
    if not input_path.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_path}")

    check_dependencies()

    json_files = sorted(
        path for path in input_path.glob("*.json") if path.is_file()
    )

    if not json_files:
        print(f"No Node 01 JSON files found in: {input_path}")
        return {
            "total": 0,
            "success": 0,
            "errors": 0,
            "skipped": 0,
            "files": [],
        }

    print_section("NODE 03: WORD-LEVEL TIMESTAMPS")
    print(f"Node 01 directory: {input_path}")
    if diarization_path is None:
        print("Node 02 directory: DISABLED")
    else:
        print(f"Node 02 directory: {diarization_path}")
    print(f"Output directory:  {output_path}")
    print(f"Diarization:       {'ENABLED' if diarization_path is not None else 'DISABLED'}")
    print(f"JSON files:        {len(json_files)}")
    print(f"GigaAM model:      {model_version}")

    model = GigaAMTimestampModel(model_version=model_version)
    results = []

    try:
        # Модель загружается один раз на весь batch.
        model.load()

        for index, transcription_json in enumerate(json_files, start=1):
            print_section(
                f"FILE {index}/{len(json_files)}: {transcription_json.name}"
            )
            try:
                result = process_audio(
                    transcription_json=transcription_json,
                    node01_output_dir=input_path,
                    node02_output_dir=diarization_path,
                    output_dir=output_path,
                    model=model,
                    overwrite=overwrite,
                )
            except Exception as error:
                print(f"ERROR processing {transcription_json.name}: {error}")
                traceback.print_exc()
                result = {
                    "status": "error",
                    "filename": transcription_json.name,
                    "error": str(error),
                }

            results.append(result)

    finally:
        model.unload()

    summary = {
        "total": len(json_files),
        "success": sum(item["status"] == "success" for item in results),
        "errors": sum(item["status"] == "error" for item in results),
        "skipped": sum(item["status"] == "skipped" for item in results),
        "files": results,
    }

    print_section("NODE 03: SUMMARY")
    print(f"Total:   {summary['total']}")
    print(f"Success: {summary['success']}")
    print(f"Errors:  {summary['errors']}")
    print(f"Skipped: {summary['skipped']}")

    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run Node 03 word-level timestamps"
    )
    parser.add_argument("--input-dir", default="./results/node_01")
    parser.add_argument("--diarization-dir", default="./results/node_02")
    parser.add_argument(
        "--no-diarization",
        action="store_true",
        help="Disable speaker assignment; calculate word timestamps only",
    )
    parser.add_argument("--output-dir", default="./results/node_03")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    summary = run_word_timestamps(
        input_dir=args.input_dir,
        diarization_dir=(
            None if args.no_diarization else args.diarization_dir
        ),
        output_dir=args.output_dir,
        model_version=args.model,
        overwrite=args.overwrite,
    )
    raise SystemExit(0 if summary["errors"] == 0 else 1)
