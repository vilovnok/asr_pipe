# nodes/node_02_diarization.py

import json
import os
import shutil
import subprocess
import tempfile
import traceback

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from dotenv import load_dotenv

load_dotenv()

# ============================================================
# CONFIGURATION
# ============================================================

DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"
SAMPLE_RATE = 16000
OVERLAP_EPSILON = 0.01
ALIGNMENT_TOLERANCE = 0.05

SUPPORTED_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".flac",
    ".ogg",
    ".aac",
}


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
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))

    if millis == 1000:
        secs += 1
        millis = 0
    if secs == 60:
        minutes += 1
        secs = 0
    if minutes == 60:
        hours += 1
        minutes = 0

    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def extract_text(value) -> str:
    """Извлекает строку из текстового поля Node 01.

    Поддерживает как строку, так и объект вида {"text": "..."}.
    """
    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, dict):
        for key in ("text", "transcript", "transcription"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()

    return ""


def get_transcription_text(transcription_data: dict) -> dict:
    """Возвращает полные e2e/raw тексты из структуры Node 01."""
    transcription = transcription_data.get("transcription", {})

    if not isinstance(transcription, dict):
        transcription = {}

    return {
        "e2e": extract_text(transcription.get("e2e")),
        "raw": extract_text(transcription.get("raw")),
    }


def get_audio_duration(audio_path: Path) -> float:
    """Получает длительность WAV через SoundFile."""
    info = sf.info(str(audio_path))
    return float(info.duration)


# ============================================================
# AUDIO LOADING
# ============================================================

def convert_audio(input_path: Path, output_path: Path):
    """Конвертирует исходное аудио в WAV 16 kHz mono без изменения скорости."""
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
            f"Ошибка конвертации {input_path.name}:\n{result.stderr[-3000:]}"
        )

    if not output_path.exists():
        raise RuntimeError(f"FFmpeg не создал файл: {output_path}")


def load_audio(audio_path: Path):
    """Загружает WAV в формате, который ожидает Pyannote."""
    audio, sample_rate = sf.read(str(audio_path), dtype="float32")

    if audio.ndim == 1:
        audio = audio[np.newaxis, :]
    else:
        audio = audio.T

    waveform = torch.from_numpy(np.ascontiguousarray(audio)).float()

    return {
        "waveform": waveform,
        "sample_rate": sample_rate,
    }


# ============================================================
# PYANNOTE MODEL
# ============================================================

class DiarizationModel:
    def __init__(self, hf_token: str, device: str = "cuda"):
        if not hf_token:
            raise ValueError(
                "Не найден Hugging Face token. "
                "Установите переменную окружения HF_TOKEN."
            )

        if device not in {"cuda", "cpu"}:
            raise ValueError("device должен быть 'cuda' или 'cpu'.")

        self.hf_token = hf_token
        self.device = device
        self.pipeline = None

    def load(self):
        print_section(f"LOADING DIARIZATION MODEL: {DIARIZATION_MODEL}")
        print(f"Device: {self.device}")

        # Проверяем CUDA до загрузки тяжёлой модели.
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "Запрошен CUDA, но torch.cuda.is_available() вернул False."
            )

        # Отложенный импорт: ошибка pyannote не блокирует импорт main.py
        # до фактического запуска Node 02.
        try:
            from pyannote.audio import Pipeline
        except Exception as error:
            raise RuntimeError(
                "Не удалось импортировать pyannote.audio.Pipeline. "
                "Проверьте совместимость версий pyannote.audio, torch и torchaudio."
            ) from error

        self.pipeline = Pipeline.from_pretrained(
            DIARIZATION_MODEL,
            use_auth_token=self.hf_token,
        )

        self.pipeline.to(torch.device(self.device))
        print("Pyannote model loaded.")

    def diarize(
        self,
        audio_path: Path,
        num_speakers: int = None,
        min_speakers: int = None,
        max_speakers: int = None,
    ):
        """Диаризация полной аудиозаписи."""
        if self.pipeline is None:
            raise RuntimeError("Diarization model is not loaded.")

        audio = load_audio(audio_path)
        call_kwargs = {}

        if num_speakers is not None:
            call_kwargs["num_speakers"] = num_speakers
        else:
            if min_speakers is not None:
                call_kwargs["min_speakers"] = min_speakers
            if max_speakers is not None:
                call_kwargs["max_speakers"] = max_speakers

        output = self.pipeline(audio, **call_kwargs)
        diarization = getattr(output, "speaker_diarization", output)

        segments = []
        for turn, track, speaker in diarization.itertracks(yield_label=True):
            segments.append({
                "id": len(segments),
                "start": round(float(turn.start), 4),
                "end": round(float(turn.end), 4),
                "speaker": str(speaker),
                "text": None,
                "text_chunk_ids": [],
                "text_status": "not_aligned_to_chunk",
            })

        segments.sort(key=lambda item: (item["start"], item["end"]))

        # Повторно назначаем id после сортировки.
        for index, segment in enumerate(segments):
            segment["id"] = index

        return segments

    def unload(self):
        self.pipeline = None
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================
# NODE 01 INPUT PARSING
# ============================================================

def get_source_audio_path(
    transcription_json: Path,
    transcription_data: dict,
) -> Path:
    """Получает путь к оригинальному аудио из metadata.source_path Node 01."""
    source_path = (
        transcription_data.get("metadata", {}).get("source_path")
    )

    if not source_path:
        raise ValueError(
            f"В JSON отсутствует metadata.source_path: {transcription_json}"
        )

    audio_path = Path(source_path)
    if not audio_path.is_absolute():
        audio_path = Path.cwd() / audio_path

    if not audio_path.exists():
        raise FileNotFoundError(f"Исходное аудио не найдено: {audio_path}")

    return audio_path.resolve()


def extract_transcription_chunks(
    transcription_data: dict,
    audio_duration: float,
) -> list:
    """Извлекает текстовые чанки Node 01 с временными границами.

    Ожидаемая структура Node 01:
      transcription.e2e / transcription.raw
      chunks[].{index, start, end, duration, e2e, raw}

    Если chunks отсутствуют, создаётся один невыравненный чанк
    из полного текста транскрибации на весь файл.
    """
    raw_chunks = transcription_data.get("chunks")
    parsed_chunks = []

    if isinstance(raw_chunks, list):
        for position, chunk in enumerate(raw_chunks):
            if not isinstance(chunk, dict):
                continue

            e2e_text = extract_text(chunk.get("e2e"))
            raw_text = extract_text(chunk.get("raw"))
            display_text = e2e_text or raw_text

            if not display_text:
                continue

            try:
                start = float(chunk.get("start", 0.0))
                end_value = chunk.get("end")
                if end_value is None and chunk.get("duration") is not None:
                    end_value = start + float(chunk["duration"])
                end = float(end_value) if end_value is not None else None
            except (TypeError, ValueError):
                start, end = 0.0, None

            if end is None or end <= start:
                parsed_chunks.append({
                    "id": int(chunk.get("index", position)),
                    "start": None,
                    "end": None,
                    "e2e": e2e_text or None,
                    "raw": raw_text or None,
                    "text": display_text,
                    "text_source": "e2e" if e2e_text else "raw",
                    "alignment_status": "missing_chunk_timestamps",
                    "speaker": None,
                    "speaker_candidates": [],
                    "matched_segment_ids": [],
                    "assigned_segment_id": None,
                })
                continue

            # Временные отметки Node 01 должны быть относительно начала
            # оригинальной записи. Ограничиваем их длительностью аудио.
            start = max(0.0, min(start, audio_duration))
            end = max(0.0, min(end, audio_duration))

            if end <= start:
                continue

            parsed_chunks.append({
                "id": int(chunk.get("index", position)),
                "start": round(start, 4),
                "end": round(end, 4),
                "e2e": e2e_text or None,
                "raw": raw_text or None,
                "text": display_text,
                "text_source": "e2e" if e2e_text else "raw",
                "alignment_status": "not_processed",
                "speaker": None,
                "speaker_candidates": [],
                "matched_segment_ids": [],
                "assigned_segment_id": None,
            })

    if parsed_chunks:
        parsed_chunks.sort(
            key=lambda item: (
                item["start"] is None,
                item["start"] if item["start"] is not None else float("inf"),
                item["id"],
            )
        )
        return parsed_chunks

    # Fallback: старый или упрощённый формат Node 01 без chunks.
    full_text = get_transcription_text(transcription_data)
    e2e_text = full_text["e2e"]
    raw_text = full_text["raw"]
    display_text = e2e_text or raw_text

    if not display_text:
        return []

    return [{
        "id": 0,
        "start": 0.0,
        "end": round(audio_duration, 4),
        "e2e": e2e_text or None,
        "raw": raw_text or None,
        "text": display_text,
        "text_source": "e2e" if e2e_text else "raw",
        "alignment_status": "full_file_text_no_chunk_alignment",
        "speaker": None,
        "speaker_candidates": [],
        "matched_segment_ids": [],
        "assigned_segment_id": None,
    }]


# ============================================================
# TEXT / DIARIZATION ALIGNMENT
# ============================================================

def attach_chunk_text_to_segments(
    segments: list,
    transcription_chunks: list,
) -> tuple:
    """Связывает ASR-чанки с диаризацией без искусственного деления текста.

    Текст записывается непосредственно в segment.text только тогда,
    когда весь временной интервал чанка находится внутри одного
    диаризационного сегмента (с небольшим допуском).

    В остальных случаях чанк сохраняется отдельно в transcription_chunks,
    где указывается список пересекающихся сегментов и возможных спикеров.
    """
    for chunk in transcription_chunks:
        if chunk["start"] is None or chunk["end"] is None:
            chunk["alignment_status"] = "missing_chunk_timestamps"
            continue

        overlaps = []
        for segment in segments:
            overlap = min(chunk["end"], segment["end"]) - max(
                chunk["start"], segment["start"]
            )
            if overlap > OVERLAP_EPSILON:
                overlaps.append((segment, overlap))

        chunk["matched_segment_ids"] = [
            segment["id"] for segment, _ in overlaps
        ]
        speaker_candidates = sorted({
            segment["speaker"] for segment, _ in overlaps
        })
        chunk["speaker_candidates"] = speaker_candidates

        if len(speaker_candidates) == 1:
            chunk["speaker"] = speaker_candidates[0]

        exact_matches = []
        for segment, overlap in overlaps:
            contained = (
                chunk["start"] >= segment["start"] - ALIGNMENT_TOLERANCE
                and chunk["end"] <= segment["end"] + ALIGNMENT_TOLERANCE
            )
            if contained:
                exact_matches.append(segment)

        if len(exact_matches) == 1:
            segment = exact_matches[0]
            chunk["assigned_segment_id"] = segment["id"]
            chunk["alignment_status"] = "assigned_to_single_segment"

            if segment["text"]:
                segment["text"] += " " + chunk["text"]
            else:
                segment["text"] = chunk["text"]

            segment["text_chunk_ids"].append(chunk["id"])
            segment["text_status"] = "chunk_level_alignment"

        elif len(speaker_candidates) == 1 and len(overlaps) > 1:
            chunk["alignment_status"] = "single_speaker_multiple_segments"

        elif len(speaker_candidates) > 1:
            chunk["alignment_status"] = "multiple_speakers_in_chunk"

        elif len(overlaps) == 1:
            chunk["alignment_status"] = "partial_overlap_with_segment"

        else:
            chunk["alignment_status"] = "no_diarization_overlap"

    return segments, transcription_chunks


# ============================================================
# RESULT SAVING
# ============================================================

def save_json(
    output_path: Path,
    filename: str,
    source_audio: Path,
    audio_duration: float,
    segments: list,
    transcription_chunks: list,
    full_transcription: dict,
):
    speakers = sorted({segment["speaker"] for segment in segments})

    result = {
        "filename": filename,
        "metadata": {
            "source_path": str(source_audio),
            "model": DIARIZATION_MODEL,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "duration": round(float(audio_duration), 4),
            "speakers_count": len(speakers),
            "speakers": speakers,
            "text_alignment_method": "node_01_chunk_intersection",
            "word_level_alignment": False,
        },
        "transcription": {
            "e2e": full_transcription.get("e2e") or None,
            "raw": full_transcription.get("raw") or None,
        },
        "segments": segments,
        "transcription_chunks": transcription_chunks,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".json.tmp")

    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=4)

    temporary_path.replace(output_path)


def save_txt(
    output_path: Path,
    segments: list,
    transcription_chunks: list,
):
    """Сохраняет диаризационные интервалы и транскрипционные чанки."""
    with open(output_path, "w", encoding="utf-8") as file:
        file.write("DIARIZATION SEGMENTS\n")
        file.write("=" * 65 + "\n")

        for segment in segments:
            text = segment.get("text") or "[Текст не удалось точно привязать к сегменту]"
            file.write(
                f"\n[{segment['speaker']}] "
                f"{format_time(segment['start'])} - "
                f"{format_time(segment['end'])}\n"
            )
            file.write(f"{text}\n")

        file.write("\n\nTRANSCRIPTION CHUNKS (NODE 01)\n")
        file.write("=" * 65 + "\n")

        for chunk in transcription_chunks:
            if chunk.get("start") is None or chunk.get("end") is None:
                time_range = "timestamp unavailable"
            else:
                time_range = (
                    f"{format_time(chunk['start'])} - "
                    f"{format_time(chunk['end'])}"
                )

            speaker_info = chunk.get("speaker") or (
                ", ".join(chunk.get("speaker_candidates", [])) or "unknown"
            )

            file.write(
                f"\n[chunk {chunk['id']}] [{speaker_info}] "
                f"[{time_range}] "
                f"[status: {chunk['alignment_status']}]\n"
            )
            file.write(f"{chunk['text']}\n")


# ============================================================
# PROCESS ONE FILE
# ============================================================

def process_audio(
    transcription_json: Path,
    model: DiarizationModel,
    output_dir: Path,
    num_speakers: int = None,
    min_speakers: int = None,
    max_speakers: int = None,
    overwrite: bool = False,
):
    """Обрабатывает один JSON из Node 01."""
    filename = transcription_json.stem
    json_output = output_dir / f"{filename}.json"
    txt_output = output_dir / f"{filename}.txt"

    if not overwrite and json_output.exists() and txt_output.exists():
        print(f"Skipped: {filename} (results already exist)")
        return {"status": "skipped", "filename": filename}

    with open(transcription_json, "r", encoding="utf-8") as file:
        transcription_data = json.load(file)

    source_audio = get_source_audio_path(transcription_json, transcription_data)
    print(f"Source audio: {source_audio}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Временный WAV автоматически удаляется после обработки файла.
    with tempfile.TemporaryDirectory(prefix=f"{filename}_", dir=str(output_dir)) as temp_dir:
        converted_path = Path(temp_dir) / "converted.wav"

        print("Converting audio...")
        convert_audio(source_audio, converted_path)
        audio_duration = get_audio_duration(converted_path)

        print("Running Pyannote diarization...")
        segments = model.diarize(
            audio_path=converted_path,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )

        full_transcription = get_transcription_text(transcription_data)
        transcription_chunks = extract_transcription_chunks(
            transcription_data=transcription_data,
            audio_duration=audio_duration,
        )

        segments, transcription_chunks = attach_chunk_text_to_segments(
            segments=segments,
            transcription_chunks=transcription_chunks,
        )

        speakers = sorted({segment["speaker"] for segment in segments})

        exact_chunk_assignments = sum(
            chunk["alignment_status"] == "assigned_to_single_segment"
            for chunk in transcription_chunks
        )
        ambiguous_chunks = sum(
            chunk["alignment_status"] in {
                "multiple_speakers_in_chunk",
                "single_speaker_multiple_segments",
                "partial_overlap_with_segment",
            }
            for chunk in transcription_chunks
        )

        print(f"Audio duration: {audio_duration:.2f} sec")
        print(f"Found speakers: {len(speakers)}")
        print(f"Found diarization segments: {len(segments)}")
        print(f"Transcription chunks: {len(transcription_chunks)}")
        print(f"Chunks assigned to one segment: {exact_chunk_assignments}")
        print(f"Ambiguous chunks: {ambiguous_chunks}")

        save_json(
            output_path=json_output,
            filename=filename,
            source_audio=source_audio,
            audio_duration=audio_duration,
            segments=segments,
            transcription_chunks=transcription_chunks,
            full_transcription=full_transcription,
        )

        save_txt(
            output_path=txt_output,
            segments=segments,
            transcription_chunks=transcription_chunks,
        )

    return {
        "status": "success",
        "filename": filename,
        "speakers": len(speakers),
        "segments": len(segments),
        "transcription_chunks": len(transcription_chunks),
        "assigned_chunks": exact_chunk_assignments,
        "ambiguous_chunks": ambiguous_chunks,
        "json": str(json_output),
        "txt": str(txt_output),
    }


# ============================================================
# NODE ENTRYPOINT
# ============================================================

def run_diarization(
    input_dir: str = "./results/node_01",
    output_dir: str = "./results/node_02",
    hf_token: str = None,
    device: str = "cuda",
    num_speakers: int = None,
    min_speakers: int = None,
    max_speakers: int = None,
    overwrite: bool = False,
):
    """NODE 02: Speaker diarization + привязка текста Node 01.

    Вход:
        JSON-файлы Node 01.

    Выход:
        JSON и TXT с диаризационными сегментами, текстом,
        транскрипционными чанками и статусом сопоставления.
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Input directory not found: {input_path}")
    if not input_path.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_path}")

    if num_speakers is not None and num_speakers < 1:
        raise ValueError("num_speakers must be >= 1")
    if min_speakers is not None and min_speakers < 1:
        raise ValueError("min_speakers must be >= 1")
    if max_speakers is not None and max_speakers < 1:
        raise ValueError("max_speakers must be >= 1")
    if min_speakers is not None and max_speakers is not None and min_speakers > max_speakers:
        raise ValueError("min_speakers cannot be greater than max_speakers")
    if num_speakers is not None and (min_speakers is not None or max_speakers is not None):
        raise ValueError("Use either num_speakers or min/max_speakers, not both.")

    check_dependencies()

    json_files = sorted(
        file for file in input_path.glob("*.json") if file.is_file()
    )

    if not json_files:
        print(f"No transcription JSON files found in: {input_path}")
        return {
            "total": 0,
            "success": 0,
            "errors": 0,
            "skipped": 0,
            "files": [],
        }

    if hf_token is None:
        hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise ValueError(
            "HF_TOKEN не задан. Установите токен в переменной окружения."
        )

    print_section("NODE 02: DIARIZATION + TRANSCRIPT ASSOCIATION")
    print(f"Input directory:  {input_path}")
    print(f"Output directory: {output_path}")
    print(f"JSON files:       {len(json_files)}")
    print(f"Model:            {DIARIZATION_MODEL}")
    print(f"Device:           {device}")

    if num_speakers is not None:
        print(f"Number of speakers: {num_speakers}")
    else:
        print(f"Min speakers: {min_speakers}")
        print(f"Max speakers: {max_speakers}")

    model = DiarizationModel(hf_token=hf_token, device=device)
    results = []

    try:
        # Загружаем Pyannote один раз на весь batch.
        model.load()

        for index, transcription_json in enumerate(json_files, start=1):
            print_section(
                f"FILE {index}/{len(json_files)}: {transcription_json.name}"
            )

            try:
                result = process_audio(
                    transcription_json=transcription_json,
                    model=model,
                    output_dir=output_path,
                    num_speakers=num_speakers,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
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

    print_section("NODE 02: SUMMARY")
    print(f"Total:   {summary['total']}")
    print(f"Success: {summary['success']}")
    print(f"Errors:  {summary['errors']}")
    print(f"Skipped: {summary['skipped']}")

    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Node 02 diarization")
    parser.add_argument("--input-dir", default="./results/node_01")
    parser.add_argument("--output-dir", default="./results/node_02")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--num-speakers", type=int, default=None)
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    summary = run_diarization(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        hf_token=os.environ.get("HF_TOKEN"),
        device=args.device,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        overwrite=args.overwrite,
    )
    raise SystemExit(0 if summary["errors"] == 0 else 1)
