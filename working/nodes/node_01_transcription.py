# nodes/node_01_transcription.py

import json
import shutil
import subprocess
import traceback

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import gigaam


# ============================================================
# CONFIGURATION
# ============================================================

SUPPORTED_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".flac",
    ".ogg",
    ".aac",
}

SAMPLE_RATE = 16000

# Максимальная продолжительность одного чанка.
# GigaAM получает отдельные файлы, не превышающие это значение.
MAX_CHUNK_SECONDS = 25

# Целевая продолжительность чанка.
DEFAULT_CHUNK_SECONDS = 20

# При поиске границы чанка проверяем тишину
# в нескольких секундах перед целевой границей.
SILENCE_SEARCH_SECONDS = 3.0

# Размер окна для анализа тишины.
SILENCE_WINDOW_SECONDS = 0.1

# Порог тишины в dBFS.
SILENCE_THRESHOLD_DB = -38.0

# Не создаём слишком короткие чанки при разбиении.
MIN_CHUNK_SECONDS = 5.0


# ============================================================
# UTILS
# ============================================================

def print_section(title: str):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def check_dependencies():
    """
    Проверяет наличие внешних и Python-зависимостей.
    """

    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg не найден. Установите FFmpeg "
            "и добавьте его в PATH."
        )


def get_audio_duration(audio_path: Path) -> float:
    """
    Возвращает продолжительность аудиофайла в секундах.
    """

    info = sf.info(str(audio_path))
    return info.frames / info.samplerate


def safe_filename(path: Path) -> str:
    """
    Формирует имя для выходных файлов.
    """

    return path.stem


# ============================================================
# AUDIO CONVERSION
# ============================================================

def convert_audio(
    input_path: Path,
    output_path: Path,
):
    """
    Конвертирует исходное аудио в WAV:
    - 16 kHz;
    - mono;
    - PCM 16-bit.

    Скорость и длительность записи не изменяются.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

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
        raise RuntimeError(
            f"FFmpeg не создал файл: {output_path}"
        )


# ============================================================
# AUDIO NORMALIZATION
# ============================================================

def normalize_audio(
    input_path: Path,
    output_path: Path,
    target_peak_db: float = -1.0,
):
    """
    Нормализует пиковую громкость аудио.

    Нормализация не меняет:
    - sample rate;
    - количество аудиосэмплов;
    - продолжительность записи.
    """

    audio, sample_rate = sf.read(
        str(input_path),
        dtype="float32",
    )

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    peak = float(np.max(np.abs(audio)))

    if peak > 0:
        target_peak = 10 ** (target_peak_db / 20)
        audio = audio * (target_peak / peak)

    audio = np.clip(audio, -1.0, 1.0)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    sf.write(
        str(output_path),
        audio,
        sample_rate,
        subtype="PCM_16",
    )

    return {
        "sample_rate": sample_rate,
        "duration": len(audio) / sample_rate,
        "peak_before": peak,
        "peak_after": float(np.max(np.abs(audio))),
    }


# ============================================================
# SILENCE DETECTION
# ============================================================

def calculate_rms_db(audio: np.ndarray) -> float:
    """
    Вычисляет RMS в dBFS.
    """

    if len(audio) == 0:
        return -100.0

    rms = float(np.sqrt(np.mean(np.square(audio))))

    if rms <= 1e-10:
        return -100.0

    return 20.0 * np.log10(rms)


def find_chunk_boundary(
    audio: np.ndarray,
    sample_rate: int,
    current_start: int,
    target_end: int,
    max_end: int,
) -> int:
    """
    Ищет наиболее тихую область перед целевой границей.

    Если подходящая пауза не найдена,
    используется целевая граница.
    """

    window_size = int(
        sample_rate * SILENCE_WINDOW_SECONDS
    )

    search_samples = int(
        sample_rate * SILENCE_SEARCH_SECONDS
    )

    search_start = max(
        current_start + int(MIN_CHUNK_SECONDS * sample_rate),
        target_end - search_samples,
    )

    search_end = min(
        target_end,
        max_end,
    )

    if search_end - search_start < window_size:
        return target_end

    best_position = None
    best_rms = float("inf")

    for position in range(
        search_start,
        search_end - window_size,
        window_size,
    ):
        window = audio[
            position:position + window_size
        ]

        rms_db = calculate_rms_db(window)

        if rms_db < best_rms:
            best_rms = rms_db
            best_position = position

    if (
        best_position is not None
        and best_rms <= SILENCE_THRESHOLD_DB
    ):
        return best_position + window_size // 2

    return target_end


# ============================================================
# AUDIO CHUNKING
# ============================================================

def split_audio(
    input_path: Path,
    output_dir: Path,
    chunk_duration: int = DEFAULT_CHUNK_SECONDS,
):
    """
    Разбивает аудиозапись на чанки.

    По возможности границы устанавливаются в паузах.
    Все временные координаты относятся к оригинальному аудио.
    """

    audio, sample_rate = sf.read(
        str(input_path),
        dtype="float32",
    )

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    total_samples = len(audio)
    total_duration = total_samples / sample_rate

    max_samples = MAX_CHUNK_SECONDS * sample_rate
    target_samples = chunk_duration * sample_rate

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    chunks = []

    current_start = 0
    chunk_index = 0

    while current_start < total_samples:

        remaining = total_samples - current_start

        # Если остаток помещается в один чанк.
        if remaining <= max_samples:

            current_end = total_samples

        else:

            target_end = min(
                current_start + target_samples,
                total_samples,
            )

            max_end = min(
                current_start + max_samples,
                total_samples,
            )

            current_end = find_chunk_boundary(
                audio=audio,
                sample_rate=sample_rate,
                current_start=current_start,
                target_end=target_end,
                max_end=max_end,
            )

            # Защита от некорректной границы.
            current_end = max(
                current_start + int(
                    MIN_CHUNK_SECONDS * sample_rate
                ),
                current_end,
            )

            current_end = min(
                current_end,
                max_end,
            )

        chunk_audio = audio[
            current_start:current_end
        ]

        chunk_path = output_dir / (
            f"chunk_{chunk_index:04d}.wav"
        )

        sf.write(
            str(chunk_path),
            chunk_audio,
            sample_rate,
            subtype="PCM_16",
        )

        start_seconds = current_start / sample_rate
        end_seconds = current_end / sample_rate

        chunks.append({
            "index": chunk_index,
            "path": str(chunk_path),
            "start": round(start_seconds, 4),
            "end": round(end_seconds, 4),
            "duration": round(
                end_seconds - start_seconds,
                4,
            ),
        })

        print(
            f"  Chunk {chunk_index + 1}: "
            f"{start_seconds:.2f}s - {end_seconds:.2f}s"
        )

        current_start = current_end
        chunk_index += 1

    return chunks


# ============================================================
# GIGAAM MODEL
# ============================================================

class GigaAMModel:

    def __init__(
        self,
        model_version: str = "v4_rnnt",
    ):

        self.model_version = model_version
        self.model = None

    def load(self):

        print(
            f"Loading GigaAM model: {self.model_version}"
        )

        self.model = gigaam.load_model(
            self.model_version
        )

        print("GigaAM model loaded.")

    def unload(self):

        self.model = None

        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception:
            pass

    def transcribe(self, audio_path: str):

        if self.model is None:
            raise RuntimeError(
                "GigaAM model is not loaded."
            )

        result = self.model.transcribe(
            audio_path
        )

        e2e_text = result["e2e"].text
        raw_text = result["raw"].text

        return {
            "e2e": e2e_text,
            "raw": raw_text,
        }


# ============================================================
# TEXT MERGING
# ============================================================

def merge_chunk_texts(
    chunks: list,
    field: str,
) -> str:
    """
    Объединяет тексты чанков в один текст.
    """

    texts = [
        chunk.get(field, "").strip()
        for chunk in chunks
    ]

    texts = [
        text for text in texts
        if text
    ]

    return " ".join(texts)


# ============================================================
# JSON / TXT OUTPUT
# ============================================================

def save_results(
    output_dir: Path,
    filename: str,
    result: dict,
):
    """
    Сохраняет JSON и TXT.
    """

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    json_path = output_dir / f"{filename}.json"
    txt_path = output_dir / f"{filename}.txt"

    temporary_json = json_path.with_suffix(
        ".json.tmp"
    )

    with open(
        temporary_json,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=4,
        )

    temporary_json.replace(json_path)

    with open(
        txt_path,
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            result["transcription"]["e2e"]
        )

    return {
        "json": str(json_path),
        "txt": str(txt_path),
    }


# ============================================================
# PROCESS ONE AUDIO
# ============================================================

def process_audio(
    audio_path: Path,
    model: GigaAMModel,
    output_dir: Path,
    chunk_duration: int,
    overwrite: bool = False,
):
    """
    Полный цикл обработки одной аудиозаписи.
    """

    filename = safe_filename(audio_path)

    json_path = output_dir / f"{filename}.json"
    txt_path = output_dir / f"{filename}.txt"

    if (
        not overwrite
        and json_path.exists()
        and txt_path.exists()
    ):
        print(
            f"Skipped: {audio_path.name} "
            "(results already exist)"
        )

        return {
            "status": "skipped",
            "filename": audio_path.name,
        }

    work_dir = (
        output_dir
        / "_work"
        / filename
    )

    chunks_dir = work_dir / "audio_chunks"

    work_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    converted_path = work_dir / "converted.wav"
    normalized_path = work_dir / "normalized.wav"

    print(f"Processing: {audio_path.name}")

    # 1. Конвертация.
    print("Converting audio...")

    convert_audio(
        input_path=audio_path,
        output_path=converted_path,
    )

    original_duration = get_audio_duration(
        converted_path
    )

    # 2. Нормализация.
    print("Normalizing audio...")

    normalization_info = normalize_audio(
        input_path=converted_path,
        output_path=normalized_path,
    )

    normalized_duration = get_audio_duration(
        normalized_path
    )

    if abs(
        original_duration - normalized_duration
    ) > 0.01:

        raise RuntimeError(
            "Audio duration changed during normalization."
        )

    # 3. Разбиение на чанки.
    print("Splitting audio...")

    chunks = split_audio(
        input_path=normalized_path,
        output_dir=chunks_dir,
        chunk_duration=chunk_duration,
    )

    # 4. Транскрибация.
    print("Transcribing chunks...")

    chunk_results = []

    for chunk in chunks:

        print(
            f"Transcribing chunk "
            f"{chunk['index'] + 1}/{len(chunks)}"
        )

        transcription = model.transcribe(
            chunk["path"]
        )

        chunk_result = {
            "index": chunk["index"],
            "start": chunk["start"],
            "end": chunk["end"],
            "duration": chunk["duration"],
            "e2e": transcription["e2e"],
            "raw": transcription["raw"],
        }

        chunk_results.append(chunk_result)

    # 5. Объединение.
    full_e2e_text = merge_chunk_texts(
        chunk_results,
        "e2e",
    )

    full_raw_text = merge_chunk_texts(
        chunk_results,
        "raw",
    )

    # 6. Формирование результата.
    result = {
        "filename": audio_path.name,

        "metadata": {
            "source_path": str(audio_path),
            "sample_rate": SAMPLE_RATE,
            "duration": round(
                original_duration,
                4,
            ),
            "model": model.model_version,
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),
        },

        "preprocessing": {
            "converted": True,
            "normalized": True,
            "tempo": 1.0,
            "normalization": normalization_info,
        },

        "transcription": {
            "e2e": full_e2e_text,
            "raw": full_raw_text,
        },

        "chunks": chunk_results,
    }

    # 7. Сохранение.
    saved_paths = save_results(
        output_dir=output_dir,
        filename=filename,
        result=result,
    )

    print(f"Saved JSON: {saved_paths['json']}")
    print(f"Saved TXT:  {saved_paths['txt']}")

    return {
        "status": "success",
        "filename": audio_path.name,
        "duration": round(original_duration, 2),
        "chunks": len(chunk_results),
        "json": saved_paths["json"],
        "txt": saved_paths["txt"],
    }


# ============================================================
# NODE ENTRYPOINT
# ============================================================

def run_transcription(
    input_dir: str = "./data/pool1",
    output_dir: str = "./results/node_01",
    model_version: str = "v4_rnnt",
    chunk_duration: int = DEFAULT_CHUNK_SECONDS,
    overwrite: bool = False,
):
    """
    NODE 01: Audio transcription.

    Эта функция вызывается из main.py.

    Returns:
        dict: Статистика обработки.
    """

    input_path = Path(input_dir)
    output_path = Path(output_dir)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input directory not found: {input_path}"
        )

    if not input_path.is_dir():
        raise NotADirectoryError(
            f"Input path is not a directory: {input_path}"
        )

    if not 1 <= chunk_duration <= MAX_CHUNK_SECONDS:
        raise ValueError(
            f"chunk_duration must be between "
            f"1 and {MAX_CHUNK_SECONDS} seconds."
        )

    check_dependencies()

    audio_files = sorted(
        file
        for file in input_path.iterdir()
        if (
            file.is_file()
            and file.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    )

    if not audio_files:
        print(
            f"No audio files found in: {input_path}"
        )

        return {
            "total": 0,
            "success": 0,
            "errors": 0,
            "skipped": 0,
            "files": [],
        }

    # Проверяем коллизии имён.
    filenames = [
        safe_filename(file)
        for file in audio_files
    ]

    if len(filenames) != len(set(filenames)):
        raise ValueError(
            "Found audio files with identical names "
            "but different extensions. Rename them "
            "to avoid output collisions."
        )

    print_section("NODE 01: TRANSCRIPTION")

    print(f"Input directory:  {input_path}")
    print(f"Output directory: {output_path}")
    print(f"Audio files:      {len(audio_files)}")
    print(f"Model:            {model_version}")
    print(f"Chunk duration:   {chunk_duration}s")
    print(f"Overwrite:        {overwrite}")

    model = GigaAMModel(
        model_version=model_version
    )

    results = []

    try:
        # Модель загружается один раз на весь batch.
        model.load()

        for index, audio_file in enumerate(
            audio_files,
            start=1,
        ):

            print_section(
                f"FILE {index}/{len(audio_files)}: "
                f"{audio_file.name}"
            )

            try:
                result = process_audio(
                    audio_path=audio_file,
                    model=model,
                    output_dir=output_path,
                    chunk_duration=chunk_duration,
                    overwrite=overwrite,
                )

            except Exception as error:

                print(
                    f"ERROR processing {audio_file.name}: "
                    f"{error}"
                )

                traceback.print_exc()

                result = {
                    "status": "error",
                    "filename": audio_file.name,
                    "error": str(error),
                }

            results.append(result)

    finally:
        model.unload()

    success_count = sum(
        item["status"] == "success"
        for item in results
    )

    error_count = sum(
        item["status"] == "error"
        for item in results
    )

    skipped_count = sum(
        item["status"] == "skipped"
        for item in results
    )

    summary = {
        "total": len(audio_files),
        "success": success_count,
        "errors": error_count,
        "skipped": skipped_count,
        "files": results,
    }

    print_section("NODE 01: SUMMARY")

    print(f"Total:   {summary['total']}")
    print(f"Success: {summary['success']}")
    print(f"Errors:  {summary['errors']}")
    print(f"Skipped: {summary['skipped']}")

    return summary