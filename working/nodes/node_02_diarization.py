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

from pyannote.audio import Pipeline


# ============================================================
# CONFIGURATION
# ============================================================

DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"

SAMPLE_RATE = 16000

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
            "FFmpeg не найден. Установите FFmpeg "
            "и добавьте его в PATH."
        )


def format_time(seconds: float) -> str:

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{secs:02d}."
        f"{millis:03d}"
    )


# ============================================================
# AUDIO LOADING
# ============================================================

def convert_audio(
    input_path: Path,
    output_path: Path,
):
    """
    Конвертирует исходное аудио в WAV 16 kHz mono.

    Скорость аудио не изменяется.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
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


def load_audio(audio_path: Path):
    """
    Загружает WAV в формате, который ожидает Pyannote.

    Returns:
        dict:
            waveform: torch.Tensor [1, samples]
            sample_rate: int
    """

    audio, sample_rate = sf.read(
        str(audio_path),
        dtype="float32",
    )

    if audio.ndim == 1:
        audio = audio[np.newaxis, :]
    else:
        # Pyannote ожидает [channels, samples].
        audio = audio.T

    waveform = torch.from_numpy(
        np.ascontiguousarray(audio)
    ).float()

    return {
        "waveform": waveform,
        "sample_rate": sample_rate,
    }


# ============================================================
# PYANNOTE MODEL
# ============================================================

class DiarizationModel:

    def __init__(
        self,
        hf_token: str,
        device: str = "cuda",
    ):

        if not hf_token:
            raise ValueError(
                "Не найден Hugging Face token. "
                "Установите переменную окружения HF_TOKEN."
            )

        self.hf_token = hf_token
        self.device = device
        self.pipeline = None

    def load(self):

        print_section(
            f"LOADING DIARIZATION MODEL: {DIARIZATION_MODEL}"
        )

        print(f"Device: {self.device}")

        # Для pyannote 3.1 используется use_auth_token.
        self.pipeline = Pipeline.from_pretrained(
            DIARIZATION_MODEL,
            use_auth_token=self.hf_token,
        )

        if self.device == "cuda":

            if not torch.cuda.is_available():
                raise RuntimeError(
                    "Запрошен CUDA, но torch.cuda.is_available() "
                    "вернул False."
                )

            self.pipeline.to(
                torch.device("cuda")
            )

        else:
            self.pipeline.to(
                torch.device("cpu")
            )

        print("Pyannote model loaded.")

    def diarize(
        self,
        audio_path: Path,
        num_speakers: int = None,
        min_speakers: int = None,
        max_speakers: int = None,
    ):
        """
        Выполняет диаризацию полной аудиозаписи.

        Можно задать:
        - точное количество спикеров;
        - минимальное и максимальное количество.
        """

        if self.pipeline is None:
            raise RuntimeError(
                "Diarization model is not loaded."
            )

        audio = load_audio(audio_path)

        call_kwargs = {}

        if num_speakers is not None:

            call_kwargs["num_speakers"] = num_speakers

        else:

            if min_speakers is not None:
                call_kwargs["min_speakers"] = min_speakers

            if max_speakers is not None:
                call_kwargs["max_speakers"] = max_speakers

        output = self.pipeline(
            audio,
            **call_kwargs,
        )

        # Для pyannote 3.1 результатом является Annotation.
        # Дополнительно поддерживаем обёртку с speaker_diarization.
        diarization = getattr(
            output,
            "speaker_diarization",
            output,
        )

        segments = []

        for turn, track, speaker in diarization.itertracks(
            yield_label=True
        ):

            segments.append({
                "start": round(float(turn.start), 4),
                "end": round(float(turn.end), 4),
                "speaker": str(speaker),
            })

        segments.sort(
            key=lambda item: (
                item["start"],
                item["end"],
            )
        )

        return segments

    def unload(self):

        self.pipeline = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================
# RESULT PROCESSING
# ============================================================

def get_source_audio_path(
    transcription_json: Path,
    transcription_data: dict,
) -> Path:
    """
    Получает путь к оригинальному аудио из JSON первой ноды.
    """

    source_path = (
        transcription_data
        .get("metadata", {})
        .get("source_path")
    )

    if not source_path:
        raise ValueError(
            f"В JSON отсутствует metadata.source_path: "
            f"{transcription_json}"
        )

    audio_path = Path(source_path)

    if not audio_path.is_absolute():
        audio_path = Path.cwd() / audio_path

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Исходное аудио не найдено: {audio_path}"
        )

    return audio_path


def save_json(
    output_path: Path,
    filename: str,
    source_audio: Path,
    segments: list,
):
    """
    Сохраняет результат диаризации.
    """

    speakers = sorted({
        segment["speaker"]
        for segment in segments
    })

    result = {
        "filename": filename,

        "metadata": {
            "source_path": str(source_audio),
            "model": DIARIZATION_MODEL,
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "duration": (
                max(
                    (segment["end"] for segment in segments),
                    default=0.0,
                )
            ),
            "speakers_count": len(speakers),
            "speakers": speakers,
        },

        "segments": segments,
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_suffix(
        ".json.tmp"
    )

    with open(
        temporary_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=4,
        )

    temporary_path.replace(output_path)


def save_txt(
    output_path: Path,
    segments: list,
):
    """
    Сохраняет текстовое представление диаризации.

    Здесь пока только временные интервалы и спикеры,
    без текста транскрибации.
    """

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        current_speaker = None

        for segment in segments:

            speaker = segment["speaker"]

            if speaker != current_speaker:

                file.write(
                    f"\n[{speaker}]\n"
                )

                current_speaker = speaker

            file.write(
                f"{format_time(segment['start'])} - "
                f"{format_time(segment['end'])}\n"
            )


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
    """
    Обрабатывает один JSON из Node 01.
    """

    filename = transcription_json.stem

    json_output = output_dir / f"{filename}.json"
    txt_output = output_dir / f"{filename}.txt"

    if (
        not overwrite
        and json_output.exists()
        and txt_output.exists()
    ):

        print(
            f"Skipped: {filename} "
            "(results already exist)"
        )

        return {
            "status": "skipped",
            "filename": filename,
        }

    with open(
        transcription_json,
        "r",
        encoding="utf-8",
    ) as file:

        transcription_data = json.load(file)

    source_audio = get_source_audio_path(
        transcription_json,
        transcription_data,
    )

    print(f"Source audio: {source_audio}")

    # Временный WAV создаётся в рабочей директории ноды.
    work_dir = output_dir / "_work" / filename

    work_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    converted_path = work_dir / "converted.wav"

    print("Converting audio...")

    convert_audio(
        input_path=source_audio,
        output_path=converted_path,
    )

    print("Running Pyannote diarization...")

    segments = model.diarize(
        audio_path=converted_path,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
    )

    speakers = sorted({
        segment["speaker"]
        for segment in segments
    })

    print(f"Found speakers: {len(speakers)}")
    print(f"Found segments: {len(segments)}")

    save_json(
        output_path=json_output,
        filename=filename,
        source_audio=source_audio,
        segments=segments,
    )

    save_txt(
        output_path=txt_output,
        segments=segments,
    )

    return {
        "status": "success",
        "filename": filename,
        "speakers": len(speakers),
        "segments": len(segments),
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
    """
    NODE 02: Speaker diarization.

    Вход:
        JSON-файлы первой ноды.

    Выход:
        JSON и TXT с временными интервалами спикеров.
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

    if num_speakers is not None and num_speakers < 1:
        raise ValueError("num_speakers must be >= 1")

    if min_speakers is not None and min_speakers < 1:
        raise ValueError("min_speakers must be >= 1")

    if max_speakers is not None and max_speakers < 1:
        raise ValueError("max_speakers must be >= 1")

    if (
        min_speakers is not None
        and max_speakers is not None
        and min_speakers > max_speakers
    ):
        raise ValueError(
            "min_speakers cannot be greater than max_speakers"
        )

    if num_speakers is not None and (
        min_speakers is not None
        or max_speakers is not None
    ):
        raise ValueError(
            "Use either num_speakers or min/max_speakers, "
            "not both."
        )

    check_dependencies()

    # Не берём JSON из вложенных рабочих директорий.
    json_files = sorted(
        file
        for file in input_path.glob("*.json")
        if file.is_file()
    )

    if not json_files:

        print(
            f"No transcription JSON files found in: {input_path}"
        )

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
            "HF_TOKEN не задан. Установите токен "
            "в переменной окружения."
        )

    print_section("NODE 02: DIARIZATION")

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

    model = DiarizationModel(
        hf_token=hf_token,
        device=device,
    )

    results = []

    try:

        # Загружаем Pyannote один раз на весь batch.
        model.load()

        for index, transcription_json in enumerate(
            json_files,
            start=1,
        ):

            print_section(
                f"FILE {index}/{len(json_files)}: "
                f"{transcription_json.name}"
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

                print(
                    f"ERROR processing "
                    f"{transcription_json.name}: {error}"
                )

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
        "success": sum(
            item["status"] == "success"
            for item in results
        ),
        "errors": sum(
            item["status"] == "error"
            for item in results
        ),
        "skipped": sum(
            item["status"] == "skipped"
            for item in results
        ),
        "files": results,
    }

    print_section("NODE 02: SUMMARY")

    print(f"Total:   {summary['total']}")
    print(f"Success: {summary['success']}")
    print(f"Errors:  {summary['errors']}")
    print(f"Skipped: {summary['skipped']}")

    return summary