#!/usr/bin/env python3
"""
Единый пайплайн транскрибации, диаризации и оценки качества аудио с GigaChat Audio 10B.

Аналог audio_pipeline.py, но использует GigaChat Audio 10B вместо WhisperX.

GigaChat Audio 10B - это аудио-нативная LLM модель с поддержкой:
- Транскрибации речи (ASR) - WER 14.7% на русском
- Временной локализации событий (timestamped descriptions)
- Суммаризации с временными метками
- Обработки длинных аудио (до 120 минут)
- Вопросно-ответных задач по аудио

Пайплайн для каждого аудиофайла:
1. Препроцессинг (AudioPreprocessor): конвертация в WAV 16kHz через ffmpeg,
   шумоподавление, нормализация громкости.
2. Разбивка на чанки по 25-30 сек по падению амплитуды (AudioChunker).
   Чанки сохраняются НАВСЕГДА в data/output/gigachat/chunks/<file>_<tag>/.
3. Транскрибация каждого чанка через GigaChat Audio 10B.
4. Склейка результатов с корректировкой временных меток.
5. (Опционально) Диаризация через pyannote.audio.
6. Сохранение результатов в data/output/gigachat/results/: .txt, .json

Все чанки и результаты помечаются тегом вида "dn0.9_transcribe":
цифра силы шумоподавления (0, если отключено) + название задачи.

Использование:
    # Один файл
    python hf_gigaam_main.py audio.mp3
    python hf_gigaam_main.py audio.wav --denoise --num-speakers 2
    python hf_gigaam_main.py audio.m4a --device cuda --dtype bfloat16
    python hf_gigaam_main.py audio.flac --no-diarize

    # Папка (пакетная обработка)
    python hf_gigaam_main.py data/input/pool-1/
    python hf_gigaam_main.py /path/to/audio/ --device cuda

Установка зависимостей:
    pip install torch torchaudio transformers librosa scipy numpy
    pip install noisereduce openpyxl  # опционально

    # ffmpeg (системная установка):
    # Windows: choco install ffmpeg
    # macOS: brew install ffmpeg
    # Linux: sudo apt install ffmpeg

Токен для диаризации: передайте через --hf-token или переменную окружения HF_TOKEN.
"""

import argparse
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import traceback
import urllib3
import requests
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

# Отключаем проверку SSL сертификатов для корпоративной сети
ssl._create_default_https_context = ssl._create_unverified_context
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
os.environ['CURL_CA_BUNDLE'] = ''
os.environ['REQUESTS_CA_BUNDLE'] = ''

import numpy as np
from scipy.io import wavfile

try:
    import noisereduce as nr
    NOISEREDUCE_AVAILABLE = True
except ImportError:
    NOISEREDUCE_AVAILABLE = False

try:
    import torch
    import librosa
    from transformers import AutoModelForCausalLM, AutoProcessor
except ImportError:
    print("❌ Необходимые библиотеки не установлены.")
    print("   Установите: pip install torch torchaudio transformers librosa scipy numpy")
    sys.exit(1)

# Отключение SSL verification для корпоративной сети
ssl._create_default_https_context = ssl._create_unverified_context
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Патчим huggingface_hub для отключения SSL проверки
try:
    import httpx
    from unittest.mock import patch

    # Создаем пропатченный клиент без SSL проверки
    original_client = httpx.Client

    class NoSSLClient(httpx.Client):
        def __init__(self, *args, **kwargs):
            kwargs['verify'] = False
            super().__init__(*args, **kwargs)

    httpx.Client = NoSSLClient
except Exception:
    pass  # Игнорируем если не получилось

_original_request = requests.Session.request
def _patched_request(self, *args, **kwargs):
    kwargs["verify"] = False
    return _original_request(self, *args, **kwargs)
requests.Session.request = _patched_request

os.environ.setdefault("CURL_CA_BUNDLE", "")
os.environ.setdefault("REQUESTS_CA_BUNDLE", "")

DEFAULT_HF_TOKEN = os.environ.get("HF_TOKEN", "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")

# Константы
MODEL_NAME = "ai-sage/GigaChat3.1-Audio-10B-A1.8B"
SAMPLE_RATE = 16000  # GigaChat Audio работает с 16kHz

# Для диаризации (опционально)
try:
    import whisperx
    WHISPERX_AVAILABLE = True
except ImportError:
    WHISPERX_AVAILABLE = False


# ---------------------------------------------------------------------------
# Утилиты форматирования
# ---------------------------------------------------------------------------

def print_section(title: str):
    """Печать заголовка секции с разделителем"""
    print("\n" + "=" * 70)
    print(f"{title}")
    print("=" * 70)


def format_time(seconds: float) -> str:
    """Форматирование времени в HH:MM:SS.mmm"""
    if seconds is None:
        seconds = 0.0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def build_file_tag(denoise_enabled: bool, denoise_strength: float, task: str = "transcribe") -> str:
    """
    Формирует суффикс для имён чанков и результатов вида 'dn0.9_transcribe'
    """
    denoise_value = denoise_strength if denoise_enabled else 0.0
    denoise_str = f"{denoise_value:.2f}".rstrip("0").rstrip(".")
    if denoise_str in ("", "-0"):
        denoise_str = "0"
    return f"dn{denoise_str}_{task}"


# ---------------------------------------------------------------------------
# ffmpeg утилиты
# ---------------------------------------------------------------------------

def check_ffmpeg():
    """Проверка наличия ffmpeg в системе"""
    if shutil.which("ffmpeg") is None:
        print("❌ ffmpeg не найден в системе!")
        print("\nУстановите ffmpeg:")
        print("  Windows: choco install ffmpeg")
        print("  macOS:   brew install ffmpeg")
        print("  Linux:   sudo apt install ffmpeg")
        sys.exit(1)


def _build_atempo_chain(tempo: float) -> str:
    """
    ffmpeg-фильтр atempo для изменения скорости без изменения высоты
    """
    if tempo <= 0:
        raise ValueError("tempo должен быть положительным числом")

    filters = []
    remaining = tempo
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    filters.append(f"atempo={remaining:.6f}")
    return ",".join(filters)


def convert_to_wav_ffmpeg(input_path: str, output_path: str, tempo: float = 1.0) -> str:
    """
    Конвертация любого аудио формата в WAV 16kHz mono через ffmpeg
    """
    print(f"🔄 Конвертация {Path(input_path).suffix} → WAV 16kHz mono...")

    cmd = ["ffmpeg", "-i", input_path]

    if tempo != 1.0:
        atempo_chain = _build_atempo_chain(tempo)
        cmd += ["-filter:a", atempo_chain]
        print(f"   Изменение скорости: tempo={tempo}")

    cmd += [
        "-ar", str(SAMPLE_RATE),  # 16kHz для GigaChat Audio
        "-ac", "1",                # Mono
        "-sample_fmt", "s16",      # 16-bit PCM
        "-y",                      # Overwrite
        output_path,
    ]

    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        print(f"✓ Конвертировано: {output_path}")
        return output_path
    except subprocess.CalledProcessError as e:
        print(f"❌ Ошибка конвертации: {e.stderr.decode()}")
        raise


def load_audio_with_ffmpeg(path: str) -> np.ndarray:
    """Загрузка аудио через librosa для GigaChat Audio"""
    try:
        # GigaChat Audio ожидает numpy array с sample rate 16kHz
        audio, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        return audio
    except Exception as e:
        print(f"❌ Ошибка загрузки аудио: {e}")
        raise


# ---------------------------------------------------------------------------
# Препроцессинг аудио
# ---------------------------------------------------------------------------

class AudioPreprocessor:
    """Препроцессинг аудио: конвертация, шумоподавление, нормализация"""

    def __init__(self, enable_denoise: bool = False, denoise_strength: float = 0.5, tempo: float = 1.0):
        self.enable_denoise = enable_denoise
        self.denoise_strength = denoise_strength
        self.tempo = tempo

    def normalize_volume(self, audio: np.ndarray) -> np.ndarray:
        """Нормализация громкости"""
        audio_float = audio.astype(np.float32)
        max_val = np.abs(audio_float).max()
        if max_val > 0:
            audio_float = audio_float / max_val * 32767 * 0.9
        return audio_float.astype(np.int16)

    def reduce_noise(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Шумоподавление"""
        if not NOISEREDUCE_AVAILABLE:
            print("⚠️  noisereduce не установлен, пропускаем")
            return audio
        print("🔇 Шумоподавление...")
        reduced = nr.reduce_noise(
            y=audio.astype(np.float32),
            sr=sample_rate,
            stationary=True,
            prop_decrease=self.denoise_strength,
        )
        return reduced.astype(np.int16)

    def preprocess(self, input_path: str, output_path: str) -> str:
        """Полная предобработка аудио"""
        print_section("📋 ПРЕПРОЦЕССИНГ АУДИО")

        temp_wav = output_path.replace(".wav", "_temp.wav")
        convert_to_wav_ffmpeg(input_path, temp_wav, tempo=self.tempo)

        sr, audio = wavfile.read(temp_wav)
        print(f"✓ Загружено: {len(audio)/sr:.1f}s, {sr}Hz")

        if self.enable_denoise:
            audio = self.reduce_noise(audio, sr)

        audio = self.normalize_volume(audio)
        print("✓ Громкость нормализована")

        wavfile.write(output_path, sr, audio)

        if os.path.exists(temp_wav):
            os.remove(temp_wav)

        print(f"✓ Сохранено: {output_path}")
        return output_path


# ---------------------------------------------------------------------------
# Чанкирование аудио
# ---------------------------------------------------------------------------

class AudioChunker:
    """Разбивка аудио на чанки по падению амплитуды (25-30 сек)"""

    def __init__(
            self,
            target_duration: int = 30,
            silence_thresh_percentile: int = 20,
            min_silence_len: float = 0.5,
    ):
        self.target_duration = target_duration
        self.silence_thresh_percentile = silence_thresh_percentile
        self.min_silence_len = min_silence_len

    def find_silence_moments(self, audio: np.ndarray, sample_rate: int) -> List[dict]:
        """Находит моменты тишины в аудио"""
        window_size = int(0.1 * sample_rate)
        rms = np.array([
            np.sqrt(np.mean(audio[i:i + window_size].astype(np.float64) ** 2))
            for i in range(0, len(audio) - window_size, window_size // 2)
        ])

        silence_threshold = np.percentile(rms, self.silence_thresh_percentile)
        is_silent = rms < silence_threshold

        silences = []
        in_silence = False
        silence_start = 0
        samples_per_window = window_size // 2
        min_silence_samples = int(self.min_silence_len * sample_rate / samples_per_window)

        for i, silent in enumerate(is_silent):
            if silent and not in_silence:
                silence_start = i
                in_silence = True
            elif not silent and in_silence:
                silence_duration = i - silence_start
                if silence_duration >= min_silence_samples:
                    start_ms = int(silence_start * samples_per_window / sample_rate * 1000)
                    end_ms = int(i * samples_per_window / sample_rate * 1000)
                    silences.append({"start": start_ms, "end": end_ms})
                in_silence = False

        return silences

    def find_split_points(self, silences: List[dict], duration_ms: int) -> List[int]:
        """Находит точки разбиения на чанки"""
        target_ms = self.target_duration * 1000
        min_chunk_ms = int(self.target_duration * 500)   # 50% от target
        max_chunk_ms = int(self.target_duration * 1500)  # 150% от target

        if not silences:
            return list(range(0, duration_ms, target_ms)) + [duration_ms]

        split_points = [0]
        current_pos = 0

        while current_pos < duration_ms:
            target_pos = current_pos + target_ms
            if target_pos >= duration_ms:
                break

            best_split = None
            min_distance = float("inf")
            for silence in silences:
                silence_middle = (silence["start"] + silence["end"]) // 2
                chunk_duration = silence_middle - current_pos
                if min_chunk_ms <= chunk_duration <= max_chunk_ms:
                    if silence["start"] > current_pos:
                        distance = abs(silence_middle - target_pos)
                        if distance < min_distance:
                            min_distance = distance
                            best_split = silence_middle

            if best_split:
                split_points.append(best_split)
                current_pos = best_split
            else:
                split_points.append(target_pos)
                current_pos = target_pos

        split_points.append(duration_ms)
        return split_points

    def create_chunks(self, audio_path: str, chunks_dir: str, file_tag: str = "") -> List[Dict]:
        """
        Создаёт wav-файлы чанков в chunks_dir (создаётся, если не существует)
        и возвращает список {path, offset_ms}. Чанки НЕ удаляются.
        """
        print_section("✂️  РАЗБИВКА НА ЧАНКИ")

        sr, audio = wavfile.read(audio_path)
        duration_ms = int(len(audio) / sr * 1000)

        silences = self.find_silence_moments(audio, sr)
        split_points = self.find_split_points(silences, duration_ms)

        os.makedirs(chunks_dir, exist_ok=True)
        suffix = f"_{file_tag}" if file_tag else ""

        chunks = []
        for i in range(len(split_points) - 1):
            start_ms, end_ms = split_points[i], split_points[i + 1]
            duration_s = (end_ms - start_ms) / 1000
            start_sample = int(start_ms / 1000 * sr)
            end_sample = int(end_ms / 1000 * sr)
            chunk_audio = audio[start_sample:end_sample]

            chunk_path = os.path.join(chunks_dir, f"chunk_{i:04d}{suffix}.wav")
            wavfile.write(chunk_path, sr, chunk_audio)
            chunks.append({"path": chunk_path, "offset_ms": start_ms})
            print(f"  Чанк {i+1}: {duration_s:.1f}с")

        print(f"✓ Создано чанков: {len(chunks)} (сохранены в {chunks_dir})")
        return chunks


# ---------------------------------------------------------------------------
# GigaChat Audio модель
# ---------------------------------------------------------------------------

class GigaChatAudioModel:
    """Обёртка для работы с GigaChat Audio 10B"""

    def __init__(self, device: str = "cpu", dtype_str: str = "float32", hf_token: str = None):
        self.device = device
        self.model = None
        self.processor = None
        self.hf_token = hf_token

        # Определяем dtype
        if dtype_str == "bfloat16" and torch.cuda.is_available():
            self.dtype = torch.bfloat16
        elif dtype_str == "float16":
            self.dtype = torch.float16
        else:
            self.dtype = torch.float32

    def load(self):
        """Загрузка модели и процессора"""
        if self.model is not None:
            return  # Уже загружена

        print_section(f"🤖 ЗАГРУЗКА МОДЕЛИ {MODEL_NAME}")
        print(f"Устройство: {self.device}")
        print(f"Тип данных: {self.dtype}")

        try:
            print("📥 Загрузка процессора...")


            self.processor = AutoProcessor.from_pretrained(
                MODEL_NAME,
                trust_remote_code=True,
                token=self.hf_token,
            )

            print("📥 Загрузка модели (это может занять несколько минут)...")
            device_map = "cuda:0" if self.device == "cuda" else "cpu"
            self.model = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME,
                trust_remote_code=True,
                dtype=self.dtype,
                device_map=device_map,
                token=self.hf_token,
            )
            print("✓ Модель загружена")

        except Exception as e:
            print(f"❌ Ошибка загрузки модели: {e}")
            traceback.print_exc()
            raise

    def transcribe_audio(self, audio_path: str, max_new_tokens: int = 2048) -> str:
        """Транскрибация аудио в текст"""
        messages = [{
            "role": "user",
            "content": [
                {"type": "audio", "path": audio_path},
                {"type": "text", "text": "Пожалуйста, транскрибируй эту аудиозапись в текст. Верни только текст без комментариев."},
            ]
        }]
        return self._generate(messages, max_new_tokens)

    def _generate(self, messages: List[Dict], max_new_tokens: int) -> str:
        """Внутренний метод генерации ответа"""
        try:
            inputs = self.processor.prepare_for_inference(messages, device=self.model.device)

            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,  # Greedy decoding
                )

            answer_ids = output_ids[0, inputs["input_ids"].shape[1]:]
            answer = self.processor.decode(answer_ids, skip_special_tokens=True)
            return answer.strip()

        except Exception as e:
            print(f"❌ Ошибка генерации: {e}")
            traceback.print_exc()
            return ""

    def unload(self):
        """Выгрузка модели из памяти"""
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Транскрибация чанков
# ---------------------------------------------------------------------------

def transcribe_chunks(chunks: List[Dict], model: GigaChatAudioModel,
                      max_new_tokens: int = 2048) -> List[Dict]:
    """
    Транскрибация чанков через GigaChat Audio.
    Возвращает список сегментов с текстом и временными метками.
    """
    print_section("🗣️  ТРАНСКРИБАЦИЯ ЧАНКОВ (GigaChat Audio)")

    all_segments = []

    for i, chunk in enumerate(chunks):
        print(f"  [{i+1}/{len(chunks)}] {Path(chunk['path']).name}")

        try:
            text = model.transcribe_audio(chunk["path"], max_new_tokens)

            if text:
                offset_s = chunk["offset_ms"] / 1000
                # Оцениваем длительность чанка
                sr, audio = wavfile.read(chunk["path"])
                duration_s = len(audio) / sr

                segment = {
                    "start": offset_s,
                    "end": offset_s + duration_s,
                    "text": text,
                }
                all_segments.append(segment)

                preview = text[:80] + "..." if len(text) > 80 else text
                print(f"      '{preview}'")
            else:
                print(f"      (пустой результат)")

        except Exception as e:
            print(f"      ❌ Ошибка: {e}")
            continue

    print(f"✓ Транскрибировано сегментов: {len(all_segments)}")
    return all_segments


# ---------------------------------------------------------------------------
# Диаризация (опционально, через pyannote.audio из whisperx)
# ---------------------------------------------------------------------------

def diarize_full_audio(audio_path: str, segments: List[Dict], device: str,
                       hf_token: str, num_speakers=None, min_speakers=None,
                       max_speakers=None) -> List[Dict]:
    """Диаризация на всей записи через pyannote.audio"""
    if not WHISPERX_AVAILABLE:
        print("⚠️  whisperx не установлен, диаризация недоступна")
        return segments

    print_section("🎙️  ДИАРИЗАЦИЯ (pyannote.audio)")

    try:
        diarize_model = whisperx.diarize.DiarizationPipeline(token=hf_token, device=device)
        audio = load_audio_with_ffmpeg(audio_path)
        diarize_segments = diarize_model(
            audio, num_speakers=num_speakers,
            min_speakers=min_speakers, max_speakers=max_speakers,
        )

        result = whisperx.assign_word_speakers(diarize_segments, {"segments": segments})
        speakers = {seg.get("speaker", "UNKNOWN") for seg in result["segments"]}
        print(f"✓ Найдено спикеров: {len(speakers)}")

        return result["segments"]

    except Exception as e:
        print(f"❌ Ошибка диаризации: {e}")
        traceback.print_exc()
        return segments


# ---------------------------------------------------------------------------
# Сохранение результатов
# ---------------------------------------------------------------------------

def save_txt(segments: List[Dict], output_path: str):
    """Сохранение в текстовый файл"""
    with open(output_path, "w", encoding="utf-8") as f:
        current_speaker = None
        for seg in segments:
            speaker = seg.get("speaker", "SPEAKER_00")
            if speaker != current_speaker:
                f.write(f"\n[{speaker}]\n")
                current_speaker = speaker
            f.write(f"{format_time(seg.get('start'))} | {seg['text'].strip()}\n")
    print(f"✓ Текст: {output_path}")


def save_json(segments: List[Dict], output_path: str):
    """Сохранение в JSON"""
    out = []
    for seg in segments:
        item = {
            "start": seg.get("start"),
            "end": seg.get("end"),
            "speaker": seg.get("speaker", "SPEAKER_00"),
            "text": seg["text"].strip(),
        }
        out.append(item)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"✓ JSON: {output_path}")


def print_preview(segments: List[Dict], max_lines: int = 15):
    """Вывод превью результата"""
    print_section("📄 ПРЕВЬЮ")
    current_speaker = None
    count = 0
    for seg in segments:
        speaker = seg.get("speaker", "SPEAKER_00")
        if speaker != current_speaker:
            print(f"\n[{speaker}]")
            current_speaker = speaker
        print(f"{format_time(seg.get('start'))} | {seg['text'].strip()}")
        count += 1
        if count >= max_lines:
            print("\n... (см. полный вывод в файлах)")
            return


def rescale_segment_times(segments: List[Dict], factor: float) -> List[Dict]:
    """
    Пересчитывает тайм-коды сегментов на множитель factor (если tempo != 1.0)
    """
    if factor == 1.0:
        return segments
    for seg in segments:
        if seg.get("start") is not None:
            seg["start"] *= factor
        if seg.get("end") is not None:
            seg["end"] *= factor
    return segments


# ---------------------------------------------------------------------------
# Обработка одного аудиофайла
# ---------------------------------------------------------------------------

def process_single_audio(
        audio_path: str,
        output_dir: str,
        model: GigaChatAudioModel,
        chunk_duration: int,
        denoise: bool,
        denoise_strength: float,
        hf_token: str,
        diarize: bool = True,
        num_speakers: int = None,
        min_speakers: int = None,
        max_speakers: int = None,
        tempo: float = 1.0,
        max_new_tokens: int = 2048,
        overwrite: bool = False,
) -> Tuple[Optional[List[Dict]], Optional[Dict[str, str]]]:
    """
    Полная обработка одного аудиофайла: препроцессинг -> чанкинг ->
    транскрибация -> (опционально) диаризация -> сохранение.
    """
    base_name = Path(audio_path).stem
    file_tag = build_file_tag(denoise, denoise_strength, "transcribe")

    chunks_dir = os.path.join(output_dir, "chunks", f"{base_name}_{file_tag}")
    results_dir = os.path.join(output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    txt_path = os.path.join(results_dir, f"{base_name}_{file_tag}_transcription.txt")
    json_path = os.path.join(results_dir, f"{base_name}_{file_tag}_transcription.json")
    paths = {
        "chunks_dir": chunks_dir,
        "txt_path": txt_path,
        "json_path": json_path,
    }

    # Проверка существующих результатов
    already_done = os.path.exists(txt_path) and os.path.exists(json_path)
    if already_done and not overwrite:
        print(f"⏭️  Пропускаю {base_name} [{file_tag}] - результат уже есть")
        print("   (чтобы пересчитать, запустите с --overwrite)")
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                segments = json.load(f)
            return segments, paths
        except Exception as e:
            print(f"⚠️  Не удалось прочитать результат ({e}) - обработаю заново")

    try:
        print(f"\n📋 Обработка: {base_name} [{file_tag}]")

        # Препроцессинг во временную папку
        with tempfile.TemporaryDirectory(prefix=f"gigachat_{base_name}_") as tmp_dir:
            preprocessor = AudioPreprocessor(denoise, denoise_strength, tempo=tempo)
            preprocessed_path = os.path.join(tmp_dir, f"{base_name}_preprocessed.wav")
            preprocessed_path = preprocessor.preprocess(audio_path, preprocessed_path)

            # Чанкинг - результат остаётся в chunks_dir навсегда
            chunker = AudioChunker(target_duration=chunk_duration)
            chunks = chunker.create_chunks(preprocessed_path, chunks_dir, file_tag=file_tag)

            # Транскрибация
            segments = transcribe_chunks(chunks, model, max_new_tokens)

            # Диаризация - использует препроцессированный файл
            if diarize and WHISPERX_AVAILABLE:
                segments = diarize_full_audio(
                    preprocessed_path, segments, model.device, hf_token,
                    num_speakers, min_speakers, max_speakers,
                )

        # Пересчёт временных меток если использовался tempo
        if tempo != 1.0:
            segments = rescale_segment_times(segments, tempo)

        # Сохранение результатов
        save_txt(segments, txt_path)
        save_json(segments, json_path)

        print(f"✓ Чанки:      {chunks_dir}")
        print(f"✓ Результаты: {txt_path}")

        return segments, paths

    except Exception as e:
        print(f"❌ Ошибка обработки {base_name}: {e}")
        traceback.print_exc()
        return None, None


# ---------------------------------------------------------------------------
# Режим "один файл"
# ---------------------------------------------------------------------------

def run_single(args, input_path: Path, model: GigaChatAudioModel) -> int:
    print_section("🎧 ОБРАБОТКА ОДНОГО ФАЙЛА")

    segments, paths = process_single_audio(
        str(input_path), args.output_dir, model, args.chunk_duration,
        args.denoise, args.denoise_strength, args.hf_token,
        diarize=not args.no_diarize,
        num_speakers=args.num_speakers, min_speakers=args.min_speakers,
        max_speakers=args.max_speakers, tempo=args.tempo,
        max_new_tokens=args.max_new_tokens, overwrite=args.overwrite,
    )

    if segments is None:
        return 1

    print_preview(segments)

    print("\n✅ ГОТОВО")
    print(f"  Чанки:        {paths['chunks_dir']}")
    print(f"  Транскрипт:   {paths['txt_path']}")
    print(f"                {paths['json_path']}")
    return 0


# ---------------------------------------------------------------------------
# Режим "папка" (пакетная обработка)
# ---------------------------------------------------------------------------

def run_batch(args, input_dir: Path, model: GigaChatAudioModel) -> int:
    audio_files = []
    for ext in args.extensions:
        audio_files.extend(sorted(input_dir.glob(f"*{ext}")))

    if not audio_files:
        print(f"❌ Не найдено аудиофайлов в {input_dir}")
        return 1

    file_tag = build_file_tag(args.denoise, args.denoise_strength, "transcribe")

    print_section("🎵 ПАКЕТНАЯ ОБРАБОТКА АУДИО")
    print(f"Найдено файлов: {len(audio_files)}")
    print(f"Модель: GigaChat Audio 10B")
    print(f"Устройство: {args.device}")
    print(f"Тег файлов: {file_tag}")

    results_summary = []

    for i, audio_path in enumerate(audio_files, 1):
        print("\n" + "=" * 70)
        print(f"📁 Файл {i}/{len(audio_files)}: {audio_path.name}")
        print("=" * 70)

        segments, paths = process_single_audio(
            str(audio_path), args.output_dir, model, args.chunk_duration,
            args.denoise, args.denoise_strength, args.hf_token,
            diarize=not args.no_diarize,
            num_speakers=args.num_speakers, min_speakers=args.min_speakers,
            max_speakers=args.max_speakers, tempo=args.tempo,
            max_new_tokens=args.max_new_tokens, overwrite=args.overwrite,
        )

        if segments is None:
            results_summary.append({"file_name": audio_path.name, "status": "error"})
        else:
            results_summary.append({"file_name": audio_path.name, "status": "success"})

    print_section("📈 ИТОГОВАЯ СТАТИСТИКА")
    print(f"Обработано файлов: {len(audio_files)}")
    print(f"Успешно: {sum(1 for r in results_summary if r['status'] == 'success')}")
    print(f"Ошибки: {sum(1 for r in results_summary if r['status'] == 'error')}")

    print(f"\n✓ Чанки сохранены в:    {os.path.join(args.output_dir, 'chunks')}")
    print(f"✓ Результаты сохранены в: {os.path.join(args.output_dir, 'results')}")
    print("\n✅ ГОТОВО")
    return 0


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Пайплайн транскрибации аудио с использованием GigaChat Audio 10B",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("input", help="Аудиофайл ИЛИ папка с аудиофайлами")
    parser.add_argument("--output-dir", default="data/output/gigachat",
                        help="Директория для результатов (по умолчанию: data/output/gigachat)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                        help="Устройство для модели (по умолчанию: cpu)")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"],
                        help="Тип данных модели (bfloat16 рекомендуется для GPU)")
    parser.add_argument("--chunk-duration", type=int, default=10,
                        help="Длительность чанка в секундах (по умолчанию: 30)")
    parser.add_argument("--denoise", action="store_true",
                        help="Включить шумоподавление")
    parser.add_argument("--denoise-strength", type=float, default=0.5,
                        help="Сила шумоподавления (0.0-1.0)")
    parser.add_argument("--tempo", type=float, default=1.0,
                        help="Изменение скорости речи (1.0 = без изменений)")
    parser.add_argument("--max-new-tokens", type=int, default=2048,
                        help="Максимальное количество токенов для генерации")
    parser.add_argument("--no-diarize", action="store_true",
                        help="Отключить диаризацию")
    parser.add_argument("--num-speakers", type=int, default=None,
                        help="Точное количество спикеров (для диаризации)")
    parser.add_argument("--min-speakers", type=int, default=None,
                        help="Минимальное количество спикеров")
    parser.add_argument("--max-speakers", type=int, default=None,
                        help="Максимальное количество спикеров")
    parser.add_argument("--overwrite", action="store_true",
                        help="Пересчитать заново существующие результаты")
    parser.add_argument("--hf-token", default=DEFAULT_HF_TOKEN,
                        help="HuggingFace токен")
    parser.add_argument("--extensions", nargs="+", default=[".mp3", ".wav", ".m4a", ".flac"],
                        help="(только для папки) расширения аудиофайлов")

    args = parser.parse_args()

    # Проверки
    check_ffmpeg()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ Путь не найден: {input_path}")
        return 1

    if not args.no_diarize and not WHISPERX_AVAILABLE:
        print("⚠️  whisperx не установлен - диаризация будет отключена")
        print("   Установите: pip install whisperx")
        args.no_diarize = True

    os.makedirs(args.output_dir, exist_ok=True)

    # Инициализация модели
    model = GigaChatAudioModel(
        device=args.device,
        dtype_str=args.dtype,
        hf_token=args.hf_token,
    )

    try:
        model.load()

        # Запуск обработки
        if input_path.is_dir():
            return run_batch(args, input_path, model)
        else:
            return run_single(args, input_path, model)

    finally:
        model.unload()


if __name__ == "__main__":
    sys.exit(main())
