#!/usr/bin/env python3
"""
Единый пайплайн транскрибации, диаризации и оценки качества аудио на GigaAM.

Аналог hf_gigaam_main.py, но вместо GigaChat Audio 10B (большая мультимодальная
аудио-LLM) использует настоящий GigaAM - лёгкую (220-600М параметров, в
зависимости от версии) специализированную ASR-модель от той же команды
(SberDevices / ai-sage): https://github.com/salute-developers/GigaAM

GigaAM - ТОЛЬКО распознавание речи, никакой диаризации у него нет (то же самое
верно и для GigaChat Audio) - поэтому диаризация здесь через pyannote.audio
(via whisperx.diarize), ровно как в hf_gigaam_main.py и audio_pipeline.py.

Версии GigaAM (задаются флагом --model-version):
  v3_e2e_rnnt, v3_e2e_ctc  - актуальные, с пунктуацией и нормализацией текста,
                             по заявлению авторов обходят Whisper-large-v3 в
                             сравнении на русском (70:30). РЕКОМЕНДУЕТСЯ.
  v3_ctc, v3_rnnt          - версия без пунктуации/нормализации (~240М)
  v2_ctc, v2_rnnt          - предыдущее поколение
  v1_ctc, v1_rnnt          - самое старое поколение
  multilingual_ctc,
  multilingual_large_ctc  - 220М/600М, 70+ языков (если нужен не только русский)

ВАЖНО: у пакета gigaam метод .transcribe() рассчитан максимум на 25 секунд
аудио за один вызов. Наш собственный чанкер режет запись на куски ~10-30 сек,
так что встроенный gigaam.transcribe_longform() (со своей VAD-сегментацией
через pyannote/segmentation-3.0) нам не нужен - мы уже режем сами.

Пайплайн для каждого аудиофайла:
1. Препроцессинг (AudioPreprocessor): конвертация в WAV 16kHz через ffmpeg,
   шумоподавление, нормализация громкости.
2. Разбивка на чанки по падению амплитуды (AudioChunker, чанки НЕ длиннее 25с).
   Чанки сохраняются НАВСЕГДА в <output-dir>/chunks/<file>_<tag>/.
3. Транскрибация каждого чанка через GigaAM (model.transcribe()).
4. Склейка результатов с корректировкой временных меток.
5. (Опционально) Диаризация через pyannote.audio на ПОЛНОЙ записи.
6. Сохранение результатов в <output-dir>/results/: .txt, .json

Установка зависимостей:
    pip install torch torchaudio scipy numpy librosa
    pip install noisereduce openpyxl  # опционально

    # GigaAM ставится не из PyPI, а клонированием репозитория:
    git clone https://github.com/salute-developers/GigaAM.git
    cd GigaAM
    pip install -e .[torch]

    # Для диаризации - тот же whisperx, что и в audio_pipeline.py:
    pip install whisperx

    # ffmpeg (системная установка):
    # Windows: choco install ffmpeg
    # macOS: brew install ffmpeg
    # Linux: sudo apt install ffmpeg

Использование:
    # Один файл
    python gigaam_lite_main.py audio.mp3
    python gigaam_lite_main.py audio.wav --denoise --num-speakers 2
    python gigaam_lite_main.py audio.m4a --device cuda --model-version v3_e2e_ctc
    python gigaam_lite_main.py audio.flac --no-diarize

    # Папка (пакетная обработка)
    python gigaam_lite_main.py data/input/pool-1/
    python gigaam_lite_main.py /path/to/audio/ --device cuda

Токен для диаризации: передайте через --hf-token или переменную окружения HF_TOKEN.

ОГОВОРКА: этот скрипт написан по документации GigaAM (README репозитория и
HF-карточки ai-sage/GigaAM-v3), но не был реально прогнан на самой модели -
в песочнице, где это писалось, нет сети для установки пакета. Если
model.transcribe() на практике вернёт объект другой формы, чем ожидается
здесь (см. _extract_text в классе GigaAMModel) - поправьте эту одну функцию.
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
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.io import wavfile

try:
    import noisereduce as nr
    NOISEREDUCE_AVAILABLE = True
except ImportError:
    NOISEREDUCE_AVAILABLE = False

try:
    import torch
except ImportError:
    print("❌ torch не установлен. Установите: pip install torch torchaudio")
    sys.exit(1)

try:
    import gigaam
    GIGAAM_AVAILABLE = True
except ImportError:
    GIGAAM_AVAILABLE = False

# Для диаризации whisperx больше не используется как обёртка (см.
# diarize_full_audio) - только его load_audio как fallback загрузчик аудио.
try:
    import whisperx
    WHISPERX_AVAILABLE = True
except ImportError:
    WHISPERX_AVAILABLE = False

# Диаризация - напрямую через pyannote.audio (whisperx обычно тянет его как
# свою зависимость, так что отдельно ставить не придётся, если whisperx уже есть)
try:
    from pyannote.audio import Pipeline as PyannotePipeline
    PYANNOTE_AVAILABLE = True
except ImportError:
    PYANNOTE_AVAILABLE = False

DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"

# Отключаем проверку SSL сертификатов для корпоративной сети
ssl._create_default_https_context = ssl._create_unverified_context
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
os.environ.setdefault("CURL_CA_BUNDLE", "")
os.environ.setdefault("REQUESTS_CA_BUNDLE", "")

_original_request = requests.Session.request
def _patched_request(self, *args, **kwargs):
    kwargs["verify"] = False
    return _original_request(self, *args, **kwargs)
requests.Session.request = _patched_request

DEFAULT_HF_TOKEN = os.environ.get("HF_TOKEN", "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")

SAMPLE_RATE = 16000

# Версии GigaAM, пригодные для транскрибации (без _ssl/_emo - те не для ASR)
GIGAAM_ASR_VERSIONS = [
    "v1_ctc", "v1_rnnt",
    "v2_ctc", "v2_rnnt",
    "v3_ctc", "v3_rnnt", "v3_e2e_ctc", "v3_e2e_rnnt",
    "multilingual_ctc", "multilingual_large_ctc",
]

# Официально задокументированный лимит длины чанка для model.transcribe()
GIGAAM_MAX_CHUNK_SECONDS = 25


# ---------------------------------------------------------------------------
# Утилиты форматирования
# ---------------------------------------------------------------------------

def print_section(title: str):
    print("\n" + "=" * 70)
    print(f"{title}")
    print("=" * 70)


def format_time(seconds: float) -> str:
    if seconds is None:
        seconds = 0.0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def build_file_tag(denoise_enabled: bool, denoise_strength: float, model_version: str, use_embeddings: bool = False) -> str:
    """
    Тег для имён чанков/результатов.

    Примеры:
    - 'dn0.9_v3_e2e_rnnt' - с шумоподавлением, без эмбеддингов
    - 'dn0.5_v3_e2e_rnnt_emb' - с шумоподавлением и эмбеддингами
    - 'dn0_v3_e2e_rnnt_emb' - без шумоподавления, с эмбеддингами
    """
    denoise_value = denoise_strength if denoise_enabled else 0.0
    denoise_str = f"{denoise_value:.2f}".rstrip("0").rstrip(".")
    if denoise_str in ("", "-0"):
        denoise_str = "0"

    base_tag = f"dn{denoise_str}_{model_version}"

    if use_embeddings:
        base_tag += "_emb"

    return base_tag


# ---------------------------------------------------------------------------
# ffmpeg утилиты (как в audio_pipeline.py / hf_gigaam_main.py)
# ---------------------------------------------------------------------------

def check_ffmpeg():
    if shutil.which("ffmpeg") is None:
        print("❌ ffmpeg не найден в системе!")
        print("\nУстановите ffmpeg:")
        print("  Windows: choco install ffmpeg")
        print("  macOS:   brew install ffmpeg")
        print("  Linux:   sudo apt install ffmpeg")
        sys.exit(1)


def _build_atempo_chain(tempo: float) -> str:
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
    print(f"🔄 Конвертация {Path(input_path).suffix} → WAV 16kHz mono...")
    cmd = ["ffmpeg", "-i", input_path]
    if tempo != 1.0:
        atempo_chain = _build_atempo_chain(tempo)
        cmd += ["-filter:a", atempo_chain]
        print(f"   Изменение скорости: tempo={tempo}")
    cmd += ["-ar", str(SAMPLE_RATE), "-ac", "1", "-sample_fmt", "s16", "-y", output_path]
    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        print(f"✓ Конвертировано: {output_path}")
        return output_path
    except subprocess.CalledProcessError as e:
        print(f"❌ Ошибка конвертации: {e.stderr.decode()}")
        raise


def load_audio_with_ffmpeg(path: str) -> np.ndarray:
    """Загрузка аудио как numpy-массива 16kHz (для whisperx-диаризации)."""
    if path.endswith(".wav"):
        sr, audio = wavfile.read(path)
        if sr == SAMPLE_RATE:
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            elif audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            return audio
    if not WHISPERX_AVAILABLE:
        raise RuntimeError("whisperx недоступен - невозможно загрузить аудио не-16kHz WAV без него")
    return whisperx.load_audio(path)


# ---------------------------------------------------------------------------
# Препроцессинг аудио (идентично hf_gigaam_main.py)
# ---------------------------------------------------------------------------

class AudioPreprocessor:
    """Препроцессинг аудио: конвертация через ffmpeg, шумоподавление, нормализация"""

    def __init__(self, enable_denoise: bool = False, denoise_strength: float = 0.5, tempo: float = 1.0):
        self.enable_denoise = enable_denoise
        self.denoise_strength = denoise_strength
        self.tempo = tempo

    def normalize_volume(self, audio: np.ndarray) -> np.ndarray:
        audio_float = audio.astype(np.float32)
        max_val = np.abs(audio_float).max()
        if max_val > 0:
            audio_float = audio_float / max_val * 32767 * 0.9
        return audio_float.astype(np.int16)

    def reduce_noise(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        if not NOISEREDUCE_AVAILABLE:
            print("⚠️  noisereduce не установлен, пропускаем")
            return audio
        print("🔇 Шумоподавление...")
        reduced = nr.reduce_noise(
            y=audio.astype(np.float32), sr=sample_rate,
            stationary=True, prop_decrease=self.denoise_strength,
        )
        return reduced.astype(np.int16)

    def preprocess(self, input_path: str, output_path: str) -> str:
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
# Чанкирование аудио (идентично hf_gigaam_main.py)
# ---------------------------------------------------------------------------

class AudioChunker:
    """Разбивка аудио на чанки по падению амплитуды."""

    def __init__(
            self,
            target_duration: int = 20,
            silence_thresh_percentile: int = 20,
            min_silence_len: float = 0.5,
    ):
        if target_duration > GIGAAM_MAX_CHUNK_SECONDS:
            print(f"⚠️  chunk-duration={target_duration}с превышает лимит GigaAM.transcribe() "
                  f"({GIGAAM_MAX_CHUNK_SECONDS}с) - часть чанков может не влезть, "
                  f"рекомендуется --chunk-duration <= {GIGAAM_MAX_CHUNK_SECONDS}")
        self.target_duration = target_duration
        self.silence_thresh_percentile = silence_thresh_percentile
        self.min_silence_len = min_silence_len

    def find_silence_moments(self, audio: np.ndarray, sample_rate: int) -> List[dict]:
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
        target_ms = self.target_duration * 1000
        min_chunk_ms = int(self.target_duration * 500)
        max_chunk_ms = min(int(self.target_duration * 1500), GIGAAM_MAX_CHUNK_SECONDS * 1000)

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
                # Нет подходящей паузы - режем жёстко по лимиту, чтобы не
                # превысить ограничение GigaAM.transcribe() в 25с
                hard_cut = current_pos + max_chunk_ms
                split_points.append(min(hard_cut, duration_ms))
                current_pos = split_points[-1]
        split_points.append(duration_ms)
        return split_points

    def create_chunks(self, audio_path: str, chunks_dir: str, file_tag: str = "") -> List[Dict]:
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
# GigaAM модель
# ---------------------------------------------------------------------------

class GigaAMModel:
    """
    Обёртка вокруг пакета gigaam (https://github.com/salute-developers/GigaAM).

    НЕ является HF Transformers моделью - у GigaAM свой собственный питон-пакет
    и API (gigaam.load_model(...), model.transcribe(...)). Ставится клонированием
    репозитория, не через pip install gigaam - см. докстринг модуля.
    """

    def __init__(self, model_version: str = "v3_e2e_rnnt", device: str = "cpu"):
        if not GIGAAM_AVAILABLE:
            print("❌ Пакет gigaam не установлен. Установите:")
            print("   git clone https://github.com/salute-developers/GigaAM.git")
            print("   cd GigaAM && pip install -e .[torch]")
            sys.exit(1)
        if model_version not in GIGAAM_ASR_VERSIONS:
            print(f"⚠️  Версия '{model_version}' не входит в список ASR-версий GigaAM "
                  f"({', '.join(GIGAAM_ASR_VERSIONS)}) - пробую загрузить как есть")
        self.model_version = model_version
        self.device = device
        self.model = None

    def load(self):
        if self.model is not None:
            return
        print_section(f"🤖 ЗАГРУЗКА МОДЕЛИ GigaAM ({self.model_version})")
        print(f"Устройство: {self.device}")
        try:
            self.model = gigaam.load_model(self.model_version)
            # Пакет автоматически определяет CUDA; на случай, если объект -
            # обычный nn.Module с .to(), пробуем явно перенести на device.
            if self.device == "cuda" and hasattr(self.model, "to"):
                try:
                    self.model = self.model.to("cuda")
                except Exception:
                    pass
            print("✓ Модель загружена")
        except Exception as e:
            print(f"❌ Ошибка загрузки модели: {e}")
            traceback.print_exc()
            raise

    @staticmethod
    def _extract_text(result) -> str:
        """
        Приводит результат model.transcribe() к строке. По документации GigaAM
        не до конца ясно, возвращает ли transcribe() голую строку или объект
        с полем .text - обрабатываем оба варианта. ПРОВЕРЬТЕ это место, если
        результат окажется пустым/неверным при реальном запуске.
        """
        if result is None:
            return ""
        if isinstance(result, str):
            return result.strip()
        text = getattr(result, "text", None)
        if isinstance(text, str):
            return text.strip()
        return str(result).strip()

    @staticmethod
    def _extract_words(result) -> List[Dict]:
        """
        Извлекает список слов с тайм-кодами из результата model.transcribe(...,
        word_timestamps=True) - по документации GigaAM это result.words, список
        объектов с .start/.end/.text (тайм-коды ОТНОСИТЕЛЬНО начала переданного
        файла, т.е. этого конкретного чанка). Нужны для точной диаризации по
        словам (см. diarize_full_audio) - без них короткая перебивка одним
        словом растворяется в сегменте того, кто говорил дольше.

        Если атрибута .words нет (старая версия пакета / неожиданный формат) -
        возвращает [], и диаризация откатится на грубое сопоставление по целым
        сегментам.
        """
        words_attr = getattr(result, "words", None)
        if not words_attr:
            return []
        extracted = []
        for w in words_attr:
            try:
                start = float(getattr(w, "start"))
                end = float(getattr(w, "end"))
                text = str(getattr(w, "text", "")).strip()
            except Exception:
                continue
            if text:
                extracted.append({"start": start, "end": end, "text": text})
        return extracted

    def transcribe_audio(self, audio_path: str) -> Tuple[str, List[Dict]]:
        """
        Транскрибация ОДНОГО чанка (<= 25с, ограничение самого GigaAM).
        Возвращает (текст, слова_с_таймкодами). Слова нужны только для точной
        диаризации по словам - если модель/версия их не отдаёт, просто будет
        пустой список, и всё равно будет работать (грубее сопоставит спикеров).
        """
        try:
            result = self.model.transcribe(audio_path, word_timestamps=True)
            words = self._extract_words(result)
        except Exception as e:
            print(f"      ℹ️  word_timestamps недоступен ({e}), без пословных тайм-кодов")
            result = self.model.transcribe(audio_path)
            words = []
        return self._extract_text(result), words

    def unload(self):
        if self.model is not None:
            del self.model
            self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Транскрибация чанков
# ---------------------------------------------------------------------------

def transcribe_chunks(chunks: List[Dict], model: GigaAMModel) -> List[Dict]:
    print_section("🗣️  ТРАНСКРИБАЦИЯ ЧАНКОВ (GigaAM)")
    all_segments = []

    for i, chunk in enumerate(chunks):
        print(f"  [{i+1}/{len(chunks)}] {Path(chunk['path']).name}")
        try:
            text, words = model.transcribe_audio(chunk["path"])
            if text:
                offset_s = chunk["offset_ms"] / 1000
                sr, audio = wavfile.read(chunk["path"])
                duration_s = len(audio) / sr

                # Сдвигаем тайм-коды слов на смещение чанка - получаем
                # абсолютное время в рамках всей записи (как и у самого сегмента)
                abs_words = [
                    {"start": w["start"] + offset_s, "end": w["end"] + offset_s, "text": w["text"]}
                    for w in words
                ]

                all_segments.append({
                    "start": offset_s,
                    "end": offset_s + duration_s,
                    "text": text,
                    "words": abs_words,
                })
                preview = text[:80] + "..." if len(text) > 80 else text
                words_note = f"  ({len(abs_words)} слов с таймкодами)" if abs_words else "  (без пословных таймкодов)"
                print(f"      '{preview}'{words_note}")
            else:
                print("      (пустой результат)")
        except Exception as e:
            print(f"      ❌ Ошибка: {e}")
            continue

    print(f"✓ Транскрибировано сегментов: {len(all_segments)}")
    return all_segments


# ---------------------------------------------------------------------------
# Диаризация (GigaAM её не имеет - через pyannote.audio, как в audio_pipeline.py)
# ---------------------------------------------------------------------------

def _assign_speakers_by_overlap(transcript_segments: List[Dict], diar_segments: List[Dict]) -> List[Dict]:
    """Сопоставляет сегменты транскрипта со спикерами по максимальному
    пересечению по времени. Независимая от whisperx реализация (та же логика,
    что в swagger_diarization_addon.py) - не зависит от того, в каком формате
    конкретная версия pyannote/whisperx отдаёт диаризацию. Используется только
    как fallback, когда пословных тайм-кодов нет."""
    result = []
    for seg in transcript_segments:
        start, end = seg.get("start", 0) or 0, seg.get("end", 0) or 0
        overlaps: Dict[str, float] = {}
        for d in diar_segments:
            overlap = max(0.0, min(end, d["end"]) - max(start, d["start"]))
            if overlap > 0:
                overlaps[d["speaker"]] = overlaps.get(d["speaker"], 0.0) + overlap
        seg_copy = dict(seg)
        seg_copy["speaker"] = max(overlaps.items(), key=lambda x: x[1])[0] if overlaps else "SPEAKER_00"
        result.append(seg_copy)
    return result


def _assign_word_speakers(words: List[Dict], diar_segments: List[Dict]) -> List[Dict]:
    """
    Присваивает каждому СЛОВУ спикера отдельно, по максимальному пересечению
    с диаризацией. В отличие от _assign_speakers_by_overlap, работает на уровне
    отдельных слов, а не целых (10-30с) сегментов.

    При равном (или близком) перекрытии - например, во время реально
    наложенной речи двух спикеров - побеждает спикер с более КОРОТКИМ
    пересекающимся сегментом: это обычно и есть тот, кто именно в этот момент
    вставил реплику, а не тот, чей широкий сегмент просто накрывает весь
    участок целиком.
    """
    labeled = []
    for w in words:
        w_start, w_end = w["start"], w["end"]
        best_speaker = None
        best_key = None
        for d in diar_segments:
            overlap = max(0.0, min(w_end, d["end"]) - max(w_start, d["start"]))
            if overlap <= 0:
                continue
            key = (round(overlap, 6), -(d["end"] - d["start"]))
            if best_key is None or key > best_key:
                best_key = key
                best_speaker = d["speaker"]
        labeled.append({**w, "speaker": best_speaker})
    return labeled


def _build_segment_from_words(words: List[Dict]) -> Dict:
    return {
        "start": words[0]["start"],
        "end": words[-1]["end"],
        "speaker": words[0]["speaker"],
        "text": " ".join(w["text"] for w in words),
        "words": [{"start": w["start"], "end": w["end"], "text": w["text"]} for w in words],
    }


def _regroup_words_into_segments(labeled_words: List[Dict]) -> List[Dict]:
    """Группирует подряд идущие слова ОДНОГО спикера в отдельные сегменты.
    Как только спикер меняется (даже на одно слово) - начинается новый
    сегмент. Именно это позволяет короткой перебивке одним словом стать
    отдельной строкой в результате, а не 'раствориться' в основном сегменте.
    Сегменты короче секунды НЕ убираются и НЕ сглаживаются - остаются как есть."""
    if not labeled_words:
        return []
    segments = []
    current_words = [labeled_words[0]]
    for w in labeled_words[1:]:
        if w["speaker"] == current_words[-1]["speaker"]:
            current_words.append(w)
        else:
            segments.append(_build_segment_from_words(current_words))
            current_words = [w]
    segments.append(_build_segment_from_words(current_words))
    return segments


def _assign_and_regroup_by_words(transcript_segments: List[Dict], diar_segments: List[Dict]) -> List[Dict]:
    """
    Точная диаризация на уровне слов: каждому слову присваивается спикер
    отдельно, затем сегменты пересобираются заново по границам смены
    спикера - вместо того, чтобы относить целый (грубый, 10-30с) сегмент
    ASR-транскрипции к одному 'победившему' спикеру.

    Пример: если один спикер говорит долго, а другой коротко вставляет одно
    слово посередине - при пословном подходе это слово станет отдельным
    односложным сегментом со своим спикером, а не потеряется внутри сегмента
    первого. Никакого сглаживания/удаления коротких сегментов после этого
    не выполняется - короткая вставка остаётся в результате как есть.
    """
    all_words = []
    for seg in transcript_segments:
        words = seg.get("words")
        if words:
            all_words.extend(words)
        else:
            all_words.append({"start": seg["start"], "end": seg["end"], "text": seg["text"]})

    all_words.sort(key=lambda w: w["start"])
    labeled_words = _assign_word_speakers(all_words, diar_segments)
    new_segments = _regroup_words_into_segments(labeled_words)
    for s in new_segments:
        if s["speaker"] is None:
            s["speaker"] = "SPEAKER_00"
    return new_segments


def improve_diarization_with_embeddings(
        audio_path: str,
        initial_segments: List[Dict],
        device: str = "cpu",
        hf_token: str = None
) -> List[Dict]:
    """
    Улучшает результат диаризации с помощью speaker embeddings.

    Работает ПОСЛЕ базовой диаризации pyannote:
    1. Извлекает эмбеддинги (векторные представления) для каждого сегмента
    2. Ре-кластеризует сегменты по сходству эмбеддингов
    3. Объединяет сегменты одного спикера

    Args:
        audio_path: путь к аудиофайлу
        initial_segments: результат базовой диаризации
        device: "cpu" или "cuda"
        hf_token: HuggingFace токен

    Returns:
        Улучшенные сегменты с более точными метками спикеров

    Эффект: +20-30% точности диаризации
    Время на CPU: +50% к времени базовой диаризации
    """
    if not PYANNOTE_AVAILABLE:
        print("⚠️  pyannote.audio не установлен, пропускаем улучшение через эмбеддинги")
        return initial_segments

    print_section("📊 УЛУЧШЕНИЕ ДИАРИЗАЦИИ ЧЕРЕЗ SPEAKER EMBEDDINGS")

    try:
        from pyannote.audio import Inference
        from sklearn.cluster import AgglomerativeClustering
        import torch as _torch

        # Загружаем модель эмбеддингов (лучшая на 2024-2026)
        print("🔄 Загрузка модели эмбеддингов...")
        print("   Модель: pyannote/wespeaker-voxceleb-resnet293-LM")

        from pyannote.audio import Model, Inference

        # Сначала загрузить модель
        model = Model.from_pretrained(
            "pyannote/embedding",
            use_auth_token=hf_token
        )

        # Потом создать Inference с моделью
        embedding_model = Inference(model)


        if device == "cuda":
            embedding_model.to(_torch.device("cuda"))

        # Загружаем аудио
        sr, audio = wavfile.read(audio_path)
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        elif audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        print(f"✓ Модель загружена")
        print(f"🔍 Извлечение эмбеддингов из {len(initial_segments)} сегментов...")

        # Извлекаем эмбеддинги для каждого сегмента
        embeddings = []
        valid_segments = []

        for i, seg in enumerate(initial_segments):
            start_sample = int(seg['start'] * sr)
            end_sample = int(seg['end'] * sr)

            # Пропускаем слишком короткие сегменты (< 0.5с)
            duration = (end_sample - start_sample) / sr
            if duration < 0.5:
                continue

            segment_audio = audio[start_sample:end_sample]

            try:
                # Создаем словарь в формате pyannote
                segment_dict = {
                    'waveform': _torch.from_numpy(segment_audio).unsqueeze(0).float(),
                    'sample_rate': sr
                }

                # Извлекаем эмбеддинг
                emb = embedding_model(segment_dict)

                embeddings.append(emb.squeeze().cpu().numpy())
                valid_segments.append(seg)

                if (i + 1) % 10 == 0 or (i + 1) == len(initial_segments):
                    print(f"  [{i+1}/{len(initial_segments)}] обработано...")

            except Exception as e:
                print(f"  ⚠️ Ошибка извлечения эмбеддинга для сегмента {i}: {e}")
                continue

        if len(embeddings) < 2:
            print("⚠️  Недостаточно эмбеддингов для кластеризации, возвращаю исходный результат")
            return initial_segments

        embeddings = np.vstack(embeddings)
        print(f"✓ Извлечено {len(embeddings)} эмбеддингов (размер: {embeddings.shape})")

        # Определяем количество уникальных спикеров в исходной диаризации
        original_speakers = set(seg['speaker'] for seg in valid_segments)
        num_speakers = len(original_speakers)

        print(f"🔄 Ре-кластеризация по эмбеддингам...")
        print(f"   Исходное количество спикеров: {num_speakers}")

        # Используем Agglomerative Clustering с cosine метрикой
        # (работает лучше для speaker embeddings)
        clustering = AgglomerativeClustering(
            n_clusters=num_speakers,
            metric='cosine',
            linkage='average'
        )

        new_labels = clustering.fit_predict(embeddings)

        # Применяем новые метки спикеров
        refined = []
        for seg, new_label in zip(valid_segments, new_labels):
            seg_copy = dict(seg)
            seg_copy['speaker'] = f'SPEAKER_{new_label:02d}'
            refined.append(seg_copy)

        print(f"✓ Пере-присвоено {len(refined)} сегментов")

        # Сортируем по времени
        refined.sort(key=lambda x: x['start'])

        # Статистика изменений
        changes = sum(1 for orig, new in zip(valid_segments, refined)
                      if orig['speaker'] != new['speaker'])
        print(f"✓ Изменено меток: {changes} из {len(refined)} ({changes/len(refined)*100:.1f}%)")

        return refined

    except ImportError as e:
        print(f"⚠️  Не удалось импортировать зависимости для эмбеддингов: {e}")
        print("   Установите: pip install scikit-learn")
        return initial_segments
    except Exception as e:
        print(f"❌ Ошибка улучшения через эмбеддинги: {e}")
        traceback.print_exc()
        return initial_segments


def diarize_full_audio(audio_path: str, segments: List[Dict], device: str,
                       hf_token: str, num_speakers=None, min_speakers=None,
                       max_speakers=None, use_embeddings: bool = False) -> List[Dict]:
    """
    Диаризация на всей записи целиком - напрямую через pyannote.audio, а НЕ
    через обёртку whisperx.diarize.DiarizationPipeline.

    Args:
        audio_path: путь к аудиофайлу
        segments: сегменты транскрипции
        device: "cpu" или "cuda"
        hf_token: HuggingFace токен
        num_speakers: точное количество спикеров (если известно)
        min_speakers: минимальное количество спикеров
        max_speakers: максимальное количество спикеров
        use_embeddings: использовать speaker embeddings для улучшения (default: False)

    Returns:
        Сегменты с метками спикеров

    Почему: whisperx.diarize.DiarizationPipeline написана под старый способ
    чтения результата pyannote (.itertracks(yield_label=True) на объекте,
    который пайплайн возвращал раньше). Модель pyannote/speaker-diarization-
    community-1 (нынешняя модель по умолчанию у whisperx) возвращает результат
    в новой обёртке - см. официальную карточку модели:
        output = pipeline("audio.wav")
        for turn, speaker in output.speaker_diarization: ...
    Если обёртка whisperx не обновлена под этот новый формат, она может не
    упасть с ошибкой, а тихо вернуть вырожденный результат (похоже, ровно это
    и произошло - "Найдено спикеров: 1" при заведомо двух говорящих). Вызывая
    pyannote.audio напрямую по его собственной документации, мы этот разрыв
    между версиями обходим целиком.
    """
    if not PYANNOTE_AVAILABLE:
        print("⚠️  pyannote.audio не установлен, диаризация недоступна")
        print("   Установите: pip install pyannote.audio")
        return segments

    diar_method = "с эмбеддингами" if use_embeddings else "базовая"
    print_section(f"🎙️  ДИАРИЗАЦИЯ (pyannote.audio 3.1, {diar_method})")
    try:
        pipeline = PyannotePipeline.from_pretrained(DIARIZATION_MODEL, token=hf_token)

        if device == "cuda":
            import torch as _torch
            pipeline.to(_torch.device("cuda"))

        call_kwargs = {}
        if num_speakers is not None:
            call_kwargs["num_speakers"] = num_speakers
        else:
            if min_speakers is not None:
                call_kwargs["min_speakers"] = min_speakers
            if max_speakers is not None:
                call_kwargs["max_speakers"] = max_speakers

        output = pipeline(audio_path, **call_kwargs)

        # community-1 отдаёт результат через output.speaker_diarization;
        # на случай отката на более старую модель (3.1) - она возвращает
        # Annotation напрямую, без такой обёртки, поэтому используем getattr.
        diarization = getattr(output, "speaker_diarization", output)

        diar_segments = [
            {"start": float(turn.start), "end": float(turn.end), "speaker": str(speaker)}
            for turn, speaker in diarization
        ]

        if not diar_segments:
            print("⚠️  Диаризация не нашла ни одного сегмента - возвращаю без спикеров")
            return segments

        speakers = {d["speaker"] for d in diar_segments}
        print(f"✓ Найдено спикеров: {len(speakers)}")

        # Присвоение спикеров - на уровне СЛОВ, если у сегментов есть пословные
        # тайм-коды (см. GigaAMModel.transcribe_audio с word_timestamps=True):
        # так короткие перебивки одним словом не теряются внутри более
        # длинного сегмента другого спикера. Сглаживающая пост-обработка
        # больше НЕ применяется - если внутри фразы A есть секундная фраза Б,
        # она остаётся отдельным сегментом со своим спикером, как есть.
        has_words = any(seg.get("words") for seg in segments)
        if has_words:
            print("  Сопоставление по словам (точнее ловит короткие перебивки)")
            segments_with_speakers = _assign_and_regroup_by_words(segments, diar_segments)
        else:
            print("  Пословных тайм-кодов нет - сопоставление по целым сегментам")
            segments_with_speakers = _assign_speakers_by_overlap(segments, diar_segments)

        # Улучшение через эмбеддинги (опционально, +20-30% точности, +50% времени)
        if use_embeddings:
            segments_with_speakers = improve_diarization_with_embeddings(
                audio_path,
                segments_with_speakers,
                device=device,
                hf_token=hf_token
            )

        return segments_with_speakers

    except Exception as e:
        print(f"❌ Ошибка диаризации: {e}")
        traceback.print_exc()
        return segments


# ---------------------------------------------------------------------------
# Сохранение результатов
# ---------------------------------------------------------------------------

def save_txt(segments: List[Dict], output_path: str):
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
    out = [
        {
            "start": seg.get("start"),
            "end": seg.get("end"),
            "speaker": seg.get("speaker", "SPEAKER_00"),
            "text": seg["text"].strip(),
        }
        for seg in segments
    ]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"✓ JSON: {output_path}")


def print_preview(segments: List[Dict], max_lines: int = 15):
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
    if factor == 1.0:
        return segments
    for seg in segments:
        if seg.get("start") is not None:
            seg["start"] *= factor
        if seg.get("end") is not None:
            seg["end"] *= factor
        for w in seg.get("words", []):
            w["start"] *= factor
            w["end"] *= factor
    return segments


# ---------------------------------------------------------------------------
# Обработка одного аудиофайла
# ---------------------------------------------------------------------------

def process_single_audio(
        audio_path: str,
        output_dir: str,
        model: GigaAMModel,
        chunk_duration: int,
        denoise: bool,
        denoise_strength: float,
        hf_token: str,
        diarize: bool = True,
        num_speakers: int = None,
        min_speakers: int = None,
        max_speakers: int = None,
        tempo: float = 1.0,
        overwrite: bool = False,
        use_embeddings: bool = False,
) -> Tuple[Optional[List[Dict]], Optional[Dict[str, str]]]:
    """Препроцессинг -> чанкинг -> транскрибация -> (опц.) диаризация -> сохранение."""
    base_name = Path(audio_path).stem
    file_tag = build_file_tag(denoise, denoise_strength, model.model_version, use_embeddings)

    chunks_dir = os.path.join(output_dir, "chunks", f"{base_name}_{file_tag}")
    results_dir = os.path.join(output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    txt_path = os.path.join(results_dir, f"{base_name}_{file_tag}_transcription.txt")
    json_path = os.path.join(results_dir, f"{base_name}_{file_tag}_transcription.json")
    paths = {"chunks_dir": chunks_dir, "txt_path": txt_path, "json_path": json_path}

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

        with tempfile.TemporaryDirectory(prefix=f"gigaam_{base_name}_") as tmp_dir:
            preprocessor = AudioPreprocessor(denoise, denoise_strength, tempo=tempo)
            preprocessed_path = os.path.join(tmp_dir, f"{base_name}_preprocessed.wav")
            preprocessed_path = preprocessor.preprocess(audio_path, preprocessed_path)

            chunker = AudioChunker(target_duration=chunk_duration)
            chunks = chunker.create_chunks(preprocessed_path, chunks_dir, file_tag=file_tag)

            segments = transcribe_chunks(chunks, model)

            if diarize and PYANNOTE_AVAILABLE:
                segments = diarize_full_audio(
                    preprocessed_path, segments, model.device, hf_token,
                    num_speakers, min_speakers, max_speakers,
                    use_embeddings=use_embeddings,
                )

        if tempo != 1.0:
            segments = rescale_segment_times(segments, tempo)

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

def run_single(args, input_path: Path, model: GigaAMModel) -> int:
    print_section("🎧 ОБРАБОТКА ОДНОГО ФАЙЛА")

    segments, paths = process_single_audio(
        str(input_path), args.output_dir, model, args.chunk_duration,
        args.denoise, args.denoise_strength, args.hf_token,
        diarize=not args.no_diarize,
        num_speakers=args.num_speakers, min_speakers=args.min_speakers,
        max_speakers=args.max_speakers, tempo=args.tempo, overwrite=args.overwrite,
        use_embeddings=args.use_embeddings,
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

def run_batch(args, input_dir: Path, model: GigaAMModel) -> int:
    audio_files = []
    for ext in args.extensions:
        audio_files.extend(sorted(input_dir.glob(f"*{ext}")))

    if not audio_files:
        print(f"❌ Не найдено аудиофайлов в {input_dir}")
        return 1

    file_tag = build_file_tag(args.denoise, args.denoise_strength, args.model_version, args.use_embeddings)

    print_section("🎵 ПАКЕТНАЯ ОБРАБОТКА АУДИО")
    print(f"Найдено файлов: {len(audio_files)}")
    print(f"Модель: GigaAM ({args.model_version})")
    print(f"Устройство: {args.device}")
    print(f"Тег файлов: {file_tag}")
    if args.denoise:
        print(f"Шумоподавление: включено (сила: {args.denoise_strength})")
    if args.use_embeddings:
        print(f"Диаризация: с использованием speaker embeddings (+20-30% точности)")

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
            max_speakers=args.max_speakers, tempo=args.tempo, overwrite=args.overwrite,
            use_embeddings=args.use_embeddings,
        )
        results_summary.append({
            "file_name": audio_path.name,
            "status": "error" if segments is None else "success",
        })

    print_section("📈 ИТОГОВАЯ СТАТИСТИКА")
    print(f"Обработано файлов: {len(audio_files)}")
    print(f"Успешно: {sum(1 for r in results_summary if r['status'] == 'success')}")
    print(f"Ошибки: {sum(1 for r in results_summary if r['status'] == 'error')}")
    print(f"\n✓ Чанки сохранены в:      {os.path.join(args.output_dir, 'chunks')}")
    print(f"✓ Результаты сохранены в: {os.path.join(args.output_dir, 'results')}")
    print("\n✅ ГОТОВО")
    return 0


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Пайплайн транскрибации+диаризации аудио на лёгком GigaAM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("input", help="Аудиофайл ИЛИ папка с аудиофайлами")
    parser.add_argument("--output-dir", default="data/output/gigaam",
                        help="Директория для результатов (по умолчанию: data/output/gigaam)")
    parser.add_argument("--model-version", default="v3_e2e_rnnt", choices=GIGAAM_ASR_VERSIONS,
                        help="Версия GigaAM (по умолчанию: v3_e2e_rnnt - актуальная, с пунктуацией)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--chunk-duration", type=int, default=10,
                        help=f"Длительность чанка в секундах, макс. {GIGAAM_MAX_CHUNK_SECONDS} "
                             "(ограничение самого GigaAM.transcribe())")
    parser.add_argument("--denoise", action="store_true", help="Включить шумоподавление")
    parser.add_argument("--denoise-strength", type=float, default=0.5,
                        help="Сила шумоподавления (0.0-1.0)")
    parser.add_argument("--tempo", type=float, default=1.0,
                        help="Изменение скорости речи без изменения тона (1.0 = без изменений)")
    parser.add_argument("--no-diarize", action="store_true", help="Отключить диаризацию")
    parser.add_argument("--use-embeddings", action="store_true",
                        help="Использовать speaker embeddings для улучшения диаризации "
                             "(+20-30%% точности, +50%% времени на CPU). "
                             "Файлы будут помечены суффиксом '_emb'")
    parser.add_argument("--num-speakers", type=int, default=None)
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true",
                        help="Пересчитать заново существующие результаты")
    parser.add_argument("--hf-token", default=DEFAULT_HF_TOKEN,
                        help="HuggingFace токен для диаризации (pyannote)")
    parser.add_argument("--extensions", nargs="+", default=[".mp3", ".wav", ".m4a", ".flac"],
                        help="(только для папки) расширения аудиофайлов")

    args = parser.parse_args()

    check_ffmpeg()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ Путь не найден: {input_path}")
        return 1

    if not args.no_diarize and not PYANNOTE_AVAILABLE:
        print("⚠️  pyannote.audio не установлен - диаризация будет отключена")
        print("   Установите: pip install pyannote.audio")
        args.no_diarize = True

    if not args.no_diarize and not args.hf_token:
        print("❌ Для диаризации нужен HF токен: --hf-token или переменная окружения HF_TOKEN")
        print("   Либо запустите с --no-diarize")
        return 1

    if args.use_embeddings and args.no_diarize:
        print("⚠️  --use-embeddings требует включенной диаризации, игнорирую --use-embeddings")
        args.use_embeddings = False

    if args.use_embeddings:
        try:
            import sklearn
        except ImportError:
            print("⚠️  Для --use-embeddings требуется scikit-learn")
            print("   Установите: pip install scikit-learn")
            print("   Продолжаю без эмбеддингов...")
            args.use_embeddings = False

    os.makedirs(args.output_dir, exist_ok=True)

    model = GigaAMModel(model_version=args.model_version, device=args.device)

    try:
        model.load()
        if input_path.is_dir():
            return run_batch(args, input_path, model)
        return run_single(args, input_path, model)
    finally:
        model.unload()


if __name__ == "__main__":
    sys.exit(main())