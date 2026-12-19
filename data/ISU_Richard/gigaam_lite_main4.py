#!/usr/bin/env python3
"""
Единый пайплайн транскрибации, диаризации и оценки качества аудио.

Объединяет то, что раньше было в main_ffmpeg.py + batch_process.py, в один файл.

Пайплайн для каждого аудиофайла:
1. Препроцессинг (AudioPreprocessor): конвертация в WAV 16kHz через ffmpeg,
   шумоподавление, нормализация громкости.
2. Разбивка на чанки по 25-30 сек по падению амплитуды (AudioChunker).
   Чанки сохраняются НАВСЕГДА в data/chunks/<file>_<tag>/ и не удаляются.
3. Транскрибация каждого чанка через whisperX (faster-whisper) + forced alignment.
4. Диаризация через pyannote.audio (внутри whisperX) - на всей записи целиком,
   ПОСЛОВНО: каждому слову назначается свой спикер по максимальному пересечению
   с диаризацией, после чего слова заново собираются в сегменты по границам
   смены спикера (см. _assign_word_speakers_by_overlap / _regroup_words_into_segments).
   Короткая перебивка даже в одно слово посреди чужой реплики НЕ удаляется и
   НЕ сглаживается - остаётся отдельным сегментом со своим спикером.
5. Сохранение результатов в data/results/: .txt, .json (полные сегменты) и
   json в формате OUTPUT:marks (как в answers.xlsx).

Все чанки и результативные файлы помечаются тегом вида "dn0.9_high":
цифра силы шумоподавления (0, если отключено) + метка whisper-модели
(low/medium/high, зависит от --model).

Два режима работы (определяется автоматически по типу входного пути):

  Один файл:
    python audio_pipeline.py audio.mp3
    python audio_pipeline.py audio.wav --denoise --num-speakers 2
    python audio_pipeline.py audio.m4a --model large-v3 --device cuda
    python audio_pipeline.py audio.flac --no-diarize

  Папка (пакетная обработка):
    python audio_pipeline.py data/input/pool-1/
    python audio_pipeline.py /path/to/audio/ --model large-v3
    # Если указать --filtered-answers с существующим файлом, дополнительно
    # соберётся Excel-файл с метриками (2 листа):
    python audio_pipeline.py data/input/pool-1/ --filtered-answers data/output/filtered_answers.xlsx

    Итоговый Excel (data/metrics/metrics_summary_<tag>.xlsx):
      Лист "Ответы и метрики" - копия filtered_answers.xlsx (у каждого задания
        3 строки, по одной на эталонный ответ) + колонки "Ответ_пайплайна",
        "WER", "CER" (WER/CER считаются отдельно для каждой из 3 строк).
      Лист "Сводка" - средние/мин/макс WER и CER по всему прогону + параметры запуска.

Установка зависимостей:
    pip install numpy scipy whisperx
    pip install noisereduce        # опционально, для шумоподавления
    pip install openpyxl jiwer     # нужны только для режима папки с метриками

    # Установка ffmpeg (системная):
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
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.io import wavfile

try:
    import noisereduce as nr
    NOISEREDUCE_AVAILABLE = True
except ImportError:
    NOISEREDUCE_AVAILABLE = False

try:
    import whisperx
except ImportError:
    print("❌ whisperx не установлен. Установите: pip install whisperx")
    sys.exit(1)

# Отключение SSL verification для корпоративной сети
ssl._create_default_https_context = ssl._create_unverified_context
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

_original_request = requests.Session.request
def _patched_request(self, *args, **kwargs):
    kwargs["verify"] = False
    return _original_request(self, *args, **kwargs)
requests.Session.request = _patched_request

os.environ.setdefault("CURL_CA_BUNDLE", "")
os.environ.setdefault("REQUESTS_CA_BUNDLE", "")

DEFAULT_HF_TOKEN = os.environ.get("HF_TOKEN", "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")

# openpyxl и jiwer нужны только для режима папки с расчётом метрик,
# поэтому подключаются лениво через _ensure_metrics_deps()
_openpyxl = None
_openpyxl_font = None
_openpyxl_alignment = None
_openpyxl_get_column_letter = None
_openpyxl_column_index_from_string = None
_jiwer_wer = None
_jiwer_cer = None


def _ensure_metrics_deps():
    """Лениво импортирует openpyxl/jiwer - нужны только для метрик в режиме папки"""
    global _openpyxl, _openpyxl_font, _openpyxl_alignment, _openpyxl_get_column_letter
    global _openpyxl_column_index_from_string, _jiwer_wer, _jiwer_cer
    if _openpyxl is None:
        try:
            import openpyxl as _openpyxl_module
            from openpyxl.styles import Font as _Font_cls, Alignment as _Alignment_cls
            from openpyxl.utils import (
                get_column_letter as _get_column_letter_fn,
                column_index_from_string as _column_index_from_string_fn,
            )
        except ImportError:
            print("❌ openpyxl не установлен. Установите: pip install openpyxl")
            sys.exit(1)
        _openpyxl = _openpyxl_module
        _openpyxl_font = _Font_cls
        _openpyxl_alignment = _Alignment_cls
        _openpyxl_get_column_letter = _get_column_letter_fn
        _openpyxl_column_index_from_string = _column_index_from_string_fn
    if _jiwer_wer is None:
        try:
            from jiwer import wer as _wer_fn, cer as _cer_fn
        except ImportError:
            print("❌ jiwer не установлен. Установите: pip install jiwer")
            sys.exit(1)
        _jiwer_wer, _jiwer_cer = _wer_fn, _cer_fn


# ---------------------------------------------------------------------------
# Метки качества модели и шумоподавления для именования файлов
# ---------------------------------------------------------------------------

# Условное сопоставление размера whisper-модели с "качественной" меткой,
# которая приписывается к именам чанков и результативных файлов.
MODEL_QUALITY_LABELS = {
    "tiny": "low",
    "base": "low",
    "small": "medium",
    "medium": "medium",
    "large-v2": "high",
    "large-v3": "high",
}


def get_model_quality_label(model_size: str) -> str:
    """Возвращает метку качества (low/medium/high) для размера whisper-модели"""
    return MODEL_QUALITY_LABELS.get(model_size, model_size)


def build_file_tag(denoise_enabled: bool, denoise_strength: float, model_size: str) -> str:
    """
    Формирует суффикс для имён чанков и результативных файлов вида
    'dn0.9_high': цифра шумоподавления (0, если отключено) + метка модели.
    """
    denoise_value = denoise_strength if denoise_enabled else 0.0
    denoise_str = f"{denoise_value:.2f}".rstrip("0").rstrip(".")
    if denoise_str in ("", "-0"):
        denoise_str = "0"
    quality = get_model_quality_label(model_size)
    return f"dn{denoise_str}_{quality}"


# ---------------------------------------------------------------------------
# ffmpeg и загрузка аудио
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
    ffmpeg-фильтр atempo меняет скорость звука БЕЗ изменения высоты голоса
    (в отличие от простого ресемплинга), но поддерживает только диапазон
    0.5-2.0 за один фильтр. Для более сильных замедлений/ускорений фильтры
    выстраиваются цепочкой, перемножая коэффициенты.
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
    Конвертация любого аудио формата в WAV 16kHz mono через ffmpeg.

    tempo - опциональное изменение скорости речи БЕЗ изменения высоты голоса
    (time-stretch через ffmpeg atempo): 1.0 = без изменений, 0.85 = на 15%
    медленнее, 1.2 = на 20% быстрее.
    """
    print(f"🔄 Конвертация {Path(input_path).suffix} → WAV 16kHz mono...")

    cmd = ["ffmpeg", "-i", input_path]

    if tempo != 1.0:
        atempo_chain = _build_atempo_chain(tempo)
        cmd += ["-filter:a", atempo_chain]
        print(f"   Изменение скорости: tempo={tempo} ({atempo_chain})")

    cmd += [
        "-ar", "16000",        # Sample rate 16kHz
        "-ac", "1",            # Mono
        "-sample_fmt", "s16",  # 16-bit PCM
        "-y",                  # Overwrite output
        output_path,
    ]

    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        print(f"✓ Конвертировано: {output_path}")
        return output_path
    except subprocess.CalledProcessError as e:
        print(f"❌ Ошибка конвертации: {e.stderr.decode()}")
        raise


def load_audio_with_ffmpeg(path: str) -> np.ndarray:
    """Загрузка аудио через ffmpeg (для whisperX)"""
    if path.endswith(".wav"):
        sr, audio = wavfile.read(path)
        if sr == 16000:
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            elif audio.dtype != np.float32:
                audio = audio.astype(np.float32)
            return audio

    return whisperx.load_audio(path)


# ---------------------------------------------------------------------------
# Шаг 1: Препроцессинг
# ---------------------------------------------------------------------------

class AudioPreprocessor:
    """Препроцессинг аудио: конвертация в WAV 16kHz через ffmpeg, шумоподавление, нормализация"""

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
            y=audio.astype(np.float32),
            sr=sample_rate,
            stationary=True,
            prop_decrease=self.denoise_strength,
        )
        return reduced.astype(np.int16)

    def preprocess(self, input_path: str, output_path: str) -> str:
        print("=" * 70)
        print("📋 ПРЕПРОЦЕССИНГ АУДИО")
        print("=" * 70)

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
# Шаг 2: Чанкинг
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
        min_chunk_ms = int(self.target_duration * 500)   # 50% от target = минимум
        max_chunk_ms = int(self.target_duration * 1500)  # 150% от target = максимум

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
        и возвращает список {path, offset_ms}. Чанки НЕ удаляются вызывающим
        кодом - это постоянное хранилище.

        file_tag - суффикс (шумоподавление + метка модели), приписываемый к имени
        каждого чанка, например chunk_0004_dn0.9_high.wav
        """
        print("\n" + "=" * 70)
        print("✂️  РАЗБИВКА НА ЧАНКИ")
        print("=" * 70)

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
# Шаг 3: Транскрибация чанков через whisperX + alignment
# ---------------------------------------------------------------------------

def transcribe_chunks(chunks: List[Dict], model_size: str, device: str,
                      compute_type: str, language: str, batch_size: int,
                      suppress_numerals: bool = False) -> Tuple[List[Dict], str]:
    print("\n" + "=" * 70)
    print("🗣️  ТРАНСКРИБАЦИЯ ЧАНКОВ (whisperX)")
    print("=" * 70)

    model = whisperx.load_model(
        model_size, device=device, compute_type=compute_type,
        language=language if language != "auto" else None,
        asr_options={"suppress_numerals": suppress_numerals} if suppress_numerals else None,
    )

    detected_language = language
    all_segments = []

    align_model, align_metadata, align_lang = None, None, None

    for i, chunk in enumerate(chunks):
        print(f"  [{i+1}/{len(chunks)}] {chunk['path']}")
        audio = load_audio_with_ffmpeg(chunk["path"])
        result = model.transcribe(audio, batch_size=batch_size)
        detected_language = result.get("language", detected_language)

        if not result["segments"]:
            continue

        if align_model is None or align_lang != detected_language:
            if align_model is not None:
                del align_model
            align_model, align_metadata = whisperx.load_align_model(
                language_code=detected_language, device=device
            )
            align_lang = detected_language

        aligned = whisperx.align(
            result["segments"], align_model, align_metadata, audio, device,
            return_char_alignments=False,
        )

        offset_s = chunk["offset_ms"] / 1000
        for seg in aligned["segments"]:
            seg["start"] = seg.get("start", 0) + offset_s
            seg["end"] = seg.get("end", 0) + offset_s
            for w in seg.get("words", []):
                if "start" in w:
                    w["start"] += offset_s
                if "end" in w:
                    w["end"] += offset_s
            all_segments.append(seg)

    del model
    if align_model is not None:
        del align_model

    print(f"✓ Транскрибировано сегментов: {len(all_segments)}")
    return all_segments, detected_language


# ---------------------------------------------------------------------------
# Шаг 4-5: Диаризация на полной записи + сопоставление со спикерами
#
# Присвоение спикеров идёт ПОСЛОВНО: каждому слову (с его собственным
# start/end от forced alignment) назначается спикер по максимальному
# пересечению с диаризацией pyannote, а не по "средней температуре" всего
# ASR-сегмента. Затем слова заново группируются в сегменты по границам смены
# спикера. Это принципиально отличается от whisperx.assign_word_speakers,
# который метит отдельные слова, но НЕ разбивает исходный ASR-сегмент по
# ним заново - короткая перебивка одним словом посреди чужой реплики у него
# остаётся внутри сегмента "победившего" спикера и в итоговых .txt/.json
# теряется. Здесь она гарантированно становится отдельным сегментом и
# никогда не удаляется и не сглаживается, даже если это одно слово.
# ---------------------------------------------------------------------------

def _assign_word_speakers_by_overlap(words: List[Dict], diar_segments: List[Dict]) -> List[Dict]:
    """
    Присваивает каждому СЛОВУ спикера отдельно, по максимальному пересечению
    с диаризацией. При равном (или близком) перекрытии - например, во время
    реально наложенной речи двух спикеров - побеждает спикер с более КОРОТКИМ
    пересекающимся сегментом диаризации: это обычно и есть тот, кто именно в
    этот момент вставил реплику, а не тот, чей широкий сегмент просто
    накрывает весь участок целиком.

    Слова без тайм-кодов (start/end отсутствуют - редко, но возможно для
    отдельных токенов после forced alignment) получают speaker=None и позже
    донаследуют спикера от ближайшего соседнего слова (см. _fill_missing_speakers).
    """
    labeled = []
    for w in words:
        w_start, w_end = w.get("start"), w.get("end")
        if w_start is None or w_end is None:
            labeled.append({**w, "speaker": None})
            continue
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


def _fill_missing_speakers(labeled_words: List[Dict]) -> List[Dict]:
    """Слова без пересечения с диаризацией (speaker=None) донаследуют спикера
    от предыдущего слова, а самые первые - от ближайшего следующего известного.
    Это не удаляет и не сглаживает реальные смены спикера - только закрывает
    дыры там, где пересечения физически не было (слово вне всех сегментов
    диаризации)."""
    last = None
    for w in labeled_words:
        if w["speaker"] is None:
            w["speaker"] = last
        else:
            last = w["speaker"]
    fallback = next((w["speaker"] for w in labeled_words if w["speaker"] is not None), "SPEAKER_00")
    for w in labeled_words:
        if w["speaker"] is None:
            w["speaker"] = fallback
    return labeled_words


def _build_segment_from_words(words: List[Dict]) -> Dict:
    return {
        "start": words[0].get("start"),
        "end": words[-1].get("end"),
        "speaker": words[0]["speaker"],
        "text": " ".join(w.get("word", "").strip() for w in words if w.get("word")).strip(),
        "words": words,
    }


def _regroup_words_into_segments(labeled_words: List[Dict]) -> List[Dict]:
    """Группирует подряд идущие слова ОДНОГО спикера в отдельные сегменты. Как
    только спикер меняется (даже на одно слово) - начинается новый сегмент.
    Именно это позволяет короткой перебивке одним словом стать отдельной
    строкой в результате, а не 'раствориться' в основном сегменте. Сегменты
    короче секунды НЕ убираются и НЕ сглаживаются - остаются как есть."""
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


def diarize_full_audio(audio_path: str, segments: List[Dict], device: str,
                       hf_token: str, num_speakers=None, min_speakers=None,
                       max_speakers=None) -> List[Dict]:
    print("\n" + "=" * 70)
    print("🎙️  ДИАРИЗАЦИЯ (на всей записи целиком, пословно)")
    print("=" * 70)

    diarize_model = whisperx.diarize.DiarizationPipeline(token=hf_token, device=device)
    audio = load_audio_with_ffmpeg(audio_path)
    diarize_df = diarize_model(
        audio, num_speakers=num_speakers,
        min_speakers=min_speakers, max_speakers=max_speakers,
    )

    diar_segments = [
        {"start": float(row["start"]), "end": float(row["end"]), "speaker": str(row["speaker"])}
        for _, row in diarize_df.iterrows()
    ]
    if not diar_segments:
        print("⚠️  Диаризация не нашла ни одного сегмента - возвращаю без спикеров")
        return segments

    # Собираем все слова со всех ASR-сегментов в одну общую хронологию.
    # Сегмент без пословных тайм-кодов (не должно случаться после align, но
    # на всякий случай) подставляется целиком как один "псевдо-токен".
    all_words = []
    for seg in segments:
        words = seg.get("words")
        if words:
            all_words.extend(words)
        else:
            all_words.append({"word": seg.get("text", ""), "start": seg.get("start"), "end": seg.get("end")})
    all_words.sort(key=lambda w: (w.get("start") is None, w.get("start") or 0))

    labeled_words = _assign_word_speakers_by_overlap(all_words, diar_segments)
    labeled_words = _fill_missing_speakers(labeled_words)
    new_segments = _regroup_words_into_segments(labeled_words)

    speakers = {s["speaker"] for s in new_segments}
    print(f"✓ Найдено спикеров: {len(speakers)}")
    print(f"✓ Сегментов после пересборки по словам: {len(new_segments)} (было {len(segments)} по ASR/паузам)")

    return new_segments


# ---------------------------------------------------------------------------
# Сохранение результатов
# ---------------------------------------------------------------------------

def format_time(seconds: float) -> str:
    if seconds is None:
        seconds = 0.0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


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
    out = []
    for seg in segments:
        item = {
            "start": seg.get("start"),
            "end": seg.get("end"),
            "speaker": seg.get("speaker", "SPEAKER_00"),
            "text": seg["text"].strip(),
        }
        if seg.get("words"):
            item["words"] = [
                {
                    "word": w.get("word"),
                    "start": w.get("start"),
                    "end": w.get("end"),
                    "speaker": w.get("speaker"),
                }
                for w in seg["words"]
            ]
        out.append(item)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"✓ JSON: {output_path}")


def print_preview(segments: List[Dict], max_lines: int = 15):
    print("\n" + "=" * 70)
    print("📄 ПРЕВЬЮ")
    print("=" * 70)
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


def map_speaker_to_person(speaker: str) -> str:
    """Маппинг SPEAKER_XX в Руководитель/Сотрудник1/person_3"""
    speaker_map = {
        "SPEAKER_00": "Руководитель",
        "SPEAKER_01": "Сотрудник1",
        "SPEAKER_02": "person_3",
        "SPEAKER_03": "person_4",
    }
    return speaker_map.get(speaker, speaker)


def segments_to_output_marks(segments: List[Dict]) -> List[Dict]:
    """Конвертация сегментов в формат OUTPUT:marks (для сравнения с эталонами)"""
    marks = []
    for seg in segments:
        mark = {
            "type": "segment",
            "fields": {
                "text": {
                    "type": "textarea",
                    "value": seg["text"].strip(),
                },
                "person": {
                    "type": "select",
                    "value": map_speaker_to_person(seg.get("speaker", "SPEAKER_00")),
                },
            },
            "entityId": "person-segment",
            "position": {
                "start": seg.get("start", 0),
                "finish": seg.get("end", 0),
            },
        }
        marks.append(mark)
    return marks


# ---------------------------------------------------------------------------
# Обработка одного аудиофайла (используется и в режиме файла, и в режиме папки)
# ---------------------------------------------------------------------------

def rescale_segment_times(segments: List[Dict], factor: float) -> List[Dict]:
    """
    Пересчитывает тайм-коды сегментов и слов на множитель `factor`.

    Нужно, если аудио перед распознаванием было замедлено/ускорено (tempo != 1.0):
    Whisper и диаризация работают в "растянутой" временной шкале обработанного
    файла, и без пересчёта итоговые тайм-коды не будут соответствовать реальному
    времени в ИСХОДНОМ аудио. factor = tempo (тот же коэффициент, что передавался
    в convert_to_wav_ffmpeg).
    """
    if factor == 1.0:
        return segments
    for seg in segments:
        if seg.get("start") is not None:
            seg["start"] *= factor
        if seg.get("end") is not None:
            seg["end"] *= factor
        for w in seg.get("words", []):
            if w.get("start") is not None:
                w["start"] *= factor
            if w.get("end") is not None:
                w["end"] *= factor
    return segments


def process_single_audio(
        audio_path: str,
        output_dir: str,
        model_size: str,
        device: str,
        compute_type: str,
        language: str,
        batch_size: int,
        chunk_duration: int,
        denoise: bool,
        denoise_strength: float,
        hf_token: str,
        diarize: bool = True,
        num_speakers: int = None,
        min_speakers: int = None,
        max_speakers: int = None,
        suppress_numerals: bool = False,
        tempo: float = 1.0,
        overwrite: bool = False,
) -> Tuple[Optional[List[Dict]], Optional[List[Dict]], Optional[Dict[str, str]]]:
    """
    Полная обработка одного аудиофайла: препроцессинг -> чанкинг -> транскрибация
    -> (опционально) диаризация -> сохранение результатов.

    Если результаты с таким же именем (файл + тег denoise/модели) уже существуют
    на диске - обработка ПРОПУСКАЕТСЯ, данные подхватываются из уже сохранённых
    файлов. Чтобы пересчитать заново, передайте overwrite=True.

    Чанки сохраняются НАВСЕГДА в <output_dir>/chunks/<base_name>_<tag>/ и не
    удаляются. Удаляется только промежуточный препроцессированный wav (он лежит
    во временной директории и чанкам уже не нужен).

    Возвращает (marks, segments, paths) либо (None, None, None) при ошибке.
    paths содержит ключи: chunks_dir, marks_path, txt_path, json_path
    """
    base_name = Path(audio_path).stem
    file_tag = build_file_tag(denoise, denoise_strength, model_size)

    chunks_dir = os.path.join(output_dir, "chunks", f"{base_name}_{file_tag}")
    results_dir = os.path.join(output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    marks_path = os.path.join(results_dir, f"{base_name}_{file_tag}.json")
    txt_path = os.path.join(results_dir, f"{base_name}_{file_tag}_transcription.txt")
    json_path = os.path.join(results_dir, f"{base_name}_{file_tag}_transcription.json")
    paths = {
        "chunks_dir": chunks_dir,
        "marks_path": marks_path,
        "txt_path": txt_path,
        "json_path": json_path,
    }

    already_done = (
            os.path.exists(marks_path) and os.path.exists(txt_path) and os.path.exists(json_path)
    )
    if already_done and not overwrite:
        print(f"⏭️  Пропускаю {base_name} [{file_tag}] - результат уже есть: {marks_path}")
        print("   (чтобы пересчитать заново, запустите с --overwrite)")
        try:
            with open(marks_path, "r", encoding="utf-8") as f:
                marks = json.load(f)
            with open(json_path, "r", encoding="utf-8") as f:
                segments = json.load(f)
            return marks, segments, paths
        except Exception as e:
            print(f"⚠️  Не удалось прочитать существующий результат ({e}) - обработаю заново")

    try:
        print(f"\n📋 Обработка: {base_name} [{file_tag}]")

        # Препроцессинг во временную папку: сама она удалится автоматически,
        # но чанки к этому моменту уже будут сохранены отдельно в chunks_dir
        with tempfile.TemporaryDirectory(prefix=f"preprocess_{base_name}_") as tmp_dir:
            preprocessor = AudioPreprocessor(denoise, denoise_strength, tempo=tempo)
            preprocessed_path = os.path.join(tmp_dir, f"{base_name}_preprocessed.wav")
            preprocessed_path = preprocessor.preprocess(audio_path, preprocessed_path)

            # Чанкинг - результат остаётся в chunks_dir навсегда
            chunker = AudioChunker(target_duration=chunk_duration)
            chunks = chunker.create_chunks(preprocessed_path, chunks_dir, file_tag=file_tag)

            # Транскрибация
            segments, _ = transcribe_chunks(
                chunks, model_size, device, compute_type, language, batch_size,
                suppress_numerals=suppress_numerals,
            )

            # Диаризация - использует препроцессированный файл, поэтому
            # выполняется до удаления временной директории
            if diarize:
                segments = diarize_full_audio(
                    preprocessed_path, segments, device, hf_token,
                    num_speakers, min_speakers, max_speakers,
                )
        # временная директория с препроцессированным wav удалена здесь;
        # chunks_dir и его содержимое остаются на диске

        # Если аудио замедлялось/ускорялось перед распознаванием - тайм-коды
        # сейчас в "растянутой" шкале, пересчитываем их обратно к реальному
        # времени исходного файла
        if tempo != 1.0:
            segments = rescale_segment_times(segments, tempo)

        # Сохранение результатов
        marks = segments_to_output_marks(segments)
        with open(marks_path, "w", encoding="utf-8") as f:
            json.dump(marks, f, ensure_ascii=False, indent=2)

        save_txt(segments, txt_path)
        save_json(segments, json_path)

        print(f"✓ Чанки сохранены:    {chunks_dir}")
        print(f"✓ Результат (marks):  {marks_path}")

        return marks, segments, paths

    except Exception as e:
        print(f"❌ Ошибка обработки {base_name}: {e}")
        traceback.print_exc()
        return None, None, None


# ---------------------------------------------------------------------------
# Метрики WER/CER и сборка итогового Excel-файла (режим папки)
# ---------------------------------------------------------------------------

def load_reference_answers(
        filtered_answers_path: str,
        track_col_override: Optional[str] = None,
        text_col_override: Optional[str] = None,
) -> Dict[str, List[Dict[str, str]]]:
    """
    Загрузка эталонных ответов из filtered_answers.xlsx. Поддерживает 2 формата
    (см. detect_reference_schema): "marks" (file_name + OUTPUT:marks) и "flat"
    (номер аудио дорожки + сплошной текст транскрибации).

    Возвращает {file_name: [{"original":.., "clean":..}, ...]} - по одному
    элементу списка на каждую строку-эталон этого файла (обычно их 3).
    """
    _ensure_metrics_deps()
    print("\n📂 Загрузка эталонных ответов...")

    wb = _openpyxl.load_workbook(filtered_answers_path)
    ws = wb.active
    schema = detect_reference_schema(ws, track_col_override, text_col_override)
    print(f"   Формат эталонов: {schema['kind']}")

    reference_data: Dict[str, List[Dict[str, str]]] = {}

    for row in ws.iter_rows(min_row=2):
        file_key_val = row[schema["file_col"] - 1].value
        text_val = row[schema["text_col"] - 1].value

        file_name, entry = build_reference_entry(schema, file_key_val, text_val)
        if file_name and entry:
            reference_data.setdefault(file_name, []).append(entry)

    print(f"✓ Загружено эталонных ответов для {len(reference_data)} файлов")
    return reference_data


# ---------------------------------------------------------------------------
# Извлечение реплик и очистка текста (используется только для расчёта метрик)
# ---------------------------------------------------------------------------

# Убирает вспомогательные пометки транскрибации в квадратных/круглых/фигурных
# скобках: [неразборчиво], (смех), {шум} и т.п. - на расчёт WER/CER такие
# пометки влиять не должны.
_BRACKET_NOTE_PATTERN = re.compile(r"[\[\(\{][^\]\)\}]*[\]\)\}]")
# Инлайн-метки спикера прямо внутри текста ("Спикер 0: ...", "Speaker 1: ...") -
# встречаются в "плоском" формате голдена, где вся запись - один блок текста.
_SPEAKER_LABEL_PATTERN = re.compile(r"(?:Спикер|Speaker)\s*\d+\s*:\s*", re.IGNORECASE)
_MULTISPACE_PATTERN = re.compile(r"\s+")

# ---------------------------------------------------------------------------
# Числительные словами -> цифры (только для расчёта метрик)
#
# Whisper всегда пишет числа цифрами ("15"), а голден нередко - словами
# ("пятнадцать"). Для WER/CER это выглядит как ошибка, хотя на деле это просто
# разное написание одного и того же.
#
# Используется пакет rus2num (pip install rus2num, https://pypi.org/project/rus2num/)
# - готовая библиотека на базе natasha/yargy, а не самописный словарь. Она
# опциональна: если не установлена, этот шаг очистки просто пропускается
# (пометки в скобках и метки спикера всё равно убираются). ВАЖНО: rus2num тянет
# natasha+yargy+pymorphy2 и, по документации пакета, зафиксирована на
# natasha==0.10 - при конфликте версий с другими вашими зависимостями это
# стоит поставить в отдельное окружение.
#
# Альтернатива на уровне самой транскрибации (может понадобиться в паре с этим,
# а не вместо): whisperX поддерживает asr_options={"suppress_numerals": True},
# запрещающий модели генерировать цифровые токены - тогда Whisper сам пишет
# числа словами. См. флаг --suppress-numerals у этого скрипта.
# ---------------------------------------------------------------------------

_rus2num_converter = None
_rus2num_checked = False


def _get_rus2num():
    """Лениво загружает Rus2Num. Возвращает None и печатает уведомление один
    раз, если пакет не установлен - остальная очистка текста продолжает
    работать без нормализации чисел."""
    global _rus2num_converter, _rus2num_checked
    if not _rus2num_checked:
        _rus2num_checked = True
        try:
            from run2num import Rus2Num
            _rus2num_converter = Rus2Num()
        except ImportError:
            print("ℹ️  Пакет rus2num не установлен - числительные словами не "
                  "будут приводиться к цифрам при расчёте метрик "
                  "(pip install rus2num). Остальная очистка текста работает как обычно.")
    return _rus2num_converter


def clean_transcript_text(text: str) -> str:
    """Убирает пометки в скобках, инлайн-метки спикера, приводит числительные
    словами к цифрам (через rus2num, если он установлен) и убирает лишние
    пробелы. Используется ТОЛЬКО для расчёта метрик - в колонках с исходным
    текстом ничего не убирается."""
    if not text:
        return ""
    cleaned = _BRACKET_NOTE_PATTERN.sub(" ", text)
    cleaned = _SPEAKER_LABEL_PATTERN.sub(" ", cleaned)

    converter = _get_rus2num()
    if converter is not None:
        try:
            cleaned = converter(cleaned)
        except Exception as e:
            print(f"⚠️  Ошибка нормализации чисел (rus2num): {e}")

    cleaned = _MULTISPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def extract_replicas_from_marks(marks: List[Dict]) -> List[Tuple[str, str]]:
    """Извлекает из marks только реплики (type == 'segment'), отбрасывая
    прочие типы записей. Возвращает список (спикер, текст)."""
    replicas = []
    for mark in marks:
        if mark.get("type") == "segment":
            text = mark.get("fields", {}).get("text", {}).get("value", "") or ""
            person = mark.get("fields", {}).get("person", {}).get("value", "") or ""
            text = text.strip()
            if text:
                replicas.append((person, text))
    return replicas


def format_golden_replicas(marks: List[Dict]) -> str:
    """Человекочитаемый 'изначальный' текст голдена - реплики построчно,
    в исходном виде (пометки не убраны), формат 'спикер: текст'."""
    replicas = extract_replicas_from_marks(marks)
    lines = [f"{person}: {text}" if person else text for person, text in replicas]
    return "\n".join(lines)


def extract_clean_text_from_marks(marks: List[Dict]) -> str:
    """Плоский очищенный текст голдена (только для расчёта WER/CER)."""
    replicas = extract_replicas_from_marks(marks)
    cleaned_parts = [clean_transcript_text(text) for _, text in replicas]
    return " ".join(p for p in cleaned_parts if p)


def format_pipeline_diarized(segments: List[Dict]) -> str:
    """'Изначальный' текст пайплайна - реплики построчно с диаризацией и
    таймкодами, в исходном виде (пометки не убраны), формат
    '[спикер] HH:MM:SS.mmm-HH:MM:SS.mmm: текст'."""
    lines = []
    for seg in segments:
        speaker = map_speaker_to_person(seg.get("speaker", "SPEAKER_00"))
        start = format_time(seg.get("start"))
        end = format_time(seg.get("end"))
        text = seg.get("text", "").strip()
        if text:
            lines.append(f"[{speaker}] {start}-{end}: {text}")
    return "\n".join(lines)


def extract_clean_text_from_segments(segments: List[Dict]) -> str:
    """Плоский очищенный текст пайплайна (только для расчёта WER/CER)."""
    cleaned_parts = [clean_transcript_text(seg.get("text", "")) for seg in segments]
    return " ".join(p for p in cleaned_parts if p)


# ---------------------------------------------------------------------------
# Поддержка разных форматов файла с эталонами (голденом)
#
# Формат "marks" (старый): колонки file_name + OUTPUT:marks (JSON с сегментами
#   и спикерами по каждой реплике) - имя файла берётся из file_name как есть.
#
# Формат "flat" (новый): колонка с номером аудио дорожки + колонка со сплошным
#   текстом транскрибации без разметки на сегменты. Имя файла выводится из
#   номера дорожки по правилу track_number_to_filename() - например, номер 1
#   соответствует файлу "1 (1).mp3". Если у вас файлы называются иначе,
#   поправьте только эту функцию.
# ---------------------------------------------------------------------------

def track_number_to_filename(track_number, extension: str = "mp3") -> str:
    """Номер аудио дорожки из голдена -> имя аудиофайла. Например, 1 -> '1 (1).mp3'."""
    if track_number is None:
        return ""
    if isinstance(track_number, float) and track_number.is_integer():
        track_str = str(int(track_number))
    else:
        track_str = str(track_number).strip()
    return f"{track_str} (1).{extension}"


def _resolve_column(ws, spec: Optional[str]) -> Optional[int]:
    """Разрешает заданную пользователем колонку: точное название заголовка,
    номер колонки (1, 2, ...) или буква (A, B, C...)."""
    if not spec:
        return None
    spec = str(spec).strip()
    headers = [cell.value for cell in ws[1]]
    if spec in headers:
        return headers.index(spec) + 1
    if spec.isdigit():
        return int(spec)
    try:
        return _openpyxl_column_index_from_string(spec.upper())
    except Exception:
        return None


def _find_header_columns(ws, keyword: str) -> List[int]:
    """1-based индексы всех колонок первой строки, чей заголовок содержит keyword."""
    matches = []
    for cell in ws[1]:
        header = str(cell.value or "").strip().lower()
        if keyword.lower() in header:
            matches.append(cell.column)
    return matches


def _pick_longest_text_column(ws, candidate_cols: List[int], sample_rows: int = 30) -> int:
    """Из нескольких колонок-кандидатов выбирает ту, где в среднем самый длинный
    текст - разруливает повторяющиеся/склеенные заголовки вроде 'Транскрибация'."""
    best_col, best_avg = candidate_cols[0], -1.0
    for col in candidate_cols:
        lengths = []
        for row_idx in range(2, min(2 + sample_rows, ws.max_row + 1)):
            val = ws.cell(row=row_idx, column=col).value
            lengths.append(len(str(val)) if val else 0)
        avg_len = sum(lengths) / len(lengths) if lengths else 0
        if avg_len > best_avg:
            best_avg, best_col = avg_len, col
    return best_col


def detect_reference_schema(ws, track_col_override: Optional[str] = None,
                            text_col_override: Optional[str] = None) -> Dict:
    """
    Определяет формат файла с эталонами по заголовкам первой строки:
      - "marks" - есть колонки 'file_name' и 'OUTPUT:marks'
      - "flat"  - есть колонка с номером аудио дорожки ('дорожк' в заголовке)
                  и колонка со сплошным текстом транскрибации ('транскрибац'
                  в заголовке). Обе можно задать вручную через
                  --golden-track-col / --golden-text-col, если авто-определение
                  ошибается (например, из-за повторяющихся заголовков).
    """
    headers = [cell.value for cell in ws[1]]

    if "file_name" in headers and "OUTPUT:marks" in headers:
        return {
            "kind": "marks",
            "file_col": headers.index("file_name") + 1,
            "text_col": headers.index("OUTPUT:marks") + 1,
        }

    track_col = _resolve_column(ws, track_col_override)
    text_col = _resolve_column(ws, text_col_override)

    if track_col is None:
        candidates = _find_header_columns(ws, "дорожк")
        if candidates:
            track_col = candidates[0]

    if text_col is None:
        candidates = [c for c in _find_header_columns(ws, "транскрибац") if c != track_col]
        if len(candidates) > 1:
            text_col = _pick_longest_text_column(ws, candidates)
        elif candidates:
            text_col = candidates[0]

    if track_col and text_col:
        return {"kind": "flat", "file_col": track_col, "text_col": text_col}

    raise ValueError(
        "Не удалось распознать формат файла с эталонами. Нужны либо колонки "
        "'file_name' + 'OUTPUT:marks', либо колонка с номером аудио дорожки "
        "('дорожк' в заголовке) и колонка со сплошным текстом транскрибации "
        "('транскрибац' в заголовке). Колонки можно задать вручную через "
        "--golden-track-col и --golden-text-col."
    )


def build_reference_entry(schema: Dict, file_key_val, text_val) -> Tuple[Optional[str], Optional[Dict[str, str]]]:
    """Строит нормализованную запись эталона {"original":..., "clean":...} и
    имя файла, к которому она относится - одинаково для обоих форматов."""
    if file_key_val is None:
        return None, None

    if schema["kind"] == "marks":
        file_name = file_key_val
        if not text_val:
            return file_name, None
        try:
            marks = json.loads(text_val)
        except json.JSONDecodeError:
            print(f"⚠️  Не удалось распарсить JSON для {file_name}")
            return file_name, None
        entry = {
            "original": format_golden_replicas(marks),
            "clean": extract_clean_text_from_marks(marks),
        }
    else:  # "flat"
        file_name = track_number_to_filename(file_key_val)
        raw_text = str(text_val).strip() if text_val else ""
        if not raw_text:
            return file_name, None
        entry = {"original": raw_text, "clean": clean_transcript_text(raw_text)}

    return file_name, entry


def safe_metric(ref_text: str, hyp_text: str) -> Tuple[Optional[float], Optional[float]]:
    """Считает WER и CER между ОЧИЩЕННЫМ эталонным текстом и ОЧИЩЕННЫМ ответом
    пайплайна. Возвращает (None, None), если сравнение невозможно (пустой
    текст с одной из сторон)."""
    _ensure_metrics_deps()
    if not ref_text or not hyp_text:
        return None, None
    try:
        return _jiwer_wer(ref_text, hyp_text), _jiwer_cer(ref_text, hyp_text)
    except Exception as e:
        print(f"⚠️  Ошибка расчёта метрик: {e}")
        return None, None


def calculate_metrics(pipeline_clean_text: str, reference_entries: List[Dict[str, str]]) -> Dict:
    """
    Расчёт WER и CER очищенного текста пайплайна против нескольких эталонных
    ответов (тоже очищенных, уже в нормализованном виде {"clean": ...}).
    Используется для быстрой сводки в консоли по ходу обработки - метрики
    считаются исключительно по тексту, без пометок.
    """
    wer_scores, cer_scores = [], []
    for entry in reference_entries:
        wer_score, cer_score = safe_metric(entry.get("clean", ""), pipeline_clean_text)
        if wer_score is not None:
            wer_scores.append(wer_score)
            cer_scores.append(cer_score)

    if wer_scores:
        return {
            "wer_mean": np.mean(wer_scores),
            "wer_min": np.min(wer_scores),
            "wer_max": np.max(wer_scores),
            "cer_mean": np.mean(cer_scores),
            "cer_min": np.min(cer_scores),
            "cer_max": np.max(cer_scores),
            "num_references": len(wer_scores),
        }
    return {"wer_mean": None, "cer_mean": None, "error": "No valid references"}


def build_metrics_workbook(
        filtered_answers_path: str,
        pipeline_diarized_texts: Dict[str, str],
        pipeline_clean_texts: Dict[str, str],
        run_info: Dict,
        results_summary: Optional[List[Dict]] = None,
        track_col_override: Optional[str] = None,
        text_col_override: Optional[str] = None,
):
    """
    Строит итоговую Excel-книгу с результатами и метриками. Поддерживает оба
    формата голдена (см. detect_reference_schema) - "marks" и "flat".

    Лист "Ответы и метрики" - копия filtered_answers.xlsx (каждое задание -
    обычно 3 строки, по одной на эталонный ответ) с шестью добавленными колонками:
      - "Голден_реплики"            - эталон как есть (пометки/спикеры не убраны)
      - "Голден_текст_очищенный"    - тот же текст без пометок, только для метрик
      - "Пайплайн_диаризация"       - реплики пайплайна с диаризацией и таймкодами, как есть
      - "Пайплайн_текст_очищенный"  - тот же текст без пометок, только для метрик
      - "WER", "CER"                - считаются ИСКЛЮЧИТЕЛЬНО по двум очищенным
        колонкам (эталон vs пайплайн), отдельно для каждой строки-эталона.

    Лист "Сводка" содержит:
      - параметры запуска (модель, шумоподавление, статистика по файлам);
      - ОБЩУЮ ТАБЛИЦУ РЕЗУЛЬТАТОВ - по одной строке на каждый аудиофайл:
        статус обработки и средний/мин/макс WER и CER (по всем эталонам файла);
      - итоговые средние метрики по всем сравнениям сразу.
    """
    _ensure_metrics_deps()
    results_summary = results_summary or []

    wb = _openpyxl.load_workbook(filtered_answers_path)
    ws = wb.active
    ws.title = "Ответы и метрики"

    schema = detect_reference_schema(ws, track_col_override, text_col_override)
    file_col, text_col = schema["file_col"], schema["text_col"]

    base_col = ws.max_column
    col_golden_original = base_col + 1
    col_golden_clean = base_col + 2
    col_pipeline_diarized = base_col + 3
    col_pipeline_clean = base_col + 4
    col_wer = base_col + 5
    col_cer = base_col + 6

    bold = _openpyxl_font(bold=True)
    wrap = _openpyxl_alignment(wrap_text=True, vertical="top")

    new_headers = {
        col_golden_original: "Голден_реплики",
        col_golden_clean: "Голден_текст_очищенный",
        col_pipeline_diarized: "Пайплайн_диаризация",
        col_pipeline_clean: "Пайплайн_текст_очищенный",
        col_wer: "WER",
        col_cer: "CER",
    }
    for col, title in new_headers.items():
        cell = ws.cell(row=1, column=col, value=title)
        cell.font = bold

    all_wer, all_cer = [], []

    for row_idx in range(2, ws.max_row + 1):
        file_key_val = ws.cell(row=row_idx, column=file_col).value
        text_val = ws.cell(row=row_idx, column=text_col).value

        file_name, entry = build_reference_entry(schema, file_key_val, text_val)
        golden_original = entry["original"] if entry else ""
        golden_clean = entry["clean"] if entry else ""

        pipeline_diarized = pipeline_diarized_texts.get(file_name, "")
        pipeline_clean = pipeline_clean_texts.get(file_name, "")

        # Метрики считаются ИСКЛЮЧИТЕЛЬНО по очищенным колонкам
        wer_val, cer_val = safe_metric(golden_clean, pipeline_clean)

        ws.cell(row=row_idx, column=col_golden_original, value=golden_original).alignment = wrap
        ws.cell(row=row_idx, column=col_golden_clean, value=golden_clean).alignment = wrap
        ws.cell(row=row_idx, column=col_pipeline_diarized, value=pipeline_diarized).alignment = wrap
        ws.cell(row=row_idx, column=col_pipeline_clean, value=pipeline_clean).alignment = wrap
        ws.cell(row=row_idx, column=col_wer, value=round(wer_val, 4) if wer_val is not None else None)
        ws.cell(row=row_idx, column=col_cer, value=round(cer_val, 4) if cer_val is not None else None)

        if wer_val is not None:
            all_wer.append(wer_val)
            all_cer.append(cer_val)

    # Ширина колонок с многострочным текстом - чтобы реплики были читаемы
    for col in (col_golden_original, col_golden_clean, col_pipeline_diarized, col_pipeline_clean):
        ws.column_dimensions[_openpyxl_get_column_letter(col)].width = 50

    # -----------------------------------------------------------------
    # Лист "Сводка"
    # -----------------------------------------------------------------
    summary_ws = wb.create_sheet("Сводка")
    STATUS_LABELS = {
        "success": "Успешно (сравнён с эталоном)",
        "no_reference": "Нет эталона в filtered_answers",
        "processed": "Обработан (метрики не считались)",
        "error": "Ошибка обработки",
    }

    def _section_title(text: str):
        summary_ws.append([text])
        summary_ws.cell(row=summary_ws.max_row, column=1).font = bold

    # 1. Параметры запуска
    _section_title("Информация о прогоне")
    for label, value in [
        ("Дата запуска", run_info.get("timestamp")),
        ("Модель Whisper", run_info.get("model")),
        ("Метка качества модели", run_info.get("model_quality")),
        ("Шумоподавление включено", run_info.get("denoise_enabled")),
        ("Сила шумоподавления", run_info.get("denoise_strength")),
        ("Тег файлов (dn_модель)", run_info.get("file_tag")),
        ("Всего аудиофайлов", run_info.get("total_files")),
        ("Успешно обработано", run_info.get("success_count")),
        ("Без эталона", run_info.get("no_reference_count")),
        ("Ошибки обработки", run_info.get("error_count")),
    ]:
        summary_ws.append([label, value])
    summary_ws.append([])

    # 2. Общая таблица результатов - одна строка на аудиофайл
    _section_title("Результаты по файлам")
    table_header = ["Файл", "Статус", "WER (сред.)", "WER (мин)", "WER (макс)",
                    "CER (сред.)", "CER (мин)", "CER (макс)", "Кол-во эталонов"]
    summary_ws.append(table_header)
    header_row = summary_ws.max_row
    for col in range(1, len(table_header) + 1):
        summary_ws.cell(row=header_row, column=col).font = bold

    for item in results_summary:
        file_name = item.get("file_name")
        status = STATUS_LABELS.get(item.get("status"), item.get("status"))
        metrics = item.get("metrics") or {}
        summary_ws.append([
            file_name,
            status,
            round(metrics["wer_mean"], 4) if metrics.get("wer_mean") is not None else None,
            round(metrics["wer_min"], 4) if metrics.get("wer_min") is not None else None,
            round(metrics["wer_max"], 4) if metrics.get("wer_max") is not None else None,
            round(metrics["cer_mean"], 4) if metrics.get("cer_mean") is not None else None,
            round(metrics["cer_min"], 4) if metrics.get("cer_min") is not None else None,
            round(metrics["cer_max"], 4) if metrics.get("cer_max") is not None else None,
            metrics.get("num_references"),
        ])
    summary_ws.append([])

    # 3. Итоговые средние метрики по всем сравнениям сразу
    _section_title("Общие средние метрики (по всем сравнениям)")
    for label, value in [
        ("Всего сравнений WER/CER", len(all_wer)),
        ("Средний WER", round(float(np.mean(all_wer)), 4) if all_wer else None),
        ("Мин WER", round(float(np.min(all_wer)), 4) if all_wer else None),
        ("Макс WER", round(float(np.max(all_wer)), 4) if all_wer else None),
        ("Средний CER", round(float(np.mean(all_cer)), 4) if all_cer else None),
        ("Мин CER", round(float(np.min(all_cer)), 4) if all_cer else None),
        ("Макс CER", round(float(np.max(all_cer)), 4) if all_cer else None),
    ]:
        summary_ws.append([label, value])

    # Ширина колонок таблицы результатов - чтобы имена файлов не обрезались
    summary_ws.column_dimensions["A"].width = 30
    summary_ws.column_dimensions["B"].width = 28

    return wb


# ---------------------------------------------------------------------------
# Режим "один файл"
# ---------------------------------------------------------------------------

def run_single(args, input_path: Path) -> int:
    print("=" * 70)
    print("🎧 ОБРАБОТКА ОДНОГО ФАЙЛА")
    print("=" * 70)

    marks, segments, paths = process_single_audio(
        str(input_path), args.output_dir, args.model, args.device, args.compute_type,
        args.language, args.batch_size, args.chunk_duration, args.denoise, args.denoise_strength,
        args.hf_token, diarize=not args.no_diarize,
        num_speakers=args.num_speakers, min_speakers=args.min_speakers, max_speakers=args.max_speakers,
        tempo=args.tempo, overwrite=args.overwrite, suppress_numerals=args.suppress_numerals,
    )

    if segments is None:
        return 1

    print_preview(segments)

    print("\n✅ ГОТОВО")
    print(f"  Чанки:        {paths['chunks_dir']}")
    print(f"  Marks JSON:   {paths['marks_path']}")
    print(f"  Транскрипт:   {paths['txt_path']}")
    print(f"                {paths['json_path']}")
    return 0


# ---------------------------------------------------------------------------
# Режим "папка" (пакетная обработка + опционально метрики)
# ---------------------------------------------------------------------------

def run_batch(args, input_dir: Path) -> int:
    audio_files = []
    for ext in args.extensions:
        audio_files.extend(sorted(input_dir.glob(f"*{ext}")))

    if not audio_files:
        print(f"❌ Не найдено аудиофайлов в {input_dir}")
        return 1

    file_tag = build_file_tag(args.denoise, args.denoise_strength, args.model)

    print("=" * 70)
    print("🎵 ПАКЕТНАЯ ОБРАБОТКА АУДИО")
    print("=" * 70)
    print(f"Найдено файлов: {len(audio_files)}")
    print(f"Модель: {args.model} ({get_model_quality_label(args.model)})")
    print(f"Устройство: {args.device}")
    print(f"Тег файлов: {file_tag}")

    # Эталонные ответы и метрики - опционально, только если файл указан и существует
    resolved_filtered_answers = os.path.abspath(args.filtered_answers) if args.filtered_answers else None
    use_metrics = bool(args.filtered_answers) and os.path.exists(args.filtered_answers)

    if not args.filtered_answers:
        print("ℹ️  --filtered-answers не указан: Excel с метриками собираться НЕ будет "
              "(будут только транскрипты и чанки). Чтобы включить метрики, добавьте "
              "--filtered-answers путь/к/filtered_answers.xlsx")
    elif not use_metrics:
        print(f"⚠️  Файл с эталонами не найден: {resolved_filtered_answers}")
        print("   Excel с метриками собираться НЕ будет. Проверьте путь в --filtered-answers.")
    else:
        print(f"✓ Эталоны для метрик: {resolved_filtered_answers}")

    reference_data = {}
    if use_metrics:
        try:
            reference_data = load_reference_answers(
                args.filtered_answers, args.golden_track_col, args.golden_text_col,
            )
        except Exception as e:
            print(f"❌ Не удалось прочитать {resolved_filtered_answers}: {e}")
            print("   Ожидаются либо колонки 'file_name'+'OUTPUT:marks', либо колонка с "
                  "номером аудио дорожки + колонка со сплошным текстом транскрибации "
                  "(см. --golden-track-col/--golden-text-col). Метрики считаться не будут, "
                  "обработка аудио продолжится.")
            traceback.print_exc()
            use_metrics = False

    results_summary = []
    pipeline_diarized_texts: Dict[str, str] = {}
    pipeline_clean_texts: Dict[str, str] = {}

    for i, audio_path in enumerate(audio_files, 1):
        print("\n" + "=" * 70)
        print(f"📁 Файл {i}/{len(audio_files)}: {audio_path.name}")
        print("=" * 70)

        marks, segments, paths = process_single_audio(
            str(audio_path), args.output_dir, args.model, args.device, args.compute_type,
            args.language, args.batch_size, args.chunk_duration, args.denoise, args.denoise_strength,
            args.hf_token, diarize=not args.no_diarize,
            num_speakers=args.num_speakers, min_speakers=args.min_speakers, max_speakers=args.max_speakers,
            tempo=args.tempo, overwrite=args.overwrite, suppress_numerals=args.suppress_numerals,
        )

        if marks is None:
            results_summary.append({"file_name": audio_path.name, "status": "error"})
            continue

        # "Изначальный" текст пайплайна (с диаризацией и таймкодами, пометки не убраны)
        # и очищенный текст (без пометок) - метрики считаются только по очищенному
        pipeline_diarized_texts[audio_path.name] = format_pipeline_diarized(segments)
        pipeline_clean_texts[audio_path.name] = extract_clean_text_from_segments(segments)

        if use_metrics and audio_path.name in reference_data:
            print(f"\n📊 Расчёт метрик для {audio_path.name}")
            metrics = calculate_metrics(pipeline_clean_texts[audio_path.name], reference_data[audio_path.name])
            results_summary.append({"file_name": audio_path.name, "status": "success", "metrics": metrics})

            wer_mean, cer_mean = metrics.get("wer_mean"), metrics.get("cer_mean")
            print(f"  WER: {wer_mean:.4f}" if wer_mean is not None else "  WER: N/A")
            print(f"  CER: {cer_mean:.4f}" if cer_mean is not None else "  CER: N/A")
        else:
            if use_metrics:
                print(f"⚠️  Нет эталонных данных для {audio_path.name}")
            status = "no_reference" if use_metrics else "processed"
            results_summary.append({"file_name": audio_path.name, "status": status})

    print("\n" + "=" * 70)
    print("📈 ИТОГОВАЯ СТАТИСТИКА")
    print("=" * 70)
    print(f"Обработано файлов: {len(audio_files)}")
    print(f"Успешно: {sum(1 for r in results_summary if r['status'] in ('success', 'processed'))}")
    print(f"Ошибки: {sum(1 for r in results_summary if r['status'] == 'error')}")

    if use_metrics:
        no_ref = sum(1 for r in results_summary if r["status"] == "no_reference")
        success = sum(1 for r in results_summary if r["status"] == "success")
        errors = sum(1 for r in results_summary if r["status"] == "error")
        print(f"Без эталона: {no_ref}")

        metrics_dir = os.path.join(args.output_dir, "metrics")
        os.makedirs(metrics_dir, exist_ok=True)
        metrics_path = os.path.join(metrics_dir, f"metrics_summary_{file_tag}.xlsx")

        run_info = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model": args.model,
            "model_quality": get_model_quality_label(args.model),
            "denoise_enabled": args.denoise,
            "denoise_strength": args.denoise_strength if args.denoise else 0,
            "file_tag": file_tag,
            "total_files": len(audio_files),
            "success_count": success,
            "no_reference_count": no_ref,
            "error_count": errors,
        }

        try:
            wb = build_metrics_workbook(
                args.filtered_answers, pipeline_diarized_texts, pipeline_clean_texts,
                run_info, results_summary,
                track_col_override=args.golden_track_col, text_col_override=args.golden_text_col,
            )
            wb.save(metrics_path)
            print(f"\n✓ Метрики сохранены: {os.path.abspath(metrics_path)}")
        except Exception as e:
            print(f"\n❌ Не удалось собрать Excel с метриками: {e}")
            traceback.print_exc()
            print("   Транскрипты и чанки при этом сохранены успешно (см. выше).")

    print(f"\n✓ Чанки сохранены в:    {os.path.join(args.output_dir, 'chunks')}")
    print(f"✓ Результаты сохранены в: {os.path.join(args.output_dir, 'results')}")
    print("\n✅ ГОТОВО")
    return 0


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Единый пайплайн транскрибации, диаризации и оценки качества аудио",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("input", help="Аудиофайл ИЛИ папка с аудиофайлами")
    parser.add_argument("--output-dir", default="output", help="Базовая директория для результатов")
    parser.add_argument("--filtered-answers", default="data/golden/filtered_answers.xlsx",
                        help="(только для папки) Путь к файлу с эталонными ответами - если "
                             "указан и найден, будет собран Excel с метриками. Поддерживаются "
                             "2 формата: 'file_name'+'OUTPUT:marks' (по сегментам) или колонка "
                             "с номером аудио дорожки + колонка со сплошным текстом транскрибации "
                             "(имя файла выводится как '<номер> (1).mp3')")
    parser.add_argument("--golden-track-col", default=None,
                        help="(опционально, только для 'плоского' формата голдена) название "
                             "или буква колонки с номером аудио дорожки, если авто-определение "
                             "не сработало")
    parser.add_argument("--golden-text-col", default=None,
                        help="(опционально, только для 'плоского' формата голдена) название "
                             "или буква колонки со сплошным текстом транскрибации")
    parser.add_argument("--model", default="large-v3",
                        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--language", default="ru")
    parser.add_argument("--chunk-duration", type=int, default=10)
    parser.add_argument("--denoise", action="store_true", help="Включить шумоподавление")
    parser.add_argument("--denoise-strength", type=float, default=0.5)
    parser.add_argument("--tempo", type=float, default=1.0,
                        help="Изменение скорости речи перед распознаванием без изменения "
                             "высоты голоса (time-stretch через ffmpeg atempo). "
                             "1.0 = без изменений, 0.85 = на 15%% медленнее, 1.2 = на 20%% быстрее. "
                             "Тайм-коды в результатах пересчитываются обратно к реальному времени.")
    parser.add_argument("--no-diarize", action="store_true", help="Отключить диаризацию")
    parser.add_argument("--overwrite", action="store_true",
                        help="Пересчитать заново, даже если результат для этого файла "
                             "(с тем же тегом denoise/модели) уже есть на диске. По умолчанию "
                             "уже обработанные файлы пропускаются.")
    parser.add_argument("--suppress-numerals", action="store_true",
                        help="Запретить Whisper использовать цифровые токены при декодировании - "
                             "числа будут расшифрованы словами ('пятнадцать'), а не цифрами ('15'). "
                             "Полезно, если голден тоже пишет числа словами - метрики WER/CER "
                             "будут честнее без ручной нормализации текста.")
    parser.add_argument("--num-speakers", type=int, default=None)
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=None)
    parser.add_argument("--hf-token", default=DEFAULT_HF_TOKEN, help="Токен HuggingFace для диаризации")
    parser.add_argument("--extensions", nargs="+", default=[".mp3", ".wav", ".m4a", ".flac"],
                        help="(только для папки) расширения аудиофайлов для обработки")

    args = parser.parse_args()

    check_ffmpeg()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ Путь не найден: {input_path}")
        return 1

    if not args.no_diarize and not args.hf_token:
        print("❌ Для диаризации нужен HF токен: --hf-token или переменная окружения HF_TOKEN")
        print("   Либо запустите с --no-diarize")
        return 1

    os.makedirs(args.output_dir, exist_ok=True)

    if input_path.is_dir():
        return run_batch(args, input_path)
    return run_single(args, input_path)


if __name__ == "__main__":
    sys.exit(main())