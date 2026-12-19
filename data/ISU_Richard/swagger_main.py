#!/usr/bin/env python3
"""
Клиент для работы с Speech API (SmartSpeech)
Распознавание речи из аудиофайлов через REST API
С предобработкой: шумоподавление, нормализация, ресемплинг через ffmpeg
"""

import argparse
import json
import sys
import os
import shutil
import tempfile
import time
import subprocess
from pathlib import Path
from typing import Dict, Optional, Union, List
import numpy as np
from scipy.io import wavfile
from scipy import signal
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    import noisereduce as nr
    NOISEREDUCE_AVAILABLE = True
except ImportError:
    NOISEREDUCE_AVAILABLE = False

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False

# Импорты из swagger_diarization_addon для диаризации и форматирования
try:
    from swagger_diarization_addon import (
        diarize_audio,
        assign_speakers_to_transcript,
        format_time,
        print_transcript_preview,
        save_transcript_txt,
        save_results_to_excel,
        process_with_diarization,
    )
    DIARIZATION_AVAILABLE = True
except ImportError:
    DIARIZATION_AVAILABLE = False
    print("⚠️  swagger_diarization_addon не найден - диаризация будет недоступна")


# ---------------------------------------------------------------------------
# Утилиты форматирования вывода
# ---------------------------------------------------------------------------

def print_section(title: str):
    """Печать заголовка секции с разделителем"""
    print("\n" + "=" * 70)
    print(f"{title}")
    print("=" * 70)


def build_file_tag(denoise: bool, denoise_strength: float, model: str) -> str:
    """
    Создает тег для именования файлов вида 'dn09_general'

    Args:
        denoise: Включено ли шумоподавление
        denoise_strength: Сила шумоподавления (0.0-1.0)
        model: Название модели распознавания

    Returns:
        Строка-тег, например 'dn09_general' или 'dn00_general'
    """
    denoise_val = denoise_strength if denoise else 0.0
    denoise_str = f"{denoise_val:.1f}".replace(".", "")
    return f"dn{denoise_str}_{model}"


# ---------------------------------------------------------------------------
# ffmpeg утилиты (как в audio_pipeline.py)
# ---------------------------------------------------------------------------

def check_ffmpeg():
    """Проверка наличия ffmpeg в системе"""
    if shutil.which("ffmpeg") is None:
        print("⚠️  ffmpeg не найден в системе!")
        print("   Установите: apt install ffmpeg / brew install ffmpeg / choco install ffmpeg")
        print("   Без ffmpeg работа только с WAV файлами.")
        return False
    return True


def _build_atempo_chain(tempo: float) -> str:
    """
    ffmpeg-фильтр atempo меняет скорость звука БЕЗ изменения высоты голоса,
    но поддерживает только диапазон 0.5-2.0 за один фильтр.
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
    tempo - изменение скорости речи БЕЗ изменения высоты голоса.
    """
    if not check_ffmpeg():
        raise RuntimeError("ffmpeg не найден")

    print(f"  🔄 Конвертация {Path(input_path).suffix} → WAV 16kHz mono...")

    cmd = ["ffmpeg", "-i", input_path]

    if tempo != 1.0:
        atempo_chain = _build_atempo_chain(tempo)
        cmd += ["-filter:a", atempo_chain]
        print(f"     Изменение скорости: tempo={tempo}")

    cmd += [
        "-ar", "16000",        # Sample rate 16kHz
        "-ac", "1",            # Mono
        "-sample_fmt", "s16",  # 16-bit PCM
        "-y",                  # Overwrite output
        output_path,
    ]

    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return output_path
    except subprocess.CalledProcessError as e:
        print(f"  ❌ Ошибка ffmpeg: {e.stderr.decode()}")
        raise


# ---------------------------------------------------------------------------
# Препроцессинг аудио (обновлённый с ffmpeg)
# ---------------------------------------------------------------------------

class AudioPreprocessor:
    """Препроцессинг аудио: конвертация через ffmpeg, шумоподавление, нормализация"""

    def __init__(self, enable_denoise: bool = False, denoise_strength: float = 0.5, tempo: float = 1.0):
        self.enable_denoise = enable_denoise
        self.denoise_strength = denoise_strength
        self.tempo = tempo
        self.has_ffmpeg = check_ffmpeg()

    def load_audio(self, path: str):
        """Загрузка аудио из файла"""
        path_str = str(path)
        file_ext = Path(path_str).suffix.lower()

        try:
            # Для WAV используем scipy
            if file_ext == '.wav':
                sr, audio = wavfile.read(path_str)
                if len(audio.shape) == 2:
                    audio = audio.mean(axis=1).astype(audio.dtype)
                if audio.dtype == np.int16:
                    audio = audio.astype(np.float32) / 32768.0
                elif audio.dtype == np.int32:
                    audio = audio.astype(np.float32) / 2147483648.0
                elif audio.dtype != np.float32:
                    audio = audio.astype(np.float32)
                return audio, sr

            # Для других форматов используем librosa
            elif LIBROSA_AVAILABLE:
                audio, sr = librosa.load(path_str, sr=None, mono=True)
                return audio, sr

            else:
                raise ValueError(
                    f"Формат {file_ext} не поддерживается без librosa.\n"
                    "Установите: pip install librosa"
                )

        except Exception as e:
            raise ValueError(f"Ошибка загрузки аудио: {e}")

    def normalize_volume(self, audio: np.ndarray) -> np.ndarray:
        """Нормализация громкости"""
        # Аудио в float32
        max_val = np.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val * 0.9
        return audio

    def reduce_noise(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Шумоподавление"""
        if not NOISEREDUCE_AVAILABLE:
            print("  ⚠️  noisereduce не установлен, пропускаем шумоподавление")
            return audio
        print("  🔇 Применение шумоподавления...")
        reduced = nr.reduce_noise(
            y=audio,
            sr=sample_rate,
            stationary=True,
            prop_decrease=self.denoise_strength,
        )
        return reduced

    def preprocess(self, input_path: str, output_path: str, verbose: bool = True) -> str:
        """Полная предобработка аудио с использованием ffmpeg.

        Всегда идёт через ffmpeg (как в audio_pipeline.py), независимо от
        входного формата - это даёт одинаковое качество ресемплинга/микширования
        каналов для WAV и остальных форматов. librosa/scipy используются ТОЛЬКО
        как аварийный запасной вариант, если ffmpeg не найден в системе вообще
        (тогда --tempo не применяется - atempo это фильтр именно ffmpeg)."""
        if verbose:
            print_section("📋 ПРЕПРОЦЕССИНГ АУДИО")

        if self.has_ffmpeg:
            temp_wav = output_path.replace(".wav", "_temp_ffmpeg.wav")
            convert_to_wav_ffmpeg(input_path, temp_wav, tempo=self.tempo)

            sr, audio = wavfile.read(temp_wav)
            audio = audio.astype(np.float32) / 32768.0 if audio.dtype == np.int16 else audio.astype(np.float32)

            if os.path.exists(temp_wav):
                os.remove(temp_wav)
        else:
            if verbose:
                print("  ⚠️  ffmpeg недоступен, используем librosa/scipy (без tempo)")
            audio, sr = self.load_audio(input_path)
            if sr != 16000:
                num_samples = int(len(audio) * 16000 / sr)
                audio = signal.resample(audio, num_samples)
                sr = 16000

        if verbose:
            print(f"  ✓ Загружено: {len(audio)/sr:.1f}с, {sr}Hz")

        # Шумоподавление
        if self.enable_denoise:
            audio = self.reduce_noise(audio, sr)

        # Нормализация
        audio = self.normalize_volume(audio)
        if verbose:
            print("  ✓ Громкость нормализована")

        # Конвертируем в int16 для сохранения в WAV
        audio_int16 = (audio * 32767).astype(np.int16)

        # Сохранение
        wavfile.write(output_path, sr, audio_int16)
        if verbose:
            print(f"  ✓ Сохранено: {output_path}")

        return output_path


# ---------------------------------------------------------------------------
# Чанкирование аудио
# ---------------------------------------------------------------------------

class AudioChunker:
    """Разбивка аудио на чанки по падению амплитуды"""

    def __init__(
            self,
            target_duration: int = 60,
            silence_thresh_percentile: int = 20,
            min_silence_len: float = 0.5,
    ):
        self.target_duration = target_duration
        self.silence_thresh_percentile = silence_thresh_percentile
        self.min_silence_len = min_silence_len

    def find_silence_moments(self, audio: np.ndarray, sample_rate: int) -> List[Dict]:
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
                    silences.append({'start': start_ms, 'end': end_ms})
                in_silence = False

        return silences

    def find_split_points(self, silences: List[Dict], duration_ms: int) -> List[int]:
        """Находит точки разбиения на чанки"""
        target_ms = self.target_duration * 1000
        min_chunk_ms = int(self.target_duration * 500)  # 50% от target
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
            min_distance = float('inf')
            for silence in silences:
                silence_middle = (silence['start'] + silence['end']) // 2
                chunk_duration = silence_middle - current_pos
                if min_chunk_ms <= chunk_duration <= max_chunk_ms:
                    if silence['start'] > current_pos:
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

    def create_chunks(self, audio_path: str, chunks_dir: str) -> List[Dict]:
        """Создаёт wav-файлы чанков в chunks_dir (создаётся, если не существует),
        возвращает список {path, offset_ms}. chunks_dir - точная целевая папка,
        вызывающий код отвечает за её именование (например, под конкретный файл)."""
        print_section("✂️  РАЗБИВКА НА ЧАНКИ")

        sr, audio = wavfile.read(audio_path)
        duration_ms = int(len(audio) / sr * 1000)

        chunks_dir = Path(chunks_dir)
        chunks_dir.mkdir(parents=True, exist_ok=True)

        # Для коротких файлов не разбиваем - но всё равно копируем в chunks_dir,
        # чтобы поведение (постоянное хранение чанков) было одинаковым всегда
        if duration_ms < self.target_duration * 1000:
            print(f"  ✓ Файл короткий ({duration_ms/1000:.1f}с), разбивка не требуется")
            single_chunk_path = chunks_dir / "chunk_0000.wav"
            wavfile.write(str(single_chunk_path), sr, audio)
            return [{"path": str(single_chunk_path), "offset_ms": 0}]

        silences = self.find_silence_moments(audio, sr)
        split_points = self.find_split_points(silences, duration_ms)

        chunks = []
        for i in range(len(split_points) - 1):
            start_ms, end_ms = split_points[i], split_points[i + 1]
            duration_s = (end_ms - start_ms) / 1000
            start_sample = int(start_ms / 1000 * sr)
            end_sample = int(end_ms / 1000 * sr)
            chunk_audio = audio[start_sample:end_sample]

            chunk_path = chunks_dir / f"chunk_{i:04d}.wav"
            wavfile.write(str(chunk_path), sr, chunk_audio)
            chunks.append({"path": str(chunk_path), "offset_ms": start_ms})
            print(f"  Чанк {i+1}: {duration_s:.1f}с")

        print(f"  ✓ Создано чанков: {len(chunks)} (сохранены в {chunks_dir})")
        return chunks


class SpeechAPIClient:
    """Клиент для работы с Speech API"""

    def __init__(self, base_url: str = "https://tagme.ift.delta.sbrf.ru",
                 api_token: Optional[str] = None,
                 verify_ssl: bool = False):
        """
        Инициализация клиента Speech API

        Args:
            base_url: Базовый URL API
            api_token: Токен авторизации (если требуется)
            verify_ssl: Проверять SSL сертификаты (по умолчанию False - для
                внутренних сетей с самоподписанными сертификатами)
        """
        self.base_url = base_url.rstrip('/')
        self.api_token = api_token
        self.verify_ssl = verify_ssl

        # Настройка сессии с retry
        self.session = requests.Session()
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

        # Добавление заголовков авторизации
        if self.api_token:
            self.session.headers.update({
                'Authorization': f'Bearer {self.api_token}'
            })

    def recognize_audio(
            self,
            audio_path: Union[str, Path],
            sample_rate: int = 16000,
            encoding: str = "wav",
            language: str = "ru-RU",
            model: str = "general",
            enable_multi_utterance: bool = True,
            hypotheses_count: int = 1,
            streaming: bool = False,
            additional_options: Optional[Dict] = None,
            max_retries: int = 3,
            retry_delay: float = 2.0
    ) -> Dict:
        """
        Распознавание речи из аудиофайла

        Args:
            audio_path: Путь к аудиофайлу
            sample_rate: Частота дискретизации (8000-96000 Hz)
            encoding: Кодировка аудио (pcm_s16le, opus, mp3, flac, alaw, mulaw, wav)
            language: Язык (ru-RU, en-US, kk-KZ, ky-KG, uz-UZ)
            model: Модель распознавания (general и др.)
            enable_multi_utterance: Распознавание нескольких предложений
            hypotheses_count: Количество альтернативных гипотез (0-10)
            streaming: Использовать streaming режим
            additional_options: Дополнительные параметры
            max_retries: Максимальное количество повторных попыток при ошибке
            retry_delay: Задержка между попытками (секунды)

        Returns:
            Словарь с результатами распознавания
        """
        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(f"Аудиофайл не найден: {audio_path}")

        # Подготовка опций распознавания
        options = {
            "sample_rate": sample_rate,
            "encoding": encoding,
            "language": language,
            "model": model,
            "enable_multi_utterance": enable_multi_utterance,
            "hypotheses_count": hypotheses_count,
        }

        # Добавление дополнительных опций
        if additional_options:
            options.update(additional_options)

        # Подготовка запроса
        url = f"{self.base_url}/api/v0/speech/asr"

        # Параметры запроса
        params = {}
        if streaming:
            params['streaming'] = 'true'

        # Открытие файла и отправка запроса с retry
        for attempt in range(max_retries):
            try:
                with open(audio_path, 'rb') as audio_file:
                    files = {
                        'file': (audio_path.name, audio_file, 'application/octet-stream')
                    }
                    data = {
                        'options': json.dumps(options)
                    }

                    response = self.session.post(
                        url,
                        params=params,
                        files=files,
                        data=data,
                        verify=self.verify_ssl,
                        timeout=300  # 5 минут таймаут
                    )
                    response.raise_for_status()
                    return response.json()

            except requests.exceptions.HTTPError as e:
                if attempt < max_retries - 1:
                    # Проверяем, стоит ли повторять (Internal errors, 429, 5xx)
                    if response.status_code in [429, 500, 502, 503, 504] or \
                            (response.status_code == 400 and "Internal" in response.text):
                        print(f"  ⚠️  Ошибка {response.status_code}, повтор через {retry_delay}с (попытка {attempt + 1}/{max_retries})...")
                        time.sleep(retry_delay)
                        continue
                # Последняя попытка или неповторяемая ошибка
                print(f"Ошибка HTTP: {e}")
                print(f"Ответ сервера: {response.text}")
                raise
            except requests.exceptions.RequestException as e:
                if attempt < max_retries - 1:
                    print(f"  ⚠️  Ошибка сети, повтор через {retry_delay}с (попытка {attempt + 1}/{max_retries})...")
                    time.sleep(retry_delay)
                    continue
                print(f"Ошибка запроса: {e}")
                raise

        # Если все попытки исчерпаны
        raise Exception(f"Не удалось распознать файл после {max_retries} попыток")

    def recognize_batch(
            self,
            audio_files: List[Union[str, Path]],
            output_format: str = "json",
            output_dir: str = "output",
            enable_preprocessing: bool = False,
            enable_denoise: bool = False,
            denoise_strength: float = 0.5,
            enable_chunking: bool = False,
            chunk_duration: int = 60,
            request_delay: float = 1.0,
            hf_token: Optional[str] = None,
            num_speakers: Optional[int] = None,
            min_speakers: Optional[int] = None,
            max_speakers: Optional[int] = None,
            no_diarize: bool = False,
            output_excel: Optional[str] = None,
            **kwargs
    ) -> List[Dict]:
        """
        Распознавание одного или нескольких аудиофайлов (используется и для
        одного файла, и для batch-режима - общий код путь для обоих).

        Чанки сохраняются НАВСЕГДА в <output_dir>/chunks/<file>_<tag>/ и не
        удаляются. Удаляется только промежуточный препроцессированный wav
        (лежит во временной директории на время обработки ОДНОГО файла).

        Args:
            audio_files: Список путей к аудиофайлам
            output_format: Формат вывода (json, text)
            output_dir: Базовая директория для чанков и результатов (txt)
            enable_preprocessing: Включить предобработку (ресемплинг, нормализация)
            enable_denoise: Включить шумоподавление
            denoise_strength: Сила шумоподавления (0.0-1.0)
            enable_chunking: Разбивать длинные файлы на чанки
            chunk_duration: Длительность чанка в секундах (по умолчанию 60)
            request_delay: Задержка между запросами к API (секунды)
            hf_token: HuggingFace токен для диаризации
            num_speakers: Точное количество спикеров
            min_speakers: Минимальное количество спикеров
            max_speakers: Максимальное количество спикеров
            no_diarize: Отключить диаризацию
            output_excel: Путь для сохранения результатов в Excel
            **kwargs: Дополнительные параметры для recognize_audio

        Returns:
            Список результатов распознавания
        """
        results = []

        model = kwargs.get('model', 'general')
        file_tag = build_file_tag(enable_denoise, denoise_strength, model)

        results_dir = os.path.join(output_dir, "results")
        os.makedirs(results_dir, exist_ok=True)

        chunker = AudioChunker(target_duration=chunk_duration) if enable_chunking else None

        # Проверяем доступность и настройку диаризации
        use_diarization = bool(not no_diarize and hf_token and DIARIZATION_AVAILABLE)
        if not no_diarize and hf_token and not DIARIZATION_AVAILABLE:
            print("⚠️  Диаризация запрошена, но swagger_diarization_addon недоступен")
            print("   Обработка продолжится без диаризации\n")
        if not no_diarize and not hf_token:
            print("⚠️  Диаризация не отключена (--no-diarize не передан), но не указан "
                  "--hf-token - диаризация будет пропущена\n")

        for i, audio_path in enumerate(audio_files, 1):
            audio_path = Path(audio_path)
            base_name = audio_path.stem
            print(f"[{i}/{len(audio_files)}] Обработка: {audio_path.name}")

            try:
                # Препроцессинг и диаризация используют один и тот же
                # препроцессированный файл, поэтому диаризация выполняется
                # ДО удаления временной директории с ним. Чанки при этом
                # пишутся сразу в постоянную output_dir/chunks/... и временную
                # директорию не переживают её удаление.
                with tempfile.TemporaryDirectory(prefix=f"preprocess_{base_name}_") as tmp_dir:
                    audio_to_process = str(audio_path)

                    if enable_preprocessing:
                        preprocessor = AudioPreprocessor(
                            enable_denoise, denoise_strength, tempo=kwargs.get('tempo', 1.0)
                        )
                        preprocessed_path = os.path.join(tmp_dir, f"{base_name}_preprocessed.wav")
                        audio_to_process = preprocessor.preprocess(
                            str(audio_path), preprocessed_path, verbose=False
                        )
                        print("  ✓ Предобработка завершена")

                    if enable_chunking and chunker:
                        chunks_dir = os.path.join(output_dir, "chunks", f"{base_name}_{file_tag}")
                        chunks = chunker.create_chunks(audio_to_process, chunks_dir)
                    else:
                        chunks = [{"path": audio_to_process, "offset_ms": 0}]

                    chunk_results = []
                    recognition_kwargs = kwargs.copy()
                    recognition_kwargs.pop('tempo', None)  # tempo уже применён при препроцессинге

                    # После предобработки файл становится WAV 16kHz
                    if enable_preprocessing:
                        recognition_kwargs['encoding'] = 'wav'
                        recognition_kwargs['sample_rate'] = 16000

                    for chunk_idx, chunk in enumerate(chunks):
                        if len(chunks) > 1:
                            print(f"  📝 Чанк {chunk_idx + 1}/{len(chunks)}...", end=" ")

                        result = self.recognize_audio(chunk['path'], **recognition_kwargs)
                        chunk_results.append({
                            'result': result,
                            'offset_ms': chunk['offset_ms']
                        })

                        if len(chunks) > 1:
                            text = self._extract_text(result)
                            preview = text[:50] + "..." if len(text) > 50 else text
                            print(f"'{preview}'")

                        if chunk_idx < len(chunks) - 1 and request_delay > 0:
                            time.sleep(request_delay)

                    if len(chunks) > 1:
                        merged_result = self._merge_chunk_results(chunk_results)
                    else:
                        merged_result = chunk_results[0]['result']

                    if use_diarization:
                        print_section("🎙️  ДИАРИЗАЦИЯ")
                        try:
                            merged_result = process_with_diarization(
                                str(audio_path),
                                merged_result,
                                hf_token,
                                preprocessed_audio_path=audio_to_process,
                                num_speakers=num_speakers
                            )
                        except Exception as e:
                            print(f"  ⚠️  Ошибка диаризации: {e}")
                            print("  Продолжаем без диаризации...")
                # временная директория с препроцессированным wav удалена здесь;
                # чанки в output_dir/chunks/... остаются на диске

                if merged_result.get('utterances'):
                    print_transcript_preview(merged_result['utterances'], max_lines=15)

                txt_path = os.path.join(results_dir, f"{base_name}_{file_tag}.txt")
                if merged_result.get('utterances'):
                    save_transcript_txt(merged_result['utterances'], txt_path)

                results.append({
                    'filename': audio_path.name,
                    'filepath': str(audio_path),
                    'success': True,
                    'chunks_count': len(chunks),
                    'result': merged_result
                })

                if output_format == "text":
                    text = self._extract_text(merged_result)
                    print(f"\n  ✓ Текст распознан: {len(text)} символов")

                if i < len(audio_files) and request_delay > 0:
                    time.sleep(request_delay)

            except Exception as e:
                print(f"  Ошибка: {e}")
                results.append({
                    'filename': audio_path.name,
                    'filepath': str(audio_path),
                    'success': False,
                    'error': str(e)
                })

        if output_excel and results:
            run_params = {
                'Модель': model,
                'Шумоподавление': 'Да' if enable_denoise else 'Нет',
                'Сила шумоподавления': denoise_strength if enable_denoise else 0,
                'Длительность чанка (сек)': chunk_duration if enable_chunking else 'Не используется',
                'Диаризация': 'Да' if use_diarization else 'Нет',
                'Тег файлов': file_tag,
                'Всего файлов': len(audio_files),
                'Успешно обработано': sum(1 for r in results if r.get('success')),
                'Ошибок': sum(1 for r in results if not r.get('success')),
            }
            save_results_to_excel(results, output_excel, run_params)

        return results

    @staticmethod
    def _extract_text(result: Dict) -> str:
        """
        Извлечение текста из результата распознавания

        Args:
            result: Результат от API

        Returns:
            Распознанный текст
        """
        # Попытка извлечь текст из разных возможных структур ответа
        if isinstance(result, dict):
            # Проверяем различные возможные поля
            if 'text' in result:
                return result['text']
            if 'results' in result and result['results']:
                if isinstance(result['results'], list) and len(result['results']) > 0:
                    first_result = result['results'][0]
                    if isinstance(first_result, dict):
                        if 'alternatives' in first_result and first_result['alternatives']:
                            return first_result['alternatives'][0].get('transcript', '')
                        if 'text' in first_result:
                            return first_result['text']
            if 'response' in result:
                return SpeechAPIClient._extract_text(result['response'])

        return str(result)

    @staticmethod
    def _merge_chunk_results(chunk_results: List[Dict]) -> Dict:
        """
        Склеивает результаты распознавания нескольких чанков в один результат

        Args:
            chunk_results: Список результатов API для каждого чанка

        Returns:
            Объединённый результат
        """
        if not chunk_results:
            return {"text": "", "utterances": []}

        if len(chunk_results) == 1:
            return chunk_results[0]['result']

        # Объединяем тексты
        all_texts = []
        all_utterances = []

        for chunk_data in chunk_results:
            result = chunk_data['result']
            offset_ms = chunk_data['offset_ms']

            # Добавляем текст
            text = result.get('text', '')
            if text:
                all_texts.append(text)

            # Объединяем utterances с корректировкой временных меток
            utterances = result.get('utterances', [])
            for utt in utterances:
                utt_copy = utt.copy()
                if 'start_ms' in utt_copy:
                    utt_copy['start_ms'] += offset_ms
                if 'end_ms' in utt_copy:
                    utt_copy['end_ms'] += offset_ms

                # Корректируем временные метки в словах
                if 'words' in utt_copy:
                    words_copy = []
                    for word in utt_copy['words']:
                        word_copy = word.copy()
                        if 'start_ms' in word_copy:
                            word_copy['start_ms'] += offset_ms
                        if 'end_ms' in word_copy:
                            word_copy['end_ms'] += offset_ms
                        words_copy.append(word_copy)
                    utt_copy['words'] = words_copy

                all_utterances.append(utt_copy)

        # Формируем объединённый результат
        merged = {
            'text': ' '.join(all_texts),
            'utterances': all_utterances,
        }

        # Копируем метаинформацию из первого чанка
        if chunk_results and 'result' in chunk_results[0]:
            first_result = chunk_results[0]['result']
            if 'backend_info' in first_result:
                merged['backend_info'] = first_result['backend_info']

        return merged


def get_token_from_config(config_path: str) -> str:
    """Получает Bearer-токен из конфигурационного файла через crowd_sdk."""
    # Пробуем импортировать из разных вариантов пакета
    TagmeClientAdvanced = None


    from crowd_sdk.tagme import TagmeClientAdvanced


    cfg_path = Path(config_path).resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    client = TagmeClientAdvanced(str(cfg_path))
    return client.client.token


def main():
    parser = argparse.ArgumentParser(
        description='Клиент для распознавания речи через Speech API (SmartSpeech)'
    )

    # Основные параметры
    parser.add_argument(
        'audio',
        help='Путь к аудиофайлу или директории с аудиофайлами'
    )
    parser.add_argument(
        '--config',
        help='Путь к ml_config.cfg для автоматического получения токена'
    )
    parser.add_argument(
        '--base-url',
        default='https://tagme.ift.delta.sbrf.ru',
        help='Базовый URL API (по умолчанию: https://tagme.ift.delta.sbrf.ru)'
    )
    parser.add_argument(
        '--token',
        help='API токен для авторизации'
    )
    parser.add_argument(
        '--ssl-verify',
        action='store_true',
        help='Включить проверку SSL сертификатов (по умолчанию отключена - '
             'для внутренних сетей с самоподписанными сертификатами)'
    )

    # Параметры распознавания
    parser.add_argument(
        '--sample-rate',
        type=int,
        default=16000,
        help='Частота дискретизации (8000-96000 Hz, по умолчанию: 16000)'
    )
    parser.add_argument(
        '--encoding',
        default='wav',
        choices=['wav', 'pcm_s16le', 'opus', 'mp3', 'flac', 'alaw', 'mulaw'],
        help='Кодировка аудио (по умолчанию: wav)'
    )
    parser.add_argument(
        '--language',
        default='ru-RU',
        choices=['ru-RU', 'en-US', 'kk-KZ', 'ky-KG', 'uz-UZ'],
        help='Язык распознавания (по умолчанию: ru-RU)'
    )
    parser.add_argument(
        '--model',
        default='general',
        help='Модель распознавания (по умолчанию: general)'
    )
    parser.add_argument(
        '--hypotheses-count',
        type=int,
        default=1,
        help='Количество альтернативных гипотез (0-10, по умолчанию: 1)'
    )
    parser.add_argument(
        '--streaming',
        action='store_true',
        help='Использовать streaming режим'
    )

    # Параметры предобработки
    parser.add_argument(
        '--preprocess',
        action='store_true',
        help='Включить предобработку аудио (ресемплинг в 16kHz, нормализация)'
    )
    parser.add_argument(
        '--denoise',
        action='store_true',
        help='Включить шумоподавление (требует noisereduce: pip install noisereduce)'
    )
    parser.add_argument(
        '--denoise-strength',
        type=float,
        default=0.5,
        help='Сила шумоподавления 0.0-1.0 (по умолчанию: 0.5)'
    )
    parser.add_argument(
        '--tempo',
        type=float,
        default=1.0,
        help='Изменение скорости речи без изменения высоты (через ffmpeg atempo). '
             '1.0 = без изменений, 0.85 = на 15%% медленнее, 1.2 = на 20%% быстрее'
    )

    # Параметры чанкирования
    parser.add_argument(
        '--chunking',
        action='store_true',
        help='Разбивать длинные файлы на чанки (рекомендуется для файлов >5 мин)'
    )
    parser.add_argument(
        '--chunk-duration',
        type=int,
        default=10,
        help='Длительность чанка в секундах (по умолчанию: 60)'
    )

    # Параметры диаризации
    parser.add_argument(
        '--hf-token',
        help='HuggingFace токен для диаризации (pyannote.audio)'
    )
    parser.add_argument(
        '--num-speakers',
        type=int,
        help='Точное количество спикеров (для диаризации)'
    )
    parser.add_argument(
        '--min-speakers',
        type=int,
        help='Минимальное количество спикеров (для диаризации)'
    )
    parser.add_argument(
        '--max-speakers',
        type=int,
        help='Максимальное количество спикеров (для диаризации)'
    )
    parser.add_argument(
        '--no-diarize',
        action='store_true',
        help='Отключить диаризацию (определение спикеров)'
    )

    # Параметры retry и rate limiting
    parser.add_argument(
        '--request-delay',
        type=float,
        default=1.0,
        help='Задержка между запросами в batch режиме (секунды, по умолчанию: 1.0)'
    )
    parser.add_argument(
        '--max-retries',
        type=int,
        default=3,
        help='Максимальное количество повторных попыток при ошибке (по умолчанию: 3)'
    )
    parser.add_argument(
        '--retry-delay',
        type=float,
        default=2.0,
        help='Задержка между повторными попытками (секунды, по умолчанию: 2.0)'
    )

    # Опции вывода
    parser.add_argument(
        '--output',
        '-o',
        help='Сохранить результаты в JSON файл'
    )
    parser.add_argument(
        '--output-format',
        choices=['json', 'text'],
        default='text',
        help='Формат вывода результатов (по умолчанию: text)'
    )
    parser.add_argument(
        '--output-dir',
        default='output',
        help='Базовая директория для чанков и результатов (txt) (по умолчанию: output)'
    )
    parser.add_argument(
        '--output-excel',
        default='data/output/swagger/results.xlsx',
        help='Путь для сохранения результатов в Excel'
    )
    parser.add_argument(
        '--batch',
        action='store_true',
        help='Обработать все аудиофайлы в директории (batch режим)'
    )

    args = parser.parse_args()

    # Получение токена
    api_token = args.token

    # Если токен не передан, но указан конфиг - получаем токен из конфига
    if not api_token and args.config:
        try:
            api_token = get_token_from_config(args.config)
            print("✓ Токен получен из конфига")
        except Exception as e:
            print(f"Ошибка получения токена из конфига: {e}")
            sys.exit(1)

    # Создание клиента
    client = SpeechAPIClient(
        base_url=args.base_url,
        api_token=api_token,
        verify_ssl=args.ssl_verify
    )

    # Параметры распознавания
    recognition_params = {
        'sample_rate': args.sample_rate,
        'encoding': args.encoding,
        'language': args.language,
        'model': args.model,
        'hypotheses_count': args.hypotheses_count,
        'streaming': args.streaming,
        'max_retries': args.max_retries,
        'retry_delay': args.retry_delay,
    }

    # Параметры предобработки
    preprocessing_params = {
        'enable_preprocessing': args.preprocess or args.denoise,
        'enable_denoise': args.denoise,
        'denoise_strength': args.denoise_strength,
        'enable_chunking': args.chunking,
        'chunk_duration': args.chunk_duration,
        'request_delay': args.request_delay,
        'tempo': args.tempo,
    }

    # Вывод информации о включённых опциях
    if preprocessing_params['enable_preprocessing'] or preprocessing_params['enable_chunking']:
        print("🔧 Опции обработки:")
        if args.denoise:
            if NOISEREDUCE_AVAILABLE:
                print(f"  ✓ Шумоподавление (сила: {args.denoise_strength})")
            else:
                print("  ⚠️  Шумоподавление: библиотека noisereduce не установлена")
                print("     Установите: pip install noisereduce scipy numpy")
        if preprocessing_params['enable_preprocessing']:
            print("  ✓ Ресемплинг в 16kHz")
            print("  ✓ Нормализация громкости")
        if args.chunking:
            print(f"  ✓ Чанкирование (по {args.chunk_duration}с)")
        print()

    audio_path = Path(args.audio)

    if args.batch and not audio_path.is_dir():
        print("Ошибка: для batch режима укажите директорию")
        sys.exit(1)

    if audio_path.is_dir():
        audio_extensions = ['.wav', '.mp3', '.opus', '.flac', '.ogg']
        audio_files = []
        for ext in audio_extensions:
            audio_files.extend(audio_path.glob(f'*{ext}'))

        if not audio_files:
            print(f"Аудиофайлы не найдены в директории: {audio_path}")
            sys.exit(1)
    elif audio_path.is_file():
        audio_files = [audio_path]
    else:
        print(f"Ошибка: путь не найден: {audio_path}")
        sys.exit(1)

    print(f"Найдено файлов: {len(audio_files)}\n")

    # Единый код путь для одного файла и для папки - чанкинг и диаризация
    # теперь работают одинаково в обоих случаях
    results = client.recognize_batch(
        audio_files,
        output_format=args.output_format,
        output_dir=args.output_dir,
        hf_token=args.hf_token,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        no_diarize=args.no_diarize,
        output_excel=args.output_excel,
        **recognition_params,
        **preprocessing_params
    )

    # Сохранение результатов
    if args.output:
        output_path = Path(args.output)
        payload = results[0] if len(results) == 1 else results
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"\nРезультаты сохранены в: {output_path}")

    # Для одного файла в текстовом режиме дополнительно печатаем сам текст
    if len(results) == 1 and args.output_format == 'text':
        r = results[0]
        if r.get('success'):
            text = client._extract_text(r['result'])
            print("\nРезультат распознавания:")
            print("-" * 60)
            print(text)
            print("-" * 60)
        else:
            print(f"\nОшибка при распознавании: {r.get('error')}")
            sys.exit(1)
    elif len(results) == 1 and args.output_format == 'json':
        print(json.dumps(results[0].get('result', results[0]), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()