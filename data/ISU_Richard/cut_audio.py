#!/usr/bin/env python3
"""
Разбивка аудио на чанки по методу ЮMoney:
- Разбивка по падению амплитуды (моменты тишины)
- Целевая длина ~30 секунд
- Не разрезает слова и фразы
- Опциональное шумоподавление через noisereduce

Зависимости:
    pip install numpy scipy noisereduce

Работает БЕЗ ffmpeg, ML-моделей, регистраций и токенов!
Только для WAV файлов (входной и выходной формат).
"""

import argparse
import os
import wave
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.io import wavfile

try:
    import noisereduce as nr
    NOISEREDUCE_AVAILABLE = True
except ImportError:
    NOISEREDUCE_AVAILABLE = False


class AmplitudeBasedSplitter:
    """Разбивка по падению амплитуды (метод ЮMoney)"""

    def __init__(
        self,
        target_duration: int = 30,
        silence_thresh_percentile: int = 20,
        min_silence_len: float = 0.5,
        enable_noise_reduction: bool = False,
        noise_reduction_strength: float = 0.5
    ):
        """
        Args:
            target_duration: Целевая длина чанка в секундах
            silence_thresh_percentile: Процентиль для определения порога тишины (0-100)
            min_silence_len: Минимальная длина паузы в секундах
            enable_noise_reduction: Включить шумоподавление
            noise_reduction_strength: Сила шумоподавления (0.0-1.0)
        """
        self.target_duration = target_duration
        self.silence_thresh_percentile = silence_thresh_percentile
        self.min_silence_len = min_silence_len
        self.enable_noise_reduction = enable_noise_reduction
        self.noise_reduction_strength = noise_reduction_strength

    def load_wav(self, filepath: str) -> Tuple[np.ndarray, int]:
        """Загружает WAV файл."""
        sample_rate, audio = wavfile.read(filepath)

        # Конвертируем в mono, если стерео
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)

        return audio, sample_rate

    def save_wav(self, filepath: str, audio: np.ndarray, sample_rate: int):
        """Сохраняет WAV файл."""
        wavfile.write(filepath, sample_rate, audio.astype(np.int16))

    def reduce_noise(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Применяет шумоподавление к аудио.

        Args:
            audio: Аудио сигнал
            sample_rate: Частота дискретизации

        Returns:
            Обработанный аудио сигнал
        """
        if not NOISEREDUCE_AVAILABLE:
            print("⚠️  noisereduce не установлен, пропускаем шумоподавление")
            return audio

        print("🔇 Применяем шумоподавление...")

        # Используем первую секунду как образец шума (если она тихая)
        noise_sample_duration = min(1.0, len(audio) / sample_rate / 10)  # 1 сек или 10% от длины
        noise_sample_len = int(noise_sample_duration * sample_rate)

        # Применяем шумоподавление
        reduced_audio = nr.reduce_noise(
            y=audio,
            sr=sample_rate,
            stationary=True,
            prop_decrease=self.noise_reduction_strength
        )

        print(f"✓ Шумоподавление применено (сила: {self.noise_reduction_strength})")
        return reduced_audio

    def find_silence_moments(
        self,
        audio: np.ndarray,
        sample_rate: int
    ) -> List[dict]:
        """
        Находит моменты падения амплитуды (тишины).

        Returns:
            List[dict]: [{'start': ms, 'end': ms}, ...]
        """
        print("Поиск моментов падения амплитуды...")

        # Вычисляем RMS (Root Mean Square) для скользящего окна
        window_size = int(0.1 * sample_rate)  # 100ms окно
        rms = np.array([
            np.sqrt(np.mean(audio[i:i+window_size]**2))
            for i in range(0, len(audio) - window_size, window_size // 2)
        ])

        # Определяем порог тишины как процентиль от RMS
        silence_threshold = np.percentile(rms, self.silence_thresh_percentile)

        # Находим моменты, где RMS ниже порога
        is_silent = rms < silence_threshold

        # Конвертируем в временные интервалы
        silences = []
        in_silence = False
        silence_start = 0

        samples_per_window = window_size // 2
        min_silence_samples = int(self.min_silence_len * sample_rate / samples_per_window)

        for i, silent in enumerate(is_silent):
            if silent and not in_silence:
                # Начало тишины
                silence_start = i
                in_silence = True
            elif not silent and in_silence:
                # Конец тишины
                silence_duration = i - silence_start
                if silence_duration >= min_silence_samples:
                    start_ms = int(silence_start * samples_per_window / sample_rate * 1000)
                    end_ms = int(i * samples_per_window / sample_rate * 1000)
                    silences.append({'start': start_ms, 'end': end_ms})
                in_silence = False

        # Последний сегмент
        if in_silence:
            silence_duration = len(is_silent) - silence_start
            if silence_duration >= min_silence_samples:
                start_ms = int(silence_start * samples_per_window / sample_rate * 1000)
                end_ms = int(len(is_silent) * samples_per_window / sample_rate * 1000)
                silences.append({'start': start_ms, 'end': end_ms})

        print(f"✓ Найдено {len(silences)} моментов тишины")

        if silences[:5]:
            print("Первые моменты тишины:")
            for i, s in enumerate(silences[:5]):
                duration = (s['end'] - s['start']) / 1000
                print(f"  {i+1}. {s['start']/1000:.1f}s - {s['end']/1000:.1f}s (длительность: {duration:.1f}s)")

        return silences

    def find_optimal_split_points(
        self,
        silences: List[dict],
        audio_duration_ms: int
    ) -> List[int]:
        """
        Находит оптимальные точки разреза около целевой длины.

        Returns:
            List[int]: точки разреза в миллисекундах
        """
        target_duration_ms = self.target_duration * 1000

        if not silences:
            print("⚠️  Моменты тишины не найдены, используется простая разбивка")
            points = list(range(0, audio_duration_ms, target_duration_ms))
            points.append(audio_duration_ms)
            return points

        split_points = [0]
        current_pos = 0

        while current_pos < audio_duration_ms:
            target_pos = current_pos + target_duration_ms

            if target_pos >= audio_duration_ms:
                break

            # Ищем ближайший момент тишины к целевой позиции
            best_split = None
            min_distance = float('inf')

            for silence in silences:
                silence_middle = (silence['start'] + silence['end']) // 2

                if silence['start'] > current_pos:
                    distance = abs(silence_middle - target_pos)

                    if distance < min_distance:
                        min_distance = distance
                        best_split = silence_middle

            if best_split:
                split_points.append(best_split)
                current_pos = best_split
            else:
                # Если не нашли паузу, просто режем по времени
                split_points.append(target_pos)
                current_pos = target_pos

        split_points.append(audio_duration_ms)

        print(f"✓ Определено {len(split_points) - 1} точек разбивки")
        return split_points

    def split_audio(
        self,
        input_path: str,
        output_dir: str
    ) -> List[str]:
        """Разбивает аудио на чанки."""

        os.makedirs(output_dir, exist_ok=True)

        print(f"Загрузка аудио: {input_path}")
        audio, sample_rate = self.load_wav(input_path)
        duration_min = len(audio) / sample_rate / 60
        print(f"Длительность: {duration_min:.1f} минут")
        print(f"Частота дискретизации: {sample_rate} Hz")
        print(f"Формат: {audio.dtype}")

        # Применяем шумоподавление, если включено
        if self.enable_noise_reduction:
            audio = self.reduce_noise(audio, sample_rate)

        # Находим моменты тишины
        silences = self.find_silence_moments(audio, sample_rate)

        # Определяем точки разреза
        audio_duration_ms = int(len(audio) / sample_rate * 1000)
        split_points = self.find_optimal_split_points(silences, audio_duration_ms)

        # Режем и сохраняем
        output_files = []
        base_name = Path(input_path).stem

        print(f"\n🔪 Разбивка на {len(split_points) - 1} чанков...\n")

        for i in range(len(split_points) - 1):
            start_ms = split_points[i]
            end_ms = split_points[i + 1]

            # Конвертируем из миллисекунд в сэмплы
            start_sample = int(start_ms / 1000 * sample_rate)
            end_sample = int(end_ms / 1000 * sample_rate)

            chunk = audio[start_sample:end_sample]
            duration_sec = (end_ms - start_ms) / 1000

            filename = f"{base_name}_chunk_{i+1:03d}.wav"
            filepath = os.path.join(output_dir, filename)

            self.save_wav(filepath, chunk, sample_rate)
            output_files.append(filepath)

            print(f"  ✓ {filename} ({duration_sec:.1f}s) [{start_ms/1000:.1f}s - {end_ms/1000:.1f}s]")

        print(f"\n✅ Готово! Создано {len(output_files)} файлов в '{output_dir}'")
        return output_files


def main():
    parser = argparse.ArgumentParser(
        description="Разбивка WAV аудио по падению амплитуды (метод ЮMoney)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры:
  %(prog)s audio.wav
  %(prog)s audio.wav --target-duration 45
  %(prog)s recording.wav --silence-thresh 15 --min-silence 0.3
  %(prog)s noisy_audio.wav --denoise --denoise-strength 0.7

Метод из статьи ЮMoney на Habr:
"Создаются чанки по 25-30 секунд. Разделение происходит
в моменты падения амплитуды, чтобы не разрезать слова."

Работает БЕЗ ffmpeg! Только для WAV файлов.
Опциональное шумоподавление через noisereduce.
        """
    )

    parser.add_argument("input", help="Входной WAV файл")
    parser.add_argument(
        "--target-duration",
        type=int,
        default=30,
        help="Целевая длина чанка в секундах (по умолчанию: 30)"
    )
    parser.add_argument(
        "--silence-thresh",
        type=int,
        default=20,
        help="Процентиль для порога тишины 0-100 (по умолчанию: 10, меньше=тише)"
    )
    parser.add_argument(
        "--min-silence",
        type=float,
        default=0.5,
        help="Минимальная длина паузы в секундах (по умолчанию: 0.5)"
    )
    parser.add_argument(
        "--output-dir",
        default="audio_chunks",
        help="Папка для сохранения (по умолчанию: audio_chunks)"
    )
    parser.add_argument(
        "--denoise",
        action="store_true",
        help="Включить шумоподавление перед разбивкой"
    )
    parser.add_argument(
        "--denoise-strength",
        type=float,
        default=0.5,
        help="Сила шумоподавления 0.0-1.0 (по умолчанию: 0.5)"
    )

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"❌ Файл не найден: {args.input}")
        return 1

    if not args.input.lower().endswith('.wav'):
        print(f"❌ Поддерживаются только WAV файлы")
        print(f"   Ваш файл: {args.input}")
        return 1

    try:
        # Проверка доступности noisereduce
        if args.denoise and not NOISEREDUCE_AVAILABLE:
            print("⚠️  Внимание: noisereduce не установлен")
            print("   Установите: pip install noisereduce")
            print("   Продолжаем без шумоподавления...\n")

        splitter = AmplitudeBasedSplitter(
            target_duration=args.target_duration,
            silence_thresh_percentile=args.silence_thresh,
            min_silence_len=args.min_silence,
            enable_noise_reduction=args.denoise and NOISEREDUCE_AVAILABLE,
            noise_reduction_strength=args.denoise_strength
        )

        output_files = splitter.split_audio(
            input_path=args.input,
            output_dir=args.output_dir
        )

        # Статистика
        print("\n" + "="*70)
        print("📊 СТАТИСТИКА:")
        print("="*70)

        total_duration = 0
        for i, filepath in enumerate(output_files, 1):
            with wave.open(filepath, 'rb') as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                duration = frames / float(rate)
                total_duration += duration

            size_mb = os.path.getsize(filepath) / (1024 * 1024)
            print(f"  {i:2d}. {Path(filepath).name:35s} | {duration:5.1f}s | {size_mb:5.1f} MB")

        print("="*70)
        print(f"  Всего чанков: {len(output_files)}")
        print(f"  Общая длительность: {total_duration/60:.1f} мин")
        print(f"  Средняя длина: {total_duration/len(output_files):.1f}s")
        print("="*70)

        return 0

    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
