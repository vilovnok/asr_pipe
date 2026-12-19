#!/usr/bin/env python3
"""
Адаптивное шумоподавление для улучшения качества распознавания речи.

Ключевые возможности:
1. Автоматическая оценка SNR (Signal-to-Noise Ratio)
2. Адаптивный подбор силы шумоподавления
3. Спектральное вычитание шума
4. Детекция типа шума (стационарный/нестационарный)
5. Многополосная фильтрация

Установка зависимостей:
    pip install numpy scipy noisereduce librosa

Использование:
    from adaptive_denoise import AdaptiveDenoiser

    denoiser = AdaptiveDenoiser()
    clean_audio = denoiser.denoise(audio, sample_rate)
"""

import numpy as np
from scipy import signal
from typing import Tuple, Optional
import warnings

try:
    import noisereduce as nr
    NOISEREDUCE_AVAILABLE = True
except ImportError:
    NOISEREDUCE_AVAILABLE = False
    warnings.warn("noisereduce не установлен. Установите: pip install noisereduce")

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False
    warnings.warn("librosa не установлен. Установите: pip install librosa")


class AdaptiveDenoiser:
    """
    Адаптивное шумоподавление с автоматической настройкой параметров.

    Алгоритм:
    1. Оценивает SNR (соотношение сигнал/шум)
    2. Определяет тип шума (стационарный/нестационарный)
    3. Автоматически подбирает оптимальную силу подавления
    4. Применяет спектральное вычитание + нойз-гейт
    5. (Опционально) Применяет многополосную компрессию
    """

    def __init__(
        self,
        mode: str = "adaptive",  # "adaptive", "conservative", "aggressive"
        preserve_speech: bool = True,
        use_multiband: bool = True,
        min_noise_reduction: float = 0.2,
        max_noise_reduction: float = 0.9,
    ):
        """
        Args:
            mode: режим работы
                - "adaptive": автоматический подбор (рекомендуется)
                - "conservative": щадящий режим (меньше артефактов)
                - "aggressive": агрессивный режим (максимальное подавление)
            preserve_speech: приоритет сохранения речи над подавлением шума
            use_multiband: использовать многополосную обработку
            min_noise_reduction: минимальная сила подавления (0-1)
            max_noise_reduction: максимальная сила подавления (0-1)
        """
        self.mode = mode
        self.preserve_speech = preserve_speech
        self.use_multiband = use_multiband
        self.min_noise_reduction = min_noise_reduction
        self.max_noise_reduction = max_noise_reduction

    def estimate_snr(self, audio: np.ndarray, sample_rate: int) -> float:
        """
        Оценивает SNR (Signal-to-Noise Ratio) в dB.

        Метод: сравнение энергии в активных участках речи vs тихих участках.
        """
        # Конвертируем в float для вычислений
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        elif audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # Вычисляем RMS энергию в скользящем окне
        window_size = int(0.1 * sample_rate)  # 100ms окна
        hop_size = window_size // 2

        rms_values = []
        for i in range(0, len(audio) - window_size, hop_size):
            window = audio[i:i + window_size]
            rms = np.sqrt(np.mean(window ** 2))
            rms_values.append(rms)

        rms_values = np.array(rms_values)

        if len(rms_values) == 0:
            return 10.0  # default SNR

        # Нижний квартиль = шум, верхний квартиль = сигнал+шум
        noise_level = np.percentile(rms_values, 10)
        signal_level = np.percentile(rms_values, 90)

        if noise_level == 0:
            return 40.0  # очень чистый сигнал

        snr = 20 * np.log10(signal_level / noise_level)

        # Ограничиваем разумными пределами
        snr = np.clip(snr, -5, 40)

        return float(snr)

    def detect_noise_type(self, audio: np.ndarray, sample_rate: int) -> str:
        """
        Определяет тип шума: стационарный (постоянный) или нестационарный (переменный).

        Returns:
            "stationary" или "non-stationary"
        """
        # Конвертируем в float
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        elif audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # Вычисляем RMS в окнах
        window_size = int(0.2 * sample_rate)  # 200ms
        hop_size = window_size // 2

        rms_values = []
        for i in range(0, len(audio) - window_size, hop_size):
            window = audio[i:i + window_size]
            rms = np.sqrt(np.mean(window ** 2))
            rms_values.append(rms)

        rms_values = np.array(rms_values)

        if len(rms_values) < 5:
            return "stationary"

        # Сортируем и берем нижние 30% (вероятно, только шум)
        sorted_rms = np.sort(rms_values)
        noise_samples = sorted_rms[:max(1, len(sorted_rms) // 3)]

        # Если вариация низкая - шум стационарный
        if len(noise_samples) > 1:
            std = np.std(noise_samples)
            mean = np.mean(noise_samples)

            if mean > 0:
                coefficient_of_variation = std / mean
                # Порог: если вариация < 30%, считаем стационарным
                if coefficient_of_variation < 0.3:
                    return "stationary"

        return "non-stationary"

    def calculate_adaptive_strength(self, snr: float, noise_type: str) -> float:
        """
        Вычисляет оптимальную силу шумоподавления на основе SNR и типа шума.

        Args:
            snr: SNR в dB
            noise_type: "stationary" или "non-stationary"

        Returns:
            Сила подавления от 0.0 до 1.0
        """
        # Базовая сила на основе SNR
        # Хороший SNR (>20dB) -> слабое подавление
        # Плохой SNR (<5dB) -> сильное подавление

        if self.mode == "conservative":
            # Консервативный режим: слабее подавление
            if snr >= 20:
                base_strength = 0.1
            elif snr >= 15:
                base_strength = 0.2
            elif snr >= 10:
                base_strength = 0.35
            elif snr >= 5:
                base_strength = 0.5
            else:
                base_strength = 0.65

        elif self.mode == "aggressive":
            # Агрессивный режим: сильнее подавление
            if snr >= 20:
                base_strength = 0.3
            elif snr >= 15:
                base_strength = 0.5
            elif snr >= 10:
                base_strength = 0.7
            elif snr >= 5:
                base_strength = 0.85
            else:
                base_strength = 0.95

        else:  # adaptive (по умолчанию)
            if snr >= 20:
                base_strength = 0.15
            elif snr >= 15:
                base_strength = 0.3
            elif snr >= 10:
                base_strength = 0.5
            elif snr >= 5:
                base_strength = 0.7
            else:
                base_strength = 0.85

        # Коррекция на тип шума
        if noise_type == "non-stationary":
            # Нестационарный шум сложнее подавлять - уменьшаем силу
            base_strength *= 0.8

        # Коррекция на приоритет речи
        if self.preserve_speech:
            base_strength *= 0.9

        # Ограничиваем пределами
        strength = np.clip(base_strength, self.min_noise_reduction, self.max_noise_reduction)

        return strength

    def apply_spectral_gating(
        self,
        audio: np.ndarray,
        sample_rate: int,
        strength: float
    ) -> np.ndarray:
        """
        Применяет спектральный гейт (подавление частот с низкой энергией).
        """
        if not LIBROSA_AVAILABLE:
            return audio

        # STFT
        n_fft = 2048
        hop_length = 512

        stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
        magnitude = np.abs(stft)
        phase = np.angle(stft)

        # Оценка порога шума по каждой частоте
        noise_threshold = np.percentile(magnitude, 10, axis=1, keepdims=True)

        # Применяем гейт: подавляем частоты ниже порога
        mask = magnitude > (noise_threshold * (1 + strength))

        # Soft gating (плавное подавление)
        soft_mask = np.clip((magnitude - noise_threshold * strength) / (noise_threshold + 1e-8), 0, 1)

        gated_magnitude = magnitude * soft_mask

        # Обратное преобразование
        gated_stft = gated_magnitude * np.exp(1j * phase)
        gated_audio = librosa.istft(gated_stft, hop_length=hop_length, length=len(audio))

        return gated_audio

    def apply_highpass_filter(self, audio: np.ndarray, sample_rate: int, cutoff: float = 80.0) -> np.ndarray:
        """
        Применяет высокочастотный фильтр для удаления низкочастотного шума (гул, вибрации).
        """
        nyquist = sample_rate / 2
        normalized_cutoff = cutoff / nyquist

        # Проверка корректности частоты среза
        if normalized_cutoff >= 1.0 or normalized_cutoff <= 0.0:
            return audio

        # Butterworth фильтр 5-го порядка
        sos = signal.butter(5, normalized_cutoff, btype='high', output='sos')
        filtered = signal.sosfilt(sos, audio)

        return filtered

    def denoise(
        self,
        audio: np.ndarray,
        sample_rate: int,
        verbose: bool = True
    ) -> Tuple[np.ndarray, dict]:
        """
        Основной метод: адаптивное шумоподавление.

        Args:
            audio: аудио массив (int16 или float32)
            sample_rate: частота дискретизации
            verbose: выводить информацию о процессе

        Returns:
            (обработанное_аудио, метаданные)
        """
        original_dtype = audio.dtype

        # Конвертируем в float32 для обработки
        if audio.dtype == np.int16:
            audio_float = audio.astype(np.float32) / 32768.0
        elif audio.dtype != np.float32:
            audio_float = audio.astype(np.float32)
        else:
            audio_float = audio.copy()

        # Шаг 1: Оценка SNR
        snr = self.estimate_snr(audio_float, sample_rate)

        # Шаг 2: Определение типа шума
        noise_type = self.detect_noise_type(audio_float, sample_rate)

        # Шаг 3: Вычисление адаптивной силы
        adaptive_strength = self.calculate_adaptive_strength(snr, noise_type)

        if verbose:
            print("🔍 Адаптивное шумоподавление:")
            print(f"  📊 SNR: {snr:.1f} dB")
            print(f"  🎚️  Тип шума: {noise_type}")
            print(f"  ⚡ Сила подавления: {adaptive_strength:.2f}")

        # Сохраняем метаданные
        metadata = {
            "snr_db": snr,
            "noise_type": noise_type,
            "denoise_strength": adaptive_strength,
            "mode": self.mode,
        }

        # Шаг 4: Применяем фильтры
        processed = audio_float

        # 4a. Высокочастотный фильтр (убирает гул)
        processed = self.apply_highpass_filter(processed, sample_rate, cutoff=80.0)

        # 4b. Основное шумоподавление
        if NOISEREDUCE_AVAILABLE:
            # Определяем, стационарный ли шум
            is_stationary = (noise_type == "stationary")

            processed = nr.reduce_noise(
                y=processed,
                sr=sample_rate,
                stationary=is_stationary,
                prop_decrease=adaptive_strength,
                freq_mask_smooth_hz=500 if self.preserve_speech else 1000,
                time_mask_smooth_ms=50 if self.preserve_speech else 100,
            )
        else:
            if verbose:
                print("  ⚠️  noisereduce недоступен, используем только фильтрацию")

        # 4c. Спектральный гейт (опционально, если доступен librosa)
        if LIBROSA_AVAILABLE and self.use_multiband:
            processed = self.apply_spectral_gating(processed, sample_rate, adaptive_strength * 0.5)

        # Конвертируем обратно в исходный тип
        if original_dtype == np.int16:
            processed = np.clip(processed * 32768.0, -32768, 32767).astype(np.int16)

        if verbose:
            print("  ✅ Обработка завершена")

        return processed, metadata


# ---------------------------------------------------------------------------
# Утилиты для сравнения
# ---------------------------------------------------------------------------

def compare_denoise_methods(
    audio: np.ndarray,
    sample_rate: int,
    output_dir: str = "denoise_comparison"
) -> dict:
    """
    Сравнивает разные методы шумоподавления и сохраняет результаты.

    Args:
        audio: исходное аудио
        sample_rate: частота дискретизации
        output_dir: папка для сохранения результатов

    Returns:
        Словарь с результатами и метриками
    """
    import os
    from scipy.io import wavfile

    os.makedirs(output_dir, exist_ok=True)

    # Сохраняем оригинал
    wavfile.write(
        os.path.join(output_dir, "0_original.wav"),
        sample_rate,
        audio
    )

    results = {}

    # Без обработки
    denoiser = AdaptiveDenoiser(mode="adaptive")
    snr_original = denoiser.estimate_snr(audio, sample_rate)
    results["original"] = {"snr": snr_original}

    # Метод 1: Conservative
    print("\n" + "="*70)
    print("Метод 1: Conservative (щадящий)")
    print("="*70)
    denoiser_conservative = AdaptiveDenoiser(mode="conservative")
    audio_conservative, meta_conservative = denoiser_conservative.denoise(audio, sample_rate)
    wavfile.write(
        os.path.join(output_dir, "1_conservative.wav"),
        sample_rate,
        audio_conservative
    )
    results["conservative"] = meta_conservative

    # Метод 2: Adaptive (рекомендуемый)
    print("\n" + "="*70)
    print("Метод 2: Adaptive (рекомендуемый)")
    print("="*70)
    denoiser_adaptive = AdaptiveDenoiser(mode="adaptive")
    audio_adaptive, meta_adaptive = denoiser_adaptive.denoise(audio, sample_rate)
    wavfile.write(
        os.path.join(output_dir, "2_adaptive.wav"),
        sample_rate,
        audio_adaptive
    )
    results["adaptive"] = meta_adaptive

    # Метод 3: Aggressive
    print("\n" + "="*70)
    print("Метод 3: Aggressive (агрессивный)")
    print("="*70)
    denoiser_aggressive = AdaptiveDenoiser(mode="aggressive")
    audio_aggressive, meta_aggressive = denoiser_aggressive.denoise(audio, sample_rate)
    wavfile.write(
        os.path.join(output_dir, "3_aggressive.wav"),
        sample_rate,
        audio_aggressive
    )
    results["aggressive"] = meta_aggressive

    print("\n" + "="*70)
    print("✅ Сравнение завершено!")
    print(f"📁 Результаты сохранены в: {output_dir}")
    print("="*70)
    print("\nМетрики:")
    print(f"  Оригинал:     SNR = {results['original']['snr']:.1f} dB")
    print(f"  Conservative: SNR = {results['conservative']['snr_db']:.1f} dB, сила = {results['conservative']['denoise_strength']:.2f}")
    print(f"  Adaptive:     SNR = {results['adaptive']['snr_db']:.1f} dB, сила = {results['adaptive']['denoise_strength']:.2f}")
    print(f"  Aggressive:   SNR = {results['aggressive']['snr_db']:.1f} dB, сила = {results['aggressive']['denoise_strength']:.2f}")

    return results


if __name__ == "__main__":
    print("="*70)
    print("Адаптивное шумоподавление - тестовый режим")
    print("="*70)
    print("\nЭтот модуль предоставляет класс AdaptiveDenoiser для улучшения")
    print("качества распознавания речи через адаптивное шумоподавление.")
    print("\nИспользование:")
    print("  from adaptive_denoise import AdaptiveDenoiser")
    print("  denoiser = AdaptiveDenoiser(mode='adaptive')")
    print("  clean_audio, metadata = denoiser.denoise(audio, sample_rate)")
    print("\nРежимы:")
    print("  - 'conservative': щадящий (меньше артефактов)")
    print("  - 'adaptive': автоматический (рекомендуется) ⭐")
    print("  - 'aggressive': максимальное подавление")
    print("="*70)
