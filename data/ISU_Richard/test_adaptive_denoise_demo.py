#!/usr/bin/env python3
"""
Тестовый скрипт для демонстрации адаптивного шумоподавления.

Создает синтетическое зашумленное аудио и демонстрирует работу адаптивного шумоподавления.
"""

import numpy as np
from scipy.io import wavfile
import os

def generate_test_audio(duration_sec=5, sample_rate=16000):
    """
    Генерирует тестовое аудио: синусоида (имитация голоса) + белый шум.

    Returns:
        (audio_clean, audio_noisy, sample_rate)
    """
    t = np.linspace(0, duration_sec, int(duration_sec * sample_rate))

    # Чистый сигнал: комбинация нескольких частот (имитация голоса)
    signal = np.zeros_like(t)
    signal += np.sin(2 * np.pi * 200 * t)  # Основная частота
    signal += 0.5 * np.sin(2 * np.pi * 400 * t)  # Гармоника
    signal += 0.3 * np.sin(2 * np.pi * 600 * t)  # Гармоника

    # Нормализация
    signal = signal / np.max(np.abs(signal)) * 0.7

    # Добавляем белый шум (SNR ~10dB)
    noise = np.random.normal(0, 0.2, len(signal))
    noisy_signal = signal + noise

    # Конвертируем в int16
    signal_int16 = (signal * 32767).astype(np.int16)
    noisy_int16 = (noisy_signal * 32767).astype(np.int16)

    return signal_int16, noisy_int16, sample_rate


def main():
    print("=" * 70)
    print("ДЕМОНСТРАЦИЯ АДАПТИВНОГО ШУМОПОДАВЛЕНИЯ")
    print("=" * 70)

    # Создаем тестовую директорию
    test_dir = "test_adaptive_denoise"
    os.makedirs(test_dir, exist_ok=True)
    print(f"\n📁 Создана тестовая директория: {test_dir}/")

    # Генерируем тестовое аудио
    print("\n🔊 Генерация тестового аудио...")
    clean_audio, noisy_audio, sample_rate = generate_test_audio(duration_sec=5)

    # Сохраняем исходные файлы
    clean_path = os.path.join(test_dir, "1_clean.wav")
    noisy_path = os.path.join(test_dir, "2_noisy.wav")

    wavfile.write(clean_path, sample_rate, clean_audio)
    wavfile.write(noisy_path, sample_rate, noisy_audio)

    print(f"  ✓ Чистый сигнал: {clean_path}")
    print(f"  ✓ Зашумленный сигнал: {noisy_path}")

    # Проверяем доступность адаптивного шумоподавления
    try:
        from adaptive_denoise import AdaptiveDenoiser, compare_denoise_methods

        print("\n" + "=" * 70)
        print("ПРИМЕНЕНИЕ АДАПТИВНОГО ШУМОПОДАВЛЕНИЯ")
        print("=" * 70)

        # Запускаем сравнение методов
        results = compare_denoise_methods(noisy_audio, sample_rate, output_dir=test_dir)

        print("\n" + "=" * 70)
        print("✅ ГОТОВО!")
        print("=" * 70)
        print(f"\n📁 Все результаты сохранены в: {test_dir}/")
        print("\nСозданные файлы:")
        print("  1_clean.wav         - чистый сигнал (эталон)")
        print("  2_noisy.wav         - зашумленный сигнал (исходный)")
        print("  0_original.wav      - то же что 2_noisy.wav")
        print("  1_conservative.wav  - щадящее шумоподавление")
        print("  2_adaptive.wav      - адаптивное шумоподавление ⭐")
        print("  3_aggressive.wav    - агрессивное шумоподавление")
        print("\n💡 Прослушайте файлы и сравните качество!")
        print("\n📊 Метрики:")
        for method, meta in results.items():
            if 'snr_db' in meta:
                print(f"  {method:12s}: SNR = {meta['snr_db']:.1f} dB, "
                      f"сила = {meta.get('denoise_strength', 'N/A')}")

    except ImportError:
        print("\n❌ Модуль adaptive_denoise не найден!")
        print("   Убедитесь, что файл adaptive_denoise.py находится в той же папке.")
        print(f"\n   Но тестовые файлы созданы: {test_dir}/")
        return 1

    print("\n" + "=" * 70)
    print("ИСПОЛЬЗОВАНИЕ В GIGAAM_LITE_MAIN.PY")
    print("=" * 70)
    print("\nДля обработки реального аудио с адаптивным шумоподавлением:")
    print("\n  python gigaam_lite_main.py audio.mp3 --denoise")
    print("  python gigaam_lite_main.py audio.wav --denoise --denoise-mode adaptive")
    print("  python gigaam_lite_main.py audio.m4a --denoise --denoise-mode aggressive")
    print("\n" + "=" * 70)

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
