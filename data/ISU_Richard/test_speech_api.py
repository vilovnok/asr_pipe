#!/usr/bin/env python3
"""
Быстрый пример использования Speech API Client
"""

from speech_api_client import SpeechAPIClient
from pathlib import Path

# Конфигурация
BASE_URL = "https://tagme.ift.delta.sbrf.ru"
API_TOKEN = None  # Укажите токен, если требуется
AUDIO_FILE = "audio.wav"  # Путь к вашему аудиофайлу

def main():
    # Создание клиента
    client = SpeechAPIClient(
        base_url=BASE_URL,
        api_token=API_TOKEN,
        verify_ssl=False  # Измените на True если SSL сертификат валидный
    )

    # Проверка существования файла
    audio_path = Path(AUDIO_FILE)
    if not audio_path.exists():
        print(f"Ошибка: файл не найден: {AUDIO_FILE}")
        print("Укажите корректный путь к аудиофайлу в переменной AUDIO_FILE")
        return

    print(f"Распознавание файла: {audio_path.name}")
    print("-" * 60)

    try:
        # Распознавание речи
        result = client.recognize_audio(
            audio_path=audio_path,
            sample_rate=16000,
            encoding="wav",
            language="ru-RU",
            model="general",
            enable_multi_utterance=True,
            hypotheses_count=1
        )

        # Извлечение и вывод текста
        text = client._extract_text(result)
        print("Результат распознавания:")
        print(text)
        print("-" * 60)

        # Полный ответ API
        print("\nПолный ответ API:")
        import json
        print(json.dumps(result, ensure_ascii=False, indent=2))

    except Exception as e:
        print(f"Ошибка: {e}")


if __name__ == "__main__":
    main()
