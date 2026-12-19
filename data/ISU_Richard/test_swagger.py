#!/usr/bin/env python3
"""Минимальный клиент для Speech API с диаризацией"""

import json
import sys
import requests
from pathlib import Path

def get_token(config_path: str) -> str:
    """Получение токена из конфига"""
    try:
        from crowd_sdk.tagme import TagmeClientAdvanced
        cfg_path = Path(config_path).resolve()
        if not cfg_path.exists():
            raise FileNotFoundError(f"Config not found: {cfg_path}")
        client = TagmeClientAdvanced(str(cfg_path))
        return client.client.token
    except ImportError:
        print("❌ Ошибка: crowd_sdk не установлен")
        print("   Установите: pip install crowd-kit-api-client")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Ошибка получения токена: {e}")
        sys.exit(1)

def recognize(audio_path: str, token: str, num_speakers: int = None):
    """Распознавание с диаризацией через Swagger API"""

    url = "https://tagme.ift.delta.sbrf.ru/api/v0/speech/asr"

    options = {
        "sample_rate": 16000,
        "encoding": "mp3",
        "language": "ru-RU",
        "model": "general",
        "enable_multi_utterance": True,
        "enable_vad": False,
        "speaker_separation_options": {
            "enable": True,
            "enable_only_main_speaker": False
        }
    }

    if num_speakers:
        options["speaker_separation_options"]["count"] = num_speakers

    with open(audio_path, 'rb') as f:
        files = {'file': (Path(audio_path).name, f,
                          'application/octet-stream')}
        data = {'options': json.dumps(options)}
        headers = {'Authorization': f'Bearer {token}'}

        response = requests.post(url, headers=headers, files=files, data=data,
                                 verify=False, timeout=300)
        response.raise_for_status()
        return response.json()

def print_result(result):
    """Печать результата"""
    print("\n" + "="*70)
    print("РЕЗУЛЬТАТ РАСПОЗНАВАНИЯ")
    print("="*70)

    for i, utt in enumerate(result.get('utterances', []), 1):
        start = utt.get('start_ms', 0) / 1000
        end = utt.get('end_ms', 0) / 1000
        speaker = utt.get('channel', 0)
        text = utt.get('text', '')
        print(f"[{start:.1f}s-{end:.1f}s] Спикер {speaker}: {text}")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Использование: python script.py <audio_file> <token> [num_speakers]")
        sys.exit(1)

    audio = sys.argv[1]
    token = None
    speakers = None

    # Парсинг аргументов
    i = 2
    while i < len(sys.argv):
        if sys.argv[i] == '--config':
            token = get_token(sys.argv[i+1])
            print(f"✓ Токен получен из конфига")
            i += 2
        elif sys.argv[i] == '--token':
            token = sys.argv[i+1]
            i += 2
        elif sys.argv[i] == '--speakers':
            speakers = int(sys.argv[i+1])
            i += 2
        else:
            i += 1

    if not token:
        print("❌ Ошибка: укажите --config или --token")
        sys.exit(1)

    print(f"🎙️   Распознавание: {audio}")
    if speakers:
        print(f"👥 Количество спикеров: {speakers}")

    result = recognize(audio, token, speakers)
    print_result(result)

    print(f"\n✓ Всего фраз: {len(result.get('utterances', []))}")
    print(f"✓ Текст: {len(result.get('text', ''))} символов")
