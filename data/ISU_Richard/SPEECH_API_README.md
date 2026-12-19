# Speech API Client - Клиент для работы с SmartSpeech API

## Описание

Скрипт `speech_api_client.py` предназначен для распознавания речи из аудиофайлов через REST API SmartSpeech.

Поддерживаемые форматы:
- WAV (PCM 16-bit)
- OPUS
- MP3
- FLAC
- ALAW/MULAW (G.711)

Частота дискретизации: 8000 - 96000 Hz (рекомендуется: 16000 Hz)

## Установка зависимостей

```bash
# Активируйте виртуальное окружение
source .venv/bin/activate

# Установите необходимые библиотеки
pip install requests urllib3
```

## Использование

### 1. Базовое использование - распознавание одного файла

```bash
# Распознавание с дефолтными настройками
.venv/bin/python3 speech_api_client.py audio.wav

# С указанием токена авторизации (если требуется)
.venv/bin/python3 speech_api_client.py audio.wav --token YOUR_API_TOKEN
```

### 2. Распознавание с настройками

```bash
# Указание частоты дискретизации и языка
.venv/bin/python3 speech_api_client.py audio.wav \
    --sample-rate 16000 \
    --language ru-RU \
    --model general

# Указание формата аудио
.venv/bin/python3 speech_api_client.py audio.mp3 \
    --encoding mp3 \
    --sample-rate 16000

# С несколькими альтернативными гипотезами
.venv/bin/python3 speech_api_client.py audio.wav \
    --hypotheses-count 3
```

### 3. Batch обработка директории

```bash
# Обработать все аудиофайлы в директории
.venv/bin/python3 speech_api_client.py audio_folder/ --batch

# С сохранением результатов в JSON
.venv/bin/python3 speech_api_client.py audio_folder/ \
    --batch \
    --output results.json

# Batch обработка с настройками
.venv/bin/python3 speech_api_client.py audio_folder/ \
    --batch \
    --sample-rate 16000 \
    --language ru-RU \
    --output results.json
```

### 4. Сохранение результатов

```bash
# Сохранить результат в JSON файл
.venv/bin/python3 speech_api_client.py audio.wav \
    --output result.json \
    --output-format json

# Вывести только текст (без JSON)
.venv/bin/python3 speech_api_client.py audio.wav \
    --output-format text
```

### 5. Работа с корпоративным API

```bash
# Отключить проверку SSL (для самоподписанных сертификатов)
.venv/bin/python3 speech_api_client.py audio.wav \
    --no-ssl-verify

# Указать другой базовый URL
.venv/bin/python3 speech_api_client.py audio.wav \
    --base-url https://your-api-url.com
```

## Параметры командной строки

### Основные параметры

| Параметр | Описание | По умолчанию |
|----------|----------|--------------|
| `audio` | Путь к аудиофайлу или директории | (обязательный) |
| `--base-url` | Базовый URL API | `https://tagme.ift.delta.sbrf.ru` |
| `--token` | API токен для авторизации | None |
| `--no-ssl-verify` | Отключить проверку SSL | False |

### Параметры распознавания

| Параметр | Описание | Значения | По умолчанию |
|----------|----------|----------|--------------|
| `--sample-rate` | Частота дискретизации (Hz) | 8000-96000 | 16000 |
| `--encoding` | Кодировка аудио | wav, opus, mp3, flac, alaw, mulaw | wav |
| `--language` | Язык распознавания | ru-RU, en-US, kk-KZ, ky-KG, uz-UZ | ru-RU |
| `--model` | Модель распознавания | general, ... | general |
| `--hypotheses-count` | Количество альтернативных гипотез | 0-10 | 1 |
| `--streaming` | Использовать streaming режим | - | False |

### Параметры вывода

| Параметр | Описание | Значения | По умолчанию |
|----------|----------|----------|--------------|
| `--output, -o` | Путь для сохранения результатов | - | None |
| `--output-format` | Формат вывода | json, text | text |
| `--batch` | Режим batch обработки | - | False |

## Примеры использования

### Пример 1: Простое распознавание

```bash
.venv/bin/python3 speech_api_client.py audio/meeting_001.wav
```

Вывод:
```
Распознавание файла: meeting_001.wav

Результат распознавания:
------------------------------------------------------------
Добрый день, начинаем совещание по проекту.
------------------------------------------------------------
```

### Пример 2: Batch обработка с сохранением

```bash
.venv/bin/python3 speech_api_client.py data/audio/ \
    --batch \
    --output data/recognition_results.json \
    --language ru-RU
```

Вывод:
```
Найдено файлов: 5

[1/5] Обработка: audio1.wav
  Текст: Привет как дела
[2/5] Обработка: audio2.wav
  Текст: Это тестовая запись
...

Результаты сохранены в: data/recognition_results.json
```

### Пример 3: С токеном авторизации

```bash
export SPEECH_API_TOKEN="your-secret-token"

.venv/bin/python3 speech_api_client.py audio.wav \
    --token $SPEECH_API_TOKEN \
    --sample-rate 16000 \
    --output result.json
```

## Использование в Python коде

Вы также можете использовать `SpeechAPIClient` как библиотеку в своих скриптах:

```python
from speech_api_client import SpeechAPIClient

# Создание клиента
client = SpeechAPIClient(
    base_url="https://tagme.ift.delta.sbrf.ru",
    api_token="your-token-here",
    verify_ssl=True
)

# Распознавание одного файла
result = client.recognize_audio(
    audio_path="audio.wav",
    sample_rate=16000,
    language="ru-RU",
    model="general"
)

print(result)

# Batch обработка
audio_files = ["audio1.wav", "audio2.wav", "audio3.wav"]
results = client.recognize_batch(
    audio_files=audio_files,
    output_format="text",
    sample_rate=16000,
    language="ru-RU"
)
```

## Формат результата API

Результат распознавания обычно содержит:

```json
{
  "results": [
    {
      "alternatives": [
        {
          "transcript": "Распознанный текст",
          "confidence": 0.95
        }
      ]
    }
  ]
}
```

(Точная структура зависит от настроек API)

## Troubleshooting

### Ошибка SSL сертификата

```bash
# Используйте флаг --no-ssl-verify
.venv/bin/python3 speech_api_client.py audio.wav --no-ssl-verify
```

### Ошибка авторизации 401

```bash
# Убедитесь, что указали корректный токен
.venv/bin/python3 speech_api_client.py audio.wav --token YOUR_TOKEN
```

### Таймаут при обработке больших файлов

Скрипт использует таймаут 5 минут (300 секунд). Для больших файлов можно разбить их на части используя другие инструменты.

## Дополнительные возможности API

### Hints (подсказки слов)

Для использования hints и других продвинутых опций, можно модифицировать код или передать через `additional_options`:

```python
client.recognize_audio(
    "audio.wav",
    additional_options={
        "hints": {
            "words": ["специфическое", "слово", "название"],
            "enable_letters": True
        },
        "normalization_options": {
            "enable": True,
            "punctuation": True,
            "capitalization": True
        }
    }
)
```

### Speaker Diarization (разделение спикеров)

```python
client.recognize_audio(
    "audio.wav",
    additional_options={
        "speaker_separation_options": {
            "enable": True,
            "count": 2  # ожидаемое количество спикеров
        }
    }
)
```

## WebSocket для реального времени

Для распознавания в режиме реального времени с частичными результатами используйте WebSocket endpoint:
```
wss://tagme.ift.delta.sbrf.ru/api/v0/speech/asr/ws
```

Данный скрипт работает только с HTTP API (одиночные запросы).
