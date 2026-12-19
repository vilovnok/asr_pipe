# 🎙️ ISU Meetings Protocol - Speech Recognition Scripts

## 📋 Содержание

1. [Speech API Client](#speech-api-client) - Работа с Speech API для распознавания речи
2. [Batch Processing](#batch-processing) - Массовая обработка аудиофайлов в Excel
3. [Metrics Calculator](#metrics-calculator) - Вычисление метрик WER/CER
4. [Text Normalization](#text-normalization) - Нормализация русского текста

---

## 🚀 Speech API Client

### Описание
Клиент для работы с SmartSpeech API по адресу `https://tagme.ift.delta.sbrf.ru`

### Быстрый старт

```bash
# Распознать один файл
.venv/bin/python3 speech_api_client.py audio.wav

# Распознать все файлы в папке
.venv/bin/python3 speech_api_client.py audio_folder/ --batch

# С токеном авторизации
.venv/bin/python3 speech_api_client.py audio.wav --token YOUR_TOKEN
```

### Основные параметры

| Параметр | Описание | По умолчанию |
|----------|----------|--------------|
| `--language` | Язык (ru-RU, en-US, kk-KZ, ky-KG, uz-UZ) | ru-RU |
| `--sample-rate` | Частота дискретизации | 16000 |
| `--encoding` | Формат (wav, mp3, opus, flac) | wav |
| `--model` | Модель распознавания | general |
| `--output` | Сохранить результат в файл | - |
| `--no-ssl-verify` | Отключить проверку SSL | False |

### Примеры использования

```bash
# Пример 1: Базовое использование
.venv/bin/python3 speech_api_client.py meeting_001.wav

# Пример 2: MP3 файл с сохранением результата
.venv/bin/python3 speech_api_client.py audio.mp3 \
    --encoding mp3 \
    --output result.json

# Пример 3: Batch обработка директории
.venv/bin/python3 speech_api_client.py audio_folder/ \
    --batch \
    --output results.json

# Пример 4: С отключенной проверкой SSL
.venv/bin/python3 speech_api_client.py audio.wav \
    --no-ssl-verify \
    --token YOUR_TOKEN
```

---

## 📊 Batch Processing to Excel

### Описание
Массовая обработка аудиофайлов с сохранением результатов в Excel таблицу.

### Использование

```bash
# Базовое использование
.venv/bin/python3 batch_speech_to_excel.py audio_folder/ output.xlsx

# С параметрами
.venv/bin/python3 batch_speech_to_excel.py audio_folder/ output.xlsx \
    --sample-rate 16000 \
    --language ru-RU \
    --model general

# С токеном
.venv/bin/python3 batch_speech_to_excel.py audio_folder/ output.xlsx \
    --token YOUR_TOKEN \
    --no-ssl-verify
```

### Формат выходного Excel файла

Excel таблица содержит следующие столбцы:

| Столбец | Описание |
|---------|----------|
| `filename` | Название аудиофайла |
| `filepath` | Полный путь к файлу |
| `transcription` | Распознанный текст |
| `status` | Статус (success/error) |
| `sample_rate` | Частота дискретизации |
| `language` | Язык распознавания |
| `model` | Модель распознавания |
| `full_response` | Полный ответ API (JSON) |

### Дополнительные файлы

После обработки создаются:
- `output.xlsx` - таблица с результатами
- `output_stats.txt` - статистика обработки

---

## 📈 Metrics Calculator (WER/CER)

### Описание
Вычисление метрик качества распознавания речи на основе сравнения двух Excel таблиц.

### Использование

```bash
# Базовое использование
.venv/bin/python3 metrics.py reference.xlsx hypothesis.xlsx

# С указанием названий столбцов
.venv/bin/python3 metrics.py reference.xlsx hypothesis.xlsx \
    --filename-column "file_id" \
    --transcription-column "text"

# С сохранением детальных результатов
.venv/bin/python3 metrics.py reference.xlsx hypothesis.xlsx \
    --output detailed_metrics.xlsx
```

### Входные данные

Оба Excel файла должны содержать:
- Столбец с идентификатором файла (по умолчанию: `filename`)
- Столбец с транскрипцией (по умолчанию: `transcription`)

### Выходные данные

Консольный вывод:
```
============================================================
РЕЗУЛЬТАТЫ:
============================================================
Средний WER (Word Error Rate): 0.1234 (12.34%)
Средний CER (Character Error Rate): 0.0567 (5.67%)
Обработано файлов: 50
============================================================
```

Excel файл (при использовании `--output`) содержит:
- Детальные метрики для каждого файла
- WER и CER по отдельности
- Расстояние Левенштейна
- Исходные тексты

---

## 🔄 Полный рабочий процесс

### Сценарий 1: Распознавание и оценка качества

```bash
# Шаг 1: Распознать аудиофайлы через API
.venv/bin/python3 batch_speech_to_excel.py \
    audio_folder/ \
    recognized.xlsx \
    --token YOUR_TOKEN

# Шаг 2: Сравнить с эталонными транскрипциями
.venv/bin/python3 metrics.py \
    reference.xlsx \
    recognized.xlsx \
    --output metrics_report.xlsx
```

### Сценарий 2: Тестирование одного файла

```bash
# Быстрый тест
.venv/bin/python3 speech_api_client.py test_audio.wav

# Или через Python скрипт
.venv/bin/python3 test_speech_api.py
```

Перед запуском отредактируйте `test_speech_api.py`:
```python
AUDIO_FILE = "ваш_файл.wav"  # Укажите путь к файлу
API_TOKEN = "ваш_токен"      # Укажите токен (если нужен)
```

---

## ⚙️ Конфигурация

### Переменные окружения

Можно использовать переменные окружения для удобства:

```bash
# Установить переменные
export SPEECH_API_URL="https://tagme.ift.delta.sbrf.ru"
export SPEECH_API_TOKEN="your-secret-token"

# Использовать в скриптах
.venv/bin/python3 speech_api_client.py audio.wav \
    --base-url $SPEECH_API_URL \
    --token $SPEECH_API_TOKEN
```

### SSL сертификаты

Если возникают проблемы с SSL:

```bash
# Отключить проверку SSL (не рекомендуется для prod)
.venv/bin/python3 speech_api_client.py audio.wav --no-ssl-verify
```

---

## 📝 Примеры скриптов

### Пример 1: Простое распознавание
```bash
.venv/bin/python3 speech_api_client.py meeting_recording.wav
```

### Пример 2: Batch обработка встреч
```bash
.venv/bin/python3 batch_speech_to_excel.py \
    meetings/2024-09/ \
    results/september_transcriptions.xlsx \
    --model general \
    --language ru-RU
```

### Пример 3: Оценка качества модели
```bash
# Распознать тестовые данные
.venv/bin/python3 batch_speech_to_excel.py \
    test_audio/ \
    test_results.xlsx

# Вычислить метрики
.venv/bin/python3 metrics.py \
    ground_truth.xlsx \
    test_results.xlsx \
    --output quality_metrics.xlsx
```

---

## 🐛 Troubleshooting

### Ошибка: "SSL certificate verify failed"
```bash
# Решение: отключите проверку SSL
--no-ssl-verify
```

### Ошибка: "401 Unauthorized"
```bash
# Решение: укажите корректный токен
--token YOUR_VALID_TOKEN
```

### Ошибка: "File not found"
```bash
# Проверьте путь к файлу
ls -la your_audio_file.wav
```

### Ошибка: "Module not found"
```bash
# Установите зависимости
.venv/bin/pip install requests pandas openpyxl
```

---

## 📚 Дополнительная документация

- `SPEECH_API_README.md` - Подробная документация Speech API Client
- `METRICS_README.md` - Подробная документация Metrics Calculator
- `/docs/swagger/` - Swagger UI Speech API

---

## 🔧 Технические детали

### Поддерживаемые форматы аудио
- WAV (PCM 16-bit)
- MP3
- OPUS
- FLAC
- ALAW/MULAW (G.711)

### Частоты дискретизации
- Диапазон: 8000 - 96000 Hz
- Рекомендуется: 16000 Hz

### Языки
- Русский (ru-RU)
- Английский (en-US)
- Казахский (kk-KZ)
- Киргизский (ky-KG)
- Узбекский (uz-UZ)

---

## 💡 Полезные команды

```bash
# Проверить версию Python
python3 --version

# Активировать виртуальное окружение
source .venv/bin/activate

# Установить все зависимости
.venv/bin/pip install requests pandas openpyxl urllib3

# Посмотреть все аудиофайлы в директории
ls -lh audio_folder/*.wav

# Посмотреть размер Excel файла
ls -lh output.xlsx

# Быстрый просмотр Excel в консоли (если установлен pandas)
.venv/bin/python3 -c "import pandas as pd; print(pd.read_excel('output.xlsx').head())"
```

---

## 📝 Text Normalization

### Описание
Инструменты для нормализации русского текста: конвертация текстовых чисел, исправление пробелов, пунктуации и т.д.

### Модули

1. **`russian_text2num.py`** - конвертация текстовых чисел в цифры
2. **`text_normalizer.py`** - комплексная нормализация текста

### Использование

```python
# Конвертация текстовых чисел
from russian_text2num import text2num

number = text2num("двадцать три")  # -> 23
number = text2num("две тысячи двадцать четыре")  # -> 2024

# Нормализация текста
from text_normalizer import normalize_transcription

text = "У меня   двадцать три   яблока"
normalized = normalize_transcription(text)
# -> "У меня 23 яблока"

# Полная нормализация с настройками
from text_normalizer import RussianTextNormalizer

normalizer = RussianTextNormalizer()
result = normalizer.normalize_full(
    text="Текст   с  лишними   пробелами",
    convert_numbers=True,
    fix_spaces=True,
    fix_punct=True
)
```

### Интеграция с метриками

```python
from text_normalizer import normalize_transcription
from metrics import calculate_wer

# Нормализуем тексты перед вычислением метрик
reference = normalize_transcription("У меня двадцать три яблока")
hypothesis = normalize_transcription("У меня 23 яблока")

wer, _, _ = calculate_wer(reference, hypothesis)
```

### Решение проблемы с rus2num

Если вам нужна функциональность `rus2num`, используйте наши модули - они не требуют заблокированных зависимостей.

Подробнее: **`RUS2NUM_SOLUTION.md`**

---

## 📞 Контакты и поддержка

При возникновении проблем:
1. Проверьте документацию в `/docs/swagger/`
2. Убедитесь, что токен авторизации актуален
3. Проверьте логи выполнения скриптов
4. Обратитесь к администратору API
5. См. `RUS2NUM_SOLUTION.md` для проблем с зависимостями

---

**Удачной работы с распознаванием речи! 🎤**
