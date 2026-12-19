# Дополнение swagger_main.py диаризацией

## 📦 Установка зависимостей

```bash
# Основные зависимости
pip install pandas openpyxl

# Диаризация
pip install pyannote.audio
```

## 🚀 Использование

### Вариант 1: Использование модуля addon

```python
from swagger_diarization_addon import (
    process_with_diarization,
    print_transcript_preview,
    save_transcript_txt,
    save_results_to_excel
)

# После получения результата от API
result_with_diarization = process_with_diarization(
    audio_path="audio.mp3",
    api_result=api_response,
    hf_token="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",
    num_speakers=2
)

# Вывод превью
print_transcript_preview(result_with_diarization['utterances'])

# Сохранение в TXT
save_transcript_txt(
    result_with_diarization['utterances'],
    "output/transcript.txt"
)

# Сохранение в Excel
save_results_to_excel(
    results=[{'filename': 'audio.mp3', 'success': True, 'result': result_with_diarization}],
    output_path="output/results.xlsx",
    run_params={'model': 'api', 'denoise': True}
)
```

### Вариант 2: Интеграция в swagger_main.py

Добавьте в конец функции `recognize_batch`:

```python
# После получения результатов от API
if args.diarize:
    from swagger_diarization_addon import process_with_diarization
    
    result = process_with_diarization(
        audio_path=str(audio_path),
        api_result=result,
        hf_token=args.hf_token,
        preprocessed_audio_path=audio_to_recognize if enable_preprocessing else None,
        num_speakers=args.num_speakers
    )
```

## 📊 Формат вывода

### Консоль (как в audio_pipeline.py):

```
======================================================================
📄 ПРЕВЬЮ РЕЗУЛЬТАТА
======================================================================

[SPEAKER_00]
00:00:00.000 | Добрый день, коллеги
00:00:03.500 | Начинаем совещание

[SPEAKER_01]
00:00:07.200 | Здравствуйте
00:00:08.100 | Готов к обсуждению

... (см. полный вывод в файлах)
```

### Excel файл:

**Лист "Результаты":**
| Файл | Статус | Количество чанков | Количество спикеров | Длина текста | Превью текста |
|------|--------|------------------|-------------------|--------------|---------------|
| audio1.mp3 | Успешно | 3 | 2 | 1234 | Добрый день... |

**Лист "Параметры":**
| Параметр | Значение |
|----------|----------|
| model | api |
| denoise | True |
| sample_rate | 16000 |

## ⚙️ Параметры диаризации

```python
process_with_diarization(
    audio_path="audio.mp3",
    api_result=result,
    hf_token="hf_...",
    num_speakers=2,          # Точное количество (опционально)
    min_speakers=1,          # Минимум (опционально)
    max_speakers=5           # Максимум (опционально)
)
```

## 📝 Добавление параметров в swagger_main.py

Добавьте в argparse:

```python
parser.add_argument(
    '--diarize',
    action='store_true',
    help='Включить диаризацию через pyannote.audio'
)
parser.add_argument(
    '--hf-token',
    default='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',
    help='HuggingFace токен для диаризации'
)
parser.add_argument(
    '--num-speakers',
    type=int,
    default=None,
    help='Ожидаемое количество спикеров'
)
```

## 🎯 Полный пример запуска

```bash
python swagger_main.py data/input/zakazchik_audio \
  --config /path/to/.ml_config_ift.cfg \
  --encoding mp3 \
  --batch \
  --denoise \
  --preprocess \
  --chunking \
  --diarize \
  --num-speakers 2 \
  --hf-token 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 \
  --output data/output/results.json
```

## 🔄 Полная интеграция (пример)

Создайте wrapper-скрипт `run_with_diarization.py`:

```python
#!/usr/bin/env python3
import subprocess
import json
from pathlib import Path
from swagger_diarization_addon import (
    process_with_diarization,
    print_transcript_preview,
    save_transcript_txt,
    save_results_to_excel
)

# 1. Запускаем swagger_main.py
result = subprocess.run([
    "python", "swagger_main.py",
    "data/input/audio.mp3",
    "--config", "config.cfg",
    "--encoding", "mp3",
    "--preprocess",
    "--denoise",
    "--output", "temp_result.json"
], capture_output=True)

# 2. Загружаем результаты
with open("temp_result.json") as f:
    api_results = json.load(f)

# 3. Добавляем диаризацию
results_with_diarization = []
for item in api_results:
    if item['success']:
        updated = process_with_diarization(
            audio_path=item['filepath'],
            api_result=item['result'],
            hf_token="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"
        )
        item['result'] = updated
        
        # Сохраняем TXT для каждого файла
        output_txt = f"data/output/{Path(item['filename']).stem}_transcript.txt"
        save_transcript_txt(updated['utterances'], output_txt)
        
        # Показываем превью
        print(f"\n{'='*70}")
        print(f"Файл: {item['filename']}")
        print_transcript_preview(updated['utterances'])
    
    results_with_diarization.append(item)

# 4. Сохраняем итоговый Excel
save_results_to_excel(
    results_with_diarization,
    "data/output/final_results.xlsx",
    run_params={
        'model': 'Speech API',
        'denoise': True,
        'diarization': 'pyannote.audio 3.1'
    }
)

print("\n✅ Готово! Результаты с диаризацией сохранены.")
```

Запуск:
```bash
python run_with_diarization.py
```
