# Swagger Main с диаризацией через NVIDIA NeMo

Два варианта скрипта распознавания речи с разными системами диаризации:

## 📋 Варианты скриптов

### 1. `swagger_main.py` - с pyannote.audio
- **Диаризация**: pyannote.audio (HuggingFace)
- **Требует**: HuggingFace токен
- **Модель**: pyannote/speaker-diarization-3.1

### 2. `swagger_main_nemo.py` - с NVIDIA NeMo
- **Диаризация**: NVIDIA NeMo msdd_v2 (Multi-scale Diarization Decoder)
- **Требует**: NVIDIA NeMo toolkit
- **Модели**: 
  - VAD: `vad_multilingual_marblenet`
  - Embeddings: `titanet_large`
  - Diarization: `diar_msdd_telephonic`

## 🔧 Установка зависимостей

### Для pyannote.audio версии:
```bash
pip install pyannote.audio
pip install pandas openpyxl
pip install noisereduce scipy numpy
```

Получите HuggingFace токен:
1. Зарегистрируйтесь на https://huggingface.co
2. Settings → Access Tokens → Create token
3. Примите лицензию: https://huggingface.co/pyannote/speaker-diarization-3.1

### Для NVIDIA NeMo версии:
```bash
pip install nemo_toolkit[asr]
pip install pandas openpyxl
pip install noisereduce scipy numpy
```

**Для GPU ускорения** (рекомендуется):
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## 🚀 Использование

### С pyannote.audio (требует токен):
```bash
# Одиночный файл
python swagger_main.py audio.mp3 --preprocess --denoise \
  --hf-token YOUR_HF_TOKEN --num-speakers 2

# Batch режим с Excel
python swagger_main.py /path/to/audio/ --batch --preprocess \
  --hf-token YOUR_HF_TOKEN --output-excel results.xlsx

# Без диаризации
python swagger_main.py audio.mp3 --preprocess --no-diarize
```

### С NVIDIA NeMo (токен НЕ нужен):
```bash
# Одиночный файл (GPU)
python swagger_main_nemo.py audio.mp3 --preprocess --denoise \
  --device cuda --num-speakers 2

# Batch режим с Excel (CPU)
python swagger_main_nemo.py /path/to/audio/ --batch --preprocess \
  --device cpu --output-excel results.xlsx

# Без диаризации
python swagger_main_nemo.py audio.mp3 --preprocess --no-diarize
```

## 📊 Сравнение

| Параметр | pyannote.audio | NVIDIA NeMo |
|----------|----------------|-------------|
| **Токен** | ✅ Требуется HF токен | ❌ Не требуется |
| **Скорость** | Средняя | Быстрее на GPU |
| **Качество** | Высокое | Очень высокое |
| **GPU** | Опционально | Рекомендуется |
| **Размер моделей** | ~100 MB | ~500 MB |
| **Лицензия** | MIT | Apache 2.0 |

## 🎯 Ключевые различия

### CLI аргументы

**pyannote.audio:**
- `--hf-token` - обязательный HuggingFace токен

**NVIDIA NeMo:**
- `--device cuda/cpu` - выбор устройства (по умолчанию cuda)
- Токен не требуется

### Функции диаризации

**pyannote.audio:**
```python
from swagger_diarization_addon import (
    diarize_audio,              # pyannote.audio
    process_with_diarization,   # интеграция с API
)
```

**NVIDIA NeMo:**
```python
from nemo_diarization_addon import (
    diarize_audio_nemo,              # NeMo msdd_v2
    process_with_diarization_nemo,   # интеграция с API
)
```

## 📝 Примеры вывода

Оба скрипта дают идентичный форматированный вывод:

```
======================================================================
📋 ПРЕПРОЦЕССИНГ АУДИО
======================================================================
  ✓ Загружено: 125.3с, 16000Hz
  ✓ Громкость нормализована

======================================================================
✂️ РАЗБИВКА НА ЧАНКИ
======================================================================
  Чанк 1: 30.2с
  ✓ Создано чанков: 3

======================================================================
🎙️ ДИАРИЗАЦИЯ
======================================================================
✓ Найдено спикеров: 3
✓ Сегментов диаризации: 47

======================================================================
📄 ПРЕВЬЮ РЕЗУЛЬТАТА
======================================================================

[SPEAKER_00]
00:00:02.150 | Добрый день, начинаем совещание

[SPEAKER_01]
00:00:12.340 | Докладываю по проекту
```

## ⚙️ Параметры

### Общие для обоих скриптов:
- `--preprocess` - включить предобработку аудио
- `--denoise` - шумоподавление
- `--denoise-strength 0.5` - сила шумоподавления (0-1)
- `--chunking` - разбивка на чанки
- `--chunk-duration 60` - длительность чанка (сек)
- `--num-speakers 2` - точное количество спикеров
- `--min-speakers 2` - минимум спикеров
- `--max-speakers 5` - максимум спикеров
- `--no-diarize` - отключить диаризацию
- `--output-excel results.xlsx` - сохранить в Excel
- `--batch` - пакетная обработка папки

### Уникальные параметры:

**pyannote.audio только:**
- `--hf-token TOKEN` - HuggingFace токен (обязательно)

**NeMo только:**
- `--device cuda` - устройство (cuda/cpu)

## 🐛 Troubleshooting

### pyannote.audio

**Ошибка: "Access to model requires token"**
```bash
# Получите токен на huggingface.co и примите лицензию модели
python swagger_main.py audio.mp3 --hf-token hf_xxxxx --no-diarize
```

**Ошибка: "pyannote.audio not found"**
```bash
pip install pyannote.audio torch torchaudio
```

### NVIDIA NeMo

**Ошибка: "NeMo toolkit not found"**
```bash
pip install nemo_toolkit[asr]
```

**Ошибка: "CUDA out of memory"**
```bash
# Используйте CPU вместо GPU
python swagger_main_nemo.py audio.mp3 --device cpu --preprocess
```

**Медленная работа на CPU:**
```bash
# Уменьшите размер чанков
python swagger_main_nemo.py audio.mp3 --device cpu --chunk-duration 30
```

## 📚 Структура файлов

```
.
├── swagger_main.py                  # pyannote.audio версия
├── swagger_main_nemo.py             # NVIDIA NeMo версия
├── swagger_diarization_addon.py     # addon для pyannote
├── nemo_diarization_addon.py        # addon для NeMo
└── README_nemo.md                   # эта документация
```

## 💡 Когда использовать что?

### Используйте **pyannote.audio**, если:
- ✅ У вас есть HuggingFace токен
- ✅ Нужна быстрая установка (меньше зависимостей)
- ✅ Работаете без GPU
- ✅ Требуется легковесное решение

### Используйте **NVIDIA NeMo**, если:
- ✅ Нет доступа к HuggingFace / не хотите токен
- ✅ Есть GPU NVIDIA (значительно быстрее)
- ✅ Нужна максимальная точность
- ✅ Обрабатываете много файлов (batch)
- ✅ Работаете в закрытой сети без доступа к HuggingFace

## 🔍 Техническая информация

### Архитектура NeMo msdd_v2:

1. **VAD (Voice Activity Detection)** - определение речевой активности
2. **Speaker Embeddings** - извлечение признаков спикера (TitaNet)
3. **MSDD (Multi-scale Diarization Decoder)** - многомасштабная диаризация
4. **Clustering** - группировка сегментов по спикерам

### Форматы выходных файлов:

**Оба скрипта создают:**
- `audio_dn09_general.txt` - транскрипт с метками спикеров
- `audio_dn09_general.json` - полные данные с временными метками
- `results.xlsx` - Excel таблица (batch режим)

## 📞 Поддержка

Для вопросов и проблем:
- pyannote.audio: https://github.com/pyannote/pyannote-audio
- NVIDIA NeMo: https://github.com/NVIDIA/NeMo

---

**Выбирайте версию под ваши задачи!** 🚀
