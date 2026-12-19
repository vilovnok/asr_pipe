# Обновление audio_pipeline.py - Исправление работы rus2num

## 🔧 Внесенные изменения

Файл `audio_pipeline.py` был обновлен для использования собственного модуля `russian_text2num.py` вместо заблокированного пакета `rus2num`.

## ✅ Что было исправлено:

### 1. Исправлена опечатка в импорте (строка 874)
**Было:**
```python
from run2num import Rus2Num  # ❌ Опечатка: run2num вместо rus2num
```

**Стало:**
```python
from russian_text2num import RussianText2Num  # ✅ Собственная реализация
```

### 2. Обновлена функция `_get_rus2num()` (строки 866-880)
Теперь использует класс `RussianText2Num` из нашего модуля `russian_text2num.py`.

### 3. Обновлена функция `clean_transcript_text()` (строки 883-901)
Изменен способ вызова конвертера:

**Было:**
```python
cleaned = converter(cleaned)  # ❌ Вызов как функция (rus2num API)
```

**Стало:**
```python
cleaned = converter.replace_text_numbers(cleaned, replace_with_digits=True)  # ✅ Метод нашего класса
```

### 4. Обновлены комментарии (строки 841-860)
Документация теперь отражает использование `russian_text2num.py` вместо пакета `rus2num`.

## 🎯 Результат

Функция `clean_transcript_text()` теперь корректно:
- Удаляет пометки в скобках: `[неразборчиво]`, `(смех)`, `{шум}`
- Удаляет инлайн-метки спикера: `Спикер 1:`, `Speaker 2:`
- Конвертирует текстовые числа в цифры: `двадцать три` → `23`
- Убирает лишние пробелы

## ✨ Тестирование

```bash
cd /home/work/23873694@sigma.sbrf.ru/IdeaProjects/ISU_meetings_protocol

# Быстрый тест
python3 -c "
from russian_text2num import RussianText2Num
converter = RussianText2Num()
result = converter.replace_text_numbers('У меня двадцать три яблока')
print(f'Результат: {result}')
"
```

**Примеры работы:**

| Исходный текст | Очищенный текст |
|---------------|-----------------|
| `У меня двадцать три яблока` | `У меня 23 яблока` |
| `Спикер 1: Встреча в четырнадцать часов` | `Встреча в 14 часов` |
| `[неразборчиво] стоит две тысячи рублей` | `стоит 2000 рублей` |
| `Всего сто пять участников (включая гостей)` | `Всего 105 участников` |

## 📝 Использование

Теперь `audio_pipeline.py` можно запускать как обычно:

```bash
# Один файл
python3 audio_pipeline.py audio.mp3

# Папка с файлами
python3 audio_pipeline.py data/input/pool-1/

# С метриками
python3 audio_pipeline.py data/input/pool-1/ \
    --filtered-answers data/output/filtered_answers.xlsx
```

Модуль `russian_text2num.py` будет автоматически загружен при расчёте метрик WER/CER.

## 🔗 Связанные файлы

- `russian_text2num.py` - собственная реализация конвертера
- `text_normalizer.py` - расширенная нормализация текста
- `RUS2NUM_SOLUTION.md` - полная документация решения

## ⚠️ Важно

Если модуль `russian_text2num.py` не будет найден, `audio_pipeline.py` продолжит работать, но **без конвертации текстовых чисел**. Убедитесь, что оба файла находятся в одной директории:

```
ISU_meetings_protocol/
├── audio_pipeline.py
├── russian_text2num.py
├── text_normalizer.py
└── ...
```

## ✅ Всё готово!

Проблема с заблокированным пакетом `rus2num` полностью решена. Скрипт `audio_pipeline.py` теперь использует собственную реализацию без внешних зависимостей.
