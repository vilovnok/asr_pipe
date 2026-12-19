# Решение проблемы с rus2num / natasha

## Проблема

При попытке установить `rus2num` возникает ошибка:
```
× Failed to download `natasha==0.10.0`
HTTP status client error (403 The package is blocked)
```

Пакет `natasha` заблокирован в корпоративном репозитории Sberbank.

## ✅ Решения

### Вариант 1: Собственная реализация (Рекомендуется)

Мы создали собственный модуль `russian_text2num.py`, который не требует внешних зависимостей.

**Использование:**

```python
from russian_text2num import text2num, normalize_text_numbers

# Конвертация текста в число
number = text2num("двадцать три")  # -> 23

# Нормализация текста
text = "У меня двадцать три яблока"
normalized = normalize_text_numbers(text)  # -> "У меня 23 яблока"
```

**Поддерживаемые числа:**
- Единицы: один, два, три... девять
- Десятки: десять, двадцать, тридцать... девяносто
- Сотни: сто, двести, триста... девятьсот
- Масштабы: тысяча, миллион, миллиард

**Примеры:**
```python
text2num("один") # -> 1
text2num("двадцать три") # -> 23
text2num("сто пять") # -> 105
text2num("две тысячи двадцать четыре") # -> 2024
text2num("пять тысяч") # -> 5000
text2num("один миллион") # -> 1000000
```

### Вариант 2: Полная нормализация текста

Используйте модуль `text_normalizer.py` для комплексной нормализации:

```python
from text_normalizer import normalize_transcription, RussianTextNormalizer

# Быстрая нормализация
text = "  У меня   двадцать три    яблока  "
normalized = normalize_transcription(text)
# -> "У меня 23 яблока"

# Полная нормализация с настройками
normalizer = RussianTextNormalizer()
normalized = normalizer.normalize_full(
    text,
    convert_numbers=True,    # Конвертировать числа
    fix_spaces=True,         # Исправить пробелы
    fix_punct=True,          # Исправить пунктуацию
    normalize_case='lower',  # Нормализовать регистр
    lemmatize=False          # Лемматизация
)
```

### Вариант 3: num2words (обратная конвертация)

Если нужно конвертировать цифры в текст (обратная операция):

```bash
.venv/bin/pip install num2words
```

```python
from num2words import num2words

# Цифры -> текст
num2words(23, lang='ru')  # -> 'двадцать три'
num2words(2024, lang='ru')  # -> 'две тысячи двадцать четыре'
```

### Вариант 4: pymorphy2 (морфологический анализ)

Для продвинутой работы с русским языком:

```bash
.venv/bin/pip install pymorphy2
```

```python
import pymorphy2

morph = pymorphy2.MorphAnalyzer()

# Лемматизация
word = morph.parse('яблоками')[0]
print(word.normal_form)  # -> 'яблоко'

# Склонение
word = morph.parse('яблоко')[0]
print(word.inflect({'plur', 'gent'}).word)  # -> 'яблок'
```

## 📦 Установленные пакеты

```bash
# Успешно установлены:
✅ num2words       - конвертация чисел в слова
✅ pymorphy2       - морфологический анализ русского языка
✅ requests        - HTTP клиент
✅ pandas          - обработка данных
✅ openpyxl        - работа с Excel

# Заблокированы:
❌ rus2num         - не найден в репозитории
❌ natasha         - заблокирован (403)
```

## 🔧 Интеграция в проекты

### Пример: Нормализация транскрипций для метрик

```python
from text_normalizer import normalize_transcription

# В скрипте metrics.py можно добавить нормализацию:
def calculate_wer_normalized(reference: str, hypothesis: str) -> float:
    # Нормализуем оба текста перед сравнением
    ref_norm = normalize_transcription(reference, mode='full')
    hyp_norm = normalize_transcription(hypothesis, mode='full')
    
    # Вычисляем WER
    return calculate_wer(ref_norm, hyp_norm)
```

### Пример: Постобработка результатов Speech API

```python
from text_normalizer import RussianTextNormalizer

normalizer = RussianTextNormalizer()

# После получения результата от API
api_result = "  У   меня двадцать   три яблока  "
clean_result = normalizer.normalize_full(
    api_result,
    convert_numbers=True,
    fix_spaces=True,
    fix_punct=True
)
# -> "У меня 23 яблока"
```

## 📝 Созданные файлы

1. **`russian_text2num.py`** - конвертер текстовых чисел в цифры
   - Класс `RussianText2Num`
   - Функции `text2num()`, `normalize_text_numbers()`

2. **`text_normalizer.py`** - полная нормализация текста
   - Класс `RussianTextNormalizer`
   - Функция `normalize_transcription()`
   - Поддержка pymorphy2 для лемматизации

## 🧪 Тестирование

```bash
# Тест конвертера чисел
.venv/bin/python3 russian_text2num.py

# Тест нормализатора
.venv/bin/python3 -c "from text_normalizer import normalize_transcription; print(normalize_transcription('двадцать три яблока'))"
```

## 💡 Рекомендации

1. **Для базовой конвертации чисел** → используйте `russian_text2num.py`
2. **Для комплексной нормализации** → используйте `text_normalizer.py`
3. **Для морфологии** → используйте `pymorphy2`
4. **Для обратной конвертации** → используйте `num2words`

Все модули работают без заблокированных зависимостей! ✅
