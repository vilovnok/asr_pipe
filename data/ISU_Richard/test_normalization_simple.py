#!/usr/bin/env python3
"""
Тестовый скрипт для проверки нормализации текста (без jiwer)
"""

import re

def normalize_text(text: str) -> str:
    """
    Нормализует текст для корректного сравнения
    """
    if not text:
        return ""

    text = str(text)
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = text.replace('_', ' ')
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()

    return text

# Тестовые примеры
print("=" * 70)
print("ТЕСТ НОРМАЛИЗАЦИИ ТЕКСТА")
print("=" * 70)

test_cases = [
    ("Привет, мир!", "привет мир"),
    ("Hello, World! 123", "hello world 123"),
    ("Это   текст...  с    пробелами!!!", "это текст с пробелами"),
    ("ЗАГЛАВНЫЕ буквы, знаки: ?!;", "заглавные буквы знаки"),
    ("test_with_underscore", "test with underscore"),
    ("Текст (в скобках)", "текст в скобках"),
    ("Email: user@mail.ru", "email user mail ru"),
    ("Лидия, добрый день! Как дела?", "лидия добрый день как дела"),
    ("У нас с тобой были договорённости...", "у нас с тобой были договорённости"),
]

all_passed = True
for original, expected in test_cases:
    normalized = normalize_text(original)
    status = "✓" if normalized == expected else "✗"
    print(f"\n{status} Исходный:      '{original}'")
    print(f"  Нормализован:  '{normalized}'")
    print(f"  Ожидалось:     '{expected}'")
    if normalized != expected:
        print(f"  ⚠️  ОШИБКА: не совпадает!")
        all_passed = False

print("\n" + "=" * 70)
if all_passed:
    print("✓ ВСЕ ТЕСТЫ ПРОЙДЕНЫ!")
else:
    print("✗ НЕКОТОРЫЕ ТЕСТЫ НЕ ПРОШЛИ")
print("=" * 70)

print("\nПримеры нормализации реальных данных:")
print("=" * 70)

real_examples = [
    "Лидия, добрый день. Как твое настроение? Как дела?",
    "Добрый день. Хорошее настроение",
    "Да?  Ну, щас.",
    "У нас с тобой были договоренности по нашим целевым задачам: по сохранению, по повышению уровня, по докупку опций.",
]

for example in real_examples:
    normalized = normalize_text(example)
    print(f"\nИсходный:     {example}")
    print(f"Нормализован: {normalized}")

print("\n" + "=" * 70)
print("ВАЖНАЯ ИНФОРМАЦИЯ:")
print("=" * 70)
print("""
В функции calculate_wer_cer(reference, hypothesis):
  - reference (первый параметр) = ЭТАЛОН (ground truth)
  - hypothesis (второй параметр) = ГИПОТЕЗА (предсказание)

В парах столбцов column_pairs = [(ref_col, hyp_col), ...]:
  - ref_col (первый элемент) = столбец с ЭТАЛОНОМ
  - hyp_col (второй элемент) = столбец с ГИПОТЕЗОЙ

Примеры пар:
  ("Человек_текст_очищенный", "Whisper_текст_очищенный")
   ^ЭТАЛОН                    ^ГИПОТЕЗА

  → Считаем, насколько Whisper отличается от человеческой транскрипции

  ("Заказчик_текст_очищенный", "GigaAM_текст_очищенный")
   ^ЭТАЛОН                      ^ГИПОТЕЗА

  → Считаем, насколько GigaAM отличается от транскрипции заказчика
""")
print("=" * 70)
