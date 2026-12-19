#!/usr/bin/env python3
"""
Тестовый скрипт для проверки нормализации текста и расчета WER/CER
"""

import re
from jiwer import wer, cer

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
]

for original, expected in test_cases:
    normalized = normalize_text(original)
    status = "✓" if normalized == expected else "✗"
    print(f"\n{status} Исходный:      '{original}'")
    print(f"  Нормализован:  '{normalized}'")
    print(f"  Ожидалось:     '{expected}'")
    if normalized != expected:
        print(f"  ОШИБКА: не совпадает!")

print("\n" + "=" * 70)
print("ТЕСТ РАСЧЕТА WER И CER")
print("=" * 70)

# Пример 1: Идентичные тексты
ref1 = "Привет, как дела?"
hyp1 = "Привет, как дела?"
ref1_norm = normalize_text(ref1)
hyp1_norm = normalize_text(hyp1)

print(f"\nПример 1: Идентичные тексты")
print(f"Эталон:   '{ref1}' → '{ref1_norm}'")
print(f"Гипотеза: '{hyp1}' → '{hyp1_norm}'")
print(f"WER: {wer(ref1_norm, hyp1_norm):.4f} (ожидается 0.0)")
print(f"CER: {cer(ref1_norm, hyp1_norm):.4f} (ожидается 0.0)")

# Пример 2: Одно слово отличается
ref2 = "Привет как дела"
hyp2 = "Привет как жизнь"
ref2_norm = normalize_text(ref2)
hyp2_norm = normalize_text(hyp2)

print(f"\nПример 2: Одно слово из трех отличается")
print(f"Эталон:   '{ref2}' → '{ref2_norm}'")
print(f"Гипотеза: '{hyp2}' → '{hyp2_norm}'")
wer_val = wer(ref2_norm, hyp2_norm)
cer_val = cer(ref2_norm, hyp2_norm)
print(f"WER: {wer_val:.4f} (1/3 = 0.3333)")
print(f"CER: {cer_val:.4f}")

# Пример 3: Разные знаки препинания, но одинаковые слова
ref3 = "Привет, мир!!!"
hyp3 = "Привет мир"
ref3_norm = normalize_text(ref3)
hyp3_norm = normalize_text(hyp3)

print(f"\nПример 3: Разные знаки препинания, одинаковые слова")
print(f"Эталон:   '{ref3}' → '{ref3_norm}'")
print(f"Гипотеза: '{hyp3}' → '{hyp3_norm}'")
print(f"WER: {wer(ref3_norm, hyp3_norm):.4f} (ожидается 0.0)")
print(f"CER: {cer(ref3_norm, hyp3_norm):.4f} (ожидается 0.0)")

# Пример 4: Разный регистр
ref4 = "ПРИВЕТ КАК ДЕЛА"
hyp4 = "привет как дела"
ref4_norm = normalize_text(ref4)
hyp4_norm = normalize_text(hyp4)

print(f"\nПример 4: Разный регистр букв")
print(f"Эталон:   '{ref4}' → '{ref4_norm}'")
print(f"Гипотеза: '{hyp4}' → '{hyp4_norm}'")
print(f"WER: {wer(ref4_norm, hyp4_norm):.4f} (ожидается 0.0)")
print(f"CER: {cer(ref4_norm, hyp4_norm):.4f} (ожидается 0.0)")

print("\n" + "=" * 70)
print("ВАЖНО: В каждой паре (ref, hyp):")
print("  - ref (reference) = ЭТАЛОН (ground truth)")
print("  - hyp (hypothesis) = ГИПОТЕЗА (предсказание модели)")
print("  - WER/CER показывают, насколько ГИПОТЕЗА отличается от ЭТАЛОНА")
print("=" * 70)
