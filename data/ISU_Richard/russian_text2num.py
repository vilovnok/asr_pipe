#!/usr/bin/env python3
"""
Утилита для конвертации текстовых чисел в цифры (русский язык)
Альтернатива для rus2num без зависимости от natasha
"""

import re
from typing import Dict, List, Optional


class RussianText2Num:
    """Конвертер текстовых чисел в цифры для русского языка"""

    # Словари для базовых чисел
    ONES = {
        'ноль': 0, 'один': 1, 'одна': 1, 'одно': 1,
        'два': 2, 'две': 2, 'три': 3, 'четыре': 4,
        'пять': 5, 'шесть': 6, 'семь': 7, 'восемь': 8, 'девять': 9
    }

    TEENS = {
        'десять': 10, 'одиннадцать': 11, 'двенадцать': 12,
        'тринадцать': 13, 'четырнадцать': 14, 'пятнадцать': 15,
        'шестнадцать': 16, 'семнадцать': 17, 'восемнадцать': 18, 'девятнадцать': 19
    }

    TENS = {
        'двадцать': 20, 'тридцать': 30, 'сорок': 40,
        'пятьдесят': 50, 'шестьдесят': 60, 'семьдесят': 70,
        'восемьдесят': 80, 'девяносто': 90
    }

    HUNDREDS = {
        'сто': 100, 'двести': 200, 'триста': 300,
        'четыреста': 400, 'пятьсот': 500, 'шестьсот': 600,
        'семьсот': 700, 'восемьсот': 800, 'девятьсот': 900
    }

    SCALES = {
        'тысяча': 1000, 'тысячи': 1000, 'тысяч': 1000,
        'миллион': 1000000, 'миллиона': 1000000, 'миллионов': 1000000,
        'миллиард': 1000000000, 'миллиарда': 1000000000, 'миллиардов': 1000000000,
    }

    def __init__(self):
        # Создаем общий словарь всех слов-чисел
        self.number_words = {}
        self.number_words.update(self.ONES)
        self.number_words.update(self.TEENS)
        self.number_words.update(self.TENS)
        self.number_words.update(self.HUNDREDS)
        self.number_words.update(self.SCALES)

    def text_to_num(self, text: str) -> Optional[int]:
        """
        Конвертирует текстовое представление числа в число

        Args:
            text: Текстовое число (например, "двадцать три")

        Returns:
            Число или None если не удалось распознать
        """
        text = text.lower().strip()
        words = text.split()

        if not words:
            return None

        total = 0
        current = 0

        for word in words:
            # Пропускаем соединительные слова
            if word in ['и']:
                continue

            # Проверяем масштабные единицы (тысяча, миллион и т.д.)
            if word in self.SCALES:
                if current == 0:
                    current = 1
                total += current * self.SCALES[word]
                current = 0
            # Проверяем обычные числа
            elif word in self.number_words:
                current += self.number_words[word]
            else:
                # Неизвестное слово
                return None

        return total + current

    def replace_text_numbers(self, text: str, replace_with_digits: bool = True) -> str:
        """
        Заменяет текстовые числа в тексте на цифры

        Args:
            text: Исходный текст
            replace_with_digits: Заменять на цифры (True) или оставить как есть (False)

        Returns:
            Текст с замененными числами
        """
        # Паттерн для поиска потенциальных чисел
        words = text.split()
        result = []
        i = 0

        while i < len(words):
            word = words[i].lower().strip('.,!?;:')

            # Проверяем является ли слово числом
            if word in self.number_words:
                # Собираем последовательность слов-чисел
                number_sequence = [words[i]]
                j = i + 1

                while j < len(words):
                    next_word = words[j].lower().strip('.,!?;:')
                    if next_word in self.number_words or next_word == 'и':
                        number_sequence.append(words[j])
                        j += 1
                    else:
                        break

                # Пытаемся преобразовать
                number_text = ' '.join([w.lower().strip('.,!?;:') for w in number_sequence])
                num = self.text_to_num(number_text)

                if num is not None and replace_with_digits:
                    result.append(str(num))
                else:
                    result.extend(number_sequence)

                i = j
            else:
                result.append(words[i])
                i += 1

        return ' '.join(result)


def text2num(text: str) -> Optional[int]:
    """
    Удобная функция для конвертации текста в число

    Args:
        text: Текстовое число

    Returns:
        Число или None
    """
    converter = RussianText2Num()
    return converter.text_to_num(text)


def normalize_text_numbers(text: str) -> str:
    """
    Нормализует текст, заменяя текстовые числа на цифры

    Args:
        text: Исходный текст

    Returns:
        Нормализованный текст
    """
    converter = RussianText2Num()
    return converter.replace_text_numbers(text)


# Тесты
if __name__ == '__main__':
    converter = RussianText2Num()

    # Тестовые примеры
    test_cases = [
        ('один', 1),
        ('десять', 10),
        ('двадцать три', 23),
        ('сто пять', 105),
        ('две тысячи двадцать четыре', 2024),
        ('пять тысяч', 5000),
        ('один миллион', 1000000),
        ('триста сорок два', 342),
    ]

    print("=" * 60)
    print("Тесты конвертации текстовых чисел")
    print("=" * 60)

    for text, expected in test_cases:
        result = converter.text_to_num(text)
        status = "✓" if result == expected else "✗"
        print(f"{status} '{text}' -> {result} (ожидалось: {expected})")

    print("\n" + "=" * 60)
    print("Тесты нормализации текста")
    print("=" * 60)

    text_examples = [
        "У меня есть двадцать три яблока",
        "Встреча в четырнадцать часов",
        "Цена составляет две тысячи пятьсот рублей",
        "Это произошло в две тысячи двадцать четвертом году"
    ]

    for text in text_examples:
        normalized = converter.replace_text_numbers(text)
        print(f"Исходный:      {text}")
        print(f"Нормализован:  {normalized}")
        print()
