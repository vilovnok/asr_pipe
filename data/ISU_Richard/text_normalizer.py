#!/usr/bin/env python3
"""
Утилиты для нормализации русского текста
Включает конвертацию текстовых чисел, морфологическую нормализацию и т.д.
"""

import re
from typing import Optional, List
try:
    import pymorphy2
    PYMORPHY_AVAILABLE = True
except ImportError:
    PYMORPHY_AVAILABLE = False

from russian_text2num import RussianText2Num, text2num, normalize_text_numbers


class RussianTextNormalizer:
    """Нормализатор русского текста для улучшения качества распознавания"""

    def __init__(self, use_pymorphy: bool = True):
        """
        Args:
            use_pymorphy: Использовать pymorphy2 для морфологического анализа
        """
        self.text2num = RussianText2Num()
        self.morph = None

        if use_pymorphy and PYMORPHY_AVAILABLE:
            self.morph = pymorphy2.MorphAnalyzer()

    def normalize_numbers(self, text: str) -> str:
        """
        Нормализует числа в тексте: текстовые -> цифры

        Args:
            text: Исходный текст

        Returns:
            Текст с нормализованными числами
        """
        return self.text2num.replace_text_numbers(text)

    def remove_extra_spaces(self, text: str) -> str:
        """Удаляет лишние пробелы"""
        # Заменяем множественные пробелы на одинарные
        text = re.sub(r'\s+', ' ', text)
        # Убираем пробелы в начале и конце
        text = text.strip()
        # Убираем пробелы перед знаками препинания
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        return text

    def fix_punctuation(self, text: str) -> str:
        """Исправляет пунктуацию"""
        # Добавляем пробел после знаков препинания если его нет
        text = re.sub(r'([.,!?;:])([^\s\d])', r'\1 \2', text)
        return text

    def normalize_case(self, text: str, mode: str = 'sentence') -> str:
        """
        Нормализует регистр текста

        Args:
            text: Исходный текст
            mode: Режим нормализации
                - 'lower': все в нижний регистр
                - 'upper': все в верхний регистр
                - 'sentence': первая буква предложения заглавная
                - 'title': каждое слово с заглавной

        Returns:
            Нормализованный текст
        """
        if mode == 'lower':
            return text.lower()
        elif mode == 'upper':
            return text.upper()
        elif mode == 'title':
            return text.title()
        elif mode == 'sentence':
            # Делаем первую букву каждого предложения заглавной
            sentences = re.split(r'([.!?]\s+)', text.lower())
            result = []
            for i, part in enumerate(sentences):
                if i % 2 == 0 and part:  # Это предложение, а не разделитель
                    result.append(part[0].upper() + part[1:] if part else '')
                else:
                    result.append(part)
            return ''.join(result)
        return text

    def lemmatize(self, text: str) -> str:
        """
        Приводит слова к начальной форме (лемматизация)

        Args:
            text: Исходный текст

        Returns:
            Лемматизированный текст
        """
        if not self.morph:
            return text

        words = text.split()
        lemmatized = []

        for word in words:
            # Сохраняем знаки препинания
            clean_word = word.strip('.,!?;:')
            punct = word[len(clean_word):]

            if clean_word:
                parsed = self.morph.parse(clean_word)[0]
                lemmatized.append(parsed.normal_form + punct)
            else:
                lemmatized.append(word)

        return ' '.join(lemmatized)

    def normalize_full(self, text: str,
                      convert_numbers: bool = True,
                      fix_spaces: bool = True,
                      fix_punct: bool = True,
                      normalize_case: Optional[str] = None,
                      lemmatize: bool = False) -> str:
        """
        Полная нормализация текста

        Args:
            text: Исходный текст
            convert_numbers: Конвертировать текстовые числа в цифры
            fix_spaces: Исправить пробелы
            fix_punct: Исправить пунктуацию
            normalize_case: Режим нормализации регистра (None = не менять)
            lemmatize: Лемматизировать текст

        Returns:
            Нормализованный текст
        """
        result = text

        if convert_numbers:
            result = self.normalize_numbers(result)

        if fix_spaces:
            result = self.remove_extra_spaces(result)

        if fix_punct:
            result = self.fix_punctuation(result)

        if normalize_case:
            result = self.normalize_case(result, mode=normalize_case)

        if lemmatize and self.morph:
            result = self.lemmatize(result)

        return result


def normalize_transcription(text: str, mode: str = 'default') -> str:
    """
    Удобная функция для нормализации транскрипции

    Args:
        text: Исходная транскрипция
        mode: Режим нормализации
            - 'default': конвертация чисел + пробелы + пунктуация
            - 'full': полная нормализация
            - 'minimal': только пробелы

    Returns:
        Нормализованная транскрипция
    """
    normalizer = RussianTextNormalizer()

    if mode == 'minimal':
        return normalizer.remove_extra_spaces(text)
    elif mode == 'full':
        return normalizer.normalize_full(
            text,
            convert_numbers=True,
            fix_spaces=True,
            fix_punct=True,
            normalize_case='lower',
            lemmatize=False
        )
    else:  # default
        return normalizer.normalize_full(
            text,
            convert_numbers=True,
            fix_spaces=True,
            fix_punct=True,
            normalize_case=None,
            lemmatize=False
        )


# Тесты
if __name__ == '__main__':
    normalizer = RussianTextNormalizer()

    print("=" * 70)
    print("Тесты нормализации русского текста")
    print("=" * 70)

    test_texts = [
        "  У   меня   есть    двадцать три    яблока  ",
        "встреча в четырнадцать часов.следующая в пятнадцать",
        "Это   стоит  две тысячи   пятьсот   рублей!",
        "ПРИВЕТ КАК ДЕЛА",
        "я    пошел    гулять,когда   закончил   работу"
    ]

    print("\n--- Тест 1: Базовая нормализация ---")
    for text in test_texts[:3]:
        normalized = normalize_transcription(text, mode='default')
        print(f"Исходный:  '{text}'")
        print(f"Результат: '{normalized}'")
        print()

    print("--- Тест 2: Минимальная нормализация ---")
    text = "  много    пробелов   "
    print(f"Исходный:  '{text}'")
    print(f"Результат: '{normalize_transcription(text, mode='minimal')}'")
    print()

    print("--- Тест 3: Полная нормализация ---")
    text = "  Я   ПОШЕЛ в   магазин  ,купил  два   яблока!"
    print(f"Исходный:  '{text}'")
    print(f"Результат: '{normalize_transcription(text, mode='full')}'")
    print()

    if PYMORPHY_AVAILABLE:
        print("--- Тест 4: Лемматизация ---")
        text = "я пошел в магазин и купил яблоки"
        lemmatized = normalizer.normalize_full(text, lemmatize=True)
        print(f"Исходный:       '{text}'")
        print(f"Лемматизация:   '{lemmatized}'")
    else:
        print("--- Тест 4: Лемматизация ---")
        print("pymorphy2 не установлен, лемматизация недоступна")

    print("\n" + "=" * 70)
