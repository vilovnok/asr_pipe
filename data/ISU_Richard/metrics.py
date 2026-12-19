import pandas as pd
import sys
import re
from typing import List, Tuple

try:
    from jiwer import wer, cer
    USE_JIWER = True
except ImportError:
    print("ВНИМАНИЕ: библиотека jiwer не установлена.")
    print("Установите её: pip install jiwer")
    USE_JIWER = False

def normalize_text(text: str) -> str:
    """
    Нормализует текст для корректного сравнения:
    - Приводит к нижнему регистру
    - Удаляет все знаки препинания
    - Оставляет только буквы, цифры и пробелы
    - Убирает лишние пробелы

    Args:
        text: исходный текст

    Returns:
        нормализованный текст
    """
    if not text or pd.isna(text):
        return ""

    text = str(text)

    # Приводим к нижнему регистру
    text = text.lower()

    # Удаляем все символы кроме букв, цифр и пробелов
    # \w включает буквы, цифры и подчеркивание для всех языков (включая кириллицу)
    # Оставляем только буквы (любого языка), цифры и пробелы
    text = re.sub(r'[^\w\s]', ' ', text)

    # Убираем подчеркивания (если они есть)
    text = text.replace('_', ' ')

    # Убираем множественные пробелы
    text = re.sub(r'\s+', ' ', text)

    # Убираем пробелы в начале и конце
    text = text.strip()

    return text

def calculate_wer_cer(reference: str, hypothesis: str) -> Tuple[float, float]:
    """
    Вычисляет WER и CER между эталонной и гипотетической строками
    используя библиотеку jiwer.

    ВАЖНО:
    - reference (первый параметр) - это ЭТАЛОН (ground truth)
    - hypothesis (второй параметр) - это ГИПОТЕЗА (предсказание модели)

    Перед вычислением метрик оба текста нормализуются:
    - приводятся к нижнему регистру
    - удаляются все знаки препинания
    - остаются только буквы, цифры и пробелы
    """
    if not USE_JIWER:
        return None, None

    if pd.isna(reference) or pd.isna(hypothesis):
        return None, None

    # Нормализуем оба текста
    reference = normalize_text(reference)
    hypothesis = normalize_text(hypothesis)

    # Если эталон пустой после нормализации
    if len(reference) == 0:
        if len(hypothesis) == 0:
            return 0.0, 0.0
        else:
            return float('inf'), float('inf')

    try:
        # Вычисляем WER и CER с помощью jiwer
        wer_value = wer(reference, hypothesis)
        cer_value = cer(reference, hypothesis)

        return round(wer_value, 4), round(cer_value, 4)
    except Exception as e:
        print(f"Ошибка при вычислении WER/CER: {e}")
        return None, None

def process_excel(input_file: str, output_file: str, column_pairs: List[Tuple[str, str]]):
    """
    Обрабатывает Excel файл, вычисляя WER и CER для каждой пары столбцов

    Args:
        input_file: путь к входному Excel файлу
        output_file: путь к выходному Excel файлу
        column_pairs: список кортежей (столбец_эталон, столбец_гипотеза)
                     ВАЖНО: в каждой паре (ref, hyp):
                     - ref (первый элемент) - ЭТАЛОН (ground truth)
                     - hyp (второй элемент) - ГИПОТЕЗА (предсказание)
    """
    if not USE_JIWER:
        print("ОШИБКА: Невозможно продолжить без библиотеки jiwer")
        return

    try:
        # Читаем Excel файл
        print(f"Чтение файла: {input_file}")
        df = pd.read_excel(input_file)

        print(f"Найдено строк: {len(df)}")
        print(f"Столбцы в файле: {', '.join(df.columns)}")
        print("-" * 70)

        # Проверяем наличие всех указанных столбцов
        all_columns = set()
        for ref_col, hyp_col in column_pairs:
            all_columns.add(ref_col)
            all_columns.add(hyp_col)

        missing_columns = [col for col in all_columns if col not in
                           df.columns]
        if missing_columns:
            print(f"ОШИБКА: следующие столбцы не найдены в файле:")
            for col in missing_columns:
                print(f"  - {col}")
            return

            # Обрабатываем каждую пару столбцов
        for idx, (ref_col, hyp_col) in enumerate(column_pairs, 1):
            print(f"Пара {idx}: Эталон='{ref_col}' vs Гипотеза='{hyp_col}'")

            # Создаем названия для новых столбцов
            wer_col_name = f"WER_{ref_col}_vs_{hyp_col}"
            cer_col_name = f"CER_{ref_col}_vs_{hyp_col}"

            # Вычисляем WER и CER для каждой строки
            wer_values = []
            cer_values = []

            for _, row in df.iterrows():
                ref_text = row[ref_col]
                hyp_text = row[hyp_col]

                wer_val, cer_val = calculate_wer_cer(ref_text, hyp_text)

                wer_values.append(wer_val)
                cer_values.append(cer_val)

            # Добавляем новые столбцы
            df[wer_col_name] = wer_values
            df[cer_col_name] = cer_values

            # Вычисляем средние значения (игнорируя None и inf)
            valid_wer = [w for w in wer_values if w is not None and w !=
                         float('inf')]
            valid_cer = [c for c in cer_values if c is not None and c !=
                         float('inf')]

            avg_wer = sum(valid_wer) / len(valid_wer) if valid_wer else 0
            avg_cer = sum(valid_cer) / len(valid_cer) if valid_cer else 0

            print(f"  ✓ Средний WER: {avg_wer:.4f} ({avg_wer*100:.2f}%)")
            print(f"  ✓ Средний CER: {avg_cer:.4f} ({avg_cer*100:.2f}%)")
            print(f"  ✓ Добавлены столбцы: '{wer_col_name}','{cer_col_name}'")
            print("-" * 70)

        # Сохраняем результат
        df.to_excel(output_file, index=False)
        print(f"✓ ГОТОВО! Файл сохранен: {output_file}")
        print(f"✓ Обработано строк: {len(df)}")
        print(f"✓ Обработано пар столбцов: {len(column_pairs)}")
        print(f"✓ Добавлено столбцов: {len(column_pairs) * 2} (WER + CER для каждой пары)")

    except Exception as e:
        print(f"ОШИБКА при обработке файла: {e}")
        import traceback
        traceback.print_exc()

def parse_column_pairs(args: List[str]) -> List[Tuple[str, str]]:
    """
    Парсит аргументы командной строки в пары столбцов
    Ожидается формат: col1 col2 col3 col4 ... (четное количество)
    Пары: (col1, col2), (col3, col4), ...
    """
    if len(args) % 2 != 0:
        raise ValueError("Количество столбцов должно быть четным (пары: эталон гипотеза)")

    pairs = []
    for i in range(0, len(args), 2):
        pairs.append((args[i], args[i+1]))

    return pairs

if __name__ == "__main__":
    print("=" * 70)
    print("Расчет WER и CER между парами столбцов в Excel (используя jiwer)")
    print("=" * 70)

    # Параметры по умолчанию
    input_file = "data/golden/metrics_summary_numbers.xlsx"
    output_file = "data/golden/metrics_summary_final.xlsx"

    # Пары: (ЭТАЛОН, ГИПОТЕЗА)
    # В каждой паре:
    #   - Первый столбец = ЭТАЛОН (reference, ground truth)
    #   - Второй столбец = ГИПОТЕЗА (hypothesis, предсказание модели)
    #
    # WER/CER показывают, насколько ГИПОТЕЗА отличается от ЭТАЛОНА
    column_pairs = [
        ("Человек_текст_очищенный", "Заказчик_текст_очищенный"),
        ("Заказчик_текст_очищенный", "Whisper_текст_очищенный"),
        ("Человек_текст_очищенный","Whisper_текст_очищенный"),
        ("Человек_текст_очищенный", "Swagger_текст_очищенный"),
        ("Заказчик_текст_очищенный", "Swagger_текст_очищенный"),
        ("Человек_текст_очищенный", "GigaAM_текст_очищенный"),
        ("Заказчик_текст_очищенный", "GigaAM_текст_очищенный"),
        ("Человек_текст_очищенный", "GigaAM_текст_очищенный_nvidia"),
        ("Заказчик_текст_очищенный", "GigaAM_текст_очищенный_nvidia"),
        ("Человек_текст_очищенный", "GigaAM_текст_очищенный_pyanote_адапт_шумодав"),
        ("Заказчик_текст_очищенный", "GigaAM_текст_очищенный_pyanote_адапт_шумодав"),
        ("Человек_текст_очищенный", "GigaAM_текст_очищенный_fixed"),
        ("Заказчик_текст_очищенный", "GigaAM_текст_очищенный_fixed"),
        ("Человек_текст_очищенный", "GigaAM_текст_очищенный_pyannote_community1"),
        ("Заказчик_текст_очищенный", "GigaAM_текст_очищенный_pyannote_community1")
    ]

    # Если параметры переданы через командную строку
    if len(sys.argv) >= 3:
        input_file = sys.argv[1]
        output_file = sys.argv[2]

        # Парсим пары столбцов
        if len(sys.argv) > 3:
            try:
                column_pairs = parse_column_pairs(sys.argv[3:])
            except ValueError as e:
                print(f"ОШИБКА: {e}")
                print("\nИспользование:")
                print("  python script.py input.xlsx output.xlsx ref1 hyp1 ref2 hyp2 ...")
                print("\nПример:")
                print("  python script.py data.xlsx result.xlsx 'Эталон' 'ASR результат' 'Правда' 'Предсказание'")
                sys.exit(1)

    print(f"Входной файл: {input_file}")
    print(f"Выходной файл: {output_file}")
    print(f"Пары столбцов для сравнения:")
    for idx, (ref, hyp) in enumerate(column_pairs, 1):
        print(f"  {idx}. Эталон: '{ref}' <-> Гипотеза: '{hyp}'")
    print("=" * 70)
    print()

    process_excel(input_file, output_file, column_pairs)