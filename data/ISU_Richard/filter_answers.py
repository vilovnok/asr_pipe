#!/usr/bin/env python3
"""
Скрипт для фильтрации данных из answers.xlsx

Фильтрация по критериям:
1. Оставить только строки со status = "ACCEPTED"
2. Оставить только file_name, у которых ровно 3 ответа (3 строки)

Использование:
    python filter_answers.py
    python filter_answers.py --input data/input/answers.xlsx --output data/output/filtered_answers.xlsx
"""

import argparse
import sys
from pathlib import Path
from collections import Counter

try:
    import openpyxl
    from openpyxl import Workbook
except ImportError:
    print("❌ openpyxl не установлен. Установите: pip install openpyxl")
    sys.exit(1)


def filter_excel(input_path: str, output_path: str):
    """Фильтрует Excel файл по критериям"""

    print("=" * 70)
    print("📊 ФИЛЬТРАЦИЯ ANSWERS.XLSX")
    print("=" * 70)

    # Загрузка файла
    print(f"📂 Загрузка: {input_path}")
    wb = openpyxl.load_workbook(input_path)
    ws = wb.active

    # Получение заголовков
    headers = [cell.value for cell in ws[1]]
    print(f"✓ Столбцов: {len(headers)}")

    # Найти индексы нужных столбцов
    try:
        status_idx = headers.index('status')
        file_name_idx = headers.index('file_name')
    except ValueError as e:
        print(f"❌ Не найден столбец: {e}")
        return 1

    # Шаг 1: Фильтрация по status = "ACCEPTED"
    print("\n🔍 Шаг 1: Фильтрация по status = 'ACCEPTED'")

    accepted_rows = []
    total_rows = ws.max_row - 1  # Минус заголовок

    for row in list(ws.rows)[1:]:  # Пропускаем заголовок
        row_data = [cell.value for cell in row]
        if row_data[status_idx] == 'ACCEPTED':
            accepted_rows.append(row_data)

    print(f"  Всего строк: {total_rows}")
    print(f"  ACCEPTED: {len(accepted_rows)}")
    print(f"  Отфильтровано: {total_rows - len(accepted_rows)}")

    # Шаг 2: Подсчёт количества ответов для каждого file_name
    print("\n🔍 Шаг 2: Подсчёт ответов по file_name")

    file_name_counts = Counter([row[file_name_idx] for row in accepted_rows])

    # Оставляем только file_name с ровно 3 ответами
    file_names_with_3_answers = {
        fname for fname, count in file_name_counts.items() if count == 3
    }

    print(f"  Уникальных file_name: {len(file_name_counts)}")
    print(f"  file_name с 3 ответами: {len(file_names_with_3_answers)}")

    # Распределение по количеству ответов
    count_distribution = Counter(file_name_counts.values())
    print("\n  Распределение по количеству ответов:")
    for count in sorted(count_distribution.keys()):
        print(f"    {count} ответа(ов): {count_distribution[count]} файлов")

    # Шаг 3: Фильтрация строк с file_name, у которых 3 ответа
    print("\n🔍 Шаг 3: Отбор строк с file_name (3 ответа)")

    filtered_rows = [
        row for row in accepted_rows
        if row[file_name_idx] in file_names_with_3_answers
    ]

    print(f"  Итоговое количество строк: {len(filtered_rows)}")

    # Сохранение в новый файл
    print("\n💾 Сохранение результата")

    wb_new = Workbook()
    ws_new = wb_new.active

    # Записываем заголовки
    ws_new.append(headers)

    # Записываем отфильтрованные строки
    for row_data in filtered_rows:
        ws_new.append(row_data)

    # Создаём директорию если нужно
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    wb_new.save(output_path)
    print(f"✓ Сохранено: {output_path}")

    # Статистика по file_name
    print("\n📈 СТАТИСТИКА ПО FILE_NAME (с 3 ответами)")
    print("=" * 70)

    file_names_sorted = sorted(file_names_with_3_answers)
    print(f"Всего файлов с 3 ответами: {len(file_names_sorted)}")
    print("\nПримеры file_name:")
    for fname in file_names_sorted[:10]:
        print(f"  - {fname}")

    if len(file_names_sorted) > 10:
        print(f"  ... и ещё {len(file_names_sorted) - 10} файлов")

    print("\n✅ ГОТОВО")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Фильтрация answers.xlsx: status=ACCEPTED и file_name с 3 ответами",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        default="data/input/answers.xlsx",
        help="Путь к входному файлу (default: data/input/answers.xlsx)"
    )
    parser.add_argument(
        "--output",
        default="data/golden/filtered_answers.xlsx",
        help="Путь к выходному файлу (default: data/golden/filtered_answers.xlsx)"
    )

    args = parser.parse_args()

    # Проверка существования входного файла
    if not Path(args.input).exists():
        print(f"❌ Файл не найден: {args.input}")
        return 1

    try:
        return filter_excel(args.input, args.output)
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
