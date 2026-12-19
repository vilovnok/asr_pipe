#!/usr/bin/env python3
"""
Скрипт для заполнения столбцов GigaAM_текст_очищенный и GigaAM_диаризация
в файле metrics_summary.xlsx на основе данных из папки с результатами GigaAM
"""

import json
import os
from pathlib import Path
from openpyxl import load_workbook

def load_gigaam_transcription(audio_number, results_dir):
    """
    Загружает данные транскрипции GigaAM для заданного номера аудио

    Args:
        audio_number: номер аудио дорожки
        results_dir: путь к папке с результатами GigaAM

    Returns:
        tuple: (cleaned_text, diarization_text) или (None, None) если файл не найден
    """
    # Формируем имя файла JSON
    json_filename = f"{audio_number} (1)_dn0.5_high_transcription.json"
    json_path = os.path.join(results_dir, json_filename)

    if not os.path.exists(json_path):
        print(f"ВНИМАНИЕ: файл не найден: {json_filename}")
        return None, None

    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Формируем очищенный текст (просто текст без меток спикеров)
        cleaned_text = ' '.join([segment['text'] for segment in data])

        # Формируем текст с диаризацией в формате [SPEAKER_XX]\nHH:MM:SS.mmm | текст
        diarization_lines = []
        for segment in data:
            speaker = segment['speaker']
            start_time = segment['start']
            text = segment['text']

            # Конвертируем время в формат HH:MM:SS.mmm
            hours = int(start_time // 3600)
            minutes = int((start_time % 3600) // 60)
            seconds = start_time % 60
            time_str = f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"

            diarization_lines.append(f"[{speaker}]\n{time_str} | {text}")

        diarization_text = '\n'.join(diarization_lines)

        return cleaned_text, diarization_text

    except Exception as e:
        print(f"ОШИБКА при обработке файла {json_filename}: {e}")
        return None, None


def fill_gigaam_columns(excel_path, results_dir, output_path=None):
    """
    Заполняет столбцы GigaAM в Excel файле

    Args:
        excel_path: путь к входному Excel файлу
        results_dir: путь к папке с результатами GigaAM
        output_path: путь к выходному файлу (если None, перезаписывает исходный)
    """
    if output_path is None:
        output_path = excel_path

    print(f"Загружаем Excel файл: {excel_path}")
    wb = load_workbook(excel_path)
    ws = wb.active

    # Находим индексы столбцов
    headers = [cell.value for cell in ws[1]]
    print(f"Найденные столбцы: {headers}")

    try:
        audio_col_idx = headers.index('номер аудио дорожки') + 1
        text_col_idx = headers.index('GigaAM_текст_очищенный_pyannote_community1') + 1
        diar_col_idx = headers.index('GigaAM_диаризация_pyannote_community1') + 1
    except ValueError as e:
        print(f"ОШИБКА: не удалось найти необходимые столбцы: {e}")
        return

    print(f"Индексы столбцов:")
    print(f"  - номер аудио дорожки: {audio_col_idx}")
    print(f"  - GigaAM_текст_очищенный: {text_col_idx}")
    print(f"  - GigaAM_диаризация: {diar_col_idx}")
    print("-" * 70)

    # Обрабатываем каждую строку (пропускаем заголовок)
    processed = 0
    not_found = 0

    for row_idx in range(2, ws.max_row + 1):
        audio_number = ws.cell(row=row_idx, column=audio_col_idx).value

        if audio_number is None:
            continue

        print(f"Обработка строки {row_idx}: аудио номер {audio_number}")

        # Загружаем данные транскрипции
        cleaned_text, diarization_text = load_gigaam_transcription(
            audio_number, results_dir
        )

        if cleaned_text is not None:
            ws.cell(row=row_idx, column=text_col_idx, value=cleaned_text)
            ws.cell(row=row_idx, column=diar_col_idx, value=diarization_text)
            processed += 1
            print(f"  ✓ Данные добавлены")
        else:
            not_found += 1
            print(f"  ✗ Данные не найдены")

    print("-" * 70)
    print(f"Сохраняем результат в: {output_path}")
    wb.save(output_path)

    print("=" * 70)
    print(f"✓ ГОТОВО!")
    print(f"  - Обработано строк: {processed}")
    print(f"  - Не найдено файлов: {not_found}")
    print(f"  - Всего строк: {ws.max_row - 1}")
    print("=" * 70)


if __name__ == "__main__":
    # Пути по умолчанию
    project_root = Path(__file__).parent
    excel_path = project_root / "data/golden/metrics_summary.xlsx"
    results_dir = project_root / "data/output/gigaam/results/results"

    print("=" * 70)
    print("Заполнение столбцов GigaAM в metrics_summary.xlsx")
    print("=" * 70)
    print(f"Excel файл: {excel_path}")
    print(f"Папка с результатами: {results_dir}")
    print("=" * 70)
    print()

    fill_gigaam_columns(str(excel_path), str(results_dir))
