#!/usr/bin/env python3
"""
Скрипт для заполнения столбцов GigaAM_диаризация и GigaAM_текст_очищенный
в файле metrics_summary.xlsx на основе данных из папки data/output/gigaam/results/

Использование:
    python fill_gigaam_results.py
"""

import json
import os
from pathlib import Path
from openpyxl import load_workbook


def parse_gigaam_txt(txt_path: str) -> tuple[str, str]:
    """
    Парсит .txt файл GigaAM и возвращает кортеж (диаризация, очищенный_текст)

    Формат txt файла:
    [SPEAKER_00]
    00:00:00.000 | Текст сегмента 1

    [SPEAKER_01]
    00:00:15.000 | Текст сегмента 2
    """
    with open(txt_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Разбиваем на блоки спикеров
    lines = content.strip().split('\n')

    diarization_parts = []
    text_parts = []

    current_speaker = None

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Строка со спикером
        if line.startswith('[SPEAKER_'):
            current_speaker = line.strip('[]')
        # Строка с текстом
        elif '|' in line and current_speaker:
            timestamp, text = line.split('|', 1)
            timestamp = timestamp.strip()
            text = text.strip()

            # Формируем диаризацию: [SPEAKER_XX]\nHH:MM:SS.mmm | Текст
            diarization_parts.append(f"[{current_speaker}]\n{timestamp} | {text}")

            # Для очищенного текста берем только сам текст
            text_parts.append(text)

    diarization = '\n\n'.join(diarization_parts)
    cleaned_text = ' '.join(text_parts)

    return diarization, cleaned_text


def parse_gigaam_json(json_path: str) -> tuple[str, str]:
    """
    Парсит .json файл GigaAM и возвращает кортеж (диаризация, очищенный_текст)

    Формат JSON:
    [
      {
        "start": 0.0,
        "end": 15.0,
        "speaker": "SPEAKER_00",
        "text": "Текст сегмента"
      },
      ...
    ]
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    diarization_parts = []
    text_parts = []

    for segment in data:
        speaker = segment.get('speaker', 'SPEAKER_00')
        start = segment.get('start', 0.0)
        text = segment.get('text', '').strip()

        # Конвертируем время в формат HH:MM:SS.mmm
        hours = int(start // 3600)
        minutes = int((start % 3600) // 60)
        seconds = start % 60
        timestamp = f"{hours:02d}:{minutes:02d}:{seconds:06.3f}"

        # Формируем диаризацию
        diarization_parts.append(f"[{speaker}]\n{timestamp} | {text}")

        # Для очищенного текста берем только сам текст
        text_parts.append(text)

    diarization = '\n\n'.join(diarization_parts)
    cleaned_text = ' '.join(text_parts)

    return diarization, cleaned_text


def extract_audio_number(filename: str) -> int:
    """
    Извлекает номер аудио из имени файла.
    Например: "1 (1)_dn0.5_v3_e2e_rnnt_transcription.json" -> 1
    """
    # Берем первую часть до пробела
    parts = filename.split()
    if parts:
        try:
            return int(parts[0])
        except ValueError:
            pass
    return None


def main():
    # Пути к файлам
    excel_path = "/home/work/23873694@sigma.sbrf.ru/IdeaProjects/ISU_meetings_protocol/data/golden/metrics_summary.xlsx"
    results_dir = "/home/work/23873694@sigma.sbrf.ru/IdeaProjects/ISU_meetings_protocol/data/output/gigaam/results"

    print("📂 Загрузка Excel файла...")
    wb = load_workbook(excel_path)
    ws = wb.active

    # Находим индексы нужных столбцов
    headers = [cell.value for cell in ws[1]]
    audio_num_col = headers.index('номер аудио дорожки') + 1
    gigaam_diar_col = headers.index('GigaAM_диаризация_fixed') + 1
    gigaam_text_col = headers.index('GigaAM_текст_очищенный_fixed') + 1

    print(f"✓ Найдены столбцы:")
    print(f"  - Номер аудио дорожки: столбец {audio_num_col}")
    print(f"  - GigaAM_диаризация: столбец {gigaam_diar_col}")
    print(f"  - GigaAM_текст_очищенный: столбец {gigaam_text_col}")

    # Собираем все файлы результатов GigaAM
    print(f"\n📂 Сканирование папки: {results_dir}")
    results_files = {}

    for txt_file in Path(results_dir).glob("*.txt"):
        audio_num = extract_audio_number(txt_file.name)
        if audio_num is not None:
            if audio_num not in results_files:
                results_files[audio_num] = {}
            results_files[audio_num]['txt'] = str(txt_file)

    print(f"✓ Найдено {len(results_files)} аудиофайлов с результатами")

    # Обрабатываем каждую строку Excel
    print(f"\n📝 Заполнение столбцов GigaAM...")
    updated_count = 0

    for row_idx in range(2, ws.max_row + 1):
        audio_num = ws.cell(row=row_idx, column=audio_num_col).value

        if audio_num is None:
            continue

        # Пытаемся найти соответствующий файл результатов
        if audio_num in results_files:
            txt_path = results_files[audio_num].get('txt')

            if txt_path and os.path.exists(txt_path):
                try:
                    # Парсим файл
                    diarization, cleaned_text = parse_gigaam_txt(txt_path)

                    # Записываем в Excel
                    ws.cell(row=row_idx, column=gigaam_diar_col, value=diarization)
                    ws.cell(row=row_idx, column=gigaam_text_col, value=cleaned_text)

                    updated_count += 1
                    print(f"  ✓ Строка {row_idx}: аудио #{audio_num} обновлено")

                except Exception as e:
                    print(f"  ⚠️  Строка {row_idx}: ошибка обработки аудио #{audio_num}: {e}")
            else:
                print(f"  ⚠️  Строка {row_idx}: файл не найден для аудио #{audio_num}")
        else:
            print(f"  ⚠️  Строка {row_idx}: нет данных для аудио #{audio_num}")

    # Сохраняем изменения
    print(f"\n💾 Сохранение изменений в {excel_path}...")
    wb.save(excel_path)

    print(f"\n✅ ГОТОВО!")
    print(f"   Обновлено строк: {updated_count} из {ws.max_row - 1}")


if __name__ == "__main__":
    main()
