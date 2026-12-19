#!/usr/bin/env python3
"""
Дополнительный модуль для swagger_main.py
Добавляет диаризацию и форматированный вывод

Использование:
  from swagger_diarization_addon import add_diarization_to_results, save_results_to_excel
"""

import os
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

try:
    from pyannote.audio import Pipeline
    PYANNOTE_AVAILABLE = True
except ImportError:
    PYANNOTE_AVAILABLE = False


# ---------------------------------------------------------------------------
# Диаризация через pyannote.audio
# ---------------------------------------------------------------------------

def diarize_audio(
    audio_path: str,
    hf_token: str,
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
) -> List[Dict]:
    """
    Диаризация аудио через pyannote.audio

    Args:
        audio_path: Путь к WAV файлу 16kHz
        hf_token: HuggingFace токен
        num_speakers: Точное количество спикеров (опционально)
        min_speakers: Минимальное количество спикеров
        max_speakers: Максимальное количество спикеров

    Returns:
        Список сегментов с метками спикеров
    """
    if not PYANNOTE_AVAILABLE:
        print("⚠️  pyannote.audio не установлен")
        return []

    print("\n" + "=" * 70)
    print("🎙️  ДИАРИЗАЦИЯ (pyannote.audio)")
    print("=" * 70)

    # Загрузка модели диаризации
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token
    )

    # Параметры диаризации
    params = {}
    if num_speakers is not None:
        params['num_speakers'] = num_speakers
    if min_speakers is not None:
        params['min_speakers'] = min_speakers
    if max_speakers is not None:
        params['max_speakers'] = max_speakers

    # Выполнение диаризации
    diarization = pipeline(audio_path, **params)

    # Преобразование в список сегментов
    segments = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append({
            'start': turn.start,
            'end': turn.end,
            'speaker': speaker
        })

    # Статистика
    unique_speakers = set(seg['speaker'] for seg in segments)
    print(f"✓ Найдено спикеров: {len(unique_speakers)}")
    print(f"✓ Сегментов диаризации: {len(segments)}")

    return segments


def assign_speakers_to_transcript(
    transcript_segments: List[Dict],
    diarization_segments: List[Dict]
) -> List[Dict]:
    """
    Сопоставляет сегменты транскрипта со спикерами из диаризации

    Args:
        transcript_segments: Сегменты с текстом от API
        diarization_segments: Сегменты со спикерами от pyannote

    Returns:
        Сегменты транскрипта с добавленными метками спикеров
    """
    print("\n🔗 Сопоставление спикеров с текстом...")

    result = []

    for trans_seg in transcript_segments:
        # Определяем временные границы сегмента транскрипта
        start_ms = trans_seg.get('start_ms', 0) / 1000.0  # в секунды
        end_ms = trans_seg.get('end_ms', 0) / 1000.0

        # Ищем перекрывающиеся сегменты диаризации
        overlaps = {}
        for diar_seg in diarization_segments:
            # Вычисляем перекрытие
            overlap_start = max(start_ms, diar_seg['start'])
            overlap_end = min(end_ms, diar_seg['end'])
            overlap_duration = max(0, overlap_end - overlap_start)

            if overlap_duration > 0:
                speaker = diar_seg['speaker']
                overlaps[speaker] = overlaps.get(speaker, 0) + overlap_duration

        # Выбираем спикера с максимальным перекрытием
        if overlaps:
            best_speaker = max(overlaps.items(), key=lambda x: x[1])[0]
        else:
            best_speaker = "SPEAKER_00"

        # Добавляем спикера к сегменту
        trans_seg_copy = trans_seg.copy()
        trans_seg_copy['speaker'] = best_speaker
        result.append(trans_seg_copy)

    print(f"✓ Спикеры назначены для {len(result)} сегментов")
    return result


# ---------------------------------------------------------------------------
# Форматированный вывод (как в audio_pipeline.py)
# ---------------------------------------------------------------------------

def format_time(seconds: float) -> str:
    """Форматирование времени в HH:MM:SS.mmm"""
    if seconds is None:
        seconds = 0.0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def print_transcript_preview(segments: List[Dict], max_lines: int = 15):
    """
    Вывод превью транскрипта с диаризацией в консоль
    Формат как в audio_pipeline.py
    """
    print("\n" + "=" * 70)
    print("📄 ПРЕВЬЮ РЕЗУЛЬТАТА")
    print("=" * 70)

    current_speaker = None
    count = 0

    for seg in segments:
        speaker = seg.get('speaker', 'SPEAKER_00')

        # Группируем по спикерам
        if speaker != current_speaker:
            print(f"\n[{speaker}]")
            current_speaker = speaker

        # Форматируем временные метки
        start_s = seg.get('start_ms', 0) / 1000.0
        end_s = seg.get('end_ms', 0) / 1000.0
        text = seg.get('text', '').strip()

        if text:
            print(f"{format_time(start_s)} | {text}")
            count += 1

            if count >= max_lines:
                print("\n... (см. полный вывод в файлах)")
                return


def save_transcript_txt(segments: List[Dict], output_path: str):
    """Сохранение транскрипта в TXT файл"""
    with open(output_path, "w", encoding="utf-8") as f:
        current_speaker = None

        for seg in segments:
            speaker = seg.get('speaker', 'SPEAKER_00')

            if speaker != current_speaker:
                f.write(f"\n[{speaker}]\n")
                current_speaker = speaker

            start_s = seg.get('start_ms', 0) / 1000.0
            text = seg.get('text', '').strip()

            if text:
                f.write(f"{format_time(start_s)} | {text}\n")

    print(f"✓ Сохранено в TXT: {output_path}")


# ---------------------------------------------------------------------------
# Сохранение результатов в Excel (как в audio_pipeline.py)
# ---------------------------------------------------------------------------

def save_results_to_excel(
    results: List[Dict],
    output_path: str,
    run_params: Optional[Dict] = None
):
    """
    Сохранение результатов обработки в Excel файл
    Формат: одна строка на файл с результатами транскрибации

    Args:
        results: Список результатов обработки файлов
        output_path: Путь к выходному Excel файлу
        run_params: Параметры запуска (модель, шумоподавление и т.д.)
    """
    if not PANDAS_AVAILABLE:
        print("⚠️  pandas не установлен, Excel не будет создан")
        print("   Установите: pip install pandas openpyxl")
        return

    print("\n" + "=" * 70)
    print("💾 СОХРАНЕНИЕ РЕЗУЛЬТАТОВ В EXCEL")
    print("=" * 70)

    # Подготовка данных для таблицы
    rows = []
    for item in results:
        filename = item.get('filename', '')
        success = item.get('success', False)

        # Извлекаем номер аудио дорожки из имени файла (например, "1 (1).mp3" -> 1)
        import re
        track_match = re.match(r'^(\d+)', filename)
        track_number = int(track_match.group(1)) if track_match else ''

        if not success:
            rows.append({
                'номер аудио дорожки': track_number,
                'Статус': 'Ошибка',
                'Пайплайн_диаризация': '',
                'Пайплайн_текст_очищенный': ''
            })
            continue

        # Извлекаем результат
        result = item.get('result', {})
        utterances = result.get('utterances', []) if isinstance(result, dict) else []

        # Формируем Пайплайн_диаризация (с разбивкой по строкам)
        diarized_lines = []
        for seg in utterances:
            speaker = seg.get('speaker', 'SPEAKER_00')
            start_s = seg.get('start_ms', 0) / 1000.0
            end_s = seg.get('end_ms', 0) / 1000.0
            text = seg.get('text', '').strip()

            if text:
                # Форматируем как в эталоне: [Спикер] 00:00:01.254-00:00:02.196: текст
                # Преобразуем SPEAKER_00 -> Руководитель, SPEAKER_01 -> Сотрудник1 и т.д.
                speaker_map = {
                    'SPEAKER_00': 'Руководитель',
                    'SPEAKER_01': 'Сотрудник1',
                    'SPEAKER_02': 'Сотрудник2',
                    'SPEAKER_03': 'Сотрудник3',
                }
                speaker_label = speaker_map.get(speaker, speaker)

                time_str = f"{format_time(start_s)}-{format_time(end_s)}"
                diarized_lines.append(f"[{speaker_label}] {time_str}: {text}")

        pipeline_diarized = '\n'.join(diarized_lines)

        # Формируем Пайплайн_текст_очищенный (простой текст без меток)
        clean_texts = [seg.get('text', '').strip() for seg in utterances if seg.get('text', '').strip()]
        pipeline_clean = ' '.join(clean_texts)

        rows.append({
            'номер аудио дорожки': track_number,
            'Файл': filename,
            'Статус': 'Успешно',
            'Количество чанков': item.get('chunks_count', 0),
            'Количество спикеров': len(set(seg.get('speaker', 'SPEAKER_00') for seg in utterances)),
            'Длина текста (символов)': len(pipeline_clean),
            'Пайплайн_диаризация': pipeline_diarized,
            'Пайплайн_текст_очищенный': pipeline_clean,
        })

    # Создаём DataFrame
    df = pd.DataFrame(rows)

    # Сортируем по номеру аудио дорожки
    if 'номер аудио дорожки' in df.columns:
        df = df.sort_values('номер аудио дорожки')

    # Создаём Excel файл с несколькими листами
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        # Лист 1: Результаты обработки
        df.to_excel(writer, sheet_name='Результаты', index=False)

        # Лист 2: Параметры запуска
        if run_params:
            params_df = pd.DataFrame([
                {'Параметр': k, 'Значение': str(v)}
                for k, v in run_params.items()
            ])
            params_df.to_excel(writer, sheet_name='Параметры', index=False)

        # Автоподбор ширины колонок
        for sheet_name in writer.sheets:
            worksheet = writer.sheets[sheet_name]
            for column in worksheet.columns:
                max_length = 0
                column_letter = column[0].column_letter
                for cell in column:
                    try:
                        cell_value = str(cell.value) if cell.value is not None else ''
                        # Для многострочного текста берем длину самой длинной строки
                        if '\n' in cell_value:
                            max_line = max(cell_value.split('\n'), key=len, default='')
                            max_length = max(max_length, len(max_line))
                        else:
                            max_length = max(max_length, len(cell_value))
                    except:
                        pass
                # Ограничиваем ширину колонки
                adjusted_width = min(max_length + 2, 80)
                worksheet.column_dimensions[column_letter].width = adjusted_width

            # Включаем перенос текста для всех ячеек
            from openpyxl.styles import Alignment
            for row in worksheet.iter_rows():
                for cell in row:
                    cell.alignment = Alignment(wrap_text=True, vertical='top')

    print(f"✓ Excel сохранён: {output_path}")
    print(f"  Листы: Результаты, Параметры")
    print(f"  Строк: {len(df)}")


# ---------------------------------------------------------------------------
# Утилиты для интеграции с swagger_main.py
# ---------------------------------------------------------------------------

def process_with_diarization(
    audio_path: str,
    api_result: Dict,
    hf_token: str,
    preprocessed_audio_path: Optional[str] = None,
    num_speakers: Optional[int] = None,
) -> Dict:
    """
    Добавляет диаризацию к результатам API

    Args:
        audio_path: Путь к оригинальному аудио
        api_result: Результат от Speech API
        hf_token: HuggingFace токен
        preprocessed_audio_path: Путь к предобработанному WAV (если есть)
        num_speakers: Ожидаемое количество спикеров

    Returns:
        Обновлённый результат с диаризацией
    """
    # Используем предобработанный файл если есть, иначе оригинальный
    audio_for_diarization = preprocessed_audio_path or audio_path

    # Выполняем диаризацию
    diarization_segments = diarize_audio(
        audio_for_diarization,
        hf_token,
        num_speakers=num_speakers
    )

    if not diarization_segments:
        return api_result

    # Извлекаем сегменты из результата API
    utterances = api_result.get('utterances', [])

    if not utterances:
        return api_result

    # Сопоставляем спикеров с текстом
    updated_utterances = assign_speakers_to_transcript(
        utterances,
        diarization_segments
    )

    # Обновляем результат
    api_result['utterances'] = updated_utterances
    api_result['diarization_segments'] = diarization_segments

    return api_result


if __name__ == "__main__":
    print("Это модуль дополнений для swagger_main.py")
    print("\nДоступные функции:")
    print("  - diarize_audio() - диаризация через pyannote.audio")
    print("  - assign_speakers_to_transcript() - сопоставление спикеров")
    print("  - print_transcript_preview() - вывод превью")
    print("  - save_transcript_txt() - сохранение в TXT")
    print("  - save_results_to_excel() - сохранение в Excel")
    print("  - process_with_diarization() - полная обработка с диаризацией")
