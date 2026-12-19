#!/usr/bin/env python3
"""
Пакетная обработка аудиофайлов с расчётом метрик WER и CER.

Пайплайн:
1. Обработка всех аудиофайлов из указанной папки через main_ffmpeg.py
2. Сохранение результатов в формате JSON (как в OUTPUT:marks из answers.xlsx)
3. Сравнение с каждым из 3 эталонных ответов из filtered_answers.xlsx
4. Расчёт метрик WER (Word Error Rate) и CER (Character Error Rate)
5. Сохранение итогового файла метрик в data/metrics/ в формате Excel (.xlsx):
   - Лист 1: копия filtered_answers.xlsx + колонки "Ответ_пайплайна", "WER", "CER"
     (метрики считаются построчно, то есть отдельно для каждого из 3 эталонных
     ответов на задание)
   - Лист 2: сводные средние метрики по всему прогону (WER/CER, модель, шумоподавление)

Все временные чанки и итоговые файлы результата дополнительно помечаются
суффиксом вида "dn0.9_high" - цифра силы шумоподавления (0, если отключено)
и метка используемой whisper-модели (low/medium/high).

Установка зависимостей:
    pip install jiwer  # для расчёта WER/CER

Использование:
    python batch_process.py data/input/pool-1_calibration/
    python batch_process.py /path/to/audio/files/ --model large-v3
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import subprocess
import traceback

# Импорты из main_ffmpeg.py
import numpy as np
from scipy.io import wavfile
import whisperx
import ssl
import urllib3
import requests

# Отключение SSL verification
ssl._create_default_https_context = ssl._create_unverified_context
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

try:
    import openpyxl
except ImportError:
    print("❌ openpyxl не установлен. Установите: pip install openpyxl")
    sys.exit(1)

try:
    from jiwer import wer, cer
except ImportError:
    print("❌ jiwer не установлен. Установите: pip install jiwer")
    sys.exit(1)

# Импортируем классы из main_ffmpeg
from main_ffmpeg import (
    AudioPreprocessor,
    AudioChunker,
    transcribe_chunks,
    diarize_full_audio,
    load_audio_with_ffmpeg,
    check_ffmpeg,
    build_file_tag,
    get_model_quality_label,
)


def map_speaker_to_person(speaker: str) -> str:
    """Маппинг SPEAKER_XX в Руководитель/Сотрудник1/person_3"""
    speaker_map = {
        "SPEAKER_00": "Руководитель",
        "SPEAKER_01": "Сотрудник1",
        "SPEAKER_02": "person_3",
        "SPEAKER_03": "person_4",
    }
    return speaker_map.get(speaker, speaker)


def segments_to_output_marks(segments: List[Dict]) -> List[Dict]:
    """Конвертация сегментов в формат OUTPUT:marks"""
    marks = []
    for seg in segments:
        mark = {
            "type": "segment",
            "fields": {
                "text": {
                    "type": "textarea",
                    "value": seg["text"].strip()
                },
                "person": {
                    "type": "select",
                    "value": map_speaker_to_person(seg.get("speaker", "SPEAKER_00"))
                }
            },
            "entityId": "person-segment",
            "position": {
                "start": seg.get("start", 0),
                "finish": seg.get("end", 0)
            }
        }
        marks.append(mark)
    return marks


def process_single_audio(
        audio_path: str,
        output_dir: str,
        model_size: str,
        device: str,
        compute_type: str,
        language: str,
        batch_size: int,
        chunk_duration: int,
        denoise: bool,
        denoise_strength: float,
        hf_token: str,
        num_speakers: int = None,
        min_speakers: int = None,
        max_speakers: int = None,
) -> Tuple[List[Dict], str]:
    """Обработка одного аудиофайла, возвращает сегменты и путь к результату"""

    base_name = Path(audio_path).stem
    work_dir = os.path.join(output_dir, f"temp_{base_name}")
    os.makedirs(work_dir, exist_ok=True)

    # Тег с цифрой шумоподавления и меткой модели (dn0.9_high и т.п.),
    # приписывается к именам чанков и итогового результативного файла
    file_tag = build_file_tag(denoise, denoise_strength, model_size)

    try:
        # 1. Препроцессинг
        print(f"\n📋 Обработка: {base_name} [{file_tag}]")
        preprocessor = AudioPreprocessor(denoise, denoise_strength)
        preprocessed_path = os.path.join(work_dir, f"{base_name}_preprocessed.wav")
        preprocessed_path = preprocessor.preprocess(audio_path, preprocessed_path)

        # 2. Чанкинг
        chunker = AudioChunker(target_duration=chunk_duration)
        chunks = chunker.create_chunks(preprocessed_path, work_dir, file_tag=file_tag)

        # 3. Транскрибация
        segments, detected_lang = transcribe_chunks(
            chunks, model_size, device, compute_type, language, batch_size
        )

        # 4. Диаризация
        segments = diarize_full_audio(
            preprocessed_path, segments, device, hf_token,
            num_speakers, min_speakers, max_speakers
        )

        # 5. Конвертация в формат OUTPUT:marks
        marks = segments_to_output_marks(segments)

        # 6. Сохранение
        results_dir = os.path.join(output_dir, "results")
        os.makedirs(results_dir, exist_ok=True)
        result_path = os.path.join(results_dir, f"{base_name}_{file_tag}.json")

        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(marks, f, ensure_ascii=False, indent=2)

        print(f"✓ Результат сохранён: {result_path}")

        # Очистка временных файлов
        import shutil
        shutil.rmtree(work_dir, ignore_errors=True)

        return marks, result_path

    except Exception as e:
        print(f"❌ Ошибка обработки {base_name}: {e}")
        traceback.print_exc()
        return None, None


def load_reference_answers(filtered_answers_path: str) -> Dict[str, List[List[Dict]]]:
    """
    Загрузка эталонных ответов из filtered_answers.xlsx.
    Возвращает: {file_name: [answer1_marks, answer2_marks, answer3_marks]}
    """
    print("\n📂 Загрузка эталонных ответов...")

    wb = openpyxl.load_workbook(filtered_answers_path)
    ws = wb.active

    headers = [cell.value for cell in ws[1]]
    file_name_idx = headers.index('file_name')
    marks_idx = headers.index('OUTPUT:marks')

    reference_data = {}

    for row in list(ws.rows)[1:]:
        row_data = [cell.value for cell in row]
        file_name = row_data[file_name_idx]
        marks_json = row_data[marks_idx]

        if marks_json:
            try:
                marks = json.loads(marks_json)
                if file_name not in reference_data:
                    reference_data[file_name] = []
                reference_data[file_name].append(marks)
            except json.JSONDecodeError:
                print(f"⚠️  Не удалось распарсить JSON для {file_name}")

    print(f"✓ Загружено эталонных ответов для {len(reference_data)} файлов")
    return reference_data


def extract_text_from_marks(marks: List[Dict]) -> str:
    """Извлечение текста из marks"""
    texts = []
    for mark in marks:
        if mark.get("type") == "segment":
            text = mark.get("fields", {}).get("text", {}).get("value", "")
            texts.append(text.strip())
    return " ".join(texts)


def safe_metric(ref_text: str, hyp_text: str) -> Tuple[Optional[float], Optional[float]]:
    """Считает WER и CER между эталоном и ответом пайплайна.
    Возвращает (None, None), если сравнение невозможно (пустой текст с одной из сторон)."""
    if not ref_text or not hyp_text:
        return None, None
    try:
        return wer(ref_text, hyp_text), cer(ref_text, hyp_text)
    except Exception as e:
        print(f"⚠️  Ошибка расчёта метрик: {e}")
        return None, None


def calculate_metrics(predicted_marks: List[Dict], reference_marks_list: List[List[Dict]]) -> Dict:
    """
    Расчёт WER и CER для предсказанного результата против нескольких эталонных ответов
    (используется только для быстрой сводки в консоли по ходу обработки).
    """
    predicted_text = extract_text_from_marks(predicted_marks)

    wer_scores = []
    cer_scores = []

    for ref_marks in reference_marks_list:
        ref_text = extract_text_from_marks(ref_marks)
        wer_score, cer_score = safe_metric(ref_text, predicted_text)
        if wer_score is not None:
            wer_scores.append(wer_score)
            cer_scores.append(cer_score)

    if wer_scores:
        return {
            "wer_mean": np.mean(wer_scores),
            "wer_min": np.min(wer_scores),
            "wer_max": np.max(wer_scores),
            "cer_mean": np.mean(cer_scores),
            "cer_min": np.min(cer_scores),
            "cer_max": np.max(cer_scores),
            "num_references": len(wer_scores),
        }
    else:
        return {
            "wer_mean": None,
            "cer_mean": None,
            "error": "No valid references"
        }


def build_metrics_workbook(
        filtered_answers_path: str,
        pipeline_texts: Dict[str, str],
        run_info: Dict,
):
    """
    Строит итоговую Excel-книгу с результатами и метриками:

    Лист 1 ("Ответы и метрики") - копия filtered_answers.xlsx (каждое задание -
    3 строки, по одной на эталонный ответ) с тремя добавленными колонками:
    "Ответ_пайплайна" (одинаков для всех 3 строк одного файла), "WER" и "CER"
    (считаются отдельно для каждой из 3 строк, т.к. у каждой свой эталон).

    Лист 2 ("Сводка") - общие средние метрики по всему прогону, а также
    параметры запуска (модель, шумоподавление, статистика по файлам).
    """
    wb = openpyxl.load_workbook(filtered_answers_path)
    ws = wb.active
    ws.title = "Ответы и метрики"

    headers = [cell.value for cell in ws[1]]
    file_name_idx = headers.index('file_name')
    marks_idx = headers.index('OUTPUT:marks')

    col_pipeline = ws.max_column + 1
    col_wer = ws.max_column + 2
    col_cer = ws.max_column + 3

    ws.cell(row=1, column=col_pipeline, value="Ответ_пайплайна")
    ws.cell(row=1, column=col_wer, value="WER")
    ws.cell(row=1, column=col_cer, value="CER")

    all_wer, all_cer = [], []

    for row_idx in range(2, ws.max_row + 1):
        file_name = ws.cell(row=row_idx, column=file_name_idx + 1).value
        marks_json = ws.cell(row=row_idx, column=marks_idx + 1).value

        pipeline_text = pipeline_texts.get(file_name, "")

        ref_text = ""
        if marks_json:
            try:
                ref_text = extract_text_from_marks(json.loads(marks_json))
            except json.JSONDecodeError:
                ref_text = ""

        wer_val, cer_val = safe_metric(ref_text, pipeline_text)

        ws.cell(row=row_idx, column=col_pipeline, value=pipeline_text)
        ws.cell(row=row_idx, column=col_wer, value=round(wer_val, 4) if wer_val is not None else None)
        ws.cell(row=row_idx, column=col_cer, value=round(cer_val, 4) if cer_val is not None else None)

        if wer_val is not None:
            all_wer.append(wer_val)
            all_cer.append(cer_val)

    # Лист 2: сводные средние метрики по всему прогону
    summary_ws = wb.create_sheet("Сводка")
    summary_rows = [
        ("Параметр", "Значение"),
        ("Дата запуска", run_info.get("timestamp")),
        ("Модель Whisper", run_info.get("model")),
        ("Метка качества модели", run_info.get("model_quality")),
        ("Шумоподавление включено", run_info.get("denoise_enabled")),
        ("Сила шумоподавления", run_info.get("denoise_strength")),
        ("Тег файлов (dn_модель)", run_info.get("file_tag")),
        ("", ""),
        ("Всего аудиофайлов", run_info.get("total_files")),
        ("Успешно обработано", run_info.get("success_count")),
        ("Без эталона", run_info.get("no_reference_count")),
        ("Ошибки обработки", run_info.get("error_count")),
        ("", ""),
        ("Всего сравнений WER/CER", len(all_wer)),
        ("Средний WER", round(float(np.mean(all_wer)), 4) if all_wer else None),
        ("Мин WER", round(float(np.min(all_wer)), 4) if all_wer else None),
        ("Макс WER", round(float(np.max(all_wer)), 4) if all_wer else None),
        ("Средний CER", round(float(np.mean(all_cer)), 4) if all_cer else None),
        ("Мин CER", round(float(np.min(all_cer)), 4) if all_cer else None),
        ("Макс CER", round(float(np.max(all_cer)), 4) if all_cer else None),
    ]
    for row in summary_rows:
        summary_ws.append(row)

    return wb


def main():
    parser = argparse.ArgumentParser(
        description="Пакетная обработка аудиофайлов с расчётом WER/CER метрик",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input_dir", help="Путь к папке с аудиофайлами")
    parser.add_argument("--output-dir", default="data", help="Базовая директория для результатов")
    parser.add_argument("--filtered-answers", default="data/output/filtered_answers.xlsx",
                        help="Путь к filtered_answers.xlsx с эталонными ответами")
    parser.add_argument("--model", default="base",
                        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--language", default="ru")
    parser.add_argument("--chunk-duration", type=int, default=10)
    parser.add_argument("--denoise", action="store_true")
    parser.add_argument("--denoise-strength", type=float, default=0.9)
    parser.add_argument("--num-speakers", type=int, default=None)
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=None)
    parser.add_argument("--hf-token", default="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")
    parser.add_argument("--extensions", nargs="+", default=[".mp3", ".wav", ".m4a", ".flac"],
                        help="Расширения аудиофайлов для обработки")

    args = parser.parse_args()

    # Проверка ffmpeg
    check_ffmpeg()

    # Проверка входной директории
    if not os.path.exists(args.input_dir):
        print(f"❌ Директория не найдена: {args.input_dir}")
        return 1

    # Поиск аудиофайлов
    audio_files = []
    for ext in args.extensions:
        audio_files.extend(Path(args.input_dir).glob(f"*{ext}"))

    if not audio_files:
        print(f"❌ Не найдено аудиофайлов в {args.input_dir}")
        return 1

    print("=" * 70)
    print("🎵 ПАКЕТНАЯ ОБРАБОТКА АУДИО")
    print("=" * 70)
    print(f"Найдено файлов: {len(audio_files)}")
    print(f"Модель: {args.model}")
    print(f"Устройство: {args.device}")

    # Тег с шумоподавлением и меткой модели - используется в сводке и логах
    file_tag = build_file_tag(args.denoise, args.denoise_strength, args.model)
    print(f"Тег файлов: {file_tag}")

    # Загрузка эталонных ответов (для быстрой сводки в консоли по ходу обработки)
    reference_data = load_reference_answers(args.filtered_answers)

    # Обработка каждого файла
    results_summary = []
    pipeline_texts: Dict[str, str] = {}

    for i, audio_path in enumerate(audio_files, 1):
        print("\n" + "=" * 70)
        print(f"📁 Файл {i}/{len(audio_files)}: {audio_path.name}")
        print("=" * 70)

        try:
            marks, result_path = process_single_audio(
                str(audio_path),
                args.output_dir,
                args.model,
                args.device,
                args.compute_type,
                args.language,
                args.batch_size,
                args.chunk_duration,
                args.denoise,
                args.denoise_strength,
                args.hf_token,
                args.num_speakers,
                args.min_speakers,
                args.max_speakers,
            )

            if marks is None:
                results_summary.append({
                    "file_name": audio_path.name,
                    "status": "error",
                    "error": "Processing failed"
                })
                continue

            # Ответ пайплайна в виде текста - используется дальше для построчных
            # WER/CER в итоговом Excel-файле (сравнение с каждым из 3 эталонов)
            pipeline_texts[audio_path.name] = extract_text_from_marks(marks)

            # Быстрая сводка метрик в консоли, если есть эталонные данные
            if audio_path.name in reference_data:
                print(f"\n📊 Расчёт метрик для {audio_path.name}")
                metrics = calculate_metrics(marks, reference_data[audio_path.name])

                results_summary.append({
                    "file_name": audio_path.name,
                    "status": "success",
                    "metrics": metrics,
                    "result_path": result_path,
                })

                wer_mean = metrics.get("wer_mean")
                cer_mean = metrics.get("cer_mean")
                print(f"  WER: {wer_mean:.4f}" if wer_mean is not None else "  WER: N/A")
                print(f"  CER: {cer_mean:.4f}" if cer_mean is not None else "  CER: N/A")
            else:
                print(f"⚠️  Нет эталонных данных для {audio_path.name}")
                results_summary.append({
                    "file_name": audio_path.name,
                    "status": "no_reference",
                    "result_path": result_path,
                })

        except Exception as e:
            print(f"❌ Ошибка: {e}")
            traceback.print_exc()
            results_summary.append({
                "file_name": audio_path.name,
                "status": "error",
                "error": str(e)
            })

    # Сборка итогового Excel-файла с метриками (2 листа)
    metrics_dir = os.path.join(args.output_dir, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    metrics_path = os.path.join(metrics_dir, f"metrics_summary_{file_tag}.xlsx")

    run_info = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": args.model,
        "model_quality": get_model_quality_label(args.model),
        "denoise_enabled": args.denoise,
        "denoise_strength": args.denoise_strength if args.denoise else 0,
        "file_tag": file_tag,
        "total_files": len(audio_files),
        "success_count": sum(1 for r in results_summary if r["status"] == "success"),
        "no_reference_count": sum(1 for r in results_summary if r["status"] == "no_reference"),
        "error_count": sum(1 for r in results_summary if r["status"] == "error"),
    }

    wb = build_metrics_workbook(args.filtered_answers, pipeline_texts, run_info)
    wb.save(metrics_path)

    print("\n" + "=" * 70)
    print("📈 ИТОГОВАЯ СТАТИСТИКА")
    print("=" * 70)
    print(f"Обработано файлов: {run_info['total_files']}")
    print(f"Успешно: {run_info['success_count']}")
    print(f"Без эталона: {run_info['no_reference_count']}")
    print(f"Ошибки: {run_info['error_count']}")

    print(f"\n✓ Метрики сохранены: {metrics_path}")
    print("\n✅ ГОТОВО")

    return 0


if __name__ == "__main__":
    sys.exit(main())