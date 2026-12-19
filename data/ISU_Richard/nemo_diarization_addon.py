#!/usr/bin/env python3
"""
Модуль диаризации через NVIDIA NeMo (msdd_v2 - Multi-scale Diarization Decoder)
Альтернатива pyannote.audio для swagger_main.py

Использование:
  from nemo_diarization_addon import (
      diarize_audio_nemo,
      assign_speakers_to_transcript,
      format_time,
      print_transcript_preview,
      save_transcript_txt,
      save_results_to_excel,
      process_with_diarization_nemo
  )
"""

import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

try:
    from nemo.collections.asr.models import ClusteringDiarizer
    import torch
    NEMO_AVAILABLE = True
    TORCH_AVAILABLE = True
except ImportError:
    NEMO_AVAILABLE = False
    TORCH_AVAILABLE = False
    # Создаем заглушку для torch если он не установлен
    class _TorchStub:
        class cuda:
            @staticmethod
            def is_available():
                return False
    torch = _TorchStub()


# ---------------------------------------------------------------------------
# Диаризация через NVIDIA NeMo
# ---------------------------------------------------------------------------

def diarize_audio_nemo(
    audio_path: str,
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    device: str = None,
) -> List[Dict]:
    """
    Диаризация аудио через NVIDIA NeMo (msdd_v2)

    Args:
        audio_path: Путь к WAV файлу 16kHz
        num_speakers: Точное количество спикеров (опционально)
        min_speakers: Минимальное количество спикеров
        max_speakers: Максимальное количество спикеров
        device: Устройство для вычислений (cuda/cpu)

    Returns:
        Список сегментов с метками спикеров
    """
    if not NEMO_AVAILABLE:
        print("⚠️  NVIDIA NeMo не установлен")
        print("   Установите: pip install nemo_toolkit[asr]")
        return []

    # Определяем устройство если не задано
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\n" + "=" * 70)
    print("🎙️  ДИАРИЗАЦИЯ (NVIDIA NeMo msdd_v2)")
    print("=" * 70)

    # Создаем временную директорию для конфигурации и результатов
    temp_dir = tempfile.mkdtemp(prefix="nemo_diarization_")
    output_dir = os.path.join(temp_dir, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    try:
        # Создаем манифест для NeMo (требуется JSON Lines формат)
        manifest_path = os.path.join(temp_dir, "manifest.json")
        audio_basename = Path(audio_path).stem

        import json
        with open(manifest_path, "w") as f:
            manifest_entry = {
                "audio_filepath": os.path.abspath(audio_path),
                "offset": 0,
                "duration": None,  # NeMo определит автоматически
                "label": "infer",
                "text": "-",
                "num_speakers": num_speakers,
                "rttm_filepath": None,
                "uem_filepath": None
            }
            f.write(json.dumps(manifest_entry) + "\n")

        # Конфигурация для NeMo Diarizer
        # device должен быть на верхнем уровне, а не внутри diarizer
        config = {
            "device": device,  # Device на верхнем уровне для ClusteringDiarizer
            "diarizer": {
                "manifest_filepath": manifest_path,
                "out_dir": output_dir,
                "oracle_vad": True,  # ОТКЛЮЧАЕМ VAD чтобы избежать ошибки с device
                                      # Вместо VAD используем весь аудио файл целиком
                "clustering": {
                    "parameters": {
                        "oracle_num_speakers": num_speakers is not None,
                        "max_num_speakers": max_speakers or 8,
                        "enhanced_count_thres": 80,
                        "maj_vote_spk_count": False,
                    }
                },
                "vad": {
                    "model_path": "vad_multilingual_marblenet",  # Предобученная VAD модель
                    "parameters": {
                        "onset": 0.5,
                        "offset": 0.5,
                        "pad_onset": 0.05,
                        "pad_offset": 0.05,
                        "min_duration_on": 0.2,
                        "min_duration_off": 0.2,
                        "filter_speech_first": True,
                    }
                },
                "speaker_embeddings": {
                    "model_path": "titanet_large",  # Предобученная модель эмбеддингов
                    "parameters": {
                        "window_length_in_sec": 1.5,
                        "shift_length_in_sec": 0.75,
                        "multiscale_weights": [1.0, 1.0, 1.0, 1.0, 1.0],
                    }
                },
                "msdd_model": {
                    "model_path": "diar_msdd_telephonic",  # Multi-scale Diarization Decoder
                    "parameters": {
                        "infer_batch_size": 25,
                        "sigmoid_threshold": [0.7, 1.0],
                        "seq_eval_mode": True,
                        "split_infer": True,
                        "diar_window_length": 50,
                        "overlap_infer_spks": True,
                    }
                }
            }
        }

        # Переопределяем параметры если заданы
        if num_speakers is not None:
            config["diarizer"]["clustering"]["parameters"]["oracle_num_speakers"] = True

        if min_speakers is not None:
            config["diarizer"]["clustering"]["parameters"]["max_num_speakers"] = max_speakers or min_speakers + 3

        print(f"  Устройство: {device}")
        if num_speakers:
            print(f"  Ожидаемое количество спикеров: {num_speakers}")
        elif min_speakers or max_speakers:
            print(f"  Диапазон спикеров: {min_speakers or 1}-{max_speakers or 8}")

        # Создаем модель диаризации
        from omegaconf import OmegaConf

        # Создаем OmegaConf конфигурацию БЕЗ struct mode
        config_omega = OmegaConf.create(config)
        # КРИТИЧЕСКИ ВАЖНО: отключаем struct mode ПЕРЕД передачей в ClusteringDiarizer
        OmegaConf.set_struct(config_omega, False)

        msdd_model = ClusteringDiarizer(cfg=config_omega)

        # Запускаем диаризацию
        print("  Выполнение диаризации...")
        msdd_model.diarize()

        # Читаем результаты из RTTM файла
        rttm_path = os.path.join(output_dir, "pred_rttms", f"{audio_basename}.rttm")

        if not os.path.exists(rttm_path):
            print(f"  ⚠️  RTTM файл не найден: {rttm_path}")
            return []

        segments = parse_rttm_file(rttm_path)

        # Статистика
        unique_speakers = set(seg['speaker'] for seg in segments)
        print(f"✓ Найдено спикеров: {len(unique_speakers)}")
        print(f"✓ Сегментов диаризации: {len(segments)}")

        return segments

    except Exception as e:
        print(f"  ❌ Ошибка диаризации: {e}")
        import traceback
        traceback.print_exc()
        return []

    finally:
        # Очистка временных файлов
        import shutil
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)


def parse_rttm_file(rttm_path: str) -> List[Dict]:
    """
    Парсит RTTM файл (Rich Transcription Time Marked) в список сегментов

    RTTM формат:
    SPEAKER <file> 1 <start> <duration> <NA> <NA> <speaker> <NA> <NA>
    """
    segments = []

    with open(rttm_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 8 or parts[0] != 'SPEAKER':
                continue

            start = float(parts[3])
            duration = float(parts[4])
            speaker = parts[7]

            segments.append({
                'start': start,
                'end': start + duration,
                'speaker': speaker
            })

    # Сортируем по времени начала
    segments.sort(key=lambda x: x['start'])
    return segments


def assign_speakers_to_transcript(
    transcript_segments: List[Dict],
    diarization_segments: List[Dict]
) -> List[Dict]:
    """
    Сопоставляет сегменты транскрипта со спикерами из диаризации

    Args:
        transcript_segments: Сегменты с текстом от API
        diarization_segments: Сегменты со спикерами от NeMo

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
            best_speaker = "speaker_0"

        # Добавляем спикера к сегменту
        trans_seg_copy = trans_seg.copy()
        trans_seg_copy['speaker'] = best_speaker
        result.append(trans_seg_copy)

    print(f"✓ Спикеры назначены для {len(result)} сегментов")
    return result


# ---------------------------------------------------------------------------
# Форматированный вывод (идентично pyannote версии)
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
    """
    print("\n" + "=" * 70)
    print("📄 ПРЕВЬЮ РЕЗУЛЬТАТА")
    print("=" * 70)

    current_speaker = None
    count = 0

    for seg in segments:
        speaker = seg.get('speaker', 'speaker_0')

        # Группируем по спикерам
        if speaker != current_speaker:
            print(f"\n[{speaker.upper()}]")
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
            speaker = seg.get('speaker', 'speaker_0')

            if speaker != current_speaker:
                f.write(f"\n[{speaker.upper()}]\n")
                current_speaker = speaker

            start_s = seg.get('start_ms', 0) / 1000.0
            text = seg.get('text', '').strip()

            if text:
                f.write(f"{format_time(start_s)} | {text}\n")

    print(f"✓ Сохранено в TXT: {output_path}")


# ---------------------------------------------------------------------------
# Сохранение результатов в Excel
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
            speaker = seg.get('speaker', 'speaker_0').upper()
            start_s = seg.get('start_ms', 0) / 1000.0
            end_s = seg.get('end_ms', 0) / 1000.0
            text = seg.get('text', '').strip()

            if text:
                # Форматируем как в эталоне: [Спикер] 00:00:01.254-00:00:02.196: текст
                # Преобразуем speaker_0 -> Руководитель, speaker_1 -> Сотрудник1 и т.д.
                speaker_map = {
                    'SPEAKER_0': 'Руководитель',
                    'SPEAKER_1': 'Сотрудник1',
                    'SPEAKER_2': 'Сотрудник2',
                    'SPEAKER_3': 'Сотрудник3',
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
            'Количество спикеров': len(set(seg.get('speaker', 'speaker_0') for seg in utterances)),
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

def process_with_diarization_nemo(
    audio_path: str,
    api_result: Dict,
    preprocessed_audio_path: Optional[str] = None,
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    device: str = None,
) -> Dict:
    """
    Добавляет диаризацию (NeMo) к результатам API

    Args:
        audio_path: Путь к оригинальному аудио
        api_result: Результат от Speech API
        preprocessed_audio_path: Путь к предобработанному WAV (если есть)
        num_speakers: Ожидаемое количество спикеров
        min_speakers: Минимальное количество спикеров
        max_speakers: Максимальное количество спикеров
        device: Устройство для вычислений (cuda/cpu)

    Returns:
        Обновлённый результат с диаризацией
    """
    # Определяем устройство если не задано
    if device is None:
        device = "cuda" if TORCH_AVAILABLE and torch.cuda.is_available() else "cpu"

    # Используем предобработанный файл если есть, иначе оригинальный
    audio_for_diarization = preprocessed_audio_path or audio_path

    # Выполняем диаризацию через NeMo
    diarization_segments = diarize_audio_nemo(
        audio_for_diarization,
        num_speakers=num_speakers,
        min_speakers=min_speakers,
        max_speakers=max_speakers,
        device=device,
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
    print("Это модуль дополнений для swagger_main.py с диаризацией через NVIDIA NeMo")
    print("\nДоступные функции:")
    print("  - diarize_audio_nemo() - диаризация через NeMo msdd_v2")
    print("  - assign_speakers_to_transcript() - сопоставление спикеров")
    print("  - print_transcript_preview() - вывод превью")
    print("  - save_transcript_txt() - сохранение в TXT")
    print("  - save_results_to_excel() - сохранение в Excel")
    print("  - process_with_diarization_nemo() - полная обработка с диаризацией")

    if NEMO_AVAILABLE:
        print("\n✓ NVIDIA NeMo установлен")
    else:
        print("\n⚠️  NVIDIA NeMo не установлен")
        print("   Установите: pip install nemo_toolkit[asr]")
