#!/usr/bin/env python3
"""
Batch MFA alignment: MP3 → WAV → MFA → Excel с таймкодами
Принимает папку с MP3, Excel с транскрипциями, выдаёт Excel с таймкодами
"""

import argparse
import subprocess
import tempfile
import shutil
from pathlib import Path
from typing import Dict, List
import pandas as pd
from praatio import textgrid


def mp3_to_wav(mp3_path: str, wav_path: str) -> str:
    """Конвертация MP3 в WAV 16kHz mono через ffmpeg"""
    cmd = [
        "ffmpeg", "-i", mp3_path,
        "-ar", "16000",  # 16kHz
        "-ac", "1",      # Mono
        "-y",            # Overwrite
        wav_path
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return wav_path


def prepare_text_file(text: str, output_path: str):
    """Сохранение текста в файл для MFA"""
    # Очистка текста от лишних символов (оставляем только буквы, цифры, пробелы)
    cleaned_text = text.strip()
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(cleaned_text)


def run_mfa_alignment(audio_path: str, text_path: str, output_path: str,
                      acoustic_model: str = "russian_mfa",
                      dictionary: str = "russian_mfa") -> str:
    """Запуск MFA для выравнивания одного файла"""
    cmd = [
        "mfa", "align_one",
        audio_path,
        text_path,
        acoustic_model,
        dictionary,
        output_path
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return output_path
    except subprocess.CalledProcessError as e:
        print(f"  ❌ Ошибка MFA: {e.stderr}")
        raise


def parse_textgrid(textgrid_path: str) -> List[Dict]:
    """Парсинг TextGrid файла в список словарей с таймкодами"""
    tg = textgrid.openTextgrid(textgrid_path, includeEmptyIntervals=False)

    # Пробуем найти tier со словами (обычно называется 'words' или 'Word')
    word_tier = None
    for tier_name in tg.tierNames:
        if 'word' in tier_name.lower():
            word_tier = tg.getTier(tier_name)
            break

    if not word_tier:
        # Берём первый tier если не нашли 'words'
        word_tier = tg.getTier(tg.tierNames[0])

    words_with_times = []
    for interval in word_tier.entries:
        start, end, label = interval
        if label.strip():  # Пропускаем пустые интервалы
            words_with_times.append({
                'start_s': round(start, 3),
                'end_s': round(end, 3),
                'word': label
            })

    return words_with_times


def format_transcript_with_times(words: List[Dict]) -> str:
    """Форматирование транскрипции с таймкодами в читаемый вид"""
    lines = []
    for word_info in words:
        start = word_info['start_s']
        end = word_info['end_s']
        word = word_info['word']
        lines.append(f"[{start:.2f}s-{end:.2f}s] {word}")
    return '\n'.join(lines)


def extract_audio_id(filename: str) -> str:
    """Извлечение ID из имени файла: '1 (1).mp3' → '1'"""
    # Убираем расширение и всё после первого пробела
    name = Path(filename).stem
    # Берём первую часть до пробела или скобки
    audio_id = name.split()[0].split('(')[0].strip()
    return audio_id


def process_batch(audio_dir: str, excel_path: str, text_column: str,
                  output_excel: str, acoustic_model: str = "russian_mfa",
                  dictionary: str = "russian_mfa", filename_column: str = None):
    """Обработка всей папки с аудио"""

    # Загрузка Excel
    df = pd.read_excel(excel_path)

    # Проверка столбцов
    if text_column not in df.columns:
        raise ValueError(f"Столбец '{text_column}' не найден в Excel. Доступные: {df.columns.tolist()}")

    # Определение столбца с именами файлов
    if filename_column and filename_column in df.columns:
        id_column = filename_column
    else:
        # Ищем столбец с ID/именами файлов (первый столбец по умолчанию)
        id_column = df.columns[0]

    print(f"📊 Загружен Excel: {len(df)} строк")
    print(f"📝 Столбец с ID: '{id_column}'")
    print(f"📝 Столбец с текстом: '{text_column}'")

    # Создание временной директории
    temp_dir = tempfile.mkdtemp(prefix="mfa_batch_")
    print(f"\n📁 Временная папка: {temp_dir}")

    audio_dir = Path(audio_dir)
    results = []

    # Поиск всех MP3 файлов
    mp3_files = list(audio_dir.glob("*.mp3"))
    print(f"\n🎵 Найдено MP3 файлов: {len(mp3_files)}")

    for i, row in df.iterrows():
        audio_id = str(row[id_column]).strip()
        text = str(row[text_column]).strip()

        if pd.isna(text) or not text:
            print(f"\n[{i+1}/{len(df)}] ⚠️  ID {audio_id}: Нет текста, пропускаем")
            results.append({
                'audio_id': audio_id,
                'status': 'no_text',
                'transcript_with_times': '',
                'word_count': 0
            })
            continue

        # Поиск соответствующего MP3 файла
        mp3_file = None
        for candidate in mp3_files:
            candidate_id = extract_audio_id(candidate.name)
            if candidate_id == audio_id:
                mp3_file = candidate
                break

        if not mp3_file:
            print(f"\n[{i+1}/{len(df)}] ❌ ID {audio_id}: MP3 файл не найден")
            results.append({
                'audio_id': audio_id,
                'status': 'audio_not_found',
                'transcript_with_times': '',
                'word_count': 0
            })
            continue

        print(f"\n[{i+1}/{len(df)}] 🔄 Обработка: {mp3_file.name}")

        try:
            # 1. Конвертация MP3 → WAV
            wav_path = Path(temp_dir) / f"{audio_id}.wav"
            print(f"  ⚙️  Конвертация в WAV...")
            mp3_to_wav(str(mp3_file), str(wav_path))

            # 2. Подготовка текстового файла
            txt_path = Path(temp_dir) / f"{audio_id}.txt"
            prepare_text_file(text, str(txt_path))

            # 3. Запуск MFA
            textgrid_path = Path(temp_dir) / f"{audio_id}.TextGrid"
            print(f"  🎯 Выравнивание через MFA...")
            run_mfa_alignment(
                str(wav_path),
                str(txt_path),
                str(textgrid_path),
                acoustic_model,
                dictionary
            )

            # 4. Парсинг результатов
            print(f"  📋 Извлечение таймкодов...")
            words = parse_textgrid(str(textgrid_path))
            transcript_with_times = format_transcript_with_times(words)

            print(f"  ✓ Готово: {len(words)} слов с таймкодами")

            results.append({
                'audio_id': audio_id,
                'original_text': text,
                'transcript_with_times': transcript_with_times,
                'word_count': len(words),
                'status': 'success'
            })

        except Exception as e:
            print(f"  ❌ Ошибка: {e}")
            results.append({
                'audio_id': audio_id,
                'status': f'error: {str(e)}',
                'transcript_with_times': '',
                'word_count': 0
            })

    # Сохранение результатов
    result_df = pd.DataFrame(results)
    result_df.to_excel(output_excel, index=False)
    print(f"\n✅ Результаты сохранены: {output_excel}")
    print(f"📊 Успешно обработано: {sum(1 for r in results if r['status'] == 'success')}/{len(results)}")

    # Очистка временной директории
    shutil.rmtree(temp_dir)
    print(f"🗑️  Временные файлы удалены")


def main():
    parser = argparse.ArgumentParser(
        description='Batch MFA alignment: получение таймкодов для аудио из Excel'
    )

    parser.add_argument(
        'audio_dir',
        help='Папка с MP3 файлами'
    )
    parser.add_argument(
        'excel_path',
        help='Путь к Excel файлу с транскрипциями'
    )
    parser.add_argument(
        '--text-column',
        required=True,
        help='Название столбца с текстом транскрипции'
    )
    parser.add_argument(
        '--filename-column',
        help='Название столбца с ID/именами файлов (по умолчанию: первый столбец)'
    )
    parser.add_argument(
        '--output',
        '-o',
        default='output_with_timestamps.xlsx',
        help='Путь для выходного Excel файла (по умолчанию: output_with_timestamps.xlsx)'
    )
    parser.add_argument(
        '--acoustic-model',
        default='russian_mfa',
        help='Акустическая модель MFA (по умолчанию: russian_mfa)'
    )
    parser.add_argument(
        '--dictionary',
        default='russian_mfa',
        help='Словарь MFA (по умолчанию: russian_mfa)'
    )

    args = parser.parse_args()

    print("🎯 Montreal Forced Aligner - Batch Processing")
    print("=" * 70)

    process_batch(
        args.audio_dir,
        args.excel_path,
        args.text_column,
        args.output,
        args.acoustic_model,
        args.dictionary,
        args.filename_column
    )


if __name__ == '__main__':
    main()