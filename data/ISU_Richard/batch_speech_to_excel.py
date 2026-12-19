#!/usr/bin/env python3
"""
Batch обработка аудиофайлов через Speech API с сохранением результатов в Excel
Интеграция с проектом ISU_meetings_protocol
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict
import pandas as pd
from speech_api_client import SpeechAPIClient
from datetime import datetime


def process_audio_to_excel(
    audio_dir: str,
    output_excel: str,
    base_url: str = "https://tagme.ift.delta.sbrf.ru",
    api_token: str = None,
    sample_rate: int = 16000,
    encoding: str = "wav",
    language: str = "ru-RU",
    model: str = "general",
    audio_extensions: List[str] = None,
    verify_ssl: bool = False
) -> pd.DataFrame:
    """
    Обработка директории с аудиофайлами и сохранение результатов в Excel

    Args:
        audio_dir: Путь к директории с аудиофайлами
        output_excel: Путь для сохранения Excel файла
        base_url: URL Speech API
        api_token: Токен авторизации
        sample_rate: Частота дискретизации
        encoding: Кодировка аудио
        language: Язык распознавания
        model: Модель распознавания
        audio_extensions: Список расширений аудиофайлов
        verify_ssl: Проверять SSL сертификаты

    Returns:
        DataFrame с результатами
    """
    audio_dir_path = Path(audio_dir)

    if not audio_dir_path.exists() or not audio_dir_path.is_dir():
        raise ValueError(f"Директория не найдена: {audio_dir}")

    # Расширения аудиофайлов по умолчанию
    if audio_extensions is None:
        audio_extensions = ['.wav', '.mp3', '.opus', '.flac', '.ogg']

    # Поиск аудиофайлов
    audio_files = []
    for ext in audio_extensions:
        audio_files.extend(audio_dir_path.glob(f'*{ext}'))
        audio_files.extend(audio_dir_path.glob(f'*{ext.upper()}'))

    if not audio_files:
        raise ValueError(f"Аудиофайлы не найдены в директории: {audio_dir}")

    audio_files = sorted(set(audio_files))
    print(f"Найдено аудиофайлов: {len(audio_files)}")

    # Создание клиента Speech API
    client = SpeechAPIClient(
        base_url=base_url,
        api_token=api_token,
        verify_ssl=verify_ssl
    )

    # Обработка файлов
    results = []
    start_time = datetime.now()

    for i, audio_path in enumerate(audio_files, 1):
        print(f"\n[{i}/{len(audio_files)}] Обработка: {audio_path.name}")

        try:
            # Распознавание
            api_result = client.recognize_audio(
                audio_path=audio_path,
                sample_rate=sample_rate,
                encoding=encoding,
                language=language,
                model=model
            )

            # Извлечение текста
            transcription = client._extract_text(api_result)

            # Добавление результата
            results.append({
                'filename': audio_path.name,
                'filepath': str(audio_path),
                'transcription': transcription,
                'status': 'success',
                'sample_rate': sample_rate,
                'language': language,
                'model': model,
                'full_response': json.dumps(api_result, ensure_ascii=False)
            })

            print(f"  ✓ Успешно: {transcription[:100]}...")

        except Exception as e:
            error_msg = str(e)
            print(f"  ✗ Ошибка: {error_msg}")

            results.append({
                'filename': audio_path.name,
                'filepath': str(audio_path),
                'transcription': '',
                'status': 'error',
                'sample_rate': sample_rate,
                'language': language,
                'model': model,
                'full_response': error_msg
            })

    # Создание DataFrame
    df = pd.DataFrame(results)

    # Статистика
    end_time = datetime.now()
    elapsed_time = (end_time - start_time).total_seconds()

    success_count = len(df[df['status'] == 'success'])
    error_count = len(df[df['status'] == 'error'])

    print("\n" + "=" * 70)
    print("СТАТИСТИКА ОБРАБОТКИ:")
    print("=" * 70)
    print(f"Всего файлов:           {len(df)}")
    print(f"Успешно обработано:     {success_count}")
    print(f"Ошибок:                 {error_count}")
    print(f"Время обработки:        {elapsed_time:.2f} сек")
    print(f"Среднее время/файл:     {elapsed_time/len(df):.2f} сек")
    print("=" * 70)

    # Сохранение в Excel
    output_path = Path(output_excel)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_excel(output_path, index=False, engine='openpyxl')
    print(f"\nРезультаты сохранены в: {output_path}")

    # Дополнительно сохраняем статистику
    stats_path = output_path.with_name(output_path.stem + '_stats.txt')
    with open(stats_path, 'w', encoding='utf-8') as f:
        f.write(f"Статистика обработки\n")
        f.write(f"{'=' * 70}\n")
        f.write(f"Дата/время:             {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Всего файлов:           {len(df)}\n")
        f.write(f"Успешно обработано:     {success_count}\n")
        f.write(f"Ошибок:                 {error_count}\n")
        f.write(f"Время обработки:        {elapsed_time:.2f} сек\n")
        f.write(f"Среднее время/файл:     {elapsed_time/len(df):.2f} сек\n")
        f.write(f"\nПараметры:\n")
        f.write(f"  Base URL:             {base_url}\n")
        f.write(f"  Sample rate:          {sample_rate} Hz\n")
        f.write(f"  Encoding:             {encoding}\n")
        f.write(f"  Language:             {language}\n")
        f.write(f"  Model:                {model}\n")

    print(f"Статистика сохранена в: {stats_path}")

    return df


def main():
    parser = argparse.ArgumentParser(
        description='Batch обработка аудио через Speech API с сохранением в Excel'
    )

    parser.add_argument(
        'audio_dir',
        help='Путь к директории с аудиофайлами'
    )
    parser.add_argument(
        'output_excel',
        help='Путь для сохранения Excel файла с результатами'
    )
    parser.add_argument(
        '--base-url',
        default='https://tagme.ift.delta.sbrf.ru',
        help='Базовый URL Speech API'
    )
    parser.add_argument(
        '--token',
        help='API токен для авторизации'
    )
    parser.add_argument(
        '--sample-rate',
        type=int,
        default=16000,
        help='Частота дискретизации (по умолчанию: 16000)'
    )
    parser.add_argument(
        '--encoding',
        default='wav',
        help='Кодировка аудио (по умолчанию: wav)'
    )
    parser.add_argument(
        '--language',
        default='ru-RU',
        help='Язык распознавания (по умолчанию: ru-RU)'
    )
    parser.add_argument(
        '--model',
        default='general',
        help='Модель распознавания (по умолчанию: general)'
    )
    parser.add_argument(
        '--extensions',
        nargs='+',
        default=['.wav', '.mp3', '.opus', '.flac'],
        help='Расширения аудиофайлов для обработки'
    )
    parser.add_argument(
        '--verify-ssl',
        action='store_true',
        help='Включить проверку SSL сертификатов'
    )

    args = parser.parse_args()

    try:
        df = process_audio_to_excel(
            audio_dir=args.audio_dir,
            output_excel=args.output_excel,
            base_url=args.base_url,
            api_token=args.token,
            sample_rate=args.sample_rate,
            encoding=args.encoding,
            language=args.language,
            model=args.model,
            audio_extensions=args.extensions,
            verify_ssl=args.verify_ssl
        )

        print(f"\n✓ Обработка завершена успешно!")
        print(f"  Файлов обработано: {len(df)}")

    except Exception as e:
        print(f"\n✗ Ошибка при обработке: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
