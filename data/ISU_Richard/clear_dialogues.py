import pandas as pd
import json
import sys

def parse_json_to_dialogue(json_str):
    """
    Преобразует JSON строку в текст диалога с указанием спикеров
    """
    try:
        # Парсим JSON
        data = json.loads(json_str)

        # Словарь для сопоставления ролей с номерами спикеров
        speaker_map = {}
        speaker_counter = 0

        # Сортируем сегменты по времени начала
        segments = sorted(data, key=lambda x: x['position']['start'])

        # Формируем текст диалога с разделением по спикерам
        dialogue_with_speakers = []
        dialogue_no_speakers = []

        for segment in segments:
            person = segment['fields']['person']['value']
            text = segment['fields']['text']['value']

            # Назначаем номер спикера, если еще не назначен
            if person not in speaker_map:
                speaker_map[person] = f"Спикер {speaker_counter}"
                speaker_counter += 1

                # Добавляем текст без спикеров
            dialogue_no_speakers.append(text)

        # Формируем текст со спикерами (группируем последовательные реплики одного спикера)
        current_speaker = None
        current_text = []

        for segment in segments:
            person = segment['fields']['person']['value']
            text = segment['fields']['text']['value']
            speaker = speaker_map[person]

            if speaker != current_speaker:
                if current_speaker is not None:
                    dialogue_with_speakers.append(f"{current_speaker}: {' '.join(current_text)}")
                current_speaker = speaker
                current_text = [text]
            else:
                current_text.append(text)

        # Добавляем последнюю группу
        if current_speaker is not None:
            dialogue_with_speakers.append(f"{current_speaker}: {' '.join(current_text)}")

        return ' '.join(dialogue_with_speakers), ' '.join(dialogue_no_speakers)

    except Exception as e:
        print(f"Ошибка при обработке JSON: {e}")
        return "", ""

def process_excel(input_file, output_file, column_name):
    """
    Обрабатывает Excel файл, добавляя два новых столбца с обработанными
данными

    Args:
        input_file: путь к входному Excel файлу
        output_file: путь к выходному Excel файлу
        column_name: название столбца с JSON данными
    """
    try:
        # Читаем Excel файл
        df = pd.read_excel(input_file)

        # Проверяем наличие указанного столбца
        if column_name not in df.columns:
            print(f"Ошибка: столбец '{column_name}' не найден в файле")
            print(f"Доступные столбцы: {', '.join(df.columns)}")
            return

        # Создаем новые столбцы
        dialogue_with_speakers = []
        dialogue_no_speakers = []

        # Обрабатываем каждую строку
        for idx, row in df.iterrows():
            json_data = row[column_name]

            # Проверяем, что данные не пустые
            if pd.isna(json_data) or json_data == '':
                dialogue_with_speakers.append('')
                dialogue_no_speakers.append('')
            else:
                with_speakers, no_speakers = parse_json_to_dialogue(str(json_data))
                dialogue_with_speakers.append(with_speakers)
                dialogue_no_speakers.append(no_speakers)

        # Добавляем новые столбцы в DataFrame
        df[f'{column_name}_диалог_со_спикерами'] = dialogue_with_speakers
        df[f'{column_name}_диалог_без_спикеров'] = dialogue_no_speakers

        # Сохраняем результат
        df.to_excel(output_file, index=False)
        print(f"Готово! Файл сохранен: {output_file}")
        print(f"Обработано строк: {len(df)}")

    except Exception as e:
        print(f"Ошибка при обработке файла: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # Параметры (можно изменить под ваши нужды)
    input_file = "data/golden/filtered_answers.xlsx"  # Входной файл
    output_file = "data/golden/filtered_answers_cleared.xlsx"  # Выходной файл
    column_name = "OUTPUT:marks"  # Название столбца с JSON данными

    # Если параметры переданы через командную строку
    if len(sys.argv) >= 4:
        input_file = sys.argv[1]
        output_file = sys.argv[2]
        column_name = sys.argv[3]

    print(f"Входной файл: {input_file}")
    print(f"Выходной файл: {output_file}")
    print(f"Столбец с данными: {column_name}")
    print("-" * 50)

    process_excel(input_file, output_file, column_name)