
import json
import re
import time
from pathlib import Path
from collections import Counter

from llm import GigaChatClient
from special_tags_model import GigaChatSpecialTagsModel
from prompt.special_tags_markup import system_prompt


# ==================================================
# НАСТРОЙКИ
# ==================================================

# Файл с исходными текстами для модели
TEXT_PATH = Path("./data/pool1_task.json")

# Файл с эталонной разметкой
GOLDEN_PATH = Path("./data/pool1_gt.json")

RESULTS_DIR = Path("result/special_tags")
METRICS_PATH = RESULTS_DIR / "metrics.json"
ERRORS_PATH = RESULTS_DIR / "errors.json"

# Настройки повторных запросов
MAX_RETRIES = 5
RETRY_DELAY = 2  # секунд

TAGS = [
    "fio",
    "name",
    "repeat",
    "filler",
    "miss",
]

# Регулярное выражение для извлечения слов.
# Пунктуация игнорируется, дефисные слова считаются одним словом.
WORD_PATTERN = re.compile(
    r"[^\W\d_]+(?:[-’'][^\W\d_]+)*",
    re.UNICODE
)

# Извлечение содержимого специальных тегов из ответа модели.
TAG_PATTERN = re.compile(
    r"<(fio|name|repeat|filler|miss)>(.*?)</\1>",
    re.DOTALL
)


# ==================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ==================================================

def tokenize(text: str) -> list[str]:
    """
    Разбивает текст на слова.
    Сравнение регистронезависимое.
    """

    return [
        word.lower()
        for word in WORD_PATTERN.findall(text)
    ]


def extract_golden_words(item: dict) -> dict:
    """
    Извлекает слова из golden-разметки.

    Используется структура pool1_gt.json:

    {
        "file_name": "example.wav",
        "premarkup": {
            "fio": [
                {
                    "text": "Диму Джани",
                    "position": {
                        "start": 1544,
                        "finish": 1554
                    }
                }
            ],
            "name": [],
            "repeat": [],
            "filler": [],
            "miss": []
        }
    }

    Позиции не используются.
    """

    premarkup = item.get("premarkup", {})

    tagged_words = {}

    for tag in TAGS:

        words = []

        fragments = premarkup.get(tag, [])

        for fragment in fragments:

            if isinstance(fragment, dict):
                fragment_text = fragment.get("text", "")

            else:
                fragment_text = str(fragment)

            words.extend(tokenize(fragment_text))

        tagged_words[tag] = Counter(words)

    return tagged_words


def extract_prediction_words(marked_text: str) -> dict:
    """
    Извлекает слова, обёрнутые в специальные теги,
    из текста, возвращённого моделью.
    """

    tagged_words = {
        tag: Counter()
        for tag in TAGS
    }

    for match in TAG_PATTERN.finditer(marked_text):

        tag = match.group(1)
        fragment = match.group(2)

        tagged_words[tag].update(tokenize(fragment))

    return tagged_words


def calculate_metrics(
    golden: Counter,
    prediction: Counter
) -> dict:
    """
    Сопоставляет слова по количеству вхождений.

    TP = минимальное количество совпадающих слов.
    FP = лишние предсказанные слова.
    FN = пропущенные golden-слова.
    """

    all_words = set(golden) | set(prediction)

    tp = sum(
        min(golden[word], prediction[word])
        for word in all_words
    )

    fp = sum(
        max(prediction[word] - golden[word], 0)
        for word in all_words
    )

    fn = sum(
        max(golden[word] - prediction[word], 0)
        for word in all_words
    )

    precision = (
        tp / (tp + fp)
        if tp + fp
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "f1": round(f1, 5),
    }


def get_word_errors(
    golden: Counter,
    prediction: Counter
) -> dict:
    """
    Возвращает слова, которые модель лишний раз
    разметила или пропустила.
    """

    all_words = set(golden) | set(prediction)

    false_positive = {}
    false_negative = {}

    for word in all_words:

        fp_count = max(
            prediction[word] - golden[word],
            0
        )

        fn_count = max(
            golden[word] - prediction[word],
            0
        )

        if fp_count:
            false_positive[word] = fp_count

        if fn_count:
            false_negative[word] = fn_count

    return {
        "false_positive": false_positive,
        "false_negative": false_negative,
    }


# ==================================================
# ИНИЦИАЛИЗАЦИЯ МОДЕЛИ
# ==================================================

model = GigaChatSpecialTagsModel(
    client=GigaChatClient(
        provider="direct",
        temperature=0.1,
    ),
    system_prompt=system_prompt,
)


# ==================================================
# ПОВТОРНЫЕ ЗАПРОСЫ К МОДЕЛИ
# ==================================================

def classify_with_retry(text: str) -> dict:
    """
    Выполняет запрос к модели с повторными попытками
    в случае ошибки.

    Если все попытки завершились неудачно,
    выбрасывает исключение.
    """

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            return model.classify(text)

        except Exception as error:

            print(
                f"\nОшибка запроса. "
                f"Попытка {attempt}/{MAX_RETRIES}: {error}"
            )

            if attempt < MAX_RETRIES:

                print(
                    f"Повторный запрос через {RETRY_DELAY} сек."
                )

                time.sleep(RETRY_DELAY)

            else:

                raise RuntimeError(
                    f"Не удалось получить ответ после "
                    f"{MAX_RETRIES} попыток"
                ) from error


# ==================================================
# ОСНОВНОЙ ПРОЦЕСС ОЦЕНКИ
# ==================================================

def main():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------
    # ЗАГРУЗКА ДАТАСЕТОВ
    # --------------------------------------

    with TEXT_PATH.open("r", encoding="utf-8") as file:
        text_dataset = json.load(file)

    with GOLDEN_PATH.open("r", encoding="utf-8") as file:
        golden_dataset = json.load(file)

    # --------------------------------------
    # СОПОСТАВЛЕНИЕ ПО ИМЕНАМ ФАЙЛОВ
    # --------------------------------------

    golden_by_filename = {}

    for item in golden_dataset:

        filename = item.get("file_name")

        if not filename:
            raise ValueError(
                "В pool1_gt.json обнаружена запись без file_name"
            )

        if filename in golden_by_filename:
            raise ValueError(
                f"Дублирующийся file_name в pool1_gt.json: {filename}"
            )

        golden_by_filename[filename] = item

    # Проверяем исходные записи.
    text_filenames = set()

    missing_files = []

    for item in text_dataset:

        filename = item.get("filename")

        if not filename:
            raise ValueError(
                "В pool1_task.json обнаружена запись без filename"
            )

        if filename in text_filenames:
            raise ValueError(
                f"Дублирующийся filename в pool1_task.json: {filename}"
            )

        text_filenames.add(filename)

        if filename not in golden_by_filename:
            missing_files.append(filename)

    # Если для исходного текста нет golden-разметки,
    # останавливаем выполнение до запросов к модели.
    if missing_files:

        raise ValueError(
            "Для следующих файлов не найдена golden-разметка:\n"
            + "\n".join(missing_files)
        )

    total = len(text_dataset)

    print("=" * 80)
    print("ОЦЕНКА СПЕЦИАЛЬНЫХ ТЕГОВ")
    print("=" * 80)

    print(f"Файл с текстами: {TEXT_PATH}")
    print(f"Файл с golden-разметкой: {GOLDEN_PATH}")
    print(f"Количество текстов: {len(text_dataset)}")
    print(f"Количество golden-разметок: {len(golden_dataset)}")
    print(f"Количество сопоставленных записей: {total}")
    print("Проверка соответствия filename: успешно")
    print(f"Максимум попыток: {MAX_RETRIES}")
    print(f"Задержка между попытками: {RETRY_DELAY} сек.")

    # --------------------------------------
    # ОБЩАЯ СТАТИСТИКА
    # --------------------------------------

    totals = {
        tag: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
        for tag in TAGS
    }

    errors = []

    successful = 0
    failed = 0

    # --------------------------------------
    # ОБРАБОТКА ЗАПИСЕЙ
    # --------------------------------------

    for index, text_item in enumerate(
        text_dataset,
        start=1
    ):

        # ----------------------------------
        # ИСХОДНЫЙ ТЕКСТ
        # Берём из pool1_task.json
        # ----------------------------------

        filename = text_item["filename"]

        text = text_item.get("data", {}).get("text", "")

        if not text:

            print(
                f"[{index}/{total}] "
                f"Пропуск: пустой data.text ({filename})"
            )

            failed += 1
            continue

        try:

            # ----------------------------------
            # GOLDEN
            # Берём из pool1_gt.json
            # ----------------------------------

            golden_item = golden_by_filename[filename]

            golden_words = extract_golden_words(
                golden_item
            )

            # ----------------------------------
            # PREDICTION
            # ----------------------------------

            prediction = classify_with_retry(text)

            predicted_text = prediction["text"]

            prediction_words = extract_prediction_words(
                predicted_text
            )


            print("\n" + "=" * 80)
            print(f"ФАЙЛ: {filename}")
            print("=" * 80)

            print("\nGOLDEN:")
            for tag in TAGS:
                print(f"{tag}: {golden_words[tag]}")

            print("\nPREDICTION:")
            for tag in TAGS:
                print(f"{tag}: {prediction_words[tag]}")

            print("\nИСХОДНЫЙ ОТВЕТ МОДЕЛИ:")
            print(predicted_text)


            # ----------------------------------
            # СОПОСТАВЛЕНИЕ
            # ----------------------------------

            sample_errors = {}

            for tag in TAGS:

                metrics = calculate_metrics(
                    golden_words[tag],
                    prediction_words[tag]
                )

                totals[tag]["tp"] += metrics["tp"]
                totals[tag]["fp"] += metrics["fp"]
                totals[tag]["fn"] += metrics["fn"]

                word_errors = get_word_errors(
                    golden_words[tag],
                    prediction_words[tag]
                )

                if (
                    word_errors["false_positive"]
                    or word_errors["false_negative"]
                ):

                    sample_errors[tag] = word_errors

            # ----------------------------------
            # СОХРАНЕНИЕ ОШИБОК ЗАПИСИ
            # ----------------------------------

            if sample_errors:

                errors.append({
                    "index": index,
                    "filename": filename,
                    "errors": sample_errors,
                })

            successful += 1

            print(
                f"[{index}/{total}] "
                f"Обработано: {successful} | Ошибок: {failed}"
            )

        except Exception as error:

            failed += 1

            print(
                f"[{index}/{total}] "
                f"Ошибка обработки ({filename}): {error}"
            )

    # ==================================================
    # ИТОГОВЫЕ МЕТРИКИ
    # ==================================================

    final_metrics = {}

    for tag in TAGS:

        tp = totals[tag]["tp"]
        fp = totals[tag]["fp"]
        fn = totals[tag]["fn"]

        precision = (
            tp / (tp + fp)
            if tp + fp
            else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn
            else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        final_metrics[tag] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 5),
            "recall": round(recall, 5),
            "f1": round(f1, 5),
        }

    # ==================================================
    # СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
    # ==================================================

    summary = {
        "total": total,
        "successful": successful,
        "failed": failed,
        "metrics": final_metrics,
    }

    with METRICS_PATH.open("w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=4
        )

    with ERRORS_PATH.open("w", encoding="utf-8") as file:

        json.dump(
            errors,
            file,
            ensure_ascii=False,
            indent=4
        )

    # ==================================================
    # ВЫВОД СТАТИСТИКИ
    # ==================================================

    print("\n" + "=" * 80)
    print("ИТОГОВЫЕ МЕТРИКИ")
    print("=" * 80)

    print(
        f"{'Тег':<12}"
        f"{'TP':>8}"
        f"{'FP':>8}"
        f"{'FN':>8}"
        f"{'Precision':>13}"
        f"{'Recall':>13}"
        f"{'F1':>10}"
    )

    print("-" * 80)

    for tag, metrics in final_metrics.items():

        print(
            f"{tag:<12}"
            f"{metrics['tp']:>8}"
            f"{metrics['fp']:>8}"
            f"{metrics['fn']:>8}"
            f"{metrics['precision']:>13.5f}"
            f"{metrics['recall']:>13.5f}"
            f"{metrics['f1']:>10.5f}"
        )

    print("-" * 80)

    print(f"\nВсего записей: {total}")
    print(f"Успешно обработано: {successful}")
    print(f"Ошибок обработки: {failed}")

    print(f"\nМетрики: {METRICS_PATH}")
    print(f"Ошибки: {ERRORS_PATH}")


if __name__ == "__main__":
    main()
