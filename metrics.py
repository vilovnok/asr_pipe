import json
import re
from pathlib import Path


# ---------------------------------------------------------------------
# Пути и настройки
# ---------------------------------------------------------------------

INPUT_PATH = Path("data_prep/metrics_data_pool1.json")
OUTPUT_PATH = Path("data_prep/metrics_results_pool1.json")

# Папка с готовыми транскрипциями
TRANSCRIPTIONS_DIR = Path("output/results/gigaam/results")

# Удалять знаки пунктуации перед сравнением.
# Слова, повторы, междометия и слова-паразиты сохраняются.
REMOVE_PUNCTUATION = True


# ---------------------------------------------------------------------
# Загрузка JSON
# ---------------------------------------------------------------------

def load_json(path: Path):
    """Загружает JSON-файл."""

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------
# Нормализация текста
# ---------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """
    Минимальная нормализация:
    - приведение к нижнему регистру;
    - удаление пунктуации (если включено);
    - замена подчёркиваний пробелами;
    - удаление лишних пробелов.

    Слова, повторы, междометия и слова-паразиты сохраняются.
    """

    text = text.lower()

    if REMOVE_PUNCTUATION:
        text = re.sub(r"[^\w\s]", " ", text)

    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ---------------------------------------------------------------------
# Расстояние Левенштейна и подсчёт ошибок
# ---------------------------------------------------------------------

def calculate_errors(reference: list, hypothesis: list) -> dict:
    """
    Считает:
    - substitutions (S) — замены;
    - deletions (D) — удаления;
    - insertions (I) — вставки.

    Используется динамическое программирование.
    """

    n = len(reference)
    m = len(hypothesis)

    # Матрица расстояний
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    # Начальные значения
    for i in range(n + 1):
        dp[i][0] = i

    for j in range(m + 1):
        dp[0][j] = j

    # Заполнение матрицы
    for i in range(1, n + 1):
        for j in range(1, m + 1):

            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1

            dp[i][j] = min(
                dp[i - 1][j] + 1,          # Удаление
                dp[i][j - 1] + 1,          # Вставка
                dp[i - 1][j - 1] + cost   # Совпадение или замена
            )

    # Восстановление последовательности ошибок
    substitutions = 0
    deletions = 0
    insertions = 0

    i = n
    j = m

    while i > 0 or j > 0:

        # Совпадение
        if (
            i > 0
            and j > 0
            and reference[i - 1] == hypothesis[j - 1]
            and dp[i][j] == dp[i - 1][j - 1]
        ):
            i -= 1
            j -= 1

        # Замена
        elif (
            i > 0
            and j > 0
            and dp[i][j] == dp[i - 1][j - 1] + 1
        ):
            substitutions += 1
            i -= 1
            j -= 1

        # Удаление
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            deletions += 1
            i -= 1

        # Вставка
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            insertions += 1
            j -= 1

        else:
            raise RuntimeError(
                "Не удалось восстановить последовательность ошибок"
            )

    return {
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "errors": substitutions + deletions + insertions
    }


# ---------------------------------------------------------------------
# Расчёт WER / CER
# ---------------------------------------------------------------------

def calculate_metrics(reference: str, hypothesis: str) -> dict:
    """
    Рассчитывает WER и CER для одной пары текстов.

    WER = (S + D + I) / количество слов в Reference

    CER = (S + D + I) / количество символов в Reference
    """

    reference = normalize_text(reference)
    hypothesis = normalize_text(hypothesis)

    reference_words = reference.split()
    hypothesis_words = hypothesis.split()

    reference_chars = list(reference)
    hypothesis_chars = list(hypothesis)

    # Ошибки на уровне слов
    word_errors = calculate_errors(
        reference_words,
        hypothesis_words
    )

    # Ошибки на уровне символов
    char_errors = calculate_errors(
        reference_chars,
        hypothesis_chars
    )

    # WER
    if len(reference_words) > 0:
        wer = word_errors["errors"] / len(reference_words)
    elif len(hypothesis_words) == 0:
        wer = 0.0
    else:
        wer = None

    # CER
    if len(reference_chars) > 0:
        cer = char_errors["errors"] / len(reference_chars)
    elif len(hypothesis_chars) == 0:
        cer = 0.0
    else:
        cer = None

    return {
        "wer": wer,
        "cer": cer,

        "reference_words": len(reference_words),
        "hypothesis_words": len(hypothesis_words),

        "reference_chars": len(reference_chars),
        "hypothesis_chars": len(hypothesis_chars),

        "word_errors": word_errors,
        "char_errors": char_errors
    }


# ---------------------------------------------------------------------
# Поиск и загрузка TXT-транскрипции
# ---------------------------------------------------------------------

def load_transcription(file_name: str) -> tuple[str | None, str | None]:
    """
    Находит и загружает TXT-файл транскрипции.

    Например:
        major_hall_session_2_part_2.json

    Преобразуется в:
        output/results/major_hall_session_2_part_2.txt

    Возвращает:
        (текст транскрипции, None) — если файл найден;
        (None, причина ошибки) — если файл не найден или не прочитан.
    """

    txt_name = f"{Path(file_name).stem}.txt"
    txt_path = TRANSCRIPTIONS_DIR / txt_name

    if not txt_path.exists():
        return None, f"Не найден TXT-файл: {txt_path}"

    try:
        # utf-8-sig также корректно обрабатывает UTF-8 с BOM
        hypothesis = txt_path.read_text(encoding="utf-8-sig")

    except (OSError, UnicodeDecodeError) as e:
        return None, f"Ошибка чтения TXT-файла {txt_path}: {e}"

    return hypothesis, None


# ---------------------------------------------------------------------
# Обработка всех записей
# ---------------------------------------------------------------------

def process_data(data: list) -> dict:

    results = []
    skipped = []

    # Общая статистика по всему датасету
    total = {
        "files_evaluated": 0,
        "files_in_aggregate": 0,
        "files_without_reference": 0,

        "reference_words": 0,
        "reference_chars": 0,

        "substitutions": 0,
        "deletions": 0,
        "insertions": 0,

        "char_substitutions": 0,
        "char_deletions": 0,
        "char_insertions": 0
    }

    for item in data:

        file_name = item.get("file_name", "<unknown>")

        # -------------------------------------------------------------
        # 1. Получаем Golden-текст из result.text
        # -------------------------------------------------------------

        gt_result = item.get("result") or {}
        reference = gt_result.get("text")

        if not isinstance(reference, str):
            skipped.append({
                "file_name": file_name,
                "reason": "Отсутствует или некорректен result.text"
            })
            continue

        # -------------------------------------------------------------
        # 2. Ищем готовую транскрипцию в output/results/
        # -------------------------------------------------------------

        if not isinstance(file_name, str) or not file_name:
            skipped.append({
                "file_name": file_name,
                "reason": "Отсутствует или некорректен file_name"
            })
            continue

        hypothesis, error = load_transcription(file_name)

        if error is not None:
            skipped.append({
                "file_name": file_name,
                "reason": error
            })
            continue

        # -------------------------------------------------------------
        # 3. Рассчитываем метрики
        # -------------------------------------------------------------

        metrics = calculate_metrics(reference, hypothesis)

        results.append({
            "file_name": file_name,
            "transcription_file": f"{Path(file_name).stem}.txt",
            **metrics
        })

        total["files_evaluated"] += 1

        # -------------------------------------------------------------
        # 4. Агрегируем статистику
        # -------------------------------------------------------------
        #
        # Если Golden пустой, а транскрипция содержит текст,
        # WER/CER для такой записи не определяются.
        #
        # Чтобы не искажать общие метрики, такие записи не включаем
        # в агрегированные S/D/I и знаменатели WER/CER.
        # -------------------------------------------------------------

        if metrics["reference_words"] == 0:
            total["files_without_reference"] += 1
            continue

        total["files_in_aggregate"] += 1

        total["reference_words"] += metrics["reference_words"]
        total["reference_chars"] += metrics["reference_chars"]

        # Ошибки на уровне слов
        total["substitutions"] += metrics["word_errors"]["substitutions"]
        total["deletions"] += metrics["word_errors"]["deletions"]
        total["insertions"] += metrics["word_errors"]["insertions"]

        # Ошибки на уровне символов
        total["char_substitutions"] += metrics["char_errors"]["substitutions"]
        total["char_deletions"] += metrics["char_errors"]["deletions"]
        total["char_insertions"] += metrics["char_errors"]["insertions"]

    # -----------------------------------------------------------------
    # 5. Итоговый WER
    # -----------------------------------------------------------------

    total_word_errors = (
        total["substitutions"]
        + total["deletions"]
        + total["insertions"]
    )

    if total["reference_words"] > 0:
        total["wer"] = total_word_errors / total["reference_words"]
    else:
        total["wer"] = None

    # -----------------------------------------------------------------
    # 6. Итоговый CER
    # -----------------------------------------------------------------

    total_char_errors = (
        total["char_substitutions"]
        + total["char_deletions"]
        + total["char_insertions"]
    )

    if total["reference_chars"] > 0:
        total["cer"] = total_char_errors / total["reference_chars"]
    else:
        total["cer"] = None

    return {
        "aggregate": total,
        "files": results,
        "skipped": skipped
    }


# ---------------------------------------------------------------------
# Вывод результатов
# ---------------------------------------------------------------------

def print_report(report: dict):

    total = report["aggregate"]

    print("\n" + "=" * 60)
    print("ОЦЕНКА КАЧЕСТВА ТРАНСКРИПЦИИ")
    print("=" * 60)

    print(f"Обработано файлов:       {total['files_evaluated']}")
    print(f"Пропущено файлов:        {len(report['skipped'])}")
    print(f"Файлов в общей оценке:   {total['files_in_aggregate']}")
    print(f"Файлов без Golden-текста: {total['files_without_reference']}")

    print("\n--- Общие метрики ---")

    if total["wer"] is not None:
        print(f"WER: {total['wer']:.4f} ({total['wer'] * 100:.2f}%)")
    else:
        print("WER: не определён")

    if total["cer"] is not None:
        print(f"CER: {total['cer']:.4f} ({total['cer'] * 100:.2f}%)")
    else:
        print("CER: не определён")

    print("\n--- Ошибки на уровне слов ---")

    print(f"Замены (S):   {total['substitutions']}")
    print(f"Удаления (D): {total['deletions']}")
    print(f"Вставки (I):  {total['insertions']}")

    total_word_errors = (
        total["substitutions"]
        + total["deletions"]
        + total["insertions"]
    )

    print(f"Всего ошибок: {total_word_errors}")

    print("\n--- Ошибки на уровне символов ---")

    print(f"Замены (S):   {total['char_substitutions']}")
    print(f"Удаления (D): {total['char_deletions']}")
    print(f"Вставки (I):  {total['char_insertions']}")

    total_char_errors = (
        total["char_substitutions"]
        + total["char_deletions"]
        + total["char_insertions"]
    )

    print(f"Всего ошибок: {total_char_errors}")

    print("\n--- Объём эталонного текста ---")

    print(f"Слов:      {total['reference_words']}")
    print(f"Символов:  {total['reference_chars']}")

    if report["skipped"]:
        print("\n--- Пропущенные файлы ---")

        for item in report["skipped"]:
            print(f"{item['file_name']}: {item['reason']}")

    print("=" * 60)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():

    # Проверяем наличие входного JSON
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Не найден входной JSON: {INPUT_PATH}"
        )

    # Проверяем наличие папки с транскрипциями
    if not TRANSCRIPTIONS_DIR.exists():
        raise FileNotFoundError(
            f"Не найдена папка с транскрипциями: {TRANSCRIPTIONS_DIR}"
        )

    data = load_json(INPUT_PATH)

    if not isinstance(data, list):
        raise ValueError(
            "Ожидался JSON-массив с записями."
        )

    print(f"Загружено записей: {len(data)}")
    print(f"Источник Golden: {INPUT_PATH}")
    print(f"Источник транскрипций: {TRANSCRIPTIONS_DIR}")

    report = process_data(data)

    # Создаём папку, если её ещё нет
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Сохраняем результаты
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )

    print_report(report)

    print(f"\nРезультаты сохранены: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()