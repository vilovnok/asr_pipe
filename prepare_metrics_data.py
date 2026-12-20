
import json
from pathlib import Path
from collections import defaultdict


# ---------------------------------------------------------------------
# Пути
# ---------------------------------------------------------------------

TASK_PATH = Path("data/pool1_task.json")
GT_PATH = Path("data/pool1_gt.json")

OUTPUT_PATH = Path("data_prep/metrics_data_pool1.json")


# ---------------------------------------------------------------------
# Загрузка JSON
# ---------------------------------------------------------------------

def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------
# Получение file_name
# ---------------------------------------------------------------------

def get_task_file_name(item: dict):
    """
    В task название файла может находиться:
    - в data.file_name;
    - в filename.
    """

    return (
        item.get("data", {}).get("file_name")
        or item.get("filename")
    )


# ---------------------------------------------------------------------
# Предобработка и объединение
# ---------------------------------------------------------------------

def prepare_data(task_data: list, gt_data: list):

    # Индексируем GT по file_name
    gt_by_filename = defaultdict(list)

    for item in gt_data:
        file_name = item.get("file_name")

        if file_name:
            gt_by_filename[file_name].append(item)

    prepared = []

    matched = 0
    unmatched = []
    duplicates = []

    for task_item in task_data:

        file_name = get_task_file_name(task_item)

        if not file_name:
            unmatched.append("<file_name отсутствует в task>")
            continue

        gt_matches = gt_by_filename.get(file_name, [])

        if not gt_matches:
            unmatched.append(file_name)
            continue

        # Если для одного файла несколько GT-записей,
        # пока не выбираем одну автоматически.
        if len(gt_matches) > 1:
            duplicates.append(file_name)
            continue

        gt_item = gt_matches[0]

        task_data_block = task_item.get("data", {})
        gt_result = gt_item.get("result", {})

        # Проверяем наличие текстов
        if "text" not in task_data_block:
            print(f"⚠️ Нет task.text: {file_name}")
            continue

        if "text" not in gt_result:
            print(f"⚠️ Нет GT result.text: {file_name}")
            continue

        prepared.append({
            "file_name": file_name,
            "data": {
                "audio": task_data_block.get("audio"),
                "text": task_data_block["text"]
            },
            "result": gt_result
        })

        matched += 1

    return prepared, matched, unmatched, duplicates


# ---------------------------------------------------------------------
# Сохранение
# ---------------------------------------------------------------------

def main():

    task_data = load_json(TASK_PATH)
    gt_data = load_json(GT_PATH)

    prepared, matched, unmatched, duplicates = prepare_data(
        task_data,
        gt_data
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            prepared,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 50)
    print("РЕЗУЛЬТАТ ПРЕДОБРАБОТКИ")
    print("=" * 50)

    print(f"Записей в TASK:       {len(task_data)}")
    print(f"Записей в GT:         {len(gt_data)}")
    print(f"Успешно объединено:   {matched}")
    print(f"Не найдено в GT:      {len(unmatched)}")
    print(f"Дубликатов в GT:      {len(duplicates)}")

    if unmatched:
        print("\nФайлы без соответствия:")
        for name in unmatched:
            print(f"  - {name}")

    if duplicates:
        print("\nФайлы с несколькими GT-записями:")
        for name in duplicates:
            print(f"  - {name}")

    print(f"\nРезультат сохранён: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
