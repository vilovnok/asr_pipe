
import json
from pathlib import Path

from llm import GigaChatClient
from special_tags_model import GigaChatSpecialTagsModel
from prompt.special_tags_markup import system_prompt

# --------------------------------------------------
# Системный промпт
# --------------------------------------------------

# SYSTEM_PROMPT_PATH = Path(
#     "prompts/special_tags_system_prompt.txt"
# )

# system_prompt = SYSTEM_PROMPT_PATH.read_text(
#     encoding="utf-8"
# )


# --------------------------------------------------
# Тестовые тексты
# --------------------------------------------------

TEST_TEXTS = [
    """
    Ну, добрый, добрый день.
    Сегодня мы поговорим о компании Сбер.
    Я хотел сказать один из отец, один из отцов-основателей.
    """,

    """
    Вот, меня зовут Дмитрий.
    Мы работаем с ChatGPT и искусственным интеллектом.
    Это это маст, без этого нельзя.
    """,

    """
    Следующий спикер — Дима Джани.
    У нас есть проект в Малайзии.
    Ну, это очень интересная идея.
    """,
]


# --------------------------------------------------
# Инициализация модели
# --------------------------------------------------

model = GigaChatSpecialTagsModel(
    client=GigaChatClient(
        provider="sigma",
        temperature=0.1,
    ),
    system_prompt=system_prompt,
)


# --------------------------------------------------
# Инференс
# --------------------------------------------------

for index, text in enumerate(TEST_TEXTS, start=1):

    print("\n" + "=" * 80)
    print(f"ТЕСТ №{index}")
    print("=" * 80)

    result = model.classify(text)

    print("\nРАЗМЕЧЕННЫЙ ТЕКСТ:\n")
    print(result["text"])

    print("\nНАЙДЕННЫЕ СПЕЦИАЛЬНЫЕ ТЕГИ:\n")

    for tag, fragments in result["tagged_fragments"].items():

        print(f"<{tag}>:")

        if fragments:
            for fragment in fragments:
                print(f"  - {fragment}")
        else:
            print("  Нет")

    print("\n" + "-" * 80)
