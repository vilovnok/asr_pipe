
import json
import re
from typing import Any

from llm import GigaChatClient


class GigaChatSpecialTagsModel:

    TAGS = (
        "name",
        "fio",
        "repeat",
        "filler",
        "miss",
    )

    def __init__(
        self,
        client: GigaChatClient,
        system_prompt: str,
    ):
        self.client = client
        self.system_prompt = system_prompt

    def classify(self, text: str) -> dict[str, Any]:
        """
        Расставляет специальные теги в тексте расшифровки.

        Возвращает:
        - text: полный текст с расставленными тегами;
        - tagged_fragments: список найденных фрагментов по тегам.
        """

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Передан пустой текст.")

        user_prompt = self._build_user_prompt(text)

        response = self.client.invoke(
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
        )

        result = self._parse_response(response)

        return {
            "text": result["text"],
            "tagged_fragments": self._extract_tagged_fragments(
                result["text"]
            ),
        }

    @staticmethod
    def _build_user_prompt(text: str) -> str:
        return f"""Расставь специальные теги в следующем тексте расшифровки.

Текст расшифровки:
{text}
"""

    @staticmethod
    def _parse_response(response: str) -> dict:
        """Разбирает JSON-ответ, в том числе внутри Markdown-блока."""

        response = response.strip()

        # Убираем Markdown-обёртку ```json ... ```
        response = re.sub(
            r"^```(?:json)?\s*",
            "",
            response,
            count=1,
            flags=re.IGNORECASE,
        )

        response = re.sub(
            r"\s*```$",
            "",
            response,
            count=1,
        )

        try:
            result = json.loads(response)

        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Модель вернула некорректный JSON:\n{response}"
            ) from exc

        if not isinstance(result, dict):
            raise ValueError("Ответ модели должен быть JSON-объектом.")

        text = result.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "В ответе модели отсутствует корректное поле text."
            )

        return result

    @classmethod
    def _extract_tagged_fragments(cls, text: str) -> dict:
        """Извлекает содержимое всех специальных тегов."""

        fragments = {
            tag: [] for tag in cls.TAGS
        }

        pattern = re.compile(
            r"<(name|fio|repeat|filler|miss)>(.*?)</\1>",
            flags=re.DOTALL,
        )

        for match in pattern.finditer(text):
            tag = match.group(1)
            value = match.group(2)

            fragments[tag].append(value)

        return fragments
