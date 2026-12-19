import json
import logging

from pathlib import Path
from urllib.parse import urlparse

import requests


# Директория с JSON-файлами
JSON_DIR = Path("./data/json")

# Директория для скачанных аудиофайлов
AUDIO_DIR = Path("./data/audio")

AUDIO_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


def download_audio(url: str, output_path: Path) -> bool:
    """Скачивает аудиофайл по URL."""

    try:
        response = requests.get(
            url,
            stream=True,
            timeout=60,
        )
        response.raise_for_status()

        with output_path.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)

        logging.info("Downloaded: %s", output_path.name)
        return True

    except requests.RequestException as error:
        logging.error("Download failed: %s | %s", url, error)
        return False


def extract_audio_urls(obj):
    """Рекурсивно извлекает ссылки из поля data.audio."""

    if isinstance(obj, dict):
        data = obj.get("data")

        if isinstance(data, dict):
            audio_url = data.get("audio")

            if isinstance(audio_url, str) and audio_url.startswith("http"):
                yield audio_url

        for value in obj.values():
            yield from extract_audio_urls(value)

    elif isinstance(obj, list):
        for item in obj:
            yield from extract_audio_urls(item)


def process_json_files():
    """Обрабатывает все JSON-файлы в директории."""

    json_files = list(JSON_DIR.rglob("*.json"))

    logging.info("Found %d JSON files", len(json_files))

    downloaded = 0
    failed = 0
    processed_urls = set()

    for json_path in json_files:
        logging.info("Processing: %s", json_path)

        try:
            with json_path.open("r", encoding="utf-8") as file:
                data = json.load(file)

        except (json.JSONDecodeError, OSError) as error:
            logging.error("Cannot read %s: %s", json_path, error)
            continue

        for index, audio_url in enumerate(extract_audio_urls(data)):
            if audio_url in processed_urls:
                continue

            processed_urls.add(audio_url)

            # Имя файла берём из последней части URL
            filename = Path(urlparse(audio_url).path).name

            if not filename:
                filename = f"{json_path.stem}_{index}.audio"

            output_path = AUDIO_DIR / filename

            # Не скачиваем уже существующие файлы
            if output_path.exists() and output_path.stat().st_size > 0:
                logging.info("Already exists: %s", filename)
                continue

            if download_audio(audio_url, output_path):
                downloaded += 1
            else:
                failed += 1

    logging.info(
        "Finished. Downloaded: %d | Failed: %d",
        downloaded,
        failed,
    )


if __name__ == "__main__":
    process_json_files()