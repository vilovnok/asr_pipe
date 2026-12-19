import json
import requests
from pathlib import Path

# Путь к JSON-файлу
# json_path = Path("data.json")

# # Читаем JSON
# with json_path.open("r", encoding="utf-8") as file:
#     data = json.load(file)

# Получаем ссылку на аудио
audio_url = "https://tagme.sberdevices.ru/files/0ed70b33-fdbe-4021-886a-e9ae3b9219d3"

# Выполняем GET-запрос
response = requests.get(audio_url, timeout=60)
response.raise_for_status()

# Сохраняем аудио
output_path = Path("test_audio.mp3")
output_path.write_bytes(response.content)

print(f"Audio downloaded: {output_path.resolve()}")
print(f"File size: {output_path.stat().st_size / 1024:.2f} KB")