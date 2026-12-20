import os
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import torch

from fastapi import FastAPI, UploadFile, File, HTTPException
from pyannote.audio import Pipeline


# --------------------------------------------------
# Настройки
# --------------------------------------------------

MODEL_NAME = "pyannote/speaker-diarization-3.1"

HF_TOKEN = os.getenv("HF_TOKEN")

pipeline = None
device = None

# Защищаем модель от одновременного выполнения запросов
diarization_lock = threading.Lock()


# --------------------------------------------------
# Загрузка модели при старте приложения
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline, device

    if not HF_TOKEN:
        raise RuntimeError(
            "Не задан HF_TOKEN. "
            "Передайте Hugging Face Token через переменную окружения."
        )

    print("Загрузка модели диаризации...")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Выбранное устройство: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    pipeline = Pipeline.from_pretrained(
        MODEL_NAME,
        use_auth_token=HF_TOKEN
    )

    pipeline.to(device)

    print("Модель диаризации успешно загружена.")

    yield

    pipeline = None


app = FastAPI(
    title="Speaker Diarization Service",
    description="Сервис диаризации аудио на pyannote.audio",
    version="1.0.0",
    lifespan=lifespan
)


# --------------------------------------------------
# Проверка работоспособности
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "ok",
        "model_loaded": pipeline is not None
    }


# --------------------------------------------------
# Информация о GPU и PyTorch
# --------------------------------------------------

@app.get("/info")
def info():

    return {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "device": str(device) if device else None,
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "model_loaded": pipeline is not None
    }


# --------------------------------------------------
# Диаризация аудиофайла
# --------------------------------------------------

@app.post("/diarize")
def diarize(file: UploadFile = File(...)):

    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Модель диаризации ещё не загружена."
        )

    # Получаем расширение исходного файла
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"

    temp_path = None

    try:

        # Сохраняем загруженное аудио во временный файл
        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temp_file:

            temp_path = temp_file.name

            while chunk := file.file.read(1024 * 1024):
                temp_file.write(chunk)

        # Запускаем диаризацию
        with diarization_lock:

            diarization = pipeline(temp_path)

        # Преобразуем Annotation в JSON-совместимый формат
        segments = []

        for segment, track, speaker in diarization.itertracks(
            yield_label=True
        ):
            segments.append({
                "start": float(segment.start),
                "end": float(segment.end),
                "speaker": str(speaker)
            })    

        return {
            "filename": file.filename,
            "device": str(device),
            "segments": segments,
            "num_speakers": len(
                set(segment["speaker"] for segment in segments)
            )
        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Ошибка диаризации: {str(e)}"
        )

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        file.file.close()