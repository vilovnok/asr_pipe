FROM nvidia/cuda:12.6.3-base-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# --------------------------------------------------
# Системные зависимости
# --------------------------------------------------

RUN sed -i 's|http://archive.ubuntu.com/ubuntu|https://archive.ubuntu.com/ubuntu|g' /etc/apt/sources.list && \
    sed -i 's|http://security.ubuntu.com/ubuntu|https://security.ubuntu.com/ubuntu|g' /etc/apt/sources.list && \
    apt-get update && \
    apt-get install -y \
    -o Acquire::Retries=5 \
    python3 \
    python3-pip \
    python3-dev \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN python3 -m pip install --upgrade pip

# --------------------------------------------------
# Установка зависимостей сервиса
# --------------------------------------------------

COPY requirements.txt .

RUN python3 -m pip install \
    --default-timeout=300 \
    --retries 20 \
    -r requirements.txt

# --------------------------------------------------
# Фиксация PyTorch под CUDA 12.6
# --------------------------------------------------

RUN python3 -m pip install \
    --default-timeout=300 \
    --retries 20 \
    --force-reinstall \
    --no-deps \
    torch==2.6.0 \
    torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu126

# --------------------------------------------------
# Копирование приложения
# --------------------------------------------------

COPY app.py .

EXPOSE 8000

CMD ["python3", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]