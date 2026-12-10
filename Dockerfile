FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=3 \
    WELDSIGHT_HOST=0.0.0.0 \
    WELDSIGHT_PORT=8000

WORKDIR /app

# System libraries required by OpenCV & Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY backend ./backend
COPY configs ./configs
COPY frontend ./frontend
COPY models ./models

# Note: Mount or copy classifier_efficientnetb0_v1.keras, segmentation_unet_v2.keras,
# models/resnet18/best_resnet18.pth, and experiments/ at runtime.
RUN mkdir -p /app/runtime_data/inspections

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
