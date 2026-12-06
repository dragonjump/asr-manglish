FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

ENV HF_HOME=/models/hf
ENV MODEL_REPO=Scicom-intl/Tiny-Malaysian-STT-Transducer
ENV HOST=0.0.0.0
ENV PORT=8004
ENV NUM_THREADS=2

EXPOSE 8004

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8004", "--ws", "websockets"]
