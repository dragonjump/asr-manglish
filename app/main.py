"""Tiny Malaysian STT (sherpa-onnx) demo: live WebSocket + file upload."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import subprocess
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import sherpa_onnx
import soundfile as sf
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from huggingface_hub import snapshot_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("asr-manglish")

MODEL_REPO = os.getenv("MODEL_REPO", "Scicom-intl/Tiny-Malaysian-STT-Transducer")
NUM_THREADS = int(os.getenv("NUM_THREADS", "2"))
SAMPLE_RATE = 16000
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "40"))
MAX_AUDIO_SECS = float(os.getenv("MAX_AUDIO_SECS", "120"))
CHUNK_SECS = 25.0  # offline clips longer than this are split

STATIC_DIR = Path(__file__).resolve().parent / "static"

state: dict[str, Any] = {
    "ready": False,
    "error": None,
    "offline": None,
    "online": None,
    "offline_dir": None,
    "online_dir": None,
}


def _download_models() -> tuple[str, str]:
    offline_dir = snapshot_download(
        MODEL_REPO,
        allow_patterns=[
            "encoder.int8.onnx",
            "decoder.int8.onnx",
            "joiner.int8.onnx",
            "tokens.txt",
        ],
    )
    online_root = snapshot_download(
        MODEL_REPO,
        allow_patterns=["streaming/320ms/*"],
    )
    online_dir = os.path.join(online_root, "streaming", "320ms")
    return offline_dir, online_dir


def _load_offline(d: str) -> sherpa_onnx.OfflineRecognizer:
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=f"{d}/encoder.int8.onnx",
        decoder=f"{d}/decoder.int8.onnx",
        joiner=f"{d}/joiner.int8.onnx",
        tokens=f"{d}/tokens.txt",
        num_threads=NUM_THREADS,
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
        decoding_method="greedy_search",
    )


def _load_online(d: str) -> sherpa_onnx.OnlineRecognizer:
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        encoder=f"{d}/encoder.int8.onnx",
        decoder=f"{d}/decoder.int8.onnx",
        joiner=f"{d}/joiner.int8.onnx",
        tokens=f"{d}/tokens.txt",
        num_threads=NUM_THREADS,
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
        decoding_method="greedy_search",
    )


def _decode_to_mono16k(data: bytes, suffix: str) -> np.ndarray:
    """Decode any ffmpeg-supported audio to float32 mono 16 kHz."""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / f"in{suffix}"
        dst = Path(td) / "out.wav"
        src.write_bytes(data)
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-f",
            "wav",
            str(dst),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not dst.exists():
            raise RuntimeError(proc.stderr[-800:] if proc.stderr else "ffmpeg failed")
        samples, rate = sf.read(str(dst), dtype="float32", always_2d=True)
        if rate != SAMPLE_RATE:
            raise RuntimeError(f"unexpected sample rate {rate}")
        return samples[:, 0].astype(np.float32, copy=False)


def _read_wav_bytes(data: bytes) -> np.ndarray:
    samples, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    mono = samples[:, 0].astype(np.float32, copy=False)
    if rate == SAMPLE_RATE:
        return mono
    # resample via ffmpeg for non-16k wav
    return _decode_to_mono16k(data, ".wav")


def load_audio_bytes(data: bytes, filename: str) -> np.ndarray:
    name = (filename or "audio.wav").lower()
    if name.endswith(".wav"):
        try:
            return _read_wav_bytes(data)
        except Exception:
            return _decode_to_mono16k(data, ".wav")
    ext = Path(name).suffix or ".bin"
    return _decode_to_mono16k(data, ext)


def transcribe_offline(samples: np.ndarray) -> str:
    rec: sherpa_onnx.OfflineRecognizer = state["offline"]
    if samples.size == 0:
        return ""
    max_samples = int(MAX_AUDIO_SECS * SAMPLE_RATE)
    if samples.size > max_samples:
        samples = samples[:max_samples]

    chunk = int(CHUNK_SECS * SAMPLE_RATE)
    parts: list[str] = []
    for start in range(0, samples.size, chunk):
        piece = samples[start : start + chunk]
        stream = rec.create_stream()
        stream.accept_waveform(SAMPLE_RATE, piece)
        rec.decode_stream(stream)
        text = (stream.result.text or "").strip()
        if text:
            parts.append(text)
    return " ".join(parts).strip()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    log.info("Downloading / loading models from %s …", MODEL_REPO)
    t0 = time.time()
    try:
        offline_dir, online_dir = await asyncio.to_thread(_download_models)
        state["offline_dir"] = offline_dir
        state["online_dir"] = online_dir
        state["offline"] = await asyncio.to_thread(_load_offline, offline_dir)
        state["online"] = await asyncio.to_thread(_load_online, online_dir)
        state["ready"] = True
        state["error"] = None
        log.info("Models ready in %.1fs", time.time() - t0)
    except Exception as exc:
        state["ready"] = False
        state["error"] = str(exc)
        log.exception("Model load failed")
    yield


app = FastAPI(title="ASR Manglish", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/ready")
async def ready():
    if not state["ready"]:
        return JSONResponse(
            {"ok": False, "error": state.get("error") or "loading"},
            status_code=503,
        )
    return {
        "ok": True,
        "model": MODEL_REPO,
        "offline": "v6",
        "streaming": "320ms",
        "sample_rate": SAMPLE_RATE,
    }


@app.get("/health")
async def health():
    return {"status": "ok", "ready": state["ready"]}


@app.post("/v1/transcribe")
async def transcribe(file: UploadFile = File(...)):
    if not state["ready"]:
        return JSONResponse({"error": "model not ready"}, status_code=503)

    data = await file.read()
    if not data:
        return JSONResponse({"error": "empty file"}, status_code=400)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        return JSONResponse(
            {"error": f"file too large (max {MAX_UPLOAD_MB} MB)"},
            status_code=413,
        )

    t0 = time.time()
    try:
        samples = await asyncio.to_thread(load_audio_bytes, data, file.filename or "audio.wav")
        text = await asyncio.to_thread(transcribe_offline, samples)
    except Exception as exc:
        log.exception("transcribe failed")
        return JSONResponse({"error": str(exc)}, status_code=400)

    duration = float(samples.size) / SAMPLE_RATE
    return {
        "text": text,
        "duration_sec": round(duration, 3),
        "elapsed_sec": round(time.time() - t0, 3),
        "model": "offline-v6",
    }


@app.websocket("/ws")
async def ws_asr(websocket: WebSocket):
    await websocket.accept()
    if not state["ready"]:
        await websocket.send_text(json.dumps({"type": "error", "error": "model not ready"}))
        await websocket.close()
        return

    rec: sherpa_onnx.OnlineRecognizer = state["online"]
    stream = rec.create_stream()
    last_text = ""

    try:
        await websocket.send_text(
            json.dumps({"type": "ready", "sample_rate": SAMPLE_RATE, "model": "streaming-320ms"})
        )
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            if "bytes" in msg and msg["bytes"] is not None:
                raw = msg["bytes"]
                if len(raw) < 4 or len(raw) % 4:
                    continue
                samples = np.frombuffer(raw, dtype=np.float32).copy()
                stream.accept_waveform(SAMPLE_RATE, samples)
                while rec.is_ready(stream):
                    rec.decode_stream(stream)
                text = (rec.get_result(stream) or "").strip()
                if text != last_text:
                    last_text = text
                    is_endpoint = bool(rec.is_endpoint(stream))
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "partial" if not is_endpoint else "final",
                                "text": text,
                            }
                        )
                    )
                    if is_endpoint:
                        rec.reset(stream)
                        last_text = ""
                continue

            text_msg = msg.get("text")
            if not text_msg:
                continue
            try:
                payload = json.loads(text_msg)
            except json.JSONDecodeError:
                payload = {"type": text_msg}

            kind = payload.get("type") or payload.get("cmd") or ""
            if kind in ("Done", "done", "stop", "flush"):
                # flush look-ahead (~0.66 s for 320 ms model)
                tail = np.zeros(int(0.66 * SAMPLE_RATE), dtype=np.float32)
                stream.accept_waveform(SAMPLE_RATE, tail)
                stream.input_finished()
                while rec.is_ready(stream):
                    rec.decode_stream(stream)
                text = (rec.get_result(stream) or "").strip()
                await websocket.send_text(json.dumps({"type": "final", "text": text}))
                break
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log.exception("ws error")
        try:
            await websocket.send_text(json.dumps({"type": "error", "error": str(exc)}))
        except Exception:
            pass
