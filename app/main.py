"""Tiny Malaysian STT demo: Transducer + CTC, live WebSocket + file upload."""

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
from typing import Any, Literal

import numpy as np
import sherpa_onnx
import soundfile as sf
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from huggingface_hub import snapshot_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("asr-manglish")

REPO_TX = os.getenv("MODEL_REPO_TX", "Scicom-intl/Tiny-Malaysian-STT-Transducer")
REPO_CTC = os.getenv("MODEL_REPO_CTC", "Scicom-intl/Tiny-Malaysian-STT-CTC")
NUM_THREADS = int(os.getenv("NUM_THREADS", "2"))
SAMPLE_RATE = 16000
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "40"))
MAX_AUDIO_SECS = float(os.getenv("MAX_AUDIO_SECS", "120"))
CHUNK_SECS = 25.0
DEFAULT_MODEL: Literal["transducer", "ctc"] = (
    "ctc" if os.getenv("DEFAULT_MODEL", "transducer").lower() == "ctc" else "transducer"
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

state: dict[str, Any] = {
    "ready": False,
    "error": None,
    "offline_tx": None,
    "online_tx": None,
    "offline_ctc": None,
    "online_ctc": None,
    "load_sec": None,
}


def _download_tx() -> tuple[str, str]:
    offline = snapshot_download(
        REPO_TX,
        allow_patterns=["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"],
    )
    online_root = snapshot_download(REPO_TX, allow_patterns=["streaming/320ms/*"])
    return offline, os.path.join(online_root, "streaming", "320ms")


def _download_ctc() -> tuple[str, str]:
    offline = snapshot_download(REPO_CTC, allow_patterns=["model.int8.onnx", "tokens.txt"])
    online_root = snapshot_download(REPO_CTC, allow_patterns=["streaming/320ms/*"])
    return offline, os.path.join(online_root, "streaming", "320ms")


def _load_offline_tx(d: str) -> sherpa_onnx.OfflineRecognizer:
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


def _load_online_tx(d: str) -> sherpa_onnx.OnlineRecognizer:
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


def _load_offline_ctc(d: str) -> sherpa_onnx.OfflineRecognizer:
    return sherpa_onnx.OfflineRecognizer.from_zipformer_ctc(
        model=f"{d}/model.int8.onnx",
        tokens=f"{d}/tokens.txt",
        num_threads=NUM_THREADS,
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
    )


def _load_online_ctc(d: str) -> sherpa_onnx.OnlineRecognizer:
    return sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(
        model=f"{d}/model.int8.onnx",
        tokens=f"{d}/tokens.txt",
        num_threads=NUM_THREADS,
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
        decoding_method="greedy_search",
    )


def _norm_model(value: str | None) -> Literal["transducer", "ctc"]:
    v = (value or DEFAULT_MODEL).strip().lower()
    if v in ("ctc", "zipformer-ctc", "tiny-ctc"):
        return "ctc"
    return "transducer"


def _offline_rec(model: str):
    return state["offline_ctc"] if model == "ctc" else state["offline_tx"]


def _online_rec(model: str):
    return state["online_ctc"] if model == "ctc" else state["online_tx"]


def _decode_to_mono16k(data: bytes, suffix: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / f"in{suffix}"
        dst = Path(td) / "out.wav"
        src.write_bytes(data)
        cmd = [
            "ffmpeg", "-y", "-i", str(src),
            "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "wav", str(dst),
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


def transcribe_offline(samples: np.ndarray, model: str) -> tuple[str, dict[str, Any]]:
    rec = _offline_rec(model)
    stats: dict[str, Any] = {
        "chunks": 0,
        "decode_sec": 0.0,
        "chunk_secs": [],
    }
    if samples.size == 0:
        return "", stats
    max_samples = int(MAX_AUDIO_SECS * SAMPLE_RATE)
    if samples.size > max_samples:
        samples = samples[:max_samples]

    chunk = int(CHUNK_SECS * SAMPLE_RATE)
    parts: list[str] = []
    for start in range(0, samples.size, chunk):
        piece = samples[start : start + chunk]
        t0 = time.perf_counter()
        stream = rec.create_stream()
        stream.accept_waveform(SAMPLE_RATE, piece)
        rec.decode_stream(stream)
        dt = time.perf_counter() - t0
        stats["chunks"] += 1
        stats["decode_sec"] += dt
        stats["chunk_secs"].append(round(dt, 4))
        text = (stream.result.text or "").strip()
        if text:
            parts.append(text)
    stats["decode_sec"] = round(stats["decode_sec"], 4)
    return " ".join(parts).strip(), stats


@asynccontextmanager
async def lifespan(_app: FastAPI):
    log.info("Loading Transducer + CTC models…")
    t0 = time.time()
    try:
        tx_off, tx_on = await asyncio.to_thread(_download_tx)
        ctc_off, ctc_on = await asyncio.to_thread(_download_ctc)
        state["offline_tx"] = await asyncio.to_thread(_load_offline_tx, tx_off)
        state["online_tx"] = await asyncio.to_thread(_load_online_tx, tx_on)
        state["offline_ctc"] = await asyncio.to_thread(_load_offline_ctc, ctc_off)
        state["online_ctc"] = await asyncio.to_thread(_load_online_ctc, ctc_on)
        state["load_sec"] = round(time.time() - t0, 2)
        state["ready"] = True
        state["error"] = None
        log.info("Models ready in %.1fs", state["load_sec"])
    except Exception as exc:
        state["ready"] = False
        state["error"] = str(exc)
        log.exception("Model load failed")
    yield


app = FastAPI(title="ASR Manglish", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://suarify.my",
        "https://www.suarify.my",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_origin_regex=r"https://.*\.suarify\.my",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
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
        "models": {
            "transducer": {"repo": REPO_TX, "offline": "v6", "streaming": "320ms", "size_mb": 49.8, "bench_wer": 9.6},
            "ctc": {"repo": REPO_CTC, "offline": "v6", "streaming": "320ms", "size_mb": 42.1, "bench_wer": 13.9},
        },
        "default_model": DEFAULT_MODEL,
        "sample_rate": SAMPLE_RATE,
        "load_sec": state.get("load_sec"),
        "num_threads": NUM_THREADS,
    }


@app.get("/health")
async def health():
    return {"status": "ok", "ready": state["ready"]}


@app.post("/v1/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form(DEFAULT_MODEL),
):
    if not state["ready"]:
        return JSONResponse({"error": "model not ready"}, status_code=503)

    kind = _norm_model(model)
    data = await file.read()
    if not data:
        return JSONResponse({"error": "empty file"}, status_code=400)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        return JSONResponse({"error": f"file too large (max {MAX_UPLOAD_MB} MB)"}, status_code=413)

    t0 = time.perf_counter()
    try:
        t_decode_audio = time.perf_counter()
        samples = await asyncio.to_thread(load_audio_bytes, data, file.filename or "audio.wav")
        audio_load_sec = time.perf_counter() - t_decode_audio
        text, decode_stats = await asyncio.to_thread(transcribe_offline, samples, kind)
    except Exception as exc:
        log.exception("transcribe failed")
        return JSONResponse({"error": str(exc)}, status_code=400)

    duration = float(samples.size) / SAMPLE_RATE
    elapsed = time.perf_counter() - t0
    decode_sec = float(decode_stats.get("decode_sec") or 0)
    rtf = (decode_sec / duration) if duration > 0 else None
    xrt = (duration / decode_sec) if decode_sec > 0 else None

    return {
        "text": text,
        "duration_sec": round(duration, 3),
        "elapsed_sec": round(elapsed, 3),
        "model": kind,
        "model_label": "offline-ctc-v6" if kind == "ctc" else "offline-transducer-v6",
        "stats": {
            "audio_load_sec": round(audio_load_sec, 4),
            "decode_sec": round(decode_sec, 4),
            "wall_sec": round(elapsed, 4),
            "audio_sec": round(duration, 4),
            "rtf": round(rtf, 4) if rtf is not None else None,
            "x_realtime": round(xrt, 2) if xrt is not None else None,
            "chunks": decode_stats.get("chunks"),
            "chunk_secs": decode_stats.get("chunk_secs"),
            "num_threads": NUM_THREADS,
            "sample_rate": SAMPLE_RATE,
        },
    }


@app.websocket("/ws")
async def ws_asr(websocket: WebSocket):
    await websocket.accept()
    if not state["ready"]:
        await websocket.send_text(json.dumps({"type": "error", "error": "model not ready"}))
        await websocket.close()
        return

    model = _norm_model(websocket.query_params.get("model"))
    rec = _online_rec(model)
    stream = rec.create_stream()
    last_text = ""
    audio_samples = 0
    decode_sec = 0.0
    partials = 0
    finals = 0
    t_session = time.perf_counter()

    try:
        await websocket.send_text(
            json.dumps(
                {
                    "type": "ready",
                    "sample_rate": SAMPLE_RATE,
                    "model": model,
                    "model_label": f"streaming-{model}-320ms",
                }
            )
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
                audio_samples += int(samples.size)
                stream.accept_waveform(SAMPLE_RATE, samples)
                t0 = time.perf_counter()
                while rec.is_ready(stream):
                    rec.decode_stream(stream)
                decode_sec += time.perf_counter() - t0
                text = (rec.get_result(stream) or "").strip()
                if text != last_text:
                    last_text = text
                    is_endpoint = bool(rec.is_endpoint(stream))
                    partials += 1
                    audio_sec = audio_samples / SAMPLE_RATE
                    payload = {
                        "type": "partial" if not is_endpoint else "final",
                        "text": text,
                        "stats": {
                            "audio_sec": round(audio_sec, 3),
                            "decode_sec": round(decode_sec, 4),
                            "rtf": round(decode_sec / audio_sec, 4) if audio_sec > 0 else None,
                            "x_realtime": round(audio_sec / decode_sec, 2) if decode_sec > 0 else None,
                            "partials": partials,
                            "wall_sec": round(time.perf_counter() - t_session, 3),
                        },
                    }
                    if is_endpoint:
                        finals += 1
                        payload["stats"]["finals"] = finals
                        await websocket.send_text(json.dumps(payload))
                        rec.reset(stream)
                        last_text = ""
                    else:
                        await websocket.send_text(json.dumps(payload))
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
                tail = np.zeros(int(0.66 * SAMPLE_RATE), dtype=np.float32)
                stream.accept_waveform(SAMPLE_RATE, tail)
                stream.input_finished()
                t0 = time.perf_counter()
                while rec.is_ready(stream):
                    rec.decode_stream(stream)
                decode_sec += time.perf_counter() - t0
                text = (rec.get_result(stream) or "").strip()
                audio_sec = audio_samples / SAMPLE_RATE
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "final",
                            "text": text,
                            "stats": {
                                "audio_sec": round(audio_sec, 3),
                                "decode_sec": round(decode_sec, 4),
                                "rtf": round(decode_sec / audio_sec, 4) if audio_sec > 0 else None,
                                "x_realtime": round(audio_sec / decode_sec, 2) if decode_sec > 0 else None,
                                "partials": partials,
                                "finals": finals + 1,
                                "wall_sec": round(time.perf_counter() - t_session, 3),
                                "model": model,
                            },
                        }
                    )
                )
                break
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log.exception("ws error")
        try:
            await websocket.send_text(json.dumps({"type": "error", "error": str(exc)}))
        except Exception:
            pass
