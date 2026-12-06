# ASR Manglish

Live + upload demo for Tiny Malaysian STT via sherpa-onnx:

- [Transducer](https://huggingface.co/Scicom-intl/Tiny-Malaysian-STT-Transducer) (more accurate)
- [CTC](https://huggingface.co/Scicom-intl/Tiny-Malaysian-STT-CTC) (faster / smaller)

- **Live:** WebSocket streaming (`streaming/320ms`) for either model
- **Upload:** offline v6 for either model
- **Stats:** collapsible decode timing / RTF panel
- **URL:** https://asr-manglish.suarify.my

## Run

```bash
docker compose up -d --build
curl http://127.0.0.1:8004/ready
```

Models download into the `asr-manglish-models` volume on first boot.

## Deploy (monarko)

```bash
cd /github/asr-manglish
git pull
docker compose up -d --build
```

Caddy site: `asr-manglish.suarify.my` → `127.0.0.1:8004` (see `deploy/caddy/`).

## Endpoints

| Path | Role |
|------|------|
| `GET /` | Demo UI (mic + upload + waveform) |
| `GET /ready` | Model ready |
| `POST /v1/transcribe` | Multipart audio → `{ text, duration_sec }` |
| `WS /ws` | float32 PCM @ 16 kHz → partial/final JSON |
