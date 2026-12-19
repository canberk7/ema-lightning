# OpenAI-compatible server

`ema-server` serves EMA over the OpenAI speech API (`POST /v1/audio/speech`), so
any client that speaks to OpenAI text to speech can use EMA by changing its base
URL: Open WebUI, Dograh, Pipecat, LiveKit Agents, Home Assistant and the OpenAI
SDKs.

## Install

```sh
python -m pip install "ema-lightning[server]"           # wav and pcm
python -m pip install "ema-lightning[server,codecs]"    # plus mp3, opus, aac and flac (PyAV)
```

On a machine without an NVIDIA GPU, install the CPU-only PyTorch build first, as
in the [README](../README.md#install).

## Run

```sh
ema-server                                  # http://127.0.0.1:8000
ema-server --host 0.0.0.0 --api-key secret  # reachable from other machines, with a key
```

At startup it loads the model (downloading the weights on first use), turns on
`lightning()` on a CUDA GPU, then speaks a few sentences to warm up. `/health`
answers as soon as the server listens; `/ready` and speech answer 503 until the
warmup is done.

The server runs one Uvicorn worker with one `EMA`: Playhead batches every
request on that model. To serve more, run more processes or containers, not more
workers.

## Docker

Two images are published to `ghcr.io/canberk7/ema-lightning-server` with every
GitHub release. Both hold the weights, so the server starts without a network
(`HF_HUB_OFFLINE=1`), listen on `0.0.0.0:8000`, run as a non-root user (uid 1000)
and report healthy once `/ready` answers.

| Tag | Image |
|---|---|
| `cpu`, `latest`, `<version>-cpu` | CPU only, linux/amd64 and linux/arm64 |
| `cuda`, `<version>-cuda` | NVIDIA GPU, linux/amd64, CUDA 12.9, with `lightning()` and `torch.compile` |

```sh
docker run -p 8000:8000 ghcr.io/canberk7/ema-lightning-server:cpu
docker run --gpus all -p 8000:8000 ghcr.io/canberk7/ema-lightning-server:cuda
```

The GPU image needs the NVIDIA Container Toolkit and a driver for CUDA 12 (525 or newer). On
the first start it compiles and records the graphs, which takes a few minutes;
`/ready` answers 503 until then.

Every setting in [Configuration](#configuration) is an environment variable, for
example `-e EMA_API_KEY=secret`. The batch size measured on the first start is
kept in `/home/ema/.cache/ema_lightning`; mount a volume there so that it is not
measured again on every start:

```sh
docker run -p 8000:8000 -v ema-cache:/home/ema/.cache/ema_lightning ghcr.io/canberk7/ema-lightning-server:cpu
```

### Docker Compose with Open WebUI

[`docker/compose.yaml`](../docker/compose.yaml) runs EMA with
[Open WebUI](https://github.com/open-webui/open-webui) set up to read answers
aloud with it:

```sh
docker compose -f docker/compose.yaml up -d
```

Open WebUI is then on http://localhost:3000. The file sets these Open WebUI
variables, which it reads only on its first start; later changes go through
Admin Panel > Settings > Audio.

| Variable | Value |
|---|---|
| `AUDIO_TTS_ENGINE` | `openai` |
| `AUDIO_TTS_OPENAI_API_BASE_URL` | `http://ema:8000/v1` |
| `AUDIO_TTS_OPENAI_API_KEY` | any text, or `EMA_API_KEY` if it is set |
| `AUDIO_TTS_MODEL` | `ema-lightning` |
| `AUDIO_TTS_VOICE` | `alloy` (EMA has one voice and accepts any name) |

For a GPU, switch the `ema` service to the `cuda` image and uncomment its
`deploy` section.

### Build

From the repository root:

```sh
docker build -f docker/cpu.Dockerfile -t ema-lightning-server:cpu .
docker build -f docker/cuda.Dockerfile -t ema-lightning-server:cuda .
```

The CUDA image takes PyTorch from the `TORCH_INDEX` build argument, by default
`https://download.pytorch.org/whl/cu129`.

## Configuration

Every setting is an environment variable and a flag of the same name:
`EMA_MAX_STREAMS` is `--max-streams`. Flags win.

| Variable | Default | Meaning |
|---|---|---|
| `EMA_HOST` | `127.0.0.1` | Address to listen on. Use `0.0.0.0` to accept other machines |
| `EMA_PORT` | `8000` | Port |
| `EMA_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `cuda:1`, ... |
| `EMA_LIGHTNING` | on with CUDA | The CUDA fast path, `lightning()` |
| `EMA_BATCH_SIZE` | measured | Batch size for `lightning()`; see `best_batch_size()` |
| `EMA_SAMPLE_RATE` | `24000` | Sample rate when a request does not ask for one: 48000, 24000, 16000 or 8000. `pcm` stays at 24000, OpenAI's rate, since it has no header |
| `EMA_MAX_INPUT_CHARS` | `4096` | Longest accepted `input` |
| `EMA_MAX_STREAMS` | 64 on CUDA, 8 on a CPU | Requests in progress at once, until the client has read the last byte; past it the server answers 429 |
| `EMA_API_KEY` | off | Require `Authorization: Bearer <key>` for speech |
| `EMA_CORS_ORIGINS` | off | Comma-separated origins allowed to call from a browser, or `*` |
| `EMA_WARMUP` | on | Speak a few sentences before reporting ready |
| `EMA_STRICT_FORMATS` | off | Answer 400 instead of WAV when a format needs PyAV and it is missing |
| `EMA_LOG_LEVEL` | `info` | `critical`, `error`, `warning`, `info` or `debug` |

Booleans take `1`/`0`, `true`/`false`, `yes`/`no` or `on`/`off`. Set
`HF_HUB_OFFLINE=1` to start without Hub requests once the weights are cached.
Request text is never logged; each request logs its length, format, time to
first audio, total time and seconds of audio.

## Endpoints

| Endpoint | Answer |
|---|---|
| `POST /v1/audio/speech` | The audio, streamed as it is made |
| `GET /v1/models` | The one model, `ema-lightning`, in OpenAI's list shape |
| `GET /v1/audio/models` | `{"models": [{"id": "ema-lightning"}]}` |
| `GET /v1/audio/voices` | `{"voices": [{"id": "ema", "name": "EMA (Türkçe)"}]}` |
| `GET /`, `GET /v1` | Name and version |
| `GET /health` | 200 while the process is up |
| `GET /ready` | 200 once the model is loaded and warm, 503 before |

Only speech needs the key; the other endpoints stay open, because some clients
list models and voices without one.

### `POST /v1/audio/speech`

| Field | Values |
|---|---|
| `input` | The text, required, at most `EMA_MAX_INPUT_CHARS` characters |
| `model` | Any string; there is one model |
| `voice` | Any string, or `{"id": ...}`; every name is EMA's one voice |
| `instructions` | Accepted and ignored |
| `response_format` | `mp3` (default), `opus`, `aac`, `flac`, `wav` or `pcm` |
| `speed` | 0.25 to 4, default 1 |
| `stream_format` | `audio` (default) or `sse` |
| `sample_rate` | Extension: 48000, 24000, 16000 or 8000; default 24000 for `pcm`, `EMA_SAMPLE_RATE` for the rest |
| `seed` | Extension: a non-negative integer for repeatable audio; default random |

| Format | Content-Type | Notes |
|---|---|---|
| `pcm` | `audio/pcm;rate=24000` | 16-bit signed little-endian mono, no header |
| `wav` | `audio/wav` | 44-byte header with sizes `0xFFFFFFFF`, since the length is not known while streaming |
| `mp3` | `audio/mpeg` | PyAV |
| `opus` | `audio/ogg` | Ogg Opus, PyAV |
| `aac` | `audio/aac` | ADTS, PyAV |
| `flac` | `audio/flac` | PyAV |

Without PyAV, `mp3`, `opus`, `aac` and `flac` come back as WAV with
`Content-Type: audio/wav`, and the server logs it once. Clients that read the
Content-Type (Open WebUI, LiveKit) play it as is. With `EMA_STRICT_FORMATS=on`
the request fails with 400 instead, and so does an SSE request, whose events
cannot say that the audio is WAV.

With `stream_format: "sse"` the body is `text/event-stream`: one
`data: {"type": "speech.audio.delta", "audio": "<base64>"}` event per chunk of
the encoded audio, then
`data: {"type": "speech.audio.done", "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}}`.

The first chunk is up to one second of audio, then up to four seconds at a time.
If the client hangs up, the rest of its work is dropped. A client that reads nothing
for 30 seconds is dropped the same way, so it cannot hold a stream slot.

### Errors

Errors have OpenAI's shape, `{"error": {"message", "type", "param", "code"}}`,
and come before any audio.

| Status | When |
|---|---|
| 400 | Invalid request: empty or too long `input`, `speed` out of range, unknown format or sample rate, broken JSON |
| 401 | `EMA_API_KEY` is set and the request has no key or a wrong one; checked before the body is read |
| 413 | The body is larger than `input` and `instructions` at their limits could make (112 KiB by default) |
| 429 | `EMA_MAX_STREAMS` requests are already in progress; `Retry-After: 1` |
| 503 | Still warming up |
| 500 | The model failed before any audio; the server log has the details |

A failure after the audio has started is logged, and the connection is closed
without completing the body, so the client sees an incomplete response rather
than audio that only looks finished. Over SSE, the `speech.audio.done` event is
missing instead.

## Clients

Clients that require an API key (the OpenAI SDKs, Pipecat, Dograh) accept any
non-empty value when `EMA_API_KEY` is off; `x` works.

### OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
with client.audio.speech.with_streaming_response.create(
        model="ema-lightning", voice="ema", input="Merhaba, size nasıl yardımcı olabilirim?",
        response_format="wav") as response:
    response.stream_to_file("merhaba.wav")
```

### Open WebUI

Admin Panel, Settings, Audio, Text-to-Speech: engine OpenAI, API base URL
`http://<host>:8000/v1`, API key `x` (or `EMA_API_KEY`), voice `ema`, model
`ema-lightning`. Open WebUI asks for mp3; install the `codecs` extra, or let the
WAV fallback play.

### Pipecat

```python
from pipecat.services.openai.tts import OpenAITTSService

tts = OpenAITTSService(base_url="http://127.0.0.1:8000/v1", api_key="x", voice="alloy")
```

Pipecat sends `pcm` and expects 24 kHz, which `pcm` always is unless a request asks otherwise. It only accepts
OpenAI's voice names; every one of them is EMA's voice.

### Dograh

In the TTS settings, choose OpenAI, set the base URL to
`http://<host>:8000/v1` and any API key. Dograh checks the key with
`GET /v1/models`, then uses Pipecat's OpenAI service.

### LiveKit Agents

```python
from livekit.plugins import openai

tts = openai.TTS(base_url="http://127.0.0.1:8000/v1", api_key="x", model="ema-lightning", voice="ema",
                 response_format="pcm")
```

LiveKit asks for SSE for any model other than `tts-1` and `tts-1-hd`; both work.
LiveKit plays raw `pcm` at 24 kHz, which is what the server sends.

### Home Assistant

Home Assistant's built-in OpenAI integration cannot change its URL. Install
[sfortis/openai_tts](https://github.com/sfortis/openai_tts) from HACS and set its
URL to `http://<host>:8000/v1/audio/speech`, any API key, model `ema-lightning`
and voice `ema`.

## Limits

- One voice and Turkish only. Every `voice` is the same voice; `instructions` is
  ignored.
- The listening address defaults to `127.0.0.1`. Before exposing the server, set
  `EMA_API_KEY` and put it behind a reverse proxy that terminates TLS; the key
  travels in a header.
