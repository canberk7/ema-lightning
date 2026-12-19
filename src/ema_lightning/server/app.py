"""The OpenAI-compatible HTTP surface over one EMA."""
import asyncio
import base64
import json
import logging
import secrets
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException

from .. import __version__
from .config import ServerConfig
from .encoders import FormatUnavailable, encoder_for
from .protocol import (
    OpenAIError,
    SpeechRequest,
    busy,
    from_validation,
    invalid,
    not_ready,
    too_large,
    unauthorized,
)
from .streaming import Busy, SpeechStreamer, StreamFailed

log = logging.getLogger("ema_lightning.server")

MODEL = "ema-lightning"
PCM_RATE = 24000  # OpenAI's pcm; clients play it at this rate without reading Content-Type
VOICE = {"id": "ema", "name": "EMA (Türkçe)"}
WARMUP = (
    "Merhaba.",
    "Bugün hava çok güzel, yarın da yağmur yağacakmış.",
    "Siparişiniz yola çıktı; tahmini teslimat tarihi 21 Aralık, saat 14.30 ile 18.00 arası. "
    "Herhangi bir sorunuz olursa bize yazabilirsiniz, iyi günler dileriz.",
)
DONE_EVENT = {"type": "speech.audio.done", "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}}
STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
STALL_SECONDS = 30  # a client that reads nothing for this long is dropped, freeing its stream slot
SPEECH = "/v1/audio/speech"


class _State:
    def __init__(self, tts, config):
        self.tts, self.config = tts, config
        self.streamer = None
        self.ready = False
        self.created = int(time.time())


class _SpeechResponse(StreamingResponse):
    """A streaming response that closes its stream however it ends: done, failed or hung up."""

    def __init__(self, content, speech, on_close, **kwargs):
        super().__init__(content, **kwargs)
        self.speech, self.on_close = speech, on_close

    async def __call__(self, scope, receive, send):
        stalled = False

        async def send_or_drop(message):
            nonlocal stalled
            try:
                await asyncio.wait_for(send(message), STALL_SECONDS)
            except TimeoutError:
                stalled = True
                raise OSError("the client stopped reading") from None

        try:
            await super().__call__(scope, receive, send_or_drop)
        except Exception:
            if not stalled:
                raise
            log.warning("dropped a client that read nothing for %d s", STALL_SECONDS)
        finally:
            self.speech.close()
            self.on_close()


class _SpeechGuard:
    """Checks a speech request before FastAPI reads its body: the key first, then the body's size."""

    def __init__(self, app, api_key, max_body):
        self.app, self.api_key, self.max_body = app, api_key, max_body

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or _route_path(scope) != SPEECH:
            return await self.app(scope, receive, send)
        scope["ema_guarded"] = True
        headers = dict(scope["headers"])
        if self.api_key is not None and not _key_matches(headers.get(b"authorization", b""), self.api_key):
            return await _reply(unauthorized(), scope, receive, send)
        length = headers.get(b"content-length", b"")
        if length.isdigit() and int(length) > self.max_body:
            return await _reply(too_large(self.max_body), scope, receive, send)
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body += message.get("body", b"")
            if len(body) > self.max_body:
                return await _reply(too_large(self.max_body), scope, receive, send)
            if not message.get("more_body"):
                break
        read = False

        async def replay():
            nonlocal read
            if read:
                return await receive()  # what comes after the body: a hang-up
            read = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)


def _route_path(scope):
    """The path the app routes on: without the root path it is mounted under, if the server included it."""
    path, root = scope["path"], scope.get("root_path", "")
    return path[len(root):] if root and path.startswith(root) else path


def _key_matches(header, key):
    scheme, _, given = header.decode("latin-1").partition(" ")
    return scheme.lower() == "bearer" and secrets.compare_digest(given.strip().encode(), key.encode())


async def _reply(error, scope, receive, send):
    await JSONResponse(error.body(), status_code=error.status)(scope, receive, send)


def max_body(config):
    """The largest speech body accepted: input and instructions at their limits, every character escaped."""
    return 6 * (config.max_input_chars + 4096) + 65536


def create_app(tts=None, config=None):
    """The server's FastAPI app. Without `tts` it loads `EMA(config.device)` at startup."""
    config = config or ServerConfig()
    state = _State(tts, config)

    @asynccontextmanager
    async def lifespan(app):
        if state.tts is None:
            state.tts = await asyncio.to_thread(_load, config)
        device = getattr(getattr(state.tts, "device", None), "type", "cpu")
        state.streamer = SpeechStreamer(state.tts, config.streams_for(device))
        warmup = asyncio.create_task(_warm(state)) if config.warmup else None
        if warmup is None:
            state.ready = True
        try:
            yield
        finally:
            if warmup is not None:
                warmup.cancel()
            state.streamer.shutdown()

    app = FastAPI(title="EMA Lightning", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.ema = state
    app.add_middleware(_SpeechGuard, api_key=config.api_key, max_body=max_body(config))
    if config.cors_origins:  # added last, so it wraps the guard and its 401s get CORS headers too
        from fastapi.middleware.cors import CORSMiddleware

        app.add_middleware(CORSMiddleware, allow_origins=list(config.cors_origins), allow_methods=["*"],
                           allow_headers=["*"])

    @app.exception_handler(OpenAIError)
    async def openai_error(request, error):
        headers = {"Retry-After": "1"} if error.status == 429 else None
        return JSONResponse(error.body(), status_code=error.status, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, error):
        error = from_validation(error.errors())
        return JSONResponse(error.body(), status_code=error.status)

    @app.exception_handler(HTTPException)
    async def http_error(request, error):
        kind = "invalid_request_error" if error.status_code < 500 else "server_error"
        body = OpenAIError(error.status_code, str(error.detail), kind).body()
        return JSONResponse(body, status_code=error.status_code, headers=getattr(error, "headers", None))

    def info():
        return {"name": MODEL, "version": __version__}

    for path in ("/", "/v1", "/v1/"):
        app.add_api_route(path, info, methods=["GET"], include_in_schema=path == "/")

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": MODEL, "object": "model", "created": state.created,
                                            "owned_by": "canberk7"}]}

    @app.get("/v1/audio/models")
    def audio_models():
        return {"models": [{"id": MODEL}]}

    @app.get("/v1/audio/voices")
    def audio_voices():
        return {"voices": [VOICE]}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        if not state.ready:
            return JSONResponse(not_ready().body(), status_code=503)
        return {"status": "ready"}

    @app.post(SPEECH)
    async def speech(body: SpeechRequest, request: Request):
        # The guard checks the key before the body is read; if a path mismatch ever let a request past it,
        # check here too, so the key cannot be skipped.
        if (config.api_key is not None and not request.scope.get("ema_guarded")
                and not _key_matches(request.headers.get("authorization", "").encode("latin-1"), config.api_key)):
            raise unauthorized()
        if not state.ready:
            raise not_ready()
        text = body.input
        if not text.strip():
            raise invalid("input must not be empty", "input")
        if len(text) > config.max_input_chars:
            raise invalid(f"input must be at most {config.max_input_chars} characters", "input", "string_too_long")
        if state.streamer.full:  # before building an encoder for a request that cannot run
            raise busy(state.streamer.limit)
        sse = body.stream_format == "sse"
        rate = body.sample_rate or (PCM_RATE if body.response_format == "pcm" else config.sample_rate)
        try:
            # SSE events carry no Content-Type, so a WAV fallback would go unnoticed there
            encoder = encoder_for(body.response_format, rate, config.strict_formats or sse)
        except FormatUnavailable as error:
            raise invalid(str(error), "response_format", "unsupported_format") from None
        try:
            live = await state.streamer.open(text, encoder, speed=body.speed, seed=body.seed, sample_rate=rate)
        except Busy:
            encoder.finish()
            raise busy(state.streamer.limit) from None
        except (ValueError, TypeError) as error:  # settings EMA refused before any work
            encoder.finish()
            raise invalid(str(error)) from None
        except StreamFailed:
            log.exception("speech failed before its first audio")
            raise OpenAIError(500, "speech failed before any audio; see the server log", "server_error") from None

        def done():
            first = (live.first_at - live.started) * 1000
            total = ((live.done_at or time.perf_counter()) - live.started) * 1000
            log.info("speech chars=%d format=%s rate=%d first=%.0fms total=%.0fms audio=%.2fs%s", len(text),
                     encoder.format, rate, first, total, live.samples / rate,
                     " (hung up)" if live.cancelled else "")

        content = _sse(live) if sse else _audio(live)
        media_type = "text/event-stream" if sse else encoder.media_type
        return _SpeechResponse(content, live, done, media_type=media_type, headers=STREAM_HEADERS)

    return app


async def _audio(live):
    # A failure here propagates, so the server closes the connection without the final chunk and the client
    # sees an incomplete body instead of audio that merely looks finished.
    async for data in live.chunks():
        yield data


async def _sse(live):
    try:
        async for data in live.chunks():
            event = {"type": "speech.audio.delta", "audio": base64.b64encode(data).decode()}
            yield f"data: {json.dumps(event)}\n\n".encode()
    except Exception:
        log.exception("speech failed after its first audio; the response ends early")
        return
    yield f"data: {json.dumps(DONE_EVENT)}\n\n".encode()


def _load(config):
    from .. import EMA

    log.info("loading EMA on %s", config.device)
    tts = EMA(config.device)
    lightning = config.lightning if config.lightning is not None else tts.device.type == "cuda"
    if lightning:
        tts.lightning(config.batch_size)
    return tts


async def _warm(state):
    """Speak a few sentences of different lengths before reporting ready, so the first callers wait less."""
    start = time.perf_counter()
    try:
        await asyncio.to_thread(_speak, state.tts, WARMUP, state.config.sample_rate)
    except Exception:
        log.exception("warmup failed; serving anyway")
    state.ready = True
    log.info("ready after %.1f s of warmup", time.perf_counter() - start)


def _speak(tts, texts, sample_rate):
    for text in texts:
        for _ in tts.stream(text, sample_rate=sample_rate):
            pass
