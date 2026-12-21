"""The OpenAI-compatible server on the tiny real EMA from conftest.py: no weights, no network."""
import asyncio
import base64
import io
import json
import sys
import threading
import time
import wave
from contextlib import asynccontextmanager

import numpy as np
import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from conftest import VOCAB, tiny_decoder, tiny_model  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from ema_lightning import EMA  # noqa: E402
from ema_lightning.frontend import Frontend  # noqa: E402
from ema_lightning.server import app as app_module  # noqa: E402
from ema_lightning.server import cli, create_app  # noqa: E402
from ema_lightning.server import encoders as encoders_module  # noqa: E402
from ema_lightning.server.config import ServerConfig  # noqa: E402

TEXT = "Merhaba, nasılsınız?"
LONG = "Bugün hava çok güzel, yarın da yağmur yağacakmış. " * 12
FAST = ServerConfig(warmup=False)


@pytest.fixture(scope="module")
def ema():
    return EMA._from_parts(tiny_model(True), tiny_decoder(), Frontend(VOCAB), "cpu")


@pytest.fixture(scope="module")
def client(ema):
    with TestClient(create_app(ema, FAST)) as c:
        yield c


def speak(client, **fields):
    return client.post("/v1/audio/speech", json={"model": "tts-1", "voice": "alloy", "input": TEXT, **fields})


def assert_error(response, status, param=None, kind=None):
    assert response.status_code == status, response.text
    error = response.json()["error"]
    assert set(error) == {"message", "type", "param", "code"}
    assert error["message"]
    if param is not None:
        assert error["param"] == param
    if kind is not None:
        assert error["type"] == kind
    return error


def sse_events(body):
    events = [json.loads(line[len("data: "):]) for line in body.decode().split("\n\n") if line.startswith("data: ")]
    assert events[-1] == {"type": "speech.audio.done",
                          "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}}
    assert all(e["type"] == "speech.audio.delta" for e in events[:-1])
    return b"".join(base64.b64decode(e["audio"]) for e in events[:-1])


@asynccontextmanager
async def served(app):
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c


class Held:
    """A stand-in for EMA whose streams wait for `release` before their only chunk."""

    def __init__(self):
        self.release = threading.Event()
        self.cancelled = threading.Event()

    def stream(self, text, speed=1.0, seed=None, sample_rate=24000):
        return HeldStream(self, sample_rate)


class HeldStream:
    def __init__(self, owner, rate):
        self.owner, self.rate, self.sent = owner, rate, False

    def __iter__(self):
        return self

    def __next__(self):
        self.owner.release.wait(10)
        if self.sent or self.owner.cancelled.is_set():
            raise StopIteration
        self.sent = True
        return np.zeros(self.rate // 10, np.float32)

    def cancel(self):
        self.owner.cancelled.set()
        self.owner.release.set()


class Spy:
    """The real EMA, recording every stream() call and every cancel()."""

    def __init__(self, tts):
        self.tts, self.calls, self.cancels = tts, [], []

    def stream(self, text, **kwargs):
        self.calls.append(kwargs)
        return SpyStream(self, self.tts.stream(text, **kwargs))


class SpyStream:
    def __init__(self, spy, stream):
        self.spy, self.stream = spy, stream

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.stream)

    def cancel(self):
        self.spy.cancels.append(self)
        self.stream.cancel()


# Formats


def test_pcm_is_raw_s16le_at_the_requested_rate(client):
    r = speak(client, response_format="pcm", seed=1)
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/pcm;rate=24000"
    assert len(r.content) > 0 and len(r.content) % 2 == 0
    r8 = speak(client, response_format="pcm", seed=1, sample_rate=8000)
    assert r8.headers["content-type"] == "audio/pcm;rate=8000"
    assert abs(len(r8.content) * 3 - len(r.content)) <= 64  # a third of the samples, give or take the filter


def test_wav_parses_and_holds_the_pcm(client):
    pcm = speak(client, response_format="pcm", seed=2).content
    r = speak(client, response_format="wav", seed=2)
    assert r.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(r.content)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 24000)
        assert w.readframes(len(pcm)) == pcm


@pytest.mark.parametrize("fmt,media_type", [("mp3", "audio/mpeg"), ("opus", "audio/ogg"), ("aac", "audio/aac"),
                                            ("flac", "audio/flac")])
def test_compressed_formats_decode(client, fmt, media_type):
    av = pytest.importorskip("av")
    pcm = speak(client, response_format="pcm", seed=3).content
    r = speak(client, response_format=fmt, seed=3)
    assert r.status_code == 200
    assert r.headers["content-type"] == media_type
    with av.open(io.BytesIO(r.content)) as container:
        frames = list(container.decode(audio=0))
    rate = frames[0].sample_rate
    samples = sum(f.samples for f in frames)
    expected = len(pcm) // 2 * rate // 24000
    if fmt == "flac":
        assert samples == expected
    else:  # encoder delay and padding add up to a few frames
        assert expected <= samples <= expected + 4096 * rate // 24000


def test_mp3_falls_back_to_wav_without_pyav(client, monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "av", None)  # import av raises ImportError
    monkeypatch.setattr(encoders_module, "_warned", set())
    r = speak(client)  # mp3 is the default
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"
    assert r.content[:4] == b"RIFF"
    speak(client)
    assert sum("sending WAV instead" in m for m in caplog.messages) == 1


def test_strict_formats_refuse_mp3_without_pyav(ema, monkeypatch):
    monkeypatch.setitem(sys.modules, "av", None)
    with TestClient(create_app(ema, ServerConfig(warmup=False, strict_formats=True))) as c:
        assert_error(speak(c), 400, "response_format", "invalid_request_error")


def test_sse_refuses_the_wav_fallback(client, monkeypatch):
    monkeypatch.setitem(sys.modules, "av", None)
    assert_error(speak(client, stream_format="sse"), 400, "response_format")
    assert speak(client, response_format="wav", stream_format="sse").status_code == 200


def test_sse_carries_the_same_audio(client):
    audio = speak(client, response_format="pcm", seed=4).content
    r = speak(client, response_format="pcm", seed=4, stream_format="sse")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert sse_events(r.content) == audio


def test_settings_reach_the_stream(ema):
    spy = Spy(ema)
    with TestClient(create_app(spy, FAST)) as c:
        assert speak(c, speed=1.5, seed=9, sample_rate=16000, response_format="pcm").status_code == 200
        assert speak(c, response_format="pcm").status_code == 200
    assert spy.calls == [dict(speed=1.5, seed=9, sample_rate=16000), dict(speed=1.0, seed=None, sample_rate=24000)]


def test_server_sample_rate_is_the_default_except_for_pcm(ema):
    with TestClient(create_app(ema, ServerConfig(warmup=False, sample_rate=16000))) as c:
        with wave.open(io.BytesIO(speak(c, response_format="wav").content)) as w:
            assert w.getframerate() == 16000
        # pcm has no header; OpenAI clients play it at 24 kHz whatever the server's setting
        assert speak(c, response_format="pcm").headers["content-type"] == "audio/pcm;rate=24000"
        assert speak(c, response_format="pcm", sample_rate=8000).headers["content-type"] == "audio/pcm;rate=8000"


def test_voice_and_model_are_free(client):
    for voice in ("alloy", "nova", "ema", {"id": "voice_123"}):
        assert speak(client, voice=voice, model="gpt-4o-mini-tts", instructions="neşeli",
                     response_format="pcm").status_code == 200
    r = client.post("/v1/audio/speech", json={"input": TEXT, "response_format": "pcm"})
    assert r.status_code == 200


# Listing and health


def test_listings_and_health(client):
    models = client.get("/v1/models").json()
    assert models["object"] == "list"
    assert models["data"][0]["id"] == "ema-lightning" and models["data"][0]["object"] == "model"
    assert isinstance(models["data"][0]["created"], int) and models["data"][0]["owned_by"] == "canberk7"
    assert client.get("/v1/audio/models").json() == {"models": [{"id": "ema-lightning"}]}
    assert client.get("/v1/audio/voices").json() == {"voices": [{"id": "ema", "name": "EMA (Türkçe)"}]}
    for path in ("/", "/v1", "/v1/"):
        r = client.get(path)
        assert r.status_code == 200 and r.json()["name"] == "ema-lightning" and r.json()["version"]
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200


def test_ready_waits_for_warmup():
    held = Held()
    with TestClient(create_app(held, ServerConfig(warmup=True))) as c:
        assert_error(c.get("/ready"), 503)
        assert assert_error(speak(c, response_format="pcm"), 503, kind="server_error")["code"] == "server_not_ready"
        assert c.get("/health").status_code == 200
        held.release.set()
        deadline = time.monotonic() + 10
        while c.get("/ready").status_code != 200:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert speak(c, response_format="pcm").status_code == 200


# Auth


def test_api_key_guards_only_speech(ema):
    with TestClient(create_app(ema, ServerConfig(warmup=False, api_key="secret"))) as c:
        assert assert_error(speak(c), 401)["code"] == "invalid_api_key"
        bad = c.post("/v1/audio/speech", json={"input": TEXT}, headers={"Authorization": "Bearer nope"})
        assert_error(bad, 401)
        # auth comes before validation
        assert_error(c.post("/v1/audio/speech", json={"input": ""}), 401)
        good = c.post("/v1/audio/speech", json={"input": TEXT, "response_format": "pcm"},
                      headers={"Authorization": "Bearer secret"})
        assert good.status_code == 200
        for path in ("/", "/v1", "/v1/models", "/v1/audio/models", "/v1/audio/voices", "/health", "/ready"):
            assert c.get(path).status_code == 200, path


def test_the_key_holds_when_mounted(ema):
    from starlette.applications import Starlette
    from starlette.routing import Mount

    server = create_app(ema, ServerConfig(warmup=False, api_key="secret"))
    outer = Starlette(routes=[Mount("/tts", app=server)], lifespan=lambda app: server.router.lifespan_context(server))
    with TestClient(outer) as c:
        assert_error(c.post("/tts/v1/audio/speech", json={"input": TEXT}), 401)
        good = c.post("/tts/v1/audio/speech", json={"input": TEXT, "response_format": "pcm"},
                      headers={"Authorization": "Bearer secret"})
        assert good.status_code == 200
    with TestClient(server, root_path="/tts") as c:
        assert_error(c.post("/v1/audio/speech", json={"input": TEXT}), 401)


def test_without_a_key_any_key_works(client):
    r = client.post("/v1/audio/speech", json={"input": TEXT, "response_format": "pcm"},
                    headers={"Authorization": "Bearer anything"})
    assert r.status_code == 200


# Errors


@pytest.mark.parametrize("fields,param", [
    ({"input": ""}, "input"),
    ({"input": " \n\t "}, "input"),
    ({"input": "a" * 101}, "input"),
    ({"input": 5}, "input"),
    ({"speed": 4.5}, "speed"),
    ({"speed": 0.1}, "speed"),
    ({"speed": "fast"}, "speed"),
    ({"response_format": "ogg"}, "response_format"),
    ({"stream_format": "chunks"}, "stream_format"),
    ({"sample_rate": 44100}, "sample_rate"),
    ({"seed": -1}, "seed"),
])
def test_bad_requests_are_400(ema, fields, param):
    with TestClient(create_app(ema, ServerConfig(warmup=False, max_input_chars=100))) as c:
        r = c.post("/v1/audio/speech", json={"model": "tts-1", "voice": "alloy", "input": TEXT, **fields})
        assert_error(r, 400, param, "invalid_request_error")


def test_missing_input_and_broken_json_are_400(client):
    assert_error(client.post("/v1/audio/speech", json={"voice": "alloy"}), 400, "input")
    broken = client.post("/v1/audio/speech", content=b"{", headers={"Content-Type": "application/json"})
    assert_error(broken, 400)
    assert_error(client.get("/nowhere"), 404)


def test_429_at_the_stream_limit():
    held = Held()
    app = create_app(held, ServerConfig(warmup=False, max_streams=1))

    async def run():
        async with served(app) as c:
            first = asyncio.create_task(c.post("/v1/audio/speech", json={"input": TEXT, "response_format": "pcm"}))
            while app.state.ema.streamer.active == 0:
                await asyncio.sleep(0.01)
            second = await c.post("/v1/audio/speech", json={"input": TEXT, "response_format": "pcm"})
            held.release.set()
            return second, await first

    second, first = asyncio.run(run())
    assert assert_error(second, 429, kind="rate_limit_error")["code"] == "rate_limit_exceeded"
    assert second.headers["retry-after"] == "1"
    assert first.status_code == 200 and len(first.content) == 2 * 2400


def test_a_failing_stream_is_a_logged_500(caplog):
    class Broken:
        def stream(self, text, **kwargs):
            return self

        def __iter__(self):
            return self

        def __next__(self):
            raise ValueError("internal shape mismatch")

        def cancel(self):
            pass

    app = create_app(Broken(), FAST)
    with TestClient(app) as c:
        error = assert_error(speak(c, response_format="pcm"), 500, kind="server_error")
        assert "shape" not in error["message"]
        deadline = time.monotonic() + 10
        while app.state.ema.streamer.active:  # the worker's end reaches the loop on its own schedule
            assert time.monotonic() < deadline
            time.sleep(0.01)
    assert any("before its first audio" in m for m in caplog.messages)


def test_a_slow_reader_keeps_its_slot():
    held = Held()
    held.release.set()  # the stream itself is done at once
    app = create_app(held, ServerConfig(warmup=False, max_streams=1))
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": "/v1/audio/speech", "raw_path": b"/v1/audio/speech",
             "query_string": b"", "root_path": "", "client": ("127.0.0.1", 1), "server": ("test", 80),
             "headers": [(b"host", b"test"), (b"content-type", b"application/json")]}
    request = json.dumps({"input": TEXT, "response_format": "pcm"}).encode()

    async def run():
        reading = asyncio.Event()
        unblock = asyncio.Event()

        sent = False

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": request, "more_body": False}
            await asyncio.Event().wait()  # the client never hangs up

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                reading.set()
                await unblock.wait()  # a client that does not read

        async with served(app) as c:
            slow = asyncio.create_task(app(scope, receive, send))
            await reading.wait()
            await asyncio.sleep(0.1)  # the stream's worker has finished by now
            refused = await c.post("/v1/audio/speech", json={"input": TEXT, "response_format": "pcm"})
            unblock.set()
            await slow
            assert app.state.ema.streamer.active == 0
            return refused

    assert_error(asyncio.run(run()), 429)


@pytest.mark.parametrize("spec", ["2.4", "2.3"])
def test_a_stalled_reader_is_dropped(monkeypatch, caplog, spec):
    monkeypatch.setattr(app_module, "STALL_SECONDS", 0.2)
    held = Held()
    held.release.set()
    app = create_app(held, ServerConfig(warmup=False, max_streams=1))
    request = json.dumps({"input": TEXT, "response_format": "pcm"}).encode()
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": spec}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": "/v1/audio/speech", "raw_path": b"/v1/audio/speech",
             "query_string": b"", "root_path": "", "client": ("127.0.0.1", 1), "server": ("test", 80),
             "headers": [(b"host", b"test"), (b"content-type", b"application/json")]}

    async def run():
        sent = False

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": request, "more_body": False}
            await asyncio.Event().wait()  # the client never hangs up

        async def send(message):
            if message["type"] == "http.response.body":
                await asyncio.Event().wait()  # and never reads

        async with app.router.lifespan_context(app):
            await asyncio.wait_for(app(scope, receive, send), 5)
            assert app.state.ema.streamer.active == 0

    asyncio.run(run())
    assert any("read nothing" in m for m in caplog.messages)


def test_closing_twice_keeps_the_slot_until_the_worker_ends():
    from ema_lightning.server.streaming import LiveSpeech

    released = []
    speech = LiveSpeech(HeldStream(Held(), 24000), asyncio.Queue(), lambda: released.append(1))
    speech.close()
    speech.close()
    assert released == []
    speech.let_go()  # the worker ends
    assert released == [1]


def asgi_post(body, headers=(), spec="2.4"):
    """A raw ASGI call of the speech endpoint: (scope, receive, sent messages, how many receives)."""
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": spec}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": "/v1/audio/speech", "raw_path": b"/v1/audio/speech",
             "query_string": b"", "root_path": "", "client": ("127.0.0.1", 1), "server": ("test", 80),
             "headers": [(b"host", b"test"), (b"content-type", b"application/json"), *headers]}
    parts = [body[i:i + 65536] for i in range(0, len(body), 65536)] or [b""]
    sent, received = [], []

    async def receive():
        if len(received) < len(parts):
            received.append(1)
            return {"type": "http.request", "body": parts[len(received) - 1], "more_body": len(received) < len(parts)}
        await asyncio.Event().wait()

    async def send(message):
        sent.append(message)

    return scope, receive, sent, received


def test_a_failure_after_the_first_audio_leaves_the_body_incomplete():
    class Breaks:
        def stream(self, text, **kwargs):
            return iter(self._chunks())

        def _chunks(self):
            yield np.zeros(2400, np.float32)
            raise RuntimeError("the decoder broke")

    app = create_app(Breaks(), FAST)
    scope, receive, sent, _ = asgi_post(json.dumps({"input": TEXT, "response_format": "pcm"}).encode())

    async def run():
        async with app.router.lifespan_context(app):
            with pytest.raises(Exception) as raised:  # older Starlette wraps it in an ExceptionGroup
                await app(scope, receive, lambda m: _record(sent, m))
            assert "decoder broke" in repr(raised.value)

    asyncio.run(run())
    bodies = [m for m in sent if m["type"] == "http.response.body"]
    assert bodies and bodies[0]["body"] and all(m.get("more_body") for m in bodies)  # no final chunk


async def _record(sent, message):
    sent.append(message)


def test_speech_bodies_are_bounded_before_they_are_read(ema):
    app = create_app(ema, ServerConfig(warmup=False, api_key="secret", max_input_chars=100))
    key = (b"authorization", b"Bearer secret")
    limit = 6 * (100 + 4096) + 65536
    huge = json.dumps({"input": "a" * (10 * limit)}).encode()

    async def call(body, headers):
        scope, receive, sent, received = asgi_post(body, headers)
        await app(scope, receive, lambda m: _record(sent, m))
        start = next(m for m in sent if m["type"] == "http.response.start")
        error = json.loads(b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body"))
        return start["status"], error["error"], len(received)

    async def run():
        async with app.router.lifespan_context(app):
            return [await call(huge, [(b"content-length", str(len(huge)).encode())]),  # no key
                    await call(huge, [key, (b"content-length", str(len(huge)).encode())]),
                    await call(huge, [key])]  # chunked: no length given

    (no_key, declared, chunked) = asyncio.run(run())
    assert no_key[:1] == (401,) and no_key[2] == 0  # refused before reading anything
    assert declared[0] == 413 and declared[1]["code"] == "request_too_large" and declared[2] == 0
    assert chunked[0] == 413 and chunked[2] <= limit // 65536 + 1  # stopped reading just past the limit


# Hanging up


@pytest.mark.parametrize("spec", ["2.4", "2.3"])
def test_hanging_up_cancels_the_stream(ema, spec):
    spy = Spy(ema)
    app = create_app(spy, FAST)
    request = json.dumps({"input": LONG, "response_format": "pcm"}).encode()
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": spec}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": "/v1/audio/speech", "raw_path": b"/v1/audio/speech",
             "query_string": b"", "root_path": "", "client": ("127.0.0.1", 1), "server": ("test", 80),
             "headers": [(b"host", b"test"), (b"content-type", b"application/json"),
                         (b"content-length", str(len(request)).encode())]}

    async def run():
        hung_up = asyncio.Event()
        messages = [{"type": "http.request", "body": request, "more_body": False}]

        async def receive():
            if messages:
                return messages.pop()
            await hung_up.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                hung_up.set()
                if spec == "2.4":
                    raise OSError("the client hung up")

        async with app.router.lifespan_context(app):
            try:
                await app(scope, receive, send)
            except Exception:
                pass
            assert len(spy.cancels) == 1
            deadline = time.monotonic() + 10
            while app.state.ema.streamer.active:  # the worker woke up and left
                assert time.monotonic() < deadline
                await asyncio.sleep(0.01)

    asyncio.run(run())


# Clients


def test_openai_sdk_streams_pcm_like_pipecat(ema):
    openai = pytest.importorskip("openai")
    app = create_app(ema, FAST)

    async def run():
        async with app.router.lifespan_context(app):
            http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app))
            client = openai.AsyncOpenAI(base_url="http://test/v1", api_key="x", http_client=http)
            async with client.audio.speech.with_streaming_response.create(
                    model="gpt-4o-mini-tts", voice="alloy", input=TEXT, response_format="pcm") as r:
                assert r.headers["content-type"] == "audio/pcm;rate=24000"
                audio = b"".join([chunk async for chunk in r.iter_bytes(1024)])
            models = await client.models.list()
            await http.aclose()
            return audio, [m.id for m in models.data]

    audio, models = asyncio.run(run())
    assert len(audio) > 0 and len(audio) % 2 == 0
    assert models == ["ema-lightning"]


# Command line and settings


def test_cli_explains_the_missing_extra(monkeypatch, capsys):
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    assert cli.main([]) == 1
    assert "ema-lightning[server]" in capsys.readouterr().err


def test_settings_from_env_and_flags():
    env = {"EMA_PORT": "9000", "EMA_WARMUP": "off", "EMA_CORS_ORIGINS": "http://a, http://b", "EMA_API_KEY": "",
           "EMA_MAX_STREAMS": "3"}
    config = ServerConfig.from_env(env, port=9100, host=None)
    assert (config.port, config.warmup, config.cors_origins, config.api_key) == (9100, False, ("http://a", "http://b"),
                                                                                 None)
    assert config.streams_for("cpu") == 3 and ServerConfig().streams_for("cuda") == 64
    with pytest.raises(ValueError, match="EMA_WARMUP"):
        ServerConfig.from_env({"EMA_WARMUP": "maybe"})
