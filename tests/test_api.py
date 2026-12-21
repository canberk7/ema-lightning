import threading
import time
import wave

import numpy as np
import pytest
from conftest import same_speech

from ema_lightning import Speech, Stream
from ema_lightning.scheduler import DONE

TEXT = "Bugün hava çok güzel. Yarın da yağmur yağacakmış, toplantı öğleden sonra başlayacak."
LONG = " ".join(["Bu cümle yaklaşık olarak dört saniye sürecek kadar uzun bir cümledir."] * 5)


def test_say_returns_speech(tts):
    s = tts.say(TEXT, seed=7)
    assert isinstance(s, Speech) and s.seed == 7 and s.sample_rate == 48000
    assert s.audio.dtype == np.float32 and s.audio.ndim == 1 and s.audio.size > 0
    assert s.duration == pytest.approx(s.audio.size / 48000)
    assert np.abs(s.audio).max() <= 1.0


@pytest.mark.parametrize("rate", [48000, 24000, 16000, 8000])
def test_every_sample_rate_gives_the_same_speech(tts, rate):
    full = tts.say(LONG, seed=3)
    s = tts.say(LONG, seed=3, sample_rate=rate)
    assert s.sample_rate == rate and s.audio.dtype == np.float32
    assert s.duration == pytest.approx(full.duration, abs=0.01)


@pytest.mark.parametrize("rate", [48000, 24000, 16000, 8000])
def test_stream_joined_matches_say(tts, rate):
    chunks = list(tts.stream(LONG, seed=3, sample_rate=rate))
    assert len(chunks) > 2 and all(c.dtype == np.float32 for c in chunks)
    same_speech(np.concatenate(chunks), tts.say(LONG, seed=3, sample_rate=rate).audio)


def test_first_chunk_of_a_stream_is_one_second(tts):
    first = next(iter(tts.stream(LONG, seed=0)))
    assert first.size == 25 * 1920


def _raw(request):
    chunks = []
    while (item := request.outbox.get(timeout=30)) is not DONE:
        chunks.append(item)
    return chunks


def test_say_decodes_four_second_windows_from_the_start(tts):
    request = tts._submit(LONG, 1.0, 0)
    chunks = _raw(request)
    assert chunks[0].numel() == min(request.pieces[0].frames, 100) * 1920


def test_only_a_streams_first_sentence_starts_with_one_second(tts):
    request = tts._submit(LONG, 1.0, 0, first=25)
    chunks = _raw(request)
    first, second = request.pieces[:2]
    assert chunks[0].numel() == min(first.frames, 25) * 1920
    after = len(first.spans) + (1 if first.pause else 0)  # the first sentence's windows, then its pause
    assert chunks[after].numel() == min(second.frames, 100) * 1920


def test_leaving_a_stream_early_drops_its_work(tts):
    chunks = tts.stream(" ".join([LONG] * 4), seed=0)
    assert next(chunks).size > 0
    chunks.close()
    deadline = time.time() + 10
    while (tts._playhead.sentences or tts._playhead.windows) and time.time() < deadline:
        time.sleep(0.05)
    assert not tts._playhead.sentences and not tts._playhead.windows
    assert tts.say(TEXT, seed=0).audio.size > 0


def _gate(tts):
    """Hold the loop inside the next think() until the returned event is set; `inside` is set once it waits there."""
    inside, release, think = threading.Event(), threading.Event(), tts._engine.think

    def held(pieces):
        inside.set()
        release.wait(30)
        return think(pieces)

    tts._engine.think = held
    return inside, release


def _idle(playhead):
    deadline = time.time() + 10
    while (playhead.sentences or playhead.windows) and time.time() < deadline:
        time.sleep(0.05)
    return not playhead.sentences and not playhead.windows


def test_cancel_from_another_thread_wakes_a_waiting_reader(tts):
    inside, release = _gate(tts)
    stream, got = tts.stream(LONG, seed=0), []
    reader = threading.Thread(target=lambda: got.extend(stream), daemon=True)
    reader.start()
    assert inside.wait(10)
    stream.cancel()
    reader.join(2)
    release.set()
    assert not reader.is_alive() and got == []
    assert _idle(tts._playhead)


def test_cancel_drops_only_that_streams_work(tts):
    text = " ".join([LONG] * 4)
    a, b = tts.stream(text, seed=0), tts.stream(LONG, seed=1)
    assert next(a).size > 0
    heard = [next(b)]
    a.cancel()
    heard += list(b)
    assert list(a) == [] and a._request.closed
    assert _idle(tts._playhead)
    same_speech(np.concatenate(heard), tts.say(LONG, seed=1).audio)


def test_cancel_before_the_first_chunk_submits_nothing(tts, monkeypatch):
    submitted = []
    monkeypatch.setattr(tts._playhead, "submit", lambda *a, **k: submitted.append(a))
    stream = tts.stream(TEXT, seed=0)
    stream.cancel()
    assert list(stream) == [] and submitted == []


def test_a_failed_start_ends_the_stream(tts, monkeypatch):
    submitted = []

    def fail(*a, **k):
        submitted.append(a)
        raise RuntimeError("no queue")

    monkeypatch.setattr(tts._playhead, "submit", fail)
    stream = tts.stream(TEXT, seed=0)
    with pytest.raises(RuntimeError):
        next(stream)
    assert list(stream) == [] and len(submitted) == 1


def test_an_interrupt_while_waiting_ends_the_stream_and_drops_its_work(tts):
    stream = tts.stream(" ".join([LONG] * 4), seed=0)
    assert next(stream).size > 0
    request = stream._request

    class Interrupted:
        """The outbox, but the next get() is Ctrl+C."""

        def __init__(self, outbox):
            self.outbox, self.put, self.interrupted = outbox, outbox.put, False

        def get(self):
            if not self.interrupted:
                self.interrupted = True
                raise KeyboardInterrupt
            return self.outbox.get()

    request.outbox = Interrupted(request.outbox)
    with pytest.raises(KeyboardInterrupt):
        next(stream)
    assert request.closed and list(stream) == []
    assert _idle(tts._playhead)


def test_cancel_and_close_are_idempotent_and_with_closes(tts):
    stream = tts.stream(LONG, seed=0)
    assert next(stream).size > 0
    stream.cancel()
    stream.cancel()
    stream.close()
    with pytest.raises(StopIteration):
        next(stream)
    with tts.stream(" ".join([LONG] * 4), seed=0) as stream:
        assert isinstance(stream, Stream) and next(stream).size > 0
    assert list(stream) == []
    assert _idle(tts._playhead)


def test_seed_decides_the_audio(tts):
    a, b, c = tts.say(TEXT, seed=1), tts.say(TEXT, seed=1), tts.say(TEXT, seed=2)
    assert np.array_equal(a.audio, b.audio)
    assert not np.array_equal(a.audio, c.audio)
    assert isinstance(tts.say(TEXT).seed, int)


def test_list_matches_saying_each_text(tts):
    texts = [TEXT, "Evet.", LONG, "", "Kısa bir cümle daha."]
    many = tts.say(texts, seed=5, sample_rate=16000)
    assert [s.seed for s in many] == [5] * len(texts)
    for text, s in zip(texts, many, strict=True):
        one = tts.say(text, seed=5, sample_rate=16000)
        same_speech(s.audio, one.audio)
    assert tts.say([]) == []


def test_unspeakable_text_is_silent_not_an_error(tts):
    for text in ["", "   ", "...", "?!", "\x00\x01"]:
        assert tts.say(text).audio.size == 0
        assert list(tts.stream(text)) == []
    assert [s.audio.size for s in tts.say(["", "..."])] == [0, 0]


def test_symbols_are_read_by_name(tts):
    import normalizer_tr

    if not hasattr(normalizer_tr, "NORMALIZER_ID"):
        pytest.skip("normalizer-tr not installed")
    assert tts.say("🙂").audio.size > 0  # fallback reads it as "gülümseyen yüz"


@pytest.mark.parametrize("kwargs", [dict(speed=0), dict(speed=5), dict(speed="fast"), dict(speed=True),
                                    dict(seed=-1), dict(seed=1.5), dict(sample_rate=44100)])
def test_bad_settings_raise_before_any_work(tts, kwargs):
    with pytest.raises(ValueError):
        tts.say(TEXT, **kwargs)
    with pytest.raises(ValueError):
        tts.say([TEXT], **kwargs)
    with pytest.raises(ValueError):
        tts.stream(TEXT, **kwargs)


def test_wrong_text_types_raise(tts):
    with pytest.raises(TypeError):
        tts.stream([TEXT])
    with pytest.raises(TypeError):
        tts.say(123)
    with pytest.raises(TypeError):
        tts.say([TEXT, 5])


def test_path_writes_wav_files(tts, tmp_path):
    s = tts.say(TEXT, seed=0, sample_rate=24000, path=tmp_path / "one.wav")
    with wave.open(str(tmp_path / "one.wav")) as f:
        assert f.getframerate() == 24000 and f.getnframes() == s.audio.size
    tts.say([TEXT] * 11, seed=0, path=tmp_path / "many")
    assert sorted(p.name for p in (tmp_path / "many").iterdir()) == [f"{i:02d}.wav" for i in range(11)]


def test_sentence_cuts_leave_a_pause(tts):
    request = tts._submit(LONG, 1.0, 0)
    chunks = []
    while (item := request.outbox.get()) is not DONE:
        chunks.append(item)
    assert any(c.numel() == 12000 and not c.any() for c in chunks)


def test_lightning_without_a_gpu_warns_and_keeps_working(tts):
    with pytest.warns(UserWarning):
        assert tts.lightning() is tts
    assert tts.say(TEXT).audio.size > 0


def test_best_batch_size_is_measured_once(tts, monkeypatch):
    size = tts.best_batch_size()
    assert size in (1, 2, 4, 8)
    tts._batch_size = None
    monkeypatch.setattr(type(tts), "_throughput", lambda *_: (_ for _ in ()).throw(AssertionError("measured twice")))
    assert tts.best_batch_size() == size


@pytest.mark.parametrize("damage", ["corrupt", "unwritable"])
def test_a_broken_batch_size_cache_never_fails_say(tts, monkeypatch, tmp_path, damage):
    import ema_lightning.api as api

    cache = tmp_path / "cache" / "batch.json"
    if damage == "corrupt":
        cache.parent.mkdir()
        cache.write_text("{not json")
    else:
        (tmp_path / "cache").write_text("a file where the directory should be")
    monkeypatch.setattr(api, "CACHE", cache)
    tts._batch_size = None
    assert tts.say(TEXT, seed=0).audio.size > 0
    assert tts._batch_size in (1, 2, 4, 8)


def test_batch_size_cache_is_replaced_atomically(tts, monkeypatch, tmp_path):
    import json

    import ema_lightning.api as api

    monkeypatch.setattr(api, "CACHE", tmp_path / "x" / "batch.json")
    tts._batch_size = None
    size = tts.best_batch_size()
    assert list(json.loads(api.CACHE.read_text()).values()) == [size]
    assert [p.name for p in api.CACHE.parent.iterdir()] == ["batch.json"]

    def boom(*_):
        raise OSError("disk full")

    before = api.CACHE.read_text()
    monkeypatch.setattr(api.os, "replace", boom)
    api._write_cache({"other": 3})
    assert api.CACHE.read_text() == before and [p.name for p in api.CACHE.parent.iterdir()] == ["batch.json"]


def test_batch_size_falls_back_to_one_when_nothing_fits(tts, monkeypatch, tmp_path):
    import torch

    import ema_lightning.api as api

    def oom(*_):
        raise torch.cuda.OutOfMemoryError("no room")

    monkeypatch.setattr(api, "CACHE", tmp_path / "batch.json")
    monkeypatch.setattr(type(tts), "_throughput", oom)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    tts._batch_size = None
    assert tts.best_batch_size() == 1
    assert not api.CACHE.exists()  # a transient out-of-memory is not pinned on disk


def test_a_failed_cleanup_of_the_temp_file_is_not_an_error(monkeypatch, tmp_path):
    from pathlib import Path

    import ema_lightning.api as api

    def boom(*_, **__):
        raise OSError("nope")

    monkeypatch.setattr(api, "CACHE", tmp_path / "batch.json")
    monkeypatch.setattr(api.os, "replace", boom)
    monkeypatch.setattr(Path, "unlink", boom)
    api._write_cache({"k": 1})


def test_cache_dir_on_windows_uses_localappdata(monkeypatch, tmp_path):
    import ema_lightning.api as api

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert api._cache_root(windows=True) == tmp_path
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert api._cache_root(windows=False) == tmp_path / "xdg"


def test_a_failing_list_cancels_every_submitted_request(tts, monkeypatch):
    submitted = []
    real = tts._submit

    def submit(text, speed, seed, first=None):
        if len(submitted) == 2:
            raise RuntimeError("submit failed")
        submitted.append(real(text, speed, seed))
        return submitted[-1]

    monkeypatch.setattr(tts, "_submit", submit)
    with pytest.raises(RuntimeError, match="submit failed"):
        tts.say([TEXT, TEXT, TEXT])
    assert all(r.closed for r in submitted)


def test_speeches_compare_and_hold_read_only_audio(tts):
    a, b = tts.say(TEXT, seed=1), tts.say(TEXT, seed=1)
    assert a == b and a != tts.say(TEXT, seed=2)
    with pytest.raises(ValueError, match="read-only"):
        a.audio[0] = 1.0


def test_numpy_integer_sample_rates_are_accepted(tts):
    s = tts.say(TEXT, seed=0, sample_rate=np.int64(16000))
    assert s.sample_rate == 16000 and type(s.sample_rate) is int


@pytest.mark.parametrize("rate", [48000.0, 24000.5, True, "48000"])
def test_sample_rate_must_be_an_int(tts, rate):
    with pytest.raises(ValueError, match="sample_rate"):
        tts.say(TEXT, sample_rate=rate)


def test_loading_requests_config_json_and_survives_without_it(monkeypatch):
    from conftest import tiny_decoder, tiny_model

    import ema_lightning.api as api

    requested = []

    def fake_download(repo, name):
        requested.append(name)
        if name == "config.json":
            raise FileNotFoundError("not on the Hub")
        return name

    monkeypatch.setattr(api, "hf_hub_download", fake_download)
    monkeypatch.setattr(api, "load_acoustic", lambda path, device: tiny_model(False))
    monkeypatch.setattr(api, "load_decoder", lambda path, device: tiny_decoder())
    tts = api.EMA(device="cpu")
    assert requested == ["config.json", "ema.pt", "decoder.pt"]
    assert tts.say("Merhaba.", seed=0).audio.size > 0


def test_words_cover_every_spoken_word_in_order(tts):
    s = tts.say(TEXT, seed=0)
    assert [w.text for w in s.words] == tts._frontend(TEXT).split()
    assert s.words[0].start == 0.0
    for a, b in zip(s.words, s.words[1:], strict=False):
        assert a.start < a.end <= b.start
    assert s.words[-1].end == pytest.approx(s.duration, abs=1e-3)


def test_words_skip_the_pause_between_pieces(tts):
    s = tts.say(LONG, seed=0)
    assert [w.text for w in s.words] == tts._frontend(LONG).split()
    gaps = [b.start - a.end for a, b in zip(s.words, s.words[1:], strict=False)]
    assert max(gaps) == pytest.approx(0.25, abs=1e-3)
    assert s.words[-1].end == pytest.approx(s.duration, abs=1e-3)


@pytest.mark.parametrize("rate", [48000, 16000])
def test_words_do_not_depend_on_sample_rate(tts, rate):
    assert tts.say(TEXT, seed=1, sample_rate=rate).words == tts.say(TEXT, seed=1).words


def test_list_gives_each_speech_its_own_words(tts):
    many = tts.say([TEXT, LONG], seed=2)
    assert many[0].words == tts.say(TEXT, seed=2).words
    assert many[1].words[0].start == 0.0
