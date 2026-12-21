# API reference

```python
from ema_lightning import EMA, Speech, Word
```

## `EMA(device="auto")`

Loads the acoustic model and the decoder. The weights (`ema.pt`, `decoder.pt`)
are downloaded from `canberkkkkkk/ema-lightning` on Hugging Face on first use and
cached by `huggingface_hub`. `device="auto"` picks CUDA when it is available,
otherwise the CPU; any `torch.device` string works.

Reuse one `EMA` for the whole process.

## `EMA.lightning(batch_size=None)`

The fast path for NVIDIA GPUs. Returns the same `EMA`, so it chains:
`tts = EMA().lightning()`.

Call it once at startup. It takes seconds, and everything after is faster.
Without it, or on a CPU, everything works the same, just slower.

1. Turns on cuDNN benchmark mode (`torch.backends.cudnn.benchmark`), which times
   each convolution shape once and keeps the fastest method. The setting is
   process-wide and changes speed, not the audio beyond rounding.
2. Picks the batch size: `batch_size`, or `best_batch_size()` when it is `None`.
3. Compiles the model once with `torch.compile` for any batch size, then records
   CUDA graphs at batch sizes 1, 2, 4 and every multiple of 8 up to the batch
   size; at 32, 64, 128 and 256 letters; at 40, 80, 160 and 320 frames; and at
   the two decoder window sizes, 48 and 120 frames. Each batch is padded up to the
   nearest recorded size. If the compiler is unavailable, graphs are recorded
   without it and a warning says so.
4. Runs a fixed sentence through the plain and the fast path, at both window
   sizes, and compares them. If they disagree, the fast path stays off and a
   warning says so.
5. Logs (`logging`, INFO, logger `ema_lightning.api`) the number of graphs, the
   build time, the first audio of a stream, how long `say()` takes for a short
   sentence, and the batch size. Call `logging.basicConfig(level=logging.INFO)`
   to see it.

Without CUDA it warns and returns immediately; everything keeps working on the
plain path. Calling it twice is harmless.

## `EMA.best_batch_size()`

The smallest batch that reaches 90% of this device's best throughput. Measured
once per device (1 to 128 on CUDA, 1 to 8 on CPU) and cached in
`$XDG_CACHE_HOME/ema_lightning/batch_size_v2.json` (default `~/.cache`), or in
`%LOCALAPPDATA%\ema_lightning\batch_size_v2.json` on Windows. An unreadable or
unwritable cache only costs a new measurement. It is the
most sentences or windows that go into one batch, and `lightning()` records graphs
up to it.

## `EMA.say(text, speed=1.0, seed=None, sample_rate=48000, path=None)`

| Argument | Values |
|---|---|
| `text` | A string, or a list or tuple of strings |
| `path` | Optional `.wav` file for one text, or a folder for a list |

One text returns a `Speech` once all of its audio is ready. Use `say()` for files,
voiceovers, and batch jobs. See [Options](#options) for speed, seed, and sample rate.

Safe to call from many threads at once: every call shares the GPU through one
scheduler, which queues sentences first come, first served and runs them in
shared batches. See [many callers](scheduling.md).

### Batch synthesis

Give it a list and every text is made in shared batches of `best_batch_size()`,
one `Speech` per text, in order. With a seed, every text in a list uses that seed.
The texts join the queue in list order. With `path`, the list is written into
that folder as `0.wav`, `1.wav`, … (zero-padded for larger batches). Reuse your
`EMA` instance as `tts`:

```python
speeches = tts.say(["Günaydın.", "Siparişiniz yola çıktı.", "İyi günler dileriz."], path="clips")
```

## `EMA.stream(text, speed=1.0, seed=None, sample_rate=48000)`

Each chunk is a float32 NumPy array in [-1, 1], so it can go to a speaker, a phone
line or a WebSocket. Audio starts while the rest of the text is still being made.

The first chunk is one second of audio and is ready in about 4 ms on a GPU. The
rest follows four seconds at a time, far faster than it plays, so playback never
waits. These are maximum window sizes: up to one second for the first chunk and
up to four seconds for later chunks, with separate silence chunks for pauses.
Joined together, the chunks match `say()` to within rounding with the same seed
and other settings. See [Options](#options).

Safe to call from many threads at once; streams and `say()` calls share the same
queues.

`stream()` returns a `Stream`: iterate it for the chunks. The text is submitted
when the first chunk is asked for. `cancel()` stops it from any thread, for
example when a caller hangs up: the rest of that text's work is dropped, and a
thread waiting for the next chunk wakes and its loop ends. `cancel()` can be
called more than once. `close()` does the same, and so does leaving a
`with tts.stream(text) as chunks:` block.

```python
chunks = tts.stream(text)
# on another thread, when the caller hangs up:
chunks.cancel()
```

### Streaming many texts at once

`stream()` takes one text per call, so each stream's chunks belong to one text and
nothing gets mixed up. To stream many texts at the same time, call `stream()` once
per text, each from its own thread. All the calls share the same model, and
Playhead runs them together on the GPU. Reuse your `EMA` instance as `tts`:

```python
from concurrent.futures import ThreadPoolExecutor

texts = ["Merhaba, size nasıl yardımcı olabilirim?", "Siparişiniz yola çıktı.", "Randevunuz onaylandı, görüşmek üzere."]


def stream_one(text):
    chunks = []
    for chunk in tts.stream(text):
        chunks.append(chunk)                    # in a real app: send it to this caller right away
    return chunks


with ThreadPoolExecutor(max_workers=len(texts)) as pool:
    results = list(pool.map(stream_one, texts))  # one list of chunks per text, in the same order
```

In a server it's the same idea: one `EMA` per process, and one `stream()` call per
connection. This example needs FastAPI and an ASGI server such as Uvicorn. If the
caller hangs up, sending fails and leaving the `with` block drops the rest of the
text's work:

```python
from fastapi import FastAPI, WebSocket
from starlette.concurrency import iterate_in_threadpool

from ema_lightning import EMA

app = FastAPI()
tts = EMA().lightning()                         # one model for every connection


@app.websocket("/speak")
async def speak(ws: WebSocket):
    await ws.accept()
    text = await ws.receive_text()
    with tts.stream(text) as chunks:
        async for chunk in iterate_in_threadpool(chunks):
            await ws.send_bytes(chunk.tobytes())    # float32 PCM, 48 kHz, mono
    await ws.close()
```

If you don't need the audio while it's being made, `say()` with a list is simpler:
it returns every text's audio at once, in order.

## Options

`say()` and `stream()` take the same options; `path` is for `say()` only.

| Option | Values | Default |
|---|---|---|
| `speed` | A number from 0.25 to 4; 1.0 is the natural pace | 1.0 |
| `seed` | A non-negative integer, or `None` for a random one | Random; returned in `speech.seed` by `say()` |
| `sample_rate` | 48000, 24000, 16000 or 8000, as an integer (NumPy integers work; `48000.0` does not) | 48000 |

## `Speech`

A frozen dataclass. `audio` is read-only (copy it to change it) and is left out of
`==`: two `Speech` objects are equal when every other field is. Compare audio with
`np.array_equal(a.audio, b.audio)`.

| Field | Meaning |
|---|---|
| `audio` | float32 NumPy array, mono, in [-1, 1], read-only |
| `sample_rate` | Samples per second |
| `duration` | Seconds |
| `seed` | The seed that produced it; pass it back to reproduce the audio (to within floating-point rounding when other work shares the GPU) |
| `words` | A tuple of `Word` timings in spoken order; empty if there are no spoken words |

## `Word(text, start, end)`

A frozen dataclass, exported from `ema_lightning`, with `text` as spoken after normalization, and `start` and `end`
times in seconds from the start of the audio.

### Word timings

The timings come from the same frame plan the audio is made from, so they cost
nothing extra and land exactly on the audio. Use them for live captions, karaoke
highlighting, lip-sync, or to know where a voice agent was cut off.

```python
speech = tts.say("Merhaba, size nasıl yardımcı olabilirim?")
for w in speech.words:
    print(f"{w.start:5.2f}  {w.end:5.2f}  {w.text}")
#  0.00   0.60  merhaba,
#  0.60   0.84  size
#  0.84   1.12  nasıl
#  1.12   1.56  yardımcı
#  1.56   2.12  olabilirim?
```

`text` is the word as it was read aloud, after normalization: "5 kg" comes back as
"beş kilogram". Times are on a 40 ms grid (the model's 25 Hz frames), and the pause
between sentences falls between two words, never inside one.

## Errors

| Error | When |
|---|---|
| `ValueError` | `speed`, `seed` or `sample_rate` is out of range, raised before any work |
| `TypeError` | `say()` received something other than a string or a list or tuple of strings; `stream()` received something other than a string |

Text with nothing to read (for example, an empty or whitespace-only string)
returns an empty `Speech` from `say()` and an empty iterator from `stream()`.
