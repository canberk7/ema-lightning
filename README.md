# ⚡ EMA Lightning

**Tiny, fast and accurate Turkish text to speech.** 8.6M parameters, about 34 MB,
Apache-2.0. It runs on your own GPU or CPU, offline: no text or audio leaves the
machine.

[![CI](https://img.shields.io/github/actions/workflow/status/canberk7/ema-lightning/ci.yml?branch=main&label=CI)](https://github.com/canberk7/ema-lightning/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/ema-lightning)](https://pypi.org/project/ema-lightning/)
[![PyPI downloads](https://static.pepy.tech/badge/ema-lightning)](https://pepy.tech/projects/ema-lightning)
[![Hugging Face model](https://img.shields.io/badge/Hugging%20Face-model-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/canberkkkkkk/ema-lightning)
[![Hugging Face total downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fcanberkkkkkk%2Fema-lightning%3Fexpand%255B%255D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20downloads%20%28total%29)](https://huggingface.co/canberkkkkkk/ema-lightning)
[![License](https://img.shields.io/github/license/canberk7/ema-lightning)](https://github.com/canberk7/ema-lightning/blob/main/LICENSE)

## Install

```sh
python -m pip install ema-lightning
```

CPython 3.11 to 3.13 with PyTorch 2.1 or newer. The first run downloads the weights
(about 34 MB) from [Hugging Face](https://huggingface.co/canberkkkkkk/ema-lightning);
once cached, set `HF_HUB_OFFLINE=1` before starting Python to run without Hub requests.

On Linux the default PyTorch build includes CUDA, which pulls in about 1.5 GB of
NVIDIA packages. On a machine without an NVIDIA GPU, use a fresh environment
and install the CPU-only build instead:

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install ema-lightning
```

For other platforms or GPU builds, use the
[PyTorch install selector](https://pytorch.org/get-started/locally/).

Thanks to [@keyiflerolsun](https://github.com/keyiflerolsun) for spotting the 1.5 GB
of unneeded NVIDIA packages on CPU machines
([#4](https://github.com/canberk7/ema-lightning/pull/4)).

## Quickstart: save a WAV

```python
from ema_lightning import EMA

tts = EMA()                                     # loads the model, on the GPU if there is one
speech = tts.say("Merhaba, size nasıl yardımcı olabilirim?", path="merhaba.wav")
print(speech.duration, speech.sample_rate)      # seconds of audio, 48000
```

`say()` returns a `Speech`: the `audio` (a float32 NumPy array, mono, between -1
and 1), its `sample_rate`, its `duration` in seconds, and the `seed` that made it.
With `path`, it also writes a WAV file. Pass the same `seed` again to get the same
audio.

## Highlights

- **The most accurate on Freya-TR-Eval:** 0.92% word error rate, the lowest of every
  system measured, including ElevenLabs v4, Gemini 3.8 and the 2.38B-parameter
  Trendyol-TTS.
- **Fast:** the first audio is ready in about 4 ms. One request runs 440× faster
  than real time, and batched work 1,316× (RTX 4090).
- **Cheap:** about $0.0085 per million characters on a rented RTX 4090.
- **Takes Turkish as people write it:** numbers, dates, times, money, units,
  abbreviations and symbols are read aloud.
- **Streams:** audio starts while the rest of the text is still being made.
- **One model serves many callers:** call it from as many threads as you like.
  Its built-in scheduler, Playhead, runs everyone's work together on the GPU. No
  server or queue system to run.

| System | Size | Word error rate | Speed, RTX 4090 |
|---|---|---|---|
| **EMA Lightning** | **8.6M** | **0.92%** | **440× real time** |
| Trendyol-TTS | 2.38B | 0.98% | 2.8× |
| Gemini 3.8 Flash-Lite | cloud | 1.31% | — |
| ElevenLabs v4 | cloud | 1.43% | — |
| Anka TTS † | 336M | 1.73% | 6.3× |
| XTTS-v2 † | 470M | 3.34% | 7.1× |
| FreyaTTS † | 183M | 12.02% | 8.4× |

Freya-TR-Eval, all 495 sentences, speed 1.0. † Reported on the Anka TTS model card.
The full table and how it was measured are on the
[model card](https://huggingface.co/canberkkkkkk/ema-lightning).

## Use

Make one `EMA` and keep it for the whole program. There are two ways to get
speech out of it:

| | `say()` | `stream()` |
|---|---|---|
| Gives you | the whole audio, once it's ready | the audio piece by piece, as it's made |
| Takes | one text, or a list of texts | one text per call |
| Use it for | files, voiceovers, batch jobs | playing as you go: speakers, phone calls, live apps |

### `say()`: a whole text, back when it's ready

Give it a list and every text is made in shared batches, one `Speech` per text, in
order. With `path`, the list is written into that folder as `0.wav`, `1.wav`, …:

```python
speeches = tts.say(["Günaydın.", "Siparişiniz yola çıktı.", "İyi günler dileriz."], path="clips")
```

### Word timings: when each word is heard

Every `Speech` from `say()` carries `words`: each spoken word with its `start` and
`end` in seconds. They come from the same frame plan the audio is made from, so
they cost nothing extra and land exactly on the audio. Use them for live captions,
karaoke highlighting, lip-sync, or to know where a voice agent was cut off.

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

### `stream()`: hear it while it's being made

For speaker playback, install the optional `sounddevice` package with
`python -m pip install sounddevice` and reuse `tts` from the quickstart.

```python
import sounddevice as sd

with sd.OutputStream(samplerate=48000, channels=1, dtype="float32") as speaker:
    for chunk in tts.stream("Merhaba! Bu ses siz dinlerken üretiliyor. İlk kelimeyi duyduğunuzda, "
                            "cümlenin geri kalanı çoktan hazır."):
        speaker.write(chunk)
```

The first chunk is one second of audio and is ready in about 4 ms on a GPU. The
rest follows four seconds at a time, far faster than it plays, so playback never
waits. These are maximum window sizes: up to one second for the first chunk and
up to four seconds for later chunks, with separate silence chunks for pauses.
Each chunk is a float32 NumPy array, so it can go to a speaker, a phone line or a
WebSocket. Close the iterator to drop the rest of that text's work. Joined
together, the chunks match `say()` to within rounding with the same seed and
other settings.

### Streaming many texts at once

`stream()` takes one text per call, so each stream's chunks belong to one text and
nothing gets mixed up. To stream many texts at the same time, call `stream()` once
per text, each from its own thread. All the calls share the same model, and
Playhead runs them together on the GPU:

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
connection. This example needs FastAPI and an ASGI server such as Uvicorn. It
illustrates sending audio chunks, not production disconnect handling:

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
    async for chunk in iterate_in_threadpool(tts.stream(text)):
        await ws.send_bytes(chunk.tobytes())    # float32 PCM, 48 kHz, mono
    await ws.close()
```

If you don't need the audio while it's being made, `say()` with a list is simpler:
it returns every text's audio at once, in order.

### `.lightning()`: the fast path on NVIDIA GPUs

```python
tts = EMA().lightning()
```

Call it once at startup. It measures the best batch size for your GPU (once,
then cached), compiles the model, records CUDA graphs, checks them against the
plain path and prints when it's ready, with its first-audio time. It takes
seconds, and everything after is faster. Without it, or on a CPU, everything works
the same, just slower.

### Options

`say()` and `stream()` take the same options; `path` is for `say()` only.

| Option | Values | Default |
|---|---|---|
| `speed` | 0.25 to 4 | 1.0 |
| `seed` | a non-negative integer; the same seed gives the same audio | random, returned in `speech.seed` |
| `sample_rate` | 48000, 24000, 16000, 8000 | 48000 |
| `path` | a `.wav` file for one text, a folder for a list | none |

Strings with nothing to read, such as empty strings, produce no audio. Invalid
settings raise `ValueError` before any work starts; unsupported input types raise
`TypeError`.

## Playhead: how one model serves many callers

Every `say()` and `stream()` call goes through Playhead, a scheduler inside `EMA`.
You never call it yourself. It is what lets one model serve many callers at once.

**Why it exists.** A GPU making one sentence at a time is mostly idle: it can make
many sentences in about the time it takes to make one. So instead of running each
call on its own, Playhead collects what every caller needs at that moment and runs
it together. Think of one kitchen cooking for every table: orders are taken in the
order they arrive, and each round the cooks make as many dishes as fit on the
stove, for whichever tables are next.

<p align="center">
  <img src="https://raw.githubusercontent.com/canberk7/ema-lightning/099e857cf328dd031f91e7acfac7c804e65f3673/assets/playhead.svg" alt="Playhead: three callers feed an inbox; their sentences wait in queue 1, are thought in batches on the GPU, wait as windows in queue 2, are decoded in batches, and each window returns to its own caller's outbox. On the right, one turn of the loop as an algorithm." width="100%">
</p>

**How it works.** Your text is cut into sentences, and Playhead keeps two queues,
both strictly first come, first served:

1. **Queue 1, before the model.** Your sentences join the back of it, behind
   everything that arrived before them.
2. **Each turn, Playhead takes up to one batch of sentences from the front of
   queue 1**, from any callers, and makes their sound in one pass on the GPU. The
   batch size is measured for your GPU by `best_batch_size()`, for example 16.
3. **The finished sound waits in queue 2, before the decoder,** cut into windows
   of about four seconds.
4. **In the same turn, Playhead takes up to one batch of windows from the front of
   queue 2** and turns them into audio in one pass.
5. **Each window goes straight back to the call that asked for it, in order.**
   `stream()` hands it to you right away; `say()` returns when the last one is in.

Turns repeat every few milliseconds while there is work. New callers join the
queues while the GPU is busy, Playhead never waits for a batch to fill up, and it
sleeps when there is nothing to do.

**What it means for you.**

- **Your code stays simple:** one `EMA`, and as many threads as you have callers.
- **Fair:** nobody's sentences are overtaken, and each caller's audio arrives in
  order.
- **Closing a stream early** (for example, when a caller hangs up) drops its
  remaining work from the queues.
- **If a batch fails,** for example the GPU runs out of memory, only the callers in
  that batch get the error. Everyone else keeps going.
- **A long text queues all of its sentences,** so callers behind it wait for them.
  Cut very long inputs before sending them if that matters to you.

On one RTX PRO 6000, 64 streams started at the same instant made 887 seconds of
audio in 0.74 seconds, and every one matched its text said alone. The details are
in [many callers](https://github.com/canberk7/ema-lightning/blob/main/docs/scheduling.md).

## Turkish text, as written

Text goes in as people write it. [normalizer-tr](https://github.com/erdemtuna/normalizer-tr),
with its `fallback` policy, reads numbers, dates, times, amounts, units,
abbreviations, brand names and symbols aloud, and spells out anything it cannot
resolve instead of skipping it. Long text is cut at sentence and clause boundaries, with natural
pauses between the pieces.

| Written | Spoken |
|---|---|
| `5 kişi geldi.` | beş kişi geldi. |
| `%15 indirim` | yüzde on beş indirim |
| `12,5 kg un` | on iki virgül beş kilogram un |
| `Dr. Ayşe geldi.` | doktor ayşe geldi. |
| `Kod: 00042` | kod: sıfır sıfır sıfır dört iki |
| `ChatGPT'ye sordum.` | çet ci pi tiye sordum. |

Common initialisms such as `TRT` are spelled letter by letter, and other words in
capitals are read as words. The
[text guide](https://github.com/canberk7/ema-lightning/blob/main/docs/text.md)
has the full pipeline and its known limits.

## Speed

| RTX 4090 | Plain PyTorch | `.lightning()` |
|---|---|---|
| One request | 87× real time | 440× real time |
| Batch of 64 | 952× real time | 1,316× real time |
| First audio, typical sentence | | 3.86 ms |

On a CPU it runs about 6× faster than real time. The details, the RTX PRO 6000
numbers and how to measure on your own machine are in
[PERFORMANCE.md](https://github.com/canberk7/ema-lightning/blob/main/PERFORMANCE.md).

## Limitations

- **One voice.** No voice cloning and no emotion control.
- **Turkish only.** Foreign words are read with Turkish spelling rules.
- **Naturalness is good, not the best.** UTMOS is about 3.30 on Freya-TR-Eval:
  level with ElevenLabs v4, below Gemini 3.8 and Trendyol-TTS.
- **Word error rate is measured with Whisper,** so some of the counted errors are
  the recognizer's.

## Documentation

| Guide | Contents |
|---|---|
| [API reference](https://github.com/canberk7/ema-lightning/blob/main/docs/api.md) | Every class, method, option and error |
| [Text](https://github.com/canberk7/ema-lightning/blob/main/docs/text.md) | Normalization, the alphabet, splitting and pauses |
| [Many callers](https://github.com/canberk7/ema-lightning/blob/main/docs/scheduling.md) | Playhead's two queues, windows and batches |
| [Performance](https://github.com/canberk7/ema-lightning/blob/main/PERFORMANCE.md) | Accuracy and speed, with how they were measured |
| [Contributing](https://github.com/canberk7/ema-lightning/blob/main/CONTRIBUTING.md) | Setup, code layout, tests and checks |
| [Changelog](https://github.com/canberk7/ema-lightning/blob/main/CHANGELOG.md) | Changes by release |

## Acknowledgements

Special thanks to **[Erdem Tuna](https://github.com/erdemtuna)**, who built
[normalizer-tr](https://github.com/erdemtuna/normalizer-tr), the Turkish text
normalizer behind EMA Lightning. Every number, date, amount and symbol you hear
read aloud goes through his work.

Thanks also to Freya for the Freya-TR-Eval benchmark, and to the Anka TTS authors
for the published baselines marked †.

## License

[Apache-2.0](https://github.com/canberk7/ema-lightning/blob/main/LICENSE), for the code and the weights. Commercial use included.
normalizer-tr is also Apache-2.0.

## Citation

```bibtex
@misc{aslan2026emalightning,
  title        = {EMA Lightning: Tiny, Fast and Accurate Turkish Text to Speech},
  author       = {Aslan, Canberk},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/canberkkkkkk/ema-lightning}}
}
```