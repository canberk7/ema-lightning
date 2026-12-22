# Changelog

Entries that change how text is read or alter a default carry a **Breaking** or
**Behavior** note.

## 1.3.0

- **Breaking:** `stream()` returns a `Stream` instead of a generator. Iterating
  it gives the same chunks as before. Its `cancel()` stops the stream from any
  thread, for example when a caller hangs up: the rest of the text's work is
  dropped and a thread waiting for the next chunk wakes. `close()` still works,
  and a `Stream` can be used in a `with` block. It has no generator methods
  (`send()`, `throw()`, `gi_*`)
  ([#43](https://github.com/canberk7/ema-lightning/issues/43)).
- An OpenAI-compatible speech server, `ema-server`, in the optional `server`
  extra (FastAPI and Uvicorn): `POST /v1/audio/speech` with streaming, SSE,
  `/v1/models`, `/v1/audio/models`, `/v1/audio/voices`, `/health` and `/ready`.
  wav and pcm are built in; mp3, opus, aac and flac need the `codecs` extra
  (PyAV). Open WebUI, Dograh, Pipecat, LiveKit Agents and Home Assistant use it
  by changing their base URL. See [docs/server.md](docs/server.md)
  ([#44](https://github.com/canberk7/ema-lightning/issues/44)).
- Docker images of the server, `ghcr.io/canberk7/ema-lightning-server:cpu`
  and `:cuda` (linux/amd64), with the weights inside, and a
  `docker/compose.yaml` that runs it with Open WebUI
  ([#44](https://github.com/canberk7/ema-lightning/issues/44)).

## 1.2.0

- **Breaking:** the minimum dependencies are raised to `torch>=2.6` and
  `normalizer-tr>=0.8`. Older PyTorch releases allow arbitrary code execution
  through `torch.load(..., weights_only=True)` (CVE-2025-32434), which the
  package relies on to load its weights.
- **Breaking:** `Speech.audio` is read-only and left out of `==`, so comparing
  two `Speech` objects no longer raises. Copy the array to change it.
- **Breaking:** `sample_rate` must be an integer: `48000.0` is rejected. NumPy
  integers are accepted.
- The package ships a `py.typed` marker, so type checkers use its annotations.
- **Behavior:** `lightning()` reports through `logging` (INFO, logger
  `ema_lightning.api`) instead of printing; call
  `logging.basicConfig(level=logging.INFO)` to see the ready message.
- Fixed: a corrupt or unwritable batch-size cache no longer fails `say()`; the
  value is kept in memory and the cache is written atomically. On Windows the
  cache lives in `%LOCALAPPDATA%\ema_lightning`. If even batch size 1 runs out of
  memory, the size is 1 for that run and is not cached.
- Fixed: if the playhead loop dies, every waiting caller gets the error instead
  of hanging, and the next request restarts the loop. Each caller receives its
  own exception, chained to the original.
- Fixed: `say([...])` cancels every submitted request when one fails part way.
- Fixed: the text frontend no longer drops digits on many short records
  (`"5 " * 3799`): a `limit_exceeded` from normalizer-tr splits the block
  (preferably after a sentence end) and retries. Fallbacks to the raw text are
  logged.
- Fixed: on a CPU, the first stream of a sentence no longer pauses for up to 1.5 s
  after its first second. The decoder's upsampling skips oneDNN, which spent up
  to half a second per layer the first time it saw a window length. The audio
  is unchanged ([#23](https://github.com/canberk7/ema-lightning/issues/23)).

## 1.1.2

- Text frontend on normalizer-tr 0.6. Brand names keep their reading with
  Turkish suffixes (`iPhone'umdan` → "ayfonumdan", `Instagram'da` →
  "instagramda", `WhatsApp'tan` → "vatsaptan") instead of being spelled letter
  by letter. `Instagram` is now read as "instagram" and `WhatsApp` as "vatsap".
  Any later normalizer-tr 0.x release is accepted too.

## 1.1.1

- Tag only: raised the normalizer-tr requirement to `>=0.6,<1`. The package
  metadata still said 1.1.0, so this code shipped as 1.1.2.

## 1.1.0

- Text frontend on normalizer-tr 0.5. Brand names are read as they are said
  (`ChatGPT'ye` → "çet ci pi tiye", `iPhone` → "ayfon"), more initialisms are
  spelled (`SGK` → "se ge ka"), and other words in capitals are read as words
  (`SON DAKİKA` → "son dakika"). Some brand names are still spelled letter by
  letter with a suffix (`Instagram'da`); see
  [normalizer-tr#4](https://github.com/erdemtuna/normalizer-tr/issues/4). Thanks to
  [@ayhankorkmaz](https://github.com/ayhankorkmaz)
  ([#8](https://github.com/canberk7/ema-lightning/issues/8)).
- On a CPU, a stream's one-second first window is decoded on its own instead of
  waiting in a batch with four-second windows, so its first audio comes several
  times sooner. Thanks to [@atasoglu](https://github.com/atasoglu)
  ([#6](https://github.com/canberk7/ema-lightning/pull/6)).

## 1.0.4

- The weights load with `torch.load(..., weights_only=True)`, so a checkpoint
  can only hold tensors and plain values and cannot run code when it loads.

## 1.0.3

- `Speech.words`: every spoken word with its `start` and `end` in seconds,
  read off the frame plan the audio is made from. Useful for captions,
  karaoke and alignment. Adds the `Word` dataclass. Thanks to
  [@batuhanozkose](https://github.com/batuhanozkose)
  ([#3](https://github.com/canberk7/ema-lightning/pull/3)).

## 1.0.2

- Tag only: the merge of word timings (`Speech.words`). The package metadata
  still said 1.0.1, so this code shipped as 1.0.3.

## 1.0.1

- `EMA()` requests the model's `config.json` before the weights.

## 1.0.0

First release.

- `EMA()` with `say()` for one text or a list, `stream()` and `best_batch_size()`.
- `lightning()`: cuDNN benchmark mode, one compilation for any batch size, and CUDA
  graphs at batch sizes 1, 2, 4 and every multiple of 8 up to the batch size,
  checked against the plain path at startup.
- Text frontend on [normalizer-tr](https://github.com/erdemtuna/normalizer-tr)
  0.4 with the `fallback` policy: numbers, dates, times, money, units,
  abbreviations and symbols are read aloud, and nothing is skipped.
- Playhead, a scheduler inside `EMA`: every `say()` and `stream()` call joins two
  first-come-first-served queues (sentences before the model, windows before the
  decoder) that run in shared GPU batches, with no server or database. Closed
  streams leave both queues, and a failing batch fails only its own callers.
  `benches/callers.py` measures it under load.
- Decoder windows of four seconds; a stream's first window is one second. On a
  GPU, windows are padded to 48 or 120 frames and each decode batch holds one size.
- Requires CPython 3.11 or newer, the minimum of normalizer-tr 0.4.
