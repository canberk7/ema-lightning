# Contributing

Report bugs with a minimal example: the text, the settings (`speed`, `seed`,
`sample_rate`), what you expected to hear, what you heard, the package version,
PyTorch version and device. Attach audio only if you made it with a fixed seed.
Do not include private or customer text.

If a number, date, abbreviation or symbol is read wrongly, check it with
normalizer-tr directly first:

```python
from normalizer_tr import Normalizer
print(Normalizer().normalize("3. kat", ambiguity_policy="fallback").normalized_text)
```

If normalizer-tr gives the same reading, report it
[there](https://github.com/erdemtuna/normalizer-tr/issues).

## Set up

```sh
git clone https://github.com/canberk7/ema-lightning.git
cd ema-lightning
python -m venv .venv
. .venv/bin/activate  # POSIX shells
# PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
```

The tests use tiny random models with the real architecture, so they need no
weights, no network and no GPU. GPU tests run only when CUDA is available.

## Code layout

| Module | Owns |
|---|---|
| `api.py` | The public `EMA`, `Speech` and `Stream`, settings validation, seeds and WAV output |
| `frontend.py` | Cleaning, normalizer-tr with the fallback policy, the model's alphabet |
| `chunker.py` | Splitting text into pieces with pauses |
| `scheduler.py` | Playhead: the background loop that owns the GPU, with the two first-come-first-served queues (sentences, then windows) |
| `engine.py` | The three stages Playhead runs: plan (durations and the frame timeline), think (sampling) and decode (windows, padded to the decoder sizes on a GPU) |
| `model.py` | The acoustic model: text encoder, durations, aligner and latent generator |
| `decoder.py` | The decoder from latents to 48 kHz audio |
| `graphs.py` | Compilation and CUDA graphs for `lightning()`: the batch-size ladder and the length buckets |
| `audio.py` | Resampling and WAV writing |
| `server/` | The OpenAI-compatible server (`server` extra): settings (`config.py`), request and errors (`protocol.py`), audio encoders (`encoders.py`), the thread-to-asyncio bridge with the stream limit (`streaming.py`), routes and startup (`app.py`), and `ema-server` (`cli.py`). It uses only the public API |

Language rules belong in normalizer-tr, not here. `frontend.py` only cleans, calls
it and maps to the alphabet.

## Rules

- Text never raises. A failing normalizer keeps the text as written.
- The same audio made two ways (a list, a stream, many threads, the fast path)
  must match saying the text alone: the same length, with the difference at least
  40 dB quieter than the speech. `same_speech()` in `tests/conftest.py` checks it.
- Only Playhead's loop runs the engine during `say()` and `stream()`. Anything
  else that uses the engine directly (startup checks, measurements) holds
  `engine.lock`.
- Both queues are strictly first come, first served. Whatever does not fit in a
  batch stays at the front for the next turn, and nothing is ever reordered. On a
  GPU, a decode batch holds one window size.
- A failing batch fails only the callers in it; the loop keeps serving.
- The compiled path must match the plain path; `lightning()` checks this at startup.
- Invalid settings raise `ValueError` before any work.
- Weights load with `torch.load(..., weights_only=True)`; keep it.
- Add a test with every change in behavior. Do not change expected readings just
  to make a test pass.

## Checks

```sh
python -m ruff check src tests examples benches
python -m pytest -q
```

| Tests | What they check |
|---|---|
| `test_api.py` | The public calls: `say()`, `stream()`, sample rates, seeds, lists, empty text, bad settings, files, leaving or cancelling a stream |
| `test_playhead.py` | Both queues' order, overflow, one window size per batch, hang-ups, a failure in each stage, many threads. Runs on a recording stand-in engine, so batch contents are checked exactly |
| `test_engine.py` | Windows, padding to the decoder sizes, the batch-size ladder, the bucketed path against the plain path |
| `test_model.py` | The model and the decoder are exact under padding; on a CPU the decoder upsamples without oneDNN and leaves it on for other threads |
| `test_chunker.py` | Cutting text into sentences and clauses, with pauses |
| `test_frontend.py` | Cleaning, normalizer-tr with the fallback policy, the alphabet |
| `test_audio.py` | Resampling and WAV writing |
| `test_server.py` | The server: every format, SSE, listings, readiness, auth, every error, the stream limit, hang-ups, the OpenAI SDK as Pipecat uses it. Skipped without the `server` extra |
| `test_gpu.py` | `lightning()` on a real GPU: graphs against the plain path, streams and lists, benchmark mode. Skipped without CUDA |

On a GPU, run `benches/callers.py` after any change to `scheduler.py`.

CI runs both on CPython 3.11, 3.12, 3.13 and 3.14 without weights or a GPU, and
`test_server.py` with the `server` and `codecs` extras and the OpenAI SDK on
3.11 and 3.14.

## Pull requests

Before opening a pull request, discuss the change in an issue and wait until the
issue is assigned to you. Pull requests for issues that are not assigned to their
author are closed.

1. Branch from `main` and keep the change to one topic.
2. Run the [checks](#checks); add a test with any change in behavior.
3. Add a `CHANGELOG.md` entry. When a change alters how text is read, or any
   default, put it under a **Breaking** or **Behavior** heading in that entry and
   show before and after samples in the pull request.
4. Fill in the pull request template. If `scheduler.py` changed, include
   `benches/callers.py` results from a GPU.

## Releases

Releases are made by the owner only:

1. Bump the version in `pyproject.toml` (`__version__` is read from the package
   metadata) and in `CITATION.cff` (`version` and `date-released`).
2. Add the changes to `CHANGELOG.md`.
3. Re-measure [PERFORMANCE.md](PERFORMANCE.md) if the model or frontend changed,
   and re-check the examples in [docs/text.md](docs/text.md) against the newest
   normalizer-tr (update [docs/compatibility.md](docs/compatibility.md)).
4. Run the checks, then merge to `main`.
5. Tag the release commit with `git tag v<version>` (the version in
   `pyproject.toml`) and `git push origin v<version>`.
6. Publish a GitHub Release for the tag. `release.yml` checks that the tag matches
   `pyproject.toml` and that the commit is on `main`, runs the checks, and
   uploads to PyPI.

Publishing a GitHub release also builds the server's Docker images and pushes
them to `ghcr.io/canberk7/ema-lightning-server` (`.github/workflows/docker.yml`).
As for PyPI, the tag must match the version and the commit must be on `main`. Pull requests that touch the
package or `docker/` build both images and test the CPU image without pushing.
GitHub creates the package private on the first push: make it public once under the
owner's Packages, `ema-lightning-server`, Package settings, Change visibility.
Until then the last step of the Docker workflow fails; re-run it afterwards.

Contributions are Apache-2.0. Keep weights, audio, environments and credentials
out of Git.
