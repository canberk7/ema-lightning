# AGENTS.md

EMA Lightning: tiny, fast Turkish text to speech (PyTorch, CPython 3.11+). Public
API: `EMA`, `Speech`, `Stream`, `Word`. Details are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Commands

```sh
python -m pip install -e ".[dev]"
python -m ruff check src tests examples benches
python -m pytest -q
```

Tests use tiny random models: no weights, network or GPU. `tests/test_server.py`
runs only with the `server` extra (`.[dev]` includes it). After any change to
`scheduler.py`, run `benches/callers.py` on a GPU.

## Invariants

- Text never raises. A failing normalizer keeps the text as written.
- Audio made any way (list, stream, many threads, fast path) must match saying
  the text alone: same length, difference at least 40 dB below the speech
  (`same_speech()` in `tests/conftest.py`).
- During `say()` and `stream()` only Playhead's loop runs the engine. Anything
  else that uses the engine directly holds `engine.lock`.
- Both queues are strictly first come, first served; nothing is reordered. A GPU
  decode batch holds one window size.
- A failing batch fails only the callers in it.
- The compiled path must match the plain path (`lightning()` checks at startup).
- Invalid settings raise `ValueError` before any work.
- Weights load with `torch.load(..., weights_only=True)`. Keep it.
- Language rules belong in normalizer-tr, not here.
- Every behavior change gets a test. Never change an expected reading just to
  pass a test.

## Where to look

| Need | File |
|---|---|
| Public API, settings, seeds, WAV output | `src/ema_lightning/api.py` |
| Cleaning, normalizer-tr, alphabet | `frontend.py` |
| Resampling, WAV writing | `audio.py` |
| Sentence and clause splitting | `chunker.py` |
| Scheduler (Playhead) | `scheduler.py` |
| Plan, think, decode stages | `engine.py` |
| Model, decoder | `model.py`, `decoder.py` |
| CUDA graphs, compilation | `graphs.py` |
| OpenAI-compatible server (`server` extra, `ema-server`) | `server/`, `docs/server.md` |
| Docs | `docs/`, `README.md`, `PERFORMANCE.md` |

## Do not

- Commit weights, audio, environments or credentials.
- Change reading expectations or the WER figures without re-measuring.
- Skip the changelog: every user-visible change goes in `CHANGELOG.md`, with a
  Breaking or Behavior note when readings or defaults change.
