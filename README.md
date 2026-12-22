# ⚡ EMA Lightning

**Tiny, fast and accurate Turkish text to speech.** 8.6M parameters, about 34 MB,
Apache-2.0. It runs on your own GPU or CPU, offline: no text or audio leaves the
machine.

[![CI](https://img.shields.io/github/actions/workflow/status/canberk7/ema-lightning/ci.yml?branch=main&label=CI)](https://github.com/canberk7/ema-lightning/actions/workflows/ci.yml)
[![Hugging Face model](https://img.shields.io/badge/Hugging%20Face-model-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/canberkkkkkk/ema-lightning)
[![Hugging Face total downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fcanberkkkkkk%2Fema-lightning%3Fexpand%255B%255D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20downloads%20%28total%29)](https://huggingface.co/canberkkkkkk/ema-lightning)
[![PyPI version](https://img.shields.io/pypi/v/ema-lightning)](https://pypi.org/project/ema-lightning/)
[![PyPI downloads](https://static.pepy.tech/badge/ema-lightning)](https://pepy.tech/projects/ema-lightning)
[![License](https://img.shields.io/github/license/canberk7/ema-lightning)](https://github.com/canberk7/ema-lightning/blob/main/LICENSE)

## Install

```sh
python -m pip install ema-lightning
```

CPython 3.11 to 3.14 with PyTorch 2.6 or newer. The first run downloads the weights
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

To see the `.lightning()` ready message, enable INFO-level logging:

```python
import logging
logging.basicConfig(level=logging.INFO)
```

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

The API guide has
[batch synthesis](https://github.com/canberk7/ema-lightning/blob/main/docs/api.md#batch-synthesis)
and [word timings](https://github.com/canberk7/ema-lightning/blob/main/docs/api.md#word-timings)
examples.

## Highlights

- **The most accurate on Freya-TR-Eval:** 0.92% word error rate, the lowest of every
  system measured, including ElevenLabs v4, Gemini 3.8 and the 2.38B-parameter
  Trendyol-TTS.
- **Fast:** the first audio is ready in about 4 ms. One request runs 440× faster
  than real time, and batched work 1,316× (RTX 4090).
- **Cheap:** about $0.0085 per million characters on a rented RTX 4090.

See the [benchmark comparison](https://github.com/canberk7/ema-lightning/blob/main/PERFORMANCE.md#benchmark-comparison)
and the [model card](https://huggingface.co/canberkkkkkk/ema-lightning).

## Use

Make one `EMA` and keep it for the whole program. There are two ways to get
speech out of it:

| | `say()` | `stream()` |
|---|---|---|
| Gives you | the whole audio, once it's ready | the audio piece by piece, as it's made |
| Takes | one text, or a list of texts | one text per call |
| Use it for | files, voiceovers, batch jobs | playing as you go: speakers, phone calls, live apps |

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

See the API guide for
[streaming many texts at once](https://github.com/canberk7/ema-lightning/blob/main/docs/api.md#streaming-many-texts-at-once),
the [NVIDIA fast path](https://github.com/canberk7/ema-lightning/blob/main/docs/api.md#emalightningbatch_sizenone),
and [options](https://github.com/canberk7/ema-lightning/blob/main/docs/api.md#options).

## Playhead: how one model serves many callers

Every `say()` and `stream()` call goes through Playhead, a scheduler inside `EMA`.
You never call it yourself. It is what lets one model serve many callers at once.
See [how Playhead works](https://github.com/canberk7/ema-lightning/blob/main/docs/scheduling.md#how-playhead-works).
The scheduling guide also covers
[concurrent streams](https://github.com/canberk7/ema-lightning/blob/main/docs/scheduling.md#concurrent-streams).

## Run it as an OpenAI-compatible server

Tools that take an OpenAI text to speech base URL (Open WebUI, Dograh, LiveKit
Agents, Pipecat, Home Assistant) can use EMA by pointing at `ema-server`:

```sh
python -m pip install "ema-lightning[server,codecs]"
ema-server
```

Or with Docker, from the first release that includes the images:
`docker run -p 8000:8000 ghcr.io/canberk7/ema-lightning-server:cpu`. Either way the
base URL is `http://localhost:8000/v1`. The
[server guide](https://github.com/canberk7/ema-lightning/blob/main/docs/server.md)
has the settings, the GPU image and setup for each client.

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
| `Kod: 00042` | kod: sıfır sıfır sıfır dört iki |
| `ChatGPT'ye sordum.` | çet ci pi tiye sordum. |

Common initialisms such as `TRT` are spelled letter by letter, and other words in
capitals are read as words. The
[text guide](https://github.com/canberk7/ema-lightning/blob/main/docs/text.md#fallback)
has the full pipeline and its known limits.

## Speed

| RTX 4090 | Plain PyTorch | `.lightning()` |
|---|---|---|
| One request | 87× real time | 440× real time |
| Batch of 64 | 952× real time | 1,316× real time |
| First audio, typical sentence | | 3.86 ms |

On a CPU it runs about 6× faster than real time. The details, the RTX PRO 6000
numbers and how to measure on your own machine are in
[PERFORMANCE.md](https://github.com/canberk7/ema-lightning/blob/main/PERFORMANCE.md#speed).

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
| [Compatibility](https://github.com/canberk7/ema-lightning/blob/main/docs/compatibility.md) | normalizer-tr versions and how readings change |
| [Many callers](https://github.com/canberk7/ema-lightning/blob/main/docs/scheduling.md) | Playhead's two queues, windows and batches |
| [Server](https://github.com/canberk7/ema-lightning/blob/main/docs/server.md) | `ema-server`, the OpenAI-compatible speech API, and setup for Open WebUI, Pipecat, LiveKit and more |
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
