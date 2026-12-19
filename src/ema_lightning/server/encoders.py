"""Streaming audio encoders: 16-bit PCM in, bytes of the requested format out, chunk by chunk.

`pcm` and `wav` need nothing extra. `mp3`, `opus` (Ogg), `aac` (ADTS) and `flac` use PyAV, the
`ema-lightning[codecs]` extra.
"""
import logging
import struct
from fractions import Fraction

import numpy as np

log = logging.getLogger("ema_lightning.server")

# format: (container, codecs to try in order, media type, container options)
AV_FORMATS = {
    "mp3": ("mp3", ("libmp3lame", "mp3"), "audio/mpeg", {}),
    "opus": ("ogg", ("libopus", "opus"), "audio/ogg", {"page_duration": "100000"}),  # 100 ms pages, not 1 s
    "aac": ("adts", ("aac",), "audio/aac", {}),
    "flac": ("flac", ("flac",), "audio/flac", {}),
}


class FormatUnavailable(ValueError):
    """The format needs PyAV (or a codec this PyAV build lacks) and strict formats are on."""


def pcm16(chunk):
    """float32 audio in [-1, 1] to little-endian 16-bit samples, rounded like `EMA.say(path=...)`."""
    return (np.clip(chunk, -1.0, 1.0) * 32767.0).round().astype("<i2")


class PcmEncoder:
    """Raw s16le mono, no header."""

    format = "pcm"

    def __init__(self, rate):
        self.media_type = f"audio/pcm;rate={rate}"

    def feed(self, pcm):
        return pcm.tobytes()

    def finish(self):
        return b""


class WavEncoder:
    """A 44-byte header whose sizes are 0xFFFFFFFF (the length is unknown while streaming), then s16le."""

    format = "wav"
    media_type = "audio/wav"

    def __init__(self, rate):
        self.rate = rate
        self.started = False

    def _header(self):
        if self.started:
            return b""
        self.started = True
        return (b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVEfmt "
                + struct.pack("<IHHIIHH", 16, 1, 1, self.rate, self.rate * 2, 2, 16)
                + b"data" + struct.pack("<I", 0xFFFFFFFF))

    def feed(self, pcm):
        return self._header() + pcm.tobytes()

    def finish(self):
        return self._header()


class _Sink:
    """A write-only file for PyAV. Without seek() the muxers write straight through and never go back."""

    def __init__(self):
        self.parts = []

    def write(self, data):
        self.parts.append(bytes(data))
        return len(data)

    def take(self):
        out = b"".join(self.parts)
        self.parts.clear()
        return out


class AvEncoder:
    """mp3, opus, aac or flac through PyAV, muxed as the bytes arrive."""

    def __init__(self, fmt, rate):
        import av

        container, codecs, self.media_type, options = AV_FORMATS[fmt]
        codec = next((c for c in codecs if c in av.codecs_available), None)
        if codec is None:
            raise FormatUnavailable(f"this PyAV build has no {fmt} encoder")
        self.format, self.rate, self._av, self._samples = fmt, rate, av, 0
        self._sink = _Sink()
        self._container = av.open(self._sink, mode="w", format=container, options=options)
        self._stream = self._container.add_stream(codec, rate=rate, layout="mono")

    def feed(self, pcm):
        if not len(pcm):
            return b""
        frame = self._av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate, frame.pts, frame.time_base = self.rate, self._samples, Fraction(1, self.rate)
        self._samples += len(pcm)
        for packet in self._stream.encode(frame):
            self._container.mux(packet)
        return self._sink.take()

    def finish(self):
        for packet in self._stream.encode(None):
            self._container.mux(packet)
        self._container.close()
        return self._sink.take()


_warned = set()


def encoder_for(fmt, rate, strict=False):
    """An encoder for `fmt` at `rate`. Without PyAV, a compressed format becomes WAV (with its own media type)
    unless `strict`, which raises FormatUnavailable instead."""
    if fmt == "pcm":
        return PcmEncoder(rate)
    if fmt == "wav":
        return WavEncoder(rate)
    if fmt not in AV_FORMATS:
        raise ValueError(f"unknown format {fmt!r}")
    try:
        return AvEncoder(fmt, rate)
    except ImportError:
        reason = f'{fmt} needs PyAV: python -m pip install "ema-lightning[codecs]"'
    except FormatUnavailable as error:
        reason = str(error)
    if strict:
        raise FormatUnavailable(reason)
    if fmt not in _warned:
        _warned.add(fmt)
        log.warning("%s; sending WAV instead (Content-Type: audio/wav)", reason)
    return WavEncoder(rate)
