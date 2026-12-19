"""From EMA's blocking streams to asyncio: one bounded thread pool, one asyncio.Queue per stream.

Each stream runs in a thread of the pool: it iterates `tts.stream(...)`, encodes every chunk and hands the
bytes to the event loop. The pool has one thread per allowed stream, so a stream never waits for a thread;
past the limit, `open()` refuses at once (429) instead of queueing.
"""
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

from .encoders import pcm16

_END = object()


class Busy(Exception):
    """Every stream slot is taken."""


class LiveSpeech:
    """One request's encoded audio as it is made. `cancel()` drops the rest of its work."""

    def __init__(self, stream, queue):
        self._stream, self._queue = stream, queue
        self._first = None
        self.started = time.perf_counter()
        self.first_at = self.done_at = None
        self.samples = 0
        self.done = self.cancelled = False

    async def prime(self):
        """Wait for the first bytes, so errors before any audio can still get a status code."""
        item = await self._queue.get()
        self.first_at = time.perf_counter()
        self._first = self._check(item)

    def _check(self, item):
        if item is _END:
            self._finish()
            return None
        if isinstance(item, BaseException):
            self._finish()
            raise item
        return item

    def _finish(self):
        self.done = True
        self.done_at = time.perf_counter()

    async def chunks(self):
        """The encoded bytes, starting with the primed ones. Raises what the stream raised."""
        if self._first:
            first, self._first = self._first, None
            yield first
        while not self.done:
            data = self._check(await self._queue.get())
            if data:
                yield data

    def cancel(self):
        """Stop making audio nobody will hear. Safe to call more than once, and after the end."""
        if self.done or self.cancelled:
            return
        self.cancelled = True
        self._finish()
        self._stream.cancel()


class SpeechStreamer:
    def __init__(self, tts, max_streams):
        self.tts, self.limit, self.active = tts, max_streams, 0
        self._pool = ThreadPoolExecutor(max_workers=max_streams, thread_name_prefix="ema-stream")

    async def open(self, text, encoder, speed=1.0, seed=None, sample_rate=24000):
        """Start one stream and wait for its first bytes. Raises Busy at the limit and ValueError for bad
        settings (both before any work), or whatever the stream raised before its first audio."""
        if self.active >= self.limit:
            raise Busy
        stream = self.tts.stream(text, speed=speed, seed=seed, sample_rate=sample_rate)
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        speech = LiveSpeech(stream, queue)

        def put(item):
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:  # the loop is gone: the server is shutting down
                pass

        self.active += 1
        future = loop.run_in_executor(self._pool, _pump, stream, encoder, speech, put)
        future.add_done_callback(self._release)
        try:
            await speech.prime()
        except BaseException:
            speech.cancel()
            raise
        return speech

    def _release(self, _):
        self.active -= 1

    def shutdown(self):
        self._pool.shutdown(wait=False, cancel_futures=True)


def _pump(stream, encoder, speech, put):
    """Runs in a pool thread: every chunk of the stream, encoded, into the queue; then _END or the error."""
    try:
        try:
            for chunk in stream:
                speech.samples += len(chunk)
                data = encoder.feed(pcm16(chunk))
                if data:
                    put(data)
        finally:
            tail = encoder.finish()  # also closes PyAV's container after a cancel
        if tail and not speech.cancelled:
            put(tail)
        put(_END)
    except BaseException as error:  # noqa: B036 - handed to the event loop, which raises it
        put(error)
