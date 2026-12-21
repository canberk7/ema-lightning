"""From EMA's blocking streams to asyncio: one bounded thread pool, one asyncio.Queue per stream.

Each stream runs in a thread of the pool: it iterates `tts.stream(...)`, encodes every chunk and hands the
bytes to the event loop. A slot is held until both the thread and the response are done, so the limit counts
requests in progress (and bounds the audio buffered for slow readers), and a stream never waits for a thread;
past the limit, `open()` refuses at once (429) instead of queueing.
"""
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

from .encoders import pcm16

_END = object()


class Busy(Exception):
    """Every stream slot is taken."""


class StreamFailed(Exception):
    """The stream failed before its first audio; the cause is chained."""


class LiveSpeech:
    """One request's encoded audio as it is made. `cancel()` drops the rest of its work; `close()` also gives
    back the response's hold on the slot."""

    def __init__(self, stream, queue, release):
        self._stream, self._queue, self._release = stream, queue, release
        self._holds = 2  # the worker thread and the response
        self._closed = False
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

    def close(self):
        """The response is over: cancel what is left and let go of the slot once the worker is done too."""
        if self._closed:
            return
        self._closed = True
        self.cancel()
        self.let_go()

    def let_go(self):
        """Called once by the worker's end and once by close(), both on the event loop."""
        self._holds -= 1
        if self._holds == 0:
            self._release()


class SpeechStreamer:
    def __init__(self, tts, max_streams):
        self.tts, self.limit, self.active = tts, max_streams, 0
        self._pool = ThreadPoolExecutor(max_workers=max_streams, thread_name_prefix="ema-stream")

    @property
    def full(self):
        return self.active >= self.limit

    async def open(self, text, encoder, speed=1.0, seed=None, sample_rate=24000):
        """Start one stream and wait for its first bytes. Raises Busy at the limit and ValueError or TypeError
        for bad settings (both before any work), or StreamFailed when the stream fails before its first audio.
        The caller must close() the returned speech."""
        if self.full:
            raise Busy
        stream = self.tts.stream(text, speed=speed, seed=seed, sample_rate=sample_rate)
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        speech = LiveSpeech(stream, queue, self._release)

        def put(item):
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:  # the loop is gone: the server is shutting down
                pass

        self.active += 1
        future = loop.run_in_executor(self._pool, _pump, stream, encoder, speech, put)
        future.add_done_callback(lambda _: speech.let_go())
        try:
            await speech.prime()
        except Exception as error:
            speech.close()
            raise StreamFailed(str(error)) from error
        except BaseException:
            speech.close()
            raise
        return speech

    def _release(self):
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
