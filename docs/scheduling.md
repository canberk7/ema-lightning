# Many callers

One `EMA` serves every caller in the process. Call `say()` and `stream()` from as
many threads as you like, for example one per request or phone call; there is no
server or database to run.

## How Playhead works

**Why it exists.** A GPU making one sentence at a time is mostly idle: it can make
many sentences in about the time it takes to make one. So instead of running each
call on its own, Playhead collects what every caller needs at that moment and runs
it together. Think of one kitchen cooking for every table: orders are taken in the
order they arrive, and each round the cooks make as many dishes as fit on the
stove, for whichever tables are next.

<p align="center">
  <img src="https://raw.githubusercontent.com/canberk7/ema-lightning/099e857cf328dd031f91e7acfac7c804e65f3673/assets/playhead.svg" alt="Playhead: three callers feed an inbox; their sentences wait in queue 1, are thought in batches on the GPU, wait as windows in queue 2, are decoded in batches, and each window returns to its own caller's outbox. On the right, one turn of the loop as an algorithm." width="100%">
</p>

One background loop called Playhead owns the GPU and keeps two queues, both
strictly first come, first served:

- **Queue 1, before the model:** sentences waiting to be thought. A caller's text
  is cut into sentences, and all of them join the back of the queue in order.
- **Queue 2, before the decoder:** windows waiting to become audio. When a sentence
  has been thought, its windows join the back of this queue.

Each turn, Playhead:

1. Plans everything that arrived during the last turn, so every sentence's
   length is known.
2. Thinks up to one batch of sentences from the front of queue 1.
3. Decodes up to one batch of windows from the front of queue 2.
4. Hands each caller their audio, in order, with each sentence's pause after it.
   `stream()` hands it to you right away; `say()` returns when the last one is in.

The batch size is measured for your GPU by `best_batch_size()`, for example 16.
A batch is shared by however many callers are at the front of the queue, and
whatever does not fit stays at the front for the next turn.

Turns repeat every few milliseconds while there is work. New callers join the
queues while the GPU is busy, Playhead never waits for a batch to fill up, and it
sleeps when there is nothing to do.

## Windows

A sentence is decoded in windows of four seconds, each with eight frames of the
neighbouring audio on either side, so the joins are seamless. A stream's first
sentence starts with a one-second window, so its first audio comes early. `say()`
returns once all of a text's audio is back; `stream()` hands each window over as
soon as it is decoded.

On a GPU, every window is padded to one of two decoder sizes, 48 or 120 frames,
and a decode batch holds windows of one size: it stops at the first window of
another size, which goes first in the next turn. Nothing is reordered. This keeps
a stream's one-second window from being stretched to four seconds, and keeps the
number of shapes small for the graphs of `lightning()`.

On a CPU, windows are not padded to fixed sizes, but a decode batch still never
mixes windows of one second or less with longer ones. It stops at the first window
of the other kind, in the same way, so a stream's first window is not padded to
four seconds and does not wait for them.

## Batches on the fast path

`lightning()` records graphs at batch sizes 1, 2, 4 and every multiple of 8 up to
the batch size, and each batch is padded only to the nearest of them. A lone
stream's first window runs as a batch of one; a full queue runs as a full batch.

## Long texts, hang-ups and failures

A long text queues all of its sentences, so callers behind it wait for them: cut
very long inputs before sending them if that matters to you.

Closing a stream early (for example, when a caller hangs up) drops its remaining
work from the queues.

If a batch fails (for example, out of memory), only the callers in that batch get
the error; Playhead keeps serving everyone else.

## The same audio

Because sentences and windows from different callers share GPU passes, the last
digits of the audio can differ from a run alone. On an RTX PRO 6000 the difference
measured about 60 dB quieter than the speech, which is inaudible; the tests require
at least 40 dB.

## Concurrent streams

On one RTX PRO 6000, 64 streams started at the same instant made 887 seconds of
audio in 0.74 seconds, and every one matched its text said alone.

To measure call times with many `say()` callers on your GPU, see the
[load test](../PERFORMANCE.md#many-callers).
