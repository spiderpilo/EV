"""Streaming, interruptible audio playback.

Chunks are played as the TTS produces them (so speech starts after the first sentence rather than
after the whole reply) and playback can be cut within one audio block when `should_stop()` fires.
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Callable, Iterable

import numpy as np
import sounddevice as sd

_END = object()
_BLOCK_SEC = 0.02
_FADE_SAMPLES = 480      # ~20 ms at 24 kHz: avoids a click when cutting off


class InterruptiblePlayer:
    def __init__(self, sample_rate: int, device=None):
        self._sr = sample_rate
        self._device = device

    def play(self, chunks: Iterable[np.ndarray],
             should_stop: Callable[[], bool] | None = None) -> bool:
        """Play chunks in order. Returns True if playback was cut short by should_stop()."""
        q: queue.Queue = queue.Queue(maxsize=6)
        stop = threading.Event()
        finished = threading.Event()
        state = _State()

        def produce():
            try:
                for chunk in chunks:
                    if not _put(q, np.asarray(chunk, dtype=np.float32), stop):
                        return
            except Exception as e:                        # synthesis failed mid-way
                print(f"  [TTS ERROR] {e}")
            finally:
                _put(q, _END, stop)

        threading.Thread(target=produce, daemon=True).start()

        try:                                              # wait for the first audio before opening the device
            first = q.get(timeout=60)
        except queue.Empty:
            stop.set()
            return False
        if first is _END:
            return False
        state.cur = first

        def callback(outdata, frames, time_info, status):
            fill_block(state, q, stop, outdata[:, 0], frames)
            if state.done:
                raise sd.CallbackStop

        # Explicit 20 ms blocks: some devices (e.g. the echo-cancel sink) otherwise call back every ~1 ms,
        # and that Python-callback load starves the mic stream while the TTS is synthesizing.
        stream = sd.OutputStream(samplerate=self._sr, channels=1, dtype="float32", device=self._device,
                                 blocksize=int(self._sr * _BLOCK_SEC), callback=callback,
                                 finished_callback=finished.set)
        interrupted = False
        try:
            stream.start()
            # Completion is detected from our own callback (state.done) rather than PortAudio's
            # finished_callback, which never fires on virtual sinks such as the echo-cancel sink.
            while not (finished.is_set() or state.done):
                finished.wait(0.02)
                if should_stop is not None and not stop.is_set() and should_stop():
                    stop.set()                            # callback fades out and finishes
                    interrupted = True
            if not finished.is_set():
                time.sleep(stream.latency + 0.1)          # let the last buffered audio play out
        finally:
            stop.set()
            stream.abort()                                # stop() would wait for a drain that may never be reported
            stream.close()
        return interrupted


class _State:
    def __init__(self):
        self.cur: np.ndarray | None = None
        self.pos = 0
        self.done = False
        self.fading = False


def fill_block(state: _State, q: queue.Queue, stop: threading.Event, out: np.ndarray, frames: int) -> None:
    """Fill one output block. Separated from the stream callback so it can be tested directly."""
    out[:] = 0.0
    if stop.is_set() and not state.fading:
        # Cut: fade whatever is currently playing over a few ms, then finish.
        state.fading = True
        n = min(frames, _FADE_SAMPLES)
        if state.cur is not None and state.pos < len(state.cur):
            seg = state.cur[state.pos:state.pos + n]
            out[:len(seg)] = seg * np.linspace(1.0, 0.0, len(seg), dtype=np.float32)
        state.done = True
        return

    filled = 0
    while filled < frames:
        if state.cur is None or state.pos >= len(state.cur):
            try:
                item = q.get_nowait()
            except queue.Empty:
                return                                    # synthesis behind playback: brief silence
            if item is _END:
                state.done = True
                return
            state.cur, state.pos = item, 0
        n = min(frames - filled, len(state.cur) - state.pos)
        out[filled:filled + n] = state.cur[state.pos:state.pos + n]
        state.pos += n
        filled += n


def _put(q: queue.Queue, item, stop: threading.Event) -> bool:
    while not stop.is_set():
        try:
            q.put(item, timeout=0.1)
            return True
        except queue.Full:
            continue
    return False
