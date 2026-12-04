"""Barge-in: detect the user talking over EV so playback can be cut and the user heard.

`BargeInDetector` is pure logic (unit-testable). `BargeInMonitor` wraps it with a mic stream + VAD
that runs only while EV is speaking. It relies on an echo-cancelled mic (see aec.py); on a raw mic
EV's own voice would trigger it.
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque

import numpy as np

from ev.audio.vad import FRAME_MS, FRAME_SAMPLES


class BargeInDetector:
    def __init__(self, threshold: float, min_speech_ms: float, grace_ms: float = 0.0,
                 frame_ms: float = FRAME_MS):
        self._threshold = threshold
        self._min_speech_ms = min_speech_ms
        self._grace_ms = grace_ms
        self._frame_ms = frame_ms
        self.reset()

    def reset(self) -> None:
        self._elapsed = 0.0
        self._speech_ms = 0.0

    def feed(self, prob: float) -> bool:
        """True once speech has been sustained long enough to count as an interruption."""
        self._elapsed += self._frame_ms
        if self._elapsed < self._grace_ms:      # echo canceller still adapting
            return False
        if prob >= self._threshold:
            self._speech_ms += self._frame_ms
        else:                                    # leaky: brief dips inside a word don't reset us
            self._speech_ms = max(0.0, self._speech_ms - 2 * self._frame_ms)
        return self._speech_ms >= self._min_speech_ms


class BargeInMonitor:
    """Listens on the mic while EV talks. `triggered` is set on interruption; `stop()` returns the
    audio heard from a little before the trigger onward (or None), to seed the next recording."""

    def __init__(self, vad, threshold: float, min_speech_ms: float, grace_ms: float,
                 preroll_ms: float, device=None):
        self._vad = vad
        self._detector = BargeInDetector(threshold, min_speech_ms, grace_ms)
        self._preroll_frames = max(1, int(preroll_ms / FRAME_MS))
        self._device = device
        self.triggered = threading.Event()
        self.triggered_at: float | None = None     # time.monotonic() of the interruption, for diagnostics
        self._queue: queue.Queue[np.ndarray] = queue.Queue()
        self._stop = threading.Event()
        self._stream = None
        self._thread: threading.Thread | None = None
        self._captured: list[np.ndarray] = []

    def start(self) -> None:
        import sounddevice as sd

        self.triggered.clear()
        self.triggered_at = None
        self._stop.clear()
        self._captured = []
        self._queue = queue.Queue()
        self._detector.reset()
        self._vad.reset()
        self._stream = sd.InputStream(
            samplerate=16000, channels=1, dtype="float32", blocksize=FRAME_SAMPLES, device=self._device,
            callback=lambda indata, frames, t, status: self._queue.put(indata.copy().flatten()),
        )
        self._stream.start()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        recent: deque[np.ndarray] = deque(maxlen=self._preroll_frames)
        while not self._stop.is_set():
            try:
                frame = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if self.triggered.is_set():
                self._captured.append(frame)
                continue
            recent.append(frame)
            if self._detector.feed(self._vad.prob(frame)):
                self._captured = list(recent)
                self.triggered_at = time.monotonic()
                self.triggered.set()

    def stop(self) -> np.ndarray | None:
        self._stop.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if not self.triggered.is_set() or not self._captured:
            return None
        return np.concatenate(self._captured)
