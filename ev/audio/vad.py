"""Silero VAD wrapper: per-frame speech probability."""
from __future__ import annotations

import numpy as np

FRAME_SAMPLES = 512          # Silero's required frame size at 16 kHz
FRAME_MS = FRAME_SAMPLES / 16000 * 1000   # 32 ms


class SileroVAD:
    """Stateful: feed consecutive 512-sample frames. Use one instance per audio stream."""

    def __init__(self):
        import torch
        from silero_vad import load_silero_vad

        self._torch = torch
        self._model = load_silero_vad(onnx=True)   # CPU/onnxruntime, ~0.1 ms per frame

    def reset(self) -> None:
        self._model.reset_states()

    def prob(self, frame: np.ndarray) -> float:
        with self._torch.no_grad():
            return float(self._model(self._torch.from_numpy(np.ascontiguousarray(frame, dtype=np.float32)), 16000))


def iter_frames(audio: np.ndarray):
    """Yield whole 512-sample frames (a trailing partial frame is dropped)."""
    for i in range(0, len(audio) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
        yield audio[i:i + FRAME_SAMPLES]
