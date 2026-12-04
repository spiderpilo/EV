import hashlib

import numpy as np
from faster_whisper import WhisperModel

from ev.config import WHISPER_MODEL

# Minimum loudest-100ms RMS to bother transcribing — filters dead silence and mic noise.
# Measured per chunk, not over the whole clip: trailing silence would dilute a whole-clip mean.
_RMS_THRESHOLD = 0.005
_CHUNK_SAMPLES = 1600  # 100 ms at 16 kHz
# Quiet mics: scale peak up to this level (gain capped so pure noise isn't blown up)
_TARGET_PEAK = 0.5
_MAX_GAIN = 20.0
# Whisper segments above this no-speech probability are hallucinations
_NO_SPEECH_THRESHOLD = 0.6


def _loudest_chunk_rms(audio: np.ndarray) -> float:
    if len(audio) < _CHUNK_SAMPLES:
        return float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0
    n = len(audio) // _CHUNK_SAMPLES
    chunks = audio[: n * _CHUNK_SAMPLES].reshape(n, _CHUNK_SAMPLES)
    return float(np.sqrt((chunks ** 2).mean(axis=1)).max())


class SpeechToText:
    def __init__(self):
        self._model = WhisperModel(
            WHISPER_MODEL, device="cpu", compute_type="int8"
        )
        self._last: tuple[str, str] | None = None   # (audio digest, transcript)

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe; remembers the last result so re-transcribing identical audio is free.

        (Turn detection transcribes a candidate utterance to judge whether it sounds finished; when it
        was, the conversation loop asks for the same audio again and gets the cached text.)
        """
        audio = audio.astype(np.float32)
        digest = hashlib.blake2b(audio.tobytes(), digest_size=16).hexdigest()
        if self._last is not None and self._last[0] == digest:
            return self._last[1]
        text = self._transcribe(audio)
        self._last = (digest, text)
        return text

    def _transcribe(self, audio: np.ndarray) -> str:
        if _loudest_chunk_rms(audio) < _RMS_THRESHOLD:
            return ""

        peak = float(np.abs(audio).max())
        if 0 < peak < _TARGET_PEAK:
            audio = audio * min(_TARGET_PEAK / peak, _MAX_GAIN)

        segments, _ = self._model.transcribe(
            audio,
            language="en",
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )
        words = []
        for s in segments:
            if s.no_speech_prob < _NO_SPEECH_THRESHOLD:
                words.append(s.text)
        return " ".join(words).strip()
