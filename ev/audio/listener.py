import queue
import time
import numpy as np
import sounddevice as sd

from ev.audio.turn import CHECK, ENDED, TurnConfig, TurnDetector
from ev.audio.vad import FRAME_MS, FRAME_SAMPLES, iter_frames
from ev.config import SAMPLE_RATE, AUDIO_CHANNELS

# VAD recording parameters
_CHUNK_MS       = 100    # chunk size in ms
_SPEECH_RMS     = 0.006  # RMS threshold to consider a chunk as speech (room noise floor ≈ 0.001)
_SILENCE_AFTER  = 1.8    # seconds of silence before stopping
_MAX_DURATION   = 30.0   # hard cap so EV doesn't listen forever


class _Utterance:
    """Accumulates frames and returns the recording trimmed to [preroll before speech, trailing after]."""

    def __init__(self, threshold: float, preroll_ms: float, trailing_ms: float):
        self._threshold = threshold
        self._pre = max(0, int(preroll_ms / FRAME_MS))
        self._trail = max(0, int(trailing_ms / FRAME_MS))
        self._frames: list[np.ndarray] = []
        self._first: int | None = None
        self._last: int | None = None

    def add(self, frame: np.ndarray, prob: float) -> None:
        if prob >= self._threshold:
            if self._first is None:
                self._first = len(self._frames)
            self._last = len(self._frames)
        self._frames.append(frame)

    def audio(self) -> np.ndarray:
        if not self._frames:
            return np.zeros(FRAME_SAMPLES, dtype=np.float32)
        if self._first is None:                      # nobody spoke: hand back just the tail, not the whole wait
            return np.concatenate(self._frames[-int(1000 / FRAME_MS):])
        start = max(0, self._first - self._pre)
        end = min(len(self._frames), self._last + 1 + self._trail)
        return np.concatenate(self._frames[start:end])


class AudioListener:
    def __init__(self, vad=None):
        """`vad`: a SileroVAD for neural turn detection; None falls back to the volume-based recorder."""
        self._sample_rate = SAMPLE_RATE
        self._channels = AUDIO_CHANNELS
        self._queue: queue.Queue[np.ndarray] = queue.Queue()
        self._vad = vad
        self._completion_check = None

    def set_completion_check(self, fn) -> None:
        """fn(audio) -> bool: does what was said so far sound finished? Enables smart endpointing."""
        self._completion_check = fn

    def _callback(self, indata, frames, time_info, status):
        self._queue.put(indata.copy())

    def stream_chunks(self, chunk_duration: float = 0.5):
        chunk_size = int(self._sample_rate * chunk_duration)
        with sd.InputStream(
            samplerate=self._sample_rate,
            channels=self._channels,
            dtype="float32",
            blocksize=chunk_size,
            callback=self._callback,
        ):
            while True:
                chunk = self._queue.get()
                yield chunk.flatten()

    def flush(self):
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except Exception:
                break

    def cooldown(self, seconds: float = 2.0):
        """Sleep then flush — lets openwakeword's sliding window age out."""
        time.sleep(seconds)
        self.flush()

    def record(self, duration: float | None = None, preroll: np.ndarray | None = None) -> np.ndarray:
        """Record one utterance and return it as 16 kHz mono float32.

        `duration` is a hard cap in seconds. `preroll` is audio already heard (e.g. the words that
        interrupted EV) which is treated as the start of the utterance.
        """
        if self._vad is not None:
            return self._record_vad(duration, preroll)
        return self._record_rms(duration, preroll)

    # ------------------------------------------------------------------ #
    #  Neural VAD + smart endpointing                                      #
    # ------------------------------------------------------------------ #

    def _record_vad(self, duration: float | None, preroll: np.ndarray | None) -> np.ndarray:
        from ev import config

        cfg = TurnConfig.from_config(duration)
        # Smart endpointing needs a completeness checker; without one, fall back to the fixed hard timeout
        # rather than ending at the first short pause.
        cfg.smart_endpointing = cfg.smart_endpointing and self._completion_check is not None
        detector = TurnDetector(cfg)
        utt = _Utterance(cfg.speech_threshold, config.TURN_PREROLL_MS, config.TURN_TRAILING_MS)
        self._vad.reset()
        frames_q: queue.Queue[np.ndarray] = queue.Queue()
        seeded = iter(iter_frames(preroll)) if preroll is not None and len(preroll) else iter(())

        print("  Listening...")
        reason = "no_audio"
        started_at = time.monotonic()
        with sd.InputStream(
            samplerate=self._sample_rate, channels=self._channels, dtype="float32",
            blocksize=FRAME_SAMPLES,
            callback=lambda indata, frames, t, status: frames_q.put(indata.copy().flatten()),
        ):
            while True:
                frame = next(seeded, None)
                if frame is None:
                    try:
                        frame = frames_q.get(timeout=1.0)
                    except queue.Empty:
                        break
                prob = self._vad.prob(frame)
                utt.add(frame, prob)
                action = detector.feed(prob)
                if action == CHECK:
                    action = detector.resolve(self._sounds_finished(utt.audio()))
                if action in ENDED:
                    reason = action
                    break

        print(f"  [TURN] {reason} after {time.monotonic() - started_at:.1f}s")
        return utt.audio()

    def _sounds_finished(self, audio: np.ndarray) -> bool:
        if self._completion_check is None:
            return True
        try:
            return bool(self._completion_check(audio))
        except Exception as e:      # never let the heuristic break listening
            print(f"  [TURN] completeness check failed ({e}); ending turn")
            return True

    # ------------------------------------------------------------------ #
    #  Legacy volume-based recorder (TURN_DETECTOR = "rms")                #
    # ------------------------------------------------------------------ #

    def _record_rms(self, duration: float | None, preroll: np.ndarray | None = None) -> np.ndarray:
        chunk_samples = int(self._sample_rate * _CHUNK_MS / 1000)
        silence_chunks_needed = int(_SILENCE_AFTER * 1000 / _CHUNK_MS)
        max_chunks = int((_MAX_DURATION if duration is None else duration) * 1000 / _CHUNK_MS)

        print("  Listening...")
        recorded: list[np.ndarray] = [preroll] if preroll is not None and len(preroll) else []
        silence_count = 0
        started_speaking = bool(recorded)

        with sd.InputStream(
            samplerate=self._sample_rate,
            channels=self._channels,
            dtype="float32",
            blocksize=chunk_samples,
            callback=self._callback,
        ):
            self.flush()
            for _ in range(max_chunks):
                try:
                    chunk = self._queue.get(timeout=1.0)
                except queue.Empty:
                    break

                flat = chunk.flatten()
                recorded.append(flat)
                rms = float(np.sqrt(np.mean(flat ** 2)))

                if rms >= _SPEECH_RMS:
                    started_speaking = True
                    silence_count = 0
                else:
                    if started_speaking:
                        silence_count += 1
                        if silence_count >= silence_chunks_needed:
                            break

        self.flush()
        return np.concatenate(recorded) if recorded else np.zeros(chunk_samples, dtype=np.float32)


def build_listener() -> AudioListener:
    """Create the listener with the turn detector selected in config."""
    from ev import config

    vad = None
    if config.TURN_DETECTOR == "silero":
        try:
            from ev.audio.vad import SileroVAD
            vad = SileroVAD()
            print("  Turn detection: Silero VAD" + (" + smart endpointing" if config.TURN_SMART_ENDPOINTING else ""))
        except Exception as e:
            print(f"  WARNING: Silero VAD unavailable ({e}); using the volume-based recorder.")
    return AudioListener(vad=vad)
