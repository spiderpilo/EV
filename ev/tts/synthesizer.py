import re
import subprocess
import platform

import numpy as np
import sounddevice as sd

from ev.config import TTS_DEVICE, TTS_VOICE
from ev.tts.player import InterruptiblePlayer


def _clean_for_speech(text: str) -> str:
    """Strip markdown so TTS reads clean spoken text, not symbols."""
    # Remove fenced code blocks entirely — code doesn't speak well
    text = re.sub(r"```[\s\S]*?```", "...see the code above...", text)
    # Remove inline code backticks but keep the content
    text = re.sub(r"`([^`]+)`", r"\1", text)
    # Remove markdown bold/italic markers
    text = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", text)
    # Remove markdown headers (#, ##, etc.)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # Collapse extra whitespace
    text = re.sub(r"\n{2,}", " ", text)
    return text.strip()

SAMPLE_RATE = 24000
# Synthesize a sentence at a time, so she starts talking before the whole reply is ready
_SENTENCE_BREAK = r"(?<=[.!?])\s+|\n+"


class TextToSpeech:
    def __init__(self, barge_in=None):
        """`barge_in`: optional BargeInMonitor. While EV speaks it listens for the user talking over
        her; on interruption playback is cut and the remaining speech of that reply is skipped."""
        self._system = platform.system()
        self._pipeline = None
        self._player = InterruptiblePlayer(SAMPLE_RATE)
        self.barge_in = barge_in
        self._interrupted = False
        self._interrupt_audio: np.ndarray | None = None
        try:
            from kokoro import KPipeline
            self._pipeline = KPipeline(lang_code='a', device=TTS_DEVICE)
            print(f"  Kokoro TTS loaded. Voice: {TTS_VOICE}")
        except Exception as e:
            print(f"  Kokoro not available: {e}")

    def chime(self):
        sr = 44100
        notes = [523.25, 659.25, 783.99]  # C5, E5, G5
        note_dur = 0.12
        gap = 0.03
        clips = []
        for freq in notes:
            t = np.linspace(0, note_dur, int(sr * note_dur), False)
            wave = np.sin(2 * np.pi * freq * t)
            fade = np.linspace(1.0, 0.0, len(t)) ** 2
            clips.append((wave * fade * 0.4).astype(np.float32))
            clips.append(np.zeros(int(sr * gap), dtype=np.float32))
        audio = np.concatenate(clips)
        sd.play(audio, samplerate=sr)
        sd.wait()

    @property
    def interrupted(self) -> bool:
        return self._interrupted

    def take_interrupt_audio(self) -> np.ndarray | None:
        """Call when starting to listen. Returns what the user said while interrupting (if anything)
        and re-arms speech, which stays muted from an interruption until this is called."""
        audio, self._interrupt_audio = self._interrupt_audio, None
        self._interrupted = False
        return audio

    def speak(self, text: str):
        if self._interrupted:
            return                      # user cut EV off; don't keep talking over them
        text = _clean_for_speech(text)
        if not text:
            return
        if self._pipeline:
            try:
                chunks = (np.asarray(audio, dtype=np.float32)
                          for _, _, audio in self._pipeline(text, voice=TTS_VOICE, split_pattern=_SENTENCE_BREAK))
                self._play(chunks)
            except Exception as e:
                print(f"  [TTS ERROR] {e}")
        elif self._system == "Darwin":
            subprocess.run(["say", text], check=True)
        else:
            print(f"  EV says: {text}")

    def _play(self, chunks) -> None:
        monitor = self.barge_in
        if monitor is not None:
            try:
                monitor.start()
            except Exception as e:      # e.g. mic busy: speak without barge-in rather than fail
                print(f"  [BARGE-IN] disabled for this reply: {e}")
                monitor = None
        try:
            self._player.play(chunks, should_stop=monitor.triggered.is_set if monitor else None)
        finally:
            captured = monitor.stop() if monitor else None
        if monitor is not None and monitor.triggered.is_set():
            self._interrupted = True
            self._interrupt_audio = captured
            print("  [BARGE-IN] Interrupted by user.")
