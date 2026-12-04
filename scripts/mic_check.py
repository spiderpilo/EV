"""Diagnose EV's speech capture: python -m scripts.mic_check

Records 5 seconds while you speak normally, then shows the levels EV's recorder/STT
thresholds see and what Whisper transcribes.
"""
import time

import numpy as np
import sounddevice as sd

from ev.audio import listener as L
from ev.audio import stt as S
from ev.config import SAMPLE_RATE


def main():
    print(f"Input device: {sd.query_devices(kind='input')['name']}")
    for n in (3, 2, 1):
        print(f"Speak normally in {n}...")
        time.sleep(1)
    print(">>> SPEAK NOW (5s): say a full sentence like 'what is the weather like today'")
    audio = sd.rec(int(5 * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
    sd.wait()
    audio = audio.flatten()

    step = SAMPLE_RATE // 10
    rms = np.array([np.sqrt(np.mean(audio[i:i + step] ** 2)) for i in range(0, len(audio) - step, step)])
    print(f"\nPer-100ms RMS: min={rms.min():.4f}  median={np.median(rms):.4f}  max={rms.max():.4f}  peak={np.abs(audio).max():.3f}")
    print(f"Chunks >= listener threshold ({L._SPEECH_RMS}): {(rms >= L._SPEECH_RMS).sum()} of {len(rms)}")
    print(f"Loudest-chunk RMS {S._loudest_chunk_rms(audio):.4f} vs STT gate {S._RMS_THRESHOLD}")
    if np.abs(audio).max() >= 0.99:
        print("WARNING: clipping — input gain is too high.")
    if rms.max() < L._SPEECH_RMS:
        print("=> Speech never crosses the threshold: raise mic gain (pavucontrol / `wpctl`) or lower _SPEECH_RMS.")
    if np.abs(audio).max() < 0.2:
        print("NOTE: input is quiet (peak < 0.2). EV compensates, but raising mic gain will improve accuracy.")

    print("\nTranscribing...")
    print(f"Whisper heard: {S.SpeechToText().transcribe(audio)!r}")


if __name__ == "__main__":
    main()
