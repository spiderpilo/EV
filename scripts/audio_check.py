"""Try and tune turn detection and barge-in with your own voice.

    python -m scripts.audio_check turn       # speak (try pausing mid-sentence); shows endpointing decisions
    python -m scripts.audio_check selftest   # EV talks, you stay silent: she must NOT interrupt herself
    python -m scripts.audio_check barge      # EV talks; interrupt her; shows how fast she stopped + what she heard

Uses the same settings as EV (ev/config.py: AEC_*, TURN_*, VAD_*, BARGE_IN_*). Echo cancellation is
set up exactly as at startup and removed on exit.
"""
import sys
import time

from ev import config as cfg
from ev.audio import aec
from ev.audio.barge_in import BargeInMonitor
from ev.audio.listener import build_listener
from ev.audio.stt import SpeechToText
from ev.audio.turn import looks_complete
from ev.audio.vad import SileroVAD

PARAGRAPH = (
    "Hello Piolo. I have finished setting up the new project and created the files you asked for. "
    "Everything is in the documents folder, and the tests all passed on the first run. "
    "Let me know what you would like to work on next, and I will get started right away."
)


def _monitor():
    return BargeInMonitor(SileroVAD(), cfg.BARGE_IN_THRESHOLD, cfg.BARGE_IN_MIN_SPEECH_MS,
                          cfg.BARGE_IN_GRACE_MS, cfg.BARGE_IN_PREROLL_MS)


def turn():
    listener, stt = build_listener(), SpeechToText()

    def check(audio):
        text = stt.transcribe(audio)
        ok = looks_complete(text)
        print(f"  [CHECK] {text!r} -> {'sounds finished' if ok else 'unfinished, still waiting'}")
        return ok

    listener.set_completion_check(check)
    print("\nSpeak now. Try a full sentence, then one where you pause after 'and…' or 'using…'.")
    t = time.monotonic()
    audio = listener.record()
    print(f"Recorded {len(audio) / 16000:.1f}s in {time.monotonic() - t:.1f}s")
    print(f"Transcript: {stt.transcribe(audio)!r}")


def _tts(monitor):
    from ev.tts.synthesizer import TextToSpeech
    return TextToSpeech(barge_in=monitor)


def selftest(echo_cancel):
    tts = _tts(_monitor())
    print("\nEV will talk for ~16s. Stay silent and keep the room quiet.")
    t = time.monotonic()
    tts.speak(PARAGRAPH)
    if tts.interrupted:
        print(f"\nFAIL: EV interrupted herself after {time.monotonic() - t:.1f}s. "
              + ("Echo cancellation is on, so raise BARGE_IN_THRESHOLD or BARGE_IN_MIN_SPEECH_MS."
                 if echo_cancel else "Echo cancellation is off. Use AEC_MODE = 'auto' (or headphones)."))
    else:
        print(f"\nPASS: EV spoke all {time.monotonic() - t:.1f}s without interrupting herself.")


def barge(listener_stt):
    listener, stt = listener_stt
    tts = _tts(_monitor())
    print("\nEV will talk. Start speaking over her after a few seconds, e.g. 'wait, I have a question about the tests'.")
    t = time.monotonic()
    tts.speak(PARAGRAPH)
    if not tts.interrupted:
        print(f"\nEV finished without being interrupted ({time.monotonic() - t:.1f}s). "
              "Try speaking louder or closer to the mic, or lower BARGE_IN_THRESHOLD / BARGE_IN_MIN_SPEECH_MS.")
        return
    print(f"\nInterrupted {time.monotonic() - t:.1f}s after she started. Keep talking: finishing your sentence...")
    audio = listener.record(preroll=tts.take_interrupt_audio())
    print(f"Captured {len(audio) / 16000:.1f}s including your first words. Transcript: {stt.transcribe(audio)!r}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode not in ("turn", "selftest", "barge"):
        print(__doc__)
        return 2

    echo_cancel = aec.configure(cfg.AEC_MODE, cfg.AEC_SOURCE_NAME, cfg.AEC_SINK_NAME, cfg.AEC_ARGS)
    print(f"Echo cancellation: {'on' if echo_cancel else 'off'}")
    try:
        if mode == "turn":
            turn()
        elif mode == "selftest":
            selftest(bool(echo_cancel))
        else:
            listener, stt = build_listener(), SpeechToText()
            listener.set_completion_check(lambda a: looks_complete(stt.transcribe(a)))
            barge((listener, stt))
    finally:
        if echo_cancel:
            echo_cancel.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
