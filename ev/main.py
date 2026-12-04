import re
import signal
import sys
import threading
from pathlib import Path

from ev.wake_word.detector import WakeWordDetector
from ev.agent.loop import build_agent
from ev.agent.prompt import build_system_prompt
from ev.agent.tools import Frontend, Toolbox
from ev.audio import aec
from ev.audio.barge_in import BargeInMonitor
from ev.audio.listener import build_listener
from ev.audio.turn import looks_complete
from ev.audio.vad import SileroVAD
from ev.audio.stt import SpeechToText
from ev.audio.speaker_verify import SpeakerVerifier
from ev.vision.face_recognition import FaceRecognizer
from ev.brain import load_brain
from ev.brain.ollama import BrainError
from ev.tts.synthesizer import TextToSpeech
from ev.shell.executor import run_command
from ev.shell.shortcuts import exact_shortcut
from ev.coding.service import CodingService
from ev.coding.voice import is_affirmative
from ev import config as cfg
from ev.config import LISTEN_DURATION_SEC, INTRO_TRIGGERS, INTRO_SCRIPT
from ev.logger import ConversationLogger
from ev.ui import state as ev_state

CODE_PATTERN = re.compile(r"```(?:\w*\n)?([\s\S]*?)```")

def _push_code(response: str) -> None:
    """If the response contains a code block, send it to the pet panel."""
    match = CODE_PATTERN.search(response)
    ev_state.set_code(match.group(1).strip() if match else "")


def _ask_by_voice(prompt, listener, stt, speaker, tts) -> str:
    """Speak a question and return the verified owner's transcribed answer ("" otherwise)."""
    tts.speak(prompt)
    audio = listener.record(duration=LISTEN_DURATION_SEC, preroll=tts.take_interrupt_audio())
    is_owner, _ = speaker.verify(audio)
    if not is_owner:
        return ""
    answer = stt.transcribe(audio)
    print(f"  Answer: \"{answer}\"")
    return answer


def _confirm_by_voice(prompt, listener, stt, speaker, tts) -> bool:
    """Ask a yes/no question aloud. Only the verified owner's clear 'yes' counts."""
    return is_affirmative(_ask_by_voice(prompt, listener, stt, speaker, tts))


def _say(text: str, tts) -> None:
    print(f"  [EV]: {text}")
    ev_state.set_state("speaking", text)
    tts.speak(text)


def _run_shortcut(shortcut, tts) -> str:
    command, reply = shortcut
    print(f"  [SHORTCUT] {command}")
    if reply:
        _say(reply, tts)
        run_command(command)
    else:
        _, reply = run_command(command)
        _say(reply, tts)
    return reply


def _voice_agent(brain, coding_service, listener, stt, speaker, tts):
    def say(text: str) -> None:
        _say(text, tts)
        ev_state.set_state("thinking")

    frontend = Frontend(
        note=lambda text: print(f"  {text}"),
        say=say,
        confirm=lambda prompt: _confirm_by_voice(prompt, listener, stt, speaker, tts),
        show_code=_push_code,
        show_image=ev_state.set_image,
    )
    return build_agent(brain, Toolbox(frontend, coding_service), build_system_prompt(voice=True, cwd=Path.home()))


def conversation_session(listener, stt, speaker, face, tts, agent, logger):
    """Keep listening and responding until silence is detected."""
    while True:
        listener.flush()
        audio = listener.record(preroll=tts.take_interrupt_audio())

        is_owner_voice, voice_score = speaker.verify(audio)
        print(f"  Voice verification: {'PASS' if is_owner_voice else 'FAIL'} (score: {voice_score:.3f})")

        frame = face.capture_frame()
        is_owner_face, face_status = face.recognize(frame)
        print(f"  Face recognition: {face_status} ({'PASS' if is_owner_face else 'FAIL'})")

        if not is_owner_voice and not is_owner_face:
            print("  Identity not confirmed. Ignoring.")
            tts.speak("Sorry, I don't recognize you.")
            continue

        text = stt.transcribe(audio)
        print(f"  You said: \"{text}\"")

        if not text or text.strip() in ("", ".", ".."):
            print("  No speech detected. Returning to idle.")
            return

        text_lower = text.strip().lower().rstrip(".")

        shortcut = exact_shortcut(text)
        if text_lower in INTRO_TRIGGERS:
            reply = INTRO_SCRIPT
            _say(reply, tts)
        elif shortcut:
            reply = _run_shortcut(shortcut, tts)
        else:
            ev_state.set_code("")
            ev_state.set_image("")
            ev_state.set_state("thinking")
            reply = agent.respond(text)
            _say(reply, tts)
        ev_state.set_state("listening")
        logger.log(text, reply)


def _build_barge_in(echo_cancel):
    """Barge-in needs echo cancellation (or headphones); otherwise EV would interrupt herself."""
    if not cfg.BARGE_IN_ENABLED:
        return None
    if echo_cancel is None and cfg.BARGE_IN_REQUIRE_AEC:
        print("  Barge-in: off (no echo cancellation; set BARGE_IN_REQUIRE_AEC = False if using headphones)")
        return None
    try:
        monitor = BargeInMonitor(
            SileroVAD(), cfg.BARGE_IN_THRESHOLD, cfg.BARGE_IN_MIN_SPEECH_MS,
            cfg.BARGE_IN_GRACE_MS, cfg.BARGE_IN_PREROLL_MS,
        )
    except Exception as e:
        print(f"  Barge-in: off ({e})")
        return None
    print("  Barge-in: on — speak over EV to interrupt her")
    return monitor


def ev_loop():
    print("=" * 50)
    print("  EV — Virtual Assistant")
    print("=" * 50)

    print("\n[1/6] Initializing audio listener...")
    echo_cancel = aec.configure(cfg.AEC_MODE, cfg.AEC_SOURCE_NAME, cfg.AEC_SINK_NAME)
    if echo_cancel:
        print("  Echo cancellation: on (PipeWire WebRTC)")
    listener = build_listener()

    print("[2/6] Loading wake word detector...")
    wake_word = WakeWordDetector()

    print("[3/6] Loading speech-to-text (Whisper)...")
    stt = SpeechToText()
    if cfg.TURN_SMART_ENDPOINTING:
        # After a short pause, transcribe what was said and end the turn only if it sounds finished.
        listener.set_completion_check(lambda audio: looks_complete(stt.transcribe(audio)))

    print("[4/6] Loading speaker verification...")
    speaker = SpeakerVerifier()
    if not speaker.is_enrolled:
        print("  WARNING: No voice enrolled. Run `python -m scripts.enroll_voice` first.")

    print("[5/6] Loading face recognition...")
    face = FaceRecognizer()
    if not face.is_enrolled:
        print("  WARNING: No face enrolled. Run `python -m scripts.enroll_face` first.")

    print("[6/6] Loading LLM brain...")
    brain = load_brain()

    tts = TextToSpeech(barge_in=_build_barge_in(echo_cancel))
    agent = _voice_agent(brain, CodingService.default(), listener, stt, speaker, tts)
    agent.warm_up()
    logger = ConversationLogger()

    print("\n" + "=" * 50)
    print("  EV is ready. Say 'EV' to activate!")
    print("=" * 50 + "\n")

    ev_state.set_state("idle")
    greeted = False

    try:
        while True:
            # Break out of the generator when wake word fires so its InputStream
            # is fully closed before record() opens a new one (prevents doubling).
            for chunk in listener.stream_chunks(chunk_duration=0.5):
                if wake_word.detect(chunk):
                    break

            print("\n[EV] Wake word detected! Listening...")
            ev_state.set_state("listening")

            if not greeted:
                tts.speak("Hello Piolo")
                greeted = True
            else:
                tts.chime()

            listener.flush()
            try:
                conversation_session(listener, stt, speaker, face, tts, agent, logger)
            except BrainError as e:
                print(f"  [BRAIN] {e}")
                tts.speak("Sorry, I can't think right now. The details are in the terminal.")

            ev_state.set_state("idle")
            ev_state.set_code("")
            ev_state.set_image("")
            listener.cooldown()
            wake_word.reset()
    finally:
        face.release()
        if echo_cancel:
            echo_cancel.unload()


def main():
    try:
        from PyQt6.QtWidgets import QApplication
        from ev.ui.pet import DesktopPet

        app = QApplication(sys.argv)
        app.setQuitOnLastWindowClosed(False)

        pet = DesktopPet()
        pet.show()

        def qt_shutdown(sig, frame):
            print("\n\nShutting down EV...")
            app.quit()

        signal.signal(signal.SIGINT, qt_shutdown)

        t = threading.Thread(target=ev_loop, daemon=True)
        t.start()

        sys.exit(app.exec())

    except ImportError:
        print("PyQt6 not found — running without desktop pet.")
        print("Install with: pip install PyQt6\n")

        def headless_shutdown(sig, frame):
            print("\n\nShutting down EV...")
            sys.exit(0)

        signal.signal(signal.SIGINT, headless_shutdown)
        ev_loop()


if __name__ == "__main__":
    main()
