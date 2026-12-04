import re
import shlex
import signal
import sys
import threading

from ev.wake_word.detector import WakeWordDetector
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
from ev.brain.router import CODE, PROJECT, SEARCH, route
from ev.tts.synthesizer import TextToSpeech
from ev.shell.executor import CMD_PATTERN, is_dangerous, run_command
from ev.shell.shortcuts import exact_shortcut, match_shortcut
from ev.search.chatgpt import ask_chatgpt
from ev.codex import CodexError
from ev.image.generator import ImageGenerator, is_image_query
from ev.coding.service import CodingService
from ev.coding.snippet import SnippetError, write_code
from ev.coding.voice import CodingIntent, CodingVoice, is_affirmative, parse_coding_intent
from ev.projects import PROJECT_TRIGGERS, list_projects, match_project, open_project
from ev import config as cfg
from ev.config import LISTEN_DURATION_SEC, TERMINAL_SYSTEM_PROMPT, INTRO_TRIGGERS, INTRO_SCRIPT
from ev.logger import ConversationLogger
from ev.ui import state as ev_state

CODE_PATTERN = re.compile(r"```(?:\w*\n)?([\s\S]*?)```")
TERMINAL_KEYWORDS = ("terminal", "termin")
EXIT_TRIGGERS = ("exit terminal", "exit", "quit", "stop", "leave terminal")


def _push_code(response: str) -> None:
    """If the response contains a code block, send it to the pet panel."""
    match = CODE_PATTERN.search(response)
    ev_state.set_code(match.group(1).strip() if match else "")


def is_terminal_trigger(text: str) -> bool:
    words = text.strip().lower().rstrip(".").split()
    return any(w.startswith(k) for w in words for k in TERMINAL_KEYWORDS) and \
           any(w.startswith("mod") for w in words)


def handle_response(response, brain, tts, context):
    match = CMD_PATTERN.search(response)
    if not match:
        tts.speak(response)
        return

    command = match.group(1).strip()
    spoken_part = CMD_PATTERN.sub("", response).strip()

    if is_dangerous(command):
        msg = f"That command looks dangerous: {command}. I'm not going to run that."
        print(f"  [EV]: {msg}")
        tts.speak(msg)
        return

    print(f"  [SHELL] Running: {command}")
    if spoken_part:
        tts.speak(spoken_part)

    success, output = run_command(command)
    print(f"  [SHELL] Output: {output[:500]}")

    followup = brain.think(
        f"I ran the command: {command}\n\nOutput:\n{output}\n\nSummarize the result briefly for Piolo.",
        context=context,
    )
    print(f"  [EV]: {followup}")
    tts.speak(followup)


def select_project(listener, stt, tts):
    projects = list_projects()
    if not projects:
        tts.speak("I couldn't find any projects in your projects folder.")
        return

    print(f"  [PROJECTS] Found: {', '.join(projects)}")
    tts.speak("Which project?")

    audio = listener.record(duration=LISTEN_DURATION_SEC, preroll=tts.take_interrupt_audio())
    spoken = stt.transcribe(audio).strip()
    print(f"  [PROJECTS] You said: \"{spoken}\"")

    if not spoken:
        tts.speak("I didn't catch that.")
        return

    match = match_project(spoken, projects)
    if not match:
        tts.speak(f"I couldn't find a project matching {spoken}.")
        return

    cmd = open_project(match)
    print(f"  [PROJECTS] Opening: {cmd}")
    tts.speak(f"Opening {match}.")
    run_command(cmd)


def terminal_mode(listener, stt, speaker, brain, tts):
    print("\n  [TERMINAL MODE] Activated — listening for commands...")
    tts.speak("Terminal mode activated.")

    while True:
        audio = listener.record(duration=LISTEN_DURATION_SEC, preroll=tts.take_interrupt_audio())

        is_owner, _ = speaker.verify(audio)
        if not is_owner:
            continue

        text = stt.transcribe(audio)
        text_lower = text.strip().lower().rstrip(".")

        if not text or text_lower in ("", ".", ".."):
            continue

        print(f"  [TERMINAL] You said: \"{text}\"")

        if text_lower in EXIT_TRIGGERS:
            print("  [TERMINAL MODE] Deactivated.")
            tts.speak("Leaving terminal mode.")
            return

        shortcut = match_shortcut(text)
        if shortcut:
            command, reply = shortcut
            print(f"  [SHORTCUT] {command}")
            is_shortcut = True
        else:
            response = brain.think(text, system_prompt=TERMINAL_SYSTEM_PROMPT)
            print(f"  [EV]: {response}")
            match = CMD_PATTERN.search(response)
            if not match:
                tts.speak(response)
                continue
            command, reply, is_shortcut = match.group(1).strip(), None, False

        if is_dangerous(command):
            msg = "That command looks dangerous. I won't run it."
            print(f"  [EV]: {msg}")
            tts.speak(msg)
            continue

        if reply:
            print(f"  [EV]: {reply}")
            tts.speak(reply)
        elif not is_shortcut:
            announce = brain.think(
                f"You are about to run this command: {command}\n"
                "Say ONE short sentence about what you're doing.",
            )
            print(f"  [EV]: {announce}")
            tts.speak(announce)

        print(f"  [SHELL] Running: {command}")
        success, output = run_command(command)
        print(f"  [SHELL] Output: {output[:500]}")

        followup = brain.think(
            f"I ran: {command}\n\nOutput:\n{output}\n\nRead back the result briefly.",
        )
        print(f"  [EV]: {followup}")
        tts.speak(followup)


_MAX_HISTORY_TURNS = 10  # keep last N user+assistant pairs


def _ask_by_voice(prompt, listener, stt, speaker, tts) -> str:
    """Speak a question and return the verified owner's transcribed answer ("" otherwise)."""
    tts.speak(prompt)
    audio = listener.record(duration=LISTEN_DURATION_SEC, preroll=tts.take_interrupt_audio())
    is_owner, _ = speaker.verify(audio)
    if not is_owner:
        return ""
    answer = stt.transcribe(audio)
    print(f"  [CODING] Answer: \"{answer}\"")
    return answer


def _confirm_by_voice(prompt, listener, stt, speaker, tts) -> bool:
    """Ask a yes/no question aloud. Only the verified owner's clear 'yes' counts."""
    return is_affirmative(_ask_by_voice(prompt, listener, stt, speaker, tts))


def _run_shortcut(text, shortcut, tts, logger) -> None:
    command, reply = shortcut
    print(f"  [SHORTCUT] {command}")
    if reply:
        ev_state.set_state("speaking", reply)
        print(f"  [EV]: {reply}")
        tts.speak(reply)
        logger.log(text, reply)
    ev_state.set_state("listening")
    run_command(command)


def _search(text, history, brain, tts, context) -> str:
    tts.speak("Let me check.")
    try:
        return CMD_PATTERN.sub("", ask_chatgpt(text, history, spoken=True))
    except CodexError as e:
        print(f"  [CHATGPT] {e}")
        tts.speak("I couldn't reach ChatGPT, so this is from memory.")
        return brain.think(text, context=context, history=history)


def _write_code(text, history, brain, tts, context) -> str:
    tts.speak("I'll get Claude to write that.")
    try:
        return CMD_PATTERN.sub("", write_code(text, history))
    except SnippetError as e:
        print(f"  [CLAUDE] {e}")
        return "Sorry, Claude couldn't write that. The details are in the terminal."


def conversation_session(listener, stt, speaker, face, brain, tts, image_gen, coding_service, logger):
    """Keep listening and responding until silence is detected."""
    history: list[dict] = []

    def _coding_speak(msg: str) -> None:
        print(f"  [EV]: {msg}")
        ev_state.set_state("speaking", msg)
        tts.speak(msg)
        ev_state.set_state("thinking")

    coding = CodingVoice(
        coding_service,
        speak=_coding_speak,
        confirm=lambda prompt: _confirm_by_voice(prompt, listener, stt, speaker, tts),
        show=print,
        open_editor=lambda path: run_command(f"code {shlex.quote(path)}"),
        listen=lambda prompt: _ask_by_voice(prompt, listener, stt, speaker, tts),
    )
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

        if is_terminal_trigger(text_lower):
            terminal_mode(listener, stt, speaker, brain, tts)
            continue

        if text_lower in INTRO_TRIGGERS:
            ev_state.set_state("speaking", INTRO_SCRIPT)
            print(f"  [EV]: {INTRO_SCRIPT}")
            tts.speak(INTRO_SCRIPT)
            ev_state.set_state("listening")
            logger.log(text, INTRO_SCRIPT)
            continue

        if any(text_lower.startswith(t) for t in PROJECT_TRIGGERS):
            select_project(listener, stt, tts)
            continue

        shortcut = exact_shortcut(text)
        if shortcut:
            _run_shortcut(text, shortcut, tts, logger)
            continue

        context = {
            "face_recognized": is_owner_face,
            "voice_verified": is_owner_voice,
        }

        ev_state.set_state("thinking")
        coding_intent = parse_coding_intent(text, followup=coding.followup_active)
        destination = None
        if coding_intent is None and not is_image_query(text):
            destination = route(brain, text, history)
            print(f"  [ROUTE] {destination}")
            if destination == PROJECT:
                coding_intent = coding.confirm_task(text)
                if coding_intent is None:
                    ev_state.set_state("listening")
                    continue

        if coding_intent:
            print(f"  [CODING] {coding_intent.kind}: {coding_intent.text or coding_intent.name}")
            ev_state.set_state("thinking")
            reply = coding.handle(coding_intent)
            ev_state.set_state("listening")
            logger.log(text, reply)
            history.append({"role": "user", "content": text})
            history.append({"role": "assistant", "content": reply})
            if len(history) > _MAX_HISTORY_TURNS * 2:
                history = history[-_MAX_HISTORY_TURNS * 2:]
            continue

        if is_image_query(text):
            prompt = text.strip().rstrip("?.!")
            print(f"  [IMAGE] Generating: {prompt}")
            ev_state.set_state("thinking")
            tts.speak("Let me get ChatGPT to draw that. Give me half a minute.")
            try:
                path = image_gen.generate(prompt)
                print(f"  [IMAGE] Saved: {path}")
                ev_state.set_image(path)
                reply = "Here you go."
            except Exception as e:
                print(f"  [IMAGE] Generation failed: {e}")
                reply = "Sorry, I couldn't generate that image."
            ev_state.set_state("speaking", reply)
            print(f"  [EV]: {reply}")
            tts.speak(reply)
            ev_state.set_state("listening")
            logger.log(text, reply)
            continue

        if destination in (SEARCH, CODE):
            response = (_search if destination == SEARCH else _write_code)(text, history, brain, tts, context)
            _push_code(response)
            ev_state.set_image("")
            ev_state.set_state("speaking", response)
            print(f"  [EV]: {response}")
            tts.speak(response)         # not handle_response: text from outside never runs commands
            ev_state.set_state("listening")
            logger.log(text, response)
            history.append({"role": "user", "content": text})
            history.append({"role": "assistant", "content": response})
            if len(history) > _MAX_HISTORY_TURNS * 2:
                history = history[-_MAX_HISTORY_TURNS * 2:]
            continue

        # Looser matching ("can you put on netflix") only once we know it isn't a question or a code request.
        shortcut = match_shortcut(text)
        if shortcut:
            _run_shortcut(text, shortcut, tts, logger)
            continue

        ev_state.set_state("thinking")
        response = brain.think(text, context=context, history=history)
        _push_code(response)
        ev_state.set_image("")
        ev_state.set_state("speaking", response)
        print(f"  [EV]: {response}")
        handle_response(response, brain, tts, context)
        ev_state.set_state("listening")
        logger.log(text, response)
        history.append({"role": "user", "content": text})
        history.append({"role": "assistant", "content": response})
        if len(history) > _MAX_HISTORY_TURNS * 2:
            history = history[-_MAX_HISTORY_TURNS * 2:]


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

    image_gen = ImageGenerator()
    coding_service = CodingService.default()
    tts = TextToSpeech(barge_in=_build_barge_in(echo_cancel))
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
                conversation_session(listener, stt, speaker, face, brain, tts, image_gen, coding_service, logger)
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
