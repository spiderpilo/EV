"""EV-terminal — chat with EV by typing, e.g. over SSH from another computer.

The same EV as voice mode (ev/agent), but it never touches the microphone, speakers, webcam or desktop
pet. There is no face/voice check here: whoever can log in to this account can use it, so SSH is the
authentication.
"""
from __future__ import annotations

import os
import signal
import sys
import warnings
from pathlib import Path

from ev.agent.loop import build_agent
from ev.agent.prompt import build_system_prompt
from ev.agent.tools import Frontend, Toolbox
from ev.brain import load_brain
from ev.brain.ollama import BrainError
from ev.coding.service import CodingService
from ev.coding.voice import is_affirmative
from ev.config import INTRO_SCRIPT, INTRO_TRIGGERS
from ev.logger import ConversationLogger

EXIT_WORDS = ("exit", "quit", "bye", "goodbye", "/exit", "/quit")

HELP = """\
  Just type to talk to EV. She decides what to do herself, and shows her reasoning as she goes:
    on this computer   find, read, write, move and delete files, run commands
    online             asks ChatGPT, which searches the web; also draws pictures
    code               has Claude write it, or work inside your projects
  She asks before anything risky, such as deleting. Files she changes are backed up first.

    /clear   forget this conversation      /help   show this
    /exit    leave (or Ctrl+D)             Ctrl+C  stop what she's doing"""


def has_local_display() -> bool:
    """True only when a window we open would appear in front of the person typing."""
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return False
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


class TerminalChat:
    def __init__(self, brain, coding_service, logger, *, ask=input, out=print, stream=None,
                 local_display: bool = False, cwd: Path | None = None):
        self._logger = logger
        self._ask = ask
        self._out = out
        self._stream = stream or (lambda s: print(s, end="", flush=True))
        self._talking = False
        cwd = cwd or Path.cwd()
        frontend = Frontend(
            note=lambda text: out("  " + text.replace("\n", "\n  ")),
            say=lambda text: None,          # the notes already show what she's doing
            confirm=self._confirm,
            show_code=lambda code: out(f"\n{code}\n"),
            show_image=lambda path: out(f"  picture: {path}"),
            local_display=local_display,
        )
        self.agent = build_agent(brain, Toolbox(frontend, coding_service, cwd=cwd),
                                 build_system_prompt(voice=False, cwd=cwd, remote=not local_display), self._on_text)

    def _confirm(self, prompt: str) -> bool:
        answer = self._ask(f"EV: {prompt} [y/N] ").strip()
        return answer.lower() == "y" or is_affirmative(answer)

    def _on_text(self, text: str) -> None:
        if not self._talking:
            self._talking = True
            self._stream("EV: ")
        self._stream(text)

    def handle(self, text: str) -> bool:
        """Answer one message. Returns False when the user wants to leave."""
        text = text.strip()
        lowered = text.lower().rstrip(".?!")
        if not text:
            return True
        if lowered in EXIT_WORDS:
            return False
        if lowered == "/help":
            self._out(HELP)
        elif lowered == "/clear":
            self.agent.reset()
            self._out("EV: Okay, starting fresh.")
        elif text.startswith("/") and " " not in text and "/" not in text[1:]:
            self._out(f"  Unknown command {text}. Try /help.")
        elif lowered in INTRO_TRIGGERS:
            self._out(f"EV: {INTRO_SCRIPT}")
            self._logger.log(text, INTRO_SCRIPT)
        else:
            self._talking = False
            try:
                reply = self.agent.respond(text)
            finally:
                if self._talking:
                    self._stream("\n")
            if not self._talking:
                self._out(f"EV: {reply}")
            self._logger.log(text, reply)
        return True

    def run(self) -> None:
        while True:
            try:
                text = self._ask("\nYou: ")
            except (EOFError, KeyboardInterrupt):
                break
            try:
                if not self.handle(text):
                    break
            except KeyboardInterrupt:
                self._out("\n  (stopped)")
            except EOFError:
                break
            except Exception as e:     # one bad turn shouldn't end the chat
                self._out(f"  Something went wrong: {e}")
        self._out("\nEV: Bye, Piolo.")


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print("EV-terminal — chat with EV by typing (works over SSH).\n\n" + HELP)
        return 0

    # `ssh host .local/bin/EV-terminal` skips the login profile, so `claude` may not be on PATH.
    os.environ["PATH"] = f"{os.environ.get('PATH', '')}{os.pathsep}{Path.home() / '.local' / 'bin'}"
    # A dropped connection should unwind normally, which also stops any running coding agent.
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, lambda *_: sys.exit(1))
    try:
        import readline  # noqa: F401 — gives input() line editing and history
    except ImportError:
        pass

    print("Waking EV up...", flush=True)
    warnings.filterwarnings("ignore")
    try:
        brain = load_brain()
    except KeyboardInterrupt:
        print("\nCancelled.")
        return 130
    except BrainError as e:
        print(f"  {e}")
        return 1

    chat = TerminalChat(brain, CodingService.default(), ConversationLogger(), local_display=has_local_display())
    chat.agent.warm_up()
    print("\nEV: Hello Piolo. (/help for what I can do, /exit to leave)")
    chat.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
